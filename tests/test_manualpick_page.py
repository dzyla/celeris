# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The ManualPick page in a browser (headless Chromium against a running dashboard; skipped without playwright), on the
synthetic micrographs of test_manualpick: one job as a manual and as a learned picker.

  - a fresh job with a few hand picks and no training: "Use my picks only" is offered, pressed, and the job finishes
    with exactly those picks (the dashboard's own queue runs it, without templates);
  - the same job trained: "Pick all micrographs" picks every micrograph, the hand-picked one too - the page shows the
    learned picks added beside the user's (green, counted), a click on one removes it for the next run;
  - a micrograph shown binned (2400 x 1800 px, every third pixel): a click on the canvas is a pick at that place of
    the micrograph, a click on the pick takes it away; a pick whose save fails stops Finish - nothing is started with
    the picks saved before.

    pytest -q tests/test_manualpick_page.py
"""
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

from celeris import manualpick as mp
from celeris.project import Project

from test_manualpick import D, _project


def _post(pg, path, body):
    """A changing request as the page makes it (same origin: the dashboard refuses others)."""
    r = pg.evaluate("""async ([path, body]) => {
        const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
        return {status: r.status, text: await r.text()};
    }""", [path, body])
    assert r["status"] == 200, r
    return json.loads(r["text"])


def _wait(pg, fn, timeout=240.0, why=lambda: ""):
    """Until fn() holds. The pause is the page's (not time.sleep): the browser's events - the confirm dialog a button
    opens after its saves - are answered only while a playwright call runs."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        pg.wait_for_timeout(500)
    raise AssertionError(f"timed out: {why()}")


def flow(tmp_path, shots=None):
    """The whole walk; shots: a folder for screenshots of each state."""
    from playwright.sync_api import sync_playwright
    prj, mc, truth = _project(tmp_path, n_mics=3)
    j = mp.manualpick_job(prj, mc, mp.ManualPickSettings(D))
    root, name = prj.root, j.name
    rng = np.random.default_rng(4)
    few = truth["mic01"][:6] + rng.normal(0, 3.0, (6, 2))
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                          "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    job = lambda: Project(root).job(name)                             # noqa: E731
    kept = lambda m: Project(root).picks(job(), m)                    # noqa: E731
    try:
        for line in p.stdout:
            if "Celeris dashboard on" in line:
                break
        time.sleep(1.0)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1500, "height": 1000})      # (the dashboard has one theme: dark)
            pg.on("dialog", lambda d: d.accept())
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            logs = []
            pg.on("console", lambda m: logs.append(m.text) if m.type == "error" else None)
            url = f"http://127.0.0.1:{port}/project#{name[:3]}"

            def show(tag, sel="#pk-fin"):
                pg.goto("about:blank")                               # (the same address again would not load anew)
                pg.goto(url, wait_until="domcontentloaded")
                pg.wait_for_selector(sel, timeout=60000)
                pg.wait_for_function("document.querySelector('#pk-info') && document.querySelector('#pk-info').textContent.length > 3",
                                     timeout=60000)
                pg.wait_for_timeout(800)
                if shots:
                    pg.screenshot(path=os.path.join(shots, f"{tag}.png"))
                    pg.locator(".pk-fincard").screenshot(path=os.path.join(shots, f"{tag}-finish.png"))

            # 1. a fresh job: both ways shown, neither can be pressed without a pick
            show("1-fresh", "#pk-mine")
            assert pg.is_disabled("#pk-mine") and pg.inner_text("#pk-mine") == "Use my picks only"
            assert pg.inner_text("#pk-run") == "Train a picker on my picks" and pg.is_disabled("#pk-run")
            # 2. six hand picks, nothing trained: my picks only
            _post(pg, "/api/project/manualpick/picks", dict(job=name, stem="mic01", picks=[[x, y, 0] for x, y in few],
                                                              state="reviewed"))
            show("2-picked", "#pk-mine:not([disabled])")
            assert "Writes the 6 picks you have now on 1 micrograph" in pg.inner_text("#pk-path-mine")
            said = lambda: (job().status, pg.inner_text("#pk-err"), errors, logs[-5:])     # noqa: E731
            pg.click("#pk-mine")
            _wait(pg, lambda: job().status == "finished", why=said)
            assert not mp.has_templates(job()) and job().params["picks_from"] == "manual"
            assert [int(kept(m)["keep"].sum()) for m in (1, 2, 3)] == [6, 0, 0]
            assert np.allclose(np.sort(kept(1)["xy_a"][:, 0]), np.sort(np.round(few[:, 0], 1)), atol=0.06)
            show("3-mine-done", "#pk-mine")
            assert "your picks only" in pg.inner_text("#pk-fin") and "the output is your 6 picks" in pg.inner_text("#pk-next")
            # 3. the same job as a learned picker: 40 hand picks of mic01's 81 particles, trained, Pick all
            mine = truth["mic01"][:40] + rng.normal(0, 3.0, (40, 2))
            _post(pg, "/api/project/manualpick/picks", dict(job=name, stem="mic01", picks=[[x, y, 0] for x, y in mine],
                                                              state="reviewed"))
            assert _post(pg, "/api/project/manualpick/train", dict(job=name))["version"] == 1
            show("4-trained", "#pk-rpm")
            fin = pg.inner_text("#pk-fin")                             # the output (6 picks) and the picks now (40): told apart
            assert "The job's output now (last run, your picks only): 6 picks" in fin, fin
            assert "You have 40 picks now: finish again to put them in the output." in fin
            assert "Writes the 40 picks you have now on 1 micrograph" in fin
            assert pg.inner_text("#pk-run") == "Pick all micrographs" and pg.is_checked("#pk-rpm")
            assert not pg.is_disabled("#pk-mine")                        # my picks only stays possible after training
            pg.click("#pk-run")
            _wait(pg, lambda: job().status == "finished" and job().params["picks_from"] == "both", why=said)
            p1 = kept(1)
            src = p1["source"][p1["keep"]]
            n_add = int((src == 0).sum())
            assert int((src == 1).sum()) == 40 and n_add >= 25, (int((src == 1).sum()), n_add)
            show("5-all-done", "#pk-rpm")
            pg.wait_for_function("document.querySelector('#pk-info').textContent.includes('added by the trained picker')",
                                 timeout=60000)
            info = pg.inner_text("#pk-info")
            assert "40 yours" in info and f"{n_add} added by the trained picker" in info, info
            assert f"+{n_add}" in pg.inner_text("#pk-list .pk-row.on")
            if shots:
                pg.locator("#pk-c").screenshot(path=os.path.join(shots, "5-micrograph.png"))
            assert not errors, errors
            b.close()
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


def _browser():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            pw.chromium.launch().close()
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright and its Chromium")


def test_clicks_on_a_binned_micrograph_and_a_failed_save(tmp_path):
    _browser()
    from playwright.sync_api import sync_playwright
    from celeris.preprocess import CTFFit
    from test_manualpick import APIX
    W, H = 2400, 1800                                                   # shown at 800 x 600: one pixel = 3
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(apix=APIX, dose_total=50.0, bin=1.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1,
                                       patch_ctf="off", movies=imp.id), [imp], "syn")
    for i in (1, 2):
        with prj._db() as c:
            c.execute("INSERT INTO movies VALUES (?,?,?,?,?,?,?)", (i, f"/syn/big{i:02d}.tif", f"big{i:02d}", "",
                                                                     f"{i:064x}", imp.id, 0.0))
        path = os.path.join(mc.data_path, "Micrographs", f"big{i:02d}.mrc")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        prj.write_mrc(path, np.random.default_rng(i).normal(0, 1, (H, W)).astype(np.float32), APIX, "float32")
        prj.add_micrograph(mc, i, path, APIX, (H, W), CTFFit(15000.0, 15000.0, 0.0, 6.0, 0.0, {}))
    prj.set_status(imp, "finished", dict(movies=2))
    prj.set_status(mc, "finished", dict(micrographs=2))
    j = mp.manualpick_job(prj, mc, mp.ManualPickSettings(D))
    root, name = prj.root, j.name
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                          "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    job = lambda: Project(root).job(name)                             # noqa: E731
    saved = lambda: mp.load_state(job())["mics"].get("1", {}).get("picks", [])    # noqa: E731
    try:
        for line in p.stdout:
            if "Celeris dashboard on" in line:
                break
        time.sleep(1.0)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1500, "height": 1000})
            asked = []
            pg.on("dialog", lambda d: (asked.append(d.message), d.accept()))
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pics, hold = [], [True]                                      # the second micrograph's picture: held
            pg.route("**/micraw.png*", lambda r: pics.append(r) if hold and "big02" in r.request.url else r.continue_())
            pg.goto(f"http://127.0.0.1:{port}/project#{name[:3]}", wait_until="domcontentloaded")
            pg.wait_for_selector("#pk-mine", timeout=60000)
            pg.wait_for_function("document.querySelector('#pk-info') && document.querySelector('#pk-info').textContent.length > 3",
                                 timeout=60000)
            pg.wait_for_timeout(1500)                                   # (the micrograph drawn, the canvas its size)
            box = pg.locator("#pk-c").bounding_box()
            assert abs(box["width"] / box["height"] - W / H) < 0.02, box

            def click(fx, fy):                                           # (where the canvas is now: the page scrolls)
                pg.locator("#pk-c").scroll_into_view_if_needed()
                bx = pg.locator("#pk-c").bounding_box()
                pg.mouse.click(bx["x"] + fx * bx["width"], bx["y"] + fy * bx["height"])

            def near(q, fx, fy):                                         # within 2 shown pixels of the place clicked
                return abs(q[0] - fx * W * APIX) < 6 * APIX and abs(q[1] - fy * H * APIX) < 6 * APIX
            assert pg.is_disabled("#pk-mine")
            click(0.25, 0.6)                                             # a pick at (600, 1080) px = (1200, 2160) A
            pg.wait_for_selector("#pk-mine:not([disabled])", timeout=5000)   # one pick: my picks can be used, at once
            _wait(pg, lambda: len(saved()) == 1, 30, lambda: (saved(), pg.inner_text("#pk-saved")))
            assert near(saved()[0], 0.25, 0.6) and saved()[0][2] == 0, saved()
            click(0.8, 0.3)
            _wait(pg, lambda: len(saved()) == 2, 30, lambda: saved())
            assert near(saved()[1], 0.8, 0.3), saved()
            click(0.25, 0.6)                                             # on the first pick: that one goes
            _wait(pg, lambda: len(saved()) == 1, 30, lambda: saved())
            assert near(saved()[0], 0.8, 0.3), saved()
            # a click while the next micrograph loads belongs to the micrograph still on the canvas (the save that
            # followed wrote the next micrograph, unchanged: the pick was lost)
            held = []
            pg.route("**/api/project/manualpick/mic?*", lambda r: held.append(r) if not held else r.continue_())
            pg.locator("#pk-list .pk-row").nth(1).click()
            _wait(pg, lambda: len(held) >= 1, 20, lambda: "the next micrograph was not asked for")
            click(0.4, 0.4)
            pg.wait_for_timeout(100)
            for r in list(held):
                r.continue_()
            pg.unroute("**/api/project/manualpick/mic?*")
            _wait(pg, lambda: len(saved()) == 2, 30, lambda: (saved(), mp.load_state(job())["mics"]))
            assert near(saved()[1], 0.4, 0.4) and "2" not in mp.load_state(job())["mics"]
            # the next micrograph's state is there, its picture not yet (held since the page opened): the canvas
            # still shows the first one - a click on it is no pick (it was a pick on the next micrograph, at a place
            # the user never saw there). With its picture shown, the click is a pick on it.
            pg.wait_for_function("document.querySelector('#pk-info').textContent.includes('0 yours')", timeout=30000)
            assert pics, "the second micrograph's picture was not asked for"
            click(0.6, 0.6)
            pg.wait_for_timeout(700)
            assert "0 yours" in pg.inner_text("#pk-info") and "2" not in mp.load_state(job())["mics"]
            hold.clear()
            for r in list(pics):
                r.continue_()
            pg.wait_for_timeout(2500)
            click(0.6, 0.6)
            _wait(pg, lambda: len(mp.load_state(job())["mics"].get("2", {}).get("picks", [])) == 1, 30,
                  lambda: (mp.load_state(job())["mics"], pg.inner_text("#pk-info")))
            assert near(mp.load_state(job())["mics"]["2"]["picks"][0], 0.6, 0.6)
            pg.locator("#pk-list .pk-row").nth(0).click()                # back on the first micrograph
            pg.wait_for_function("document.querySelector('#pk-info').textContent.includes('2 yours')", timeout=30000)
            pg.wait_for_timeout(1500)
            # a save that fails: Finish starts nothing (it ran with the picks saved before)
            pg.route("**/api/project/manualpick/picks*", lambda r: r.abort())
            click(0.5, 0.5)
            pg.wait_for_function("document.querySelector('#pk-saved').textContent.startsWith('not saved')", timeout=30000)
            pg.click("#pk-mine")
            pg.wait_for_function("document.querySelector('#pk-err').textContent.includes('could not be saved')",
                                 timeout=30000)
            pg.wait_for_timeout(1500)
            assert not asked and job().status == "waiting" and len(saved()) == 2, (asked, job().status)
            pg.unroute("**/api/project/manualpick/picks*")               # the connection back: saved, then it runs
            runs = []                                                    # while the run is being queued: no edit
            pg.route("**/api/project/manualpick/run", lambda r: runs.append(r))
            pg.click("#pk-mine")
            _wait(pg, lambda: len(runs) == 1, 30, lambda: (asked, pg.inner_text("#pk-err")))
            click(0.7, 0.7)
            pg.wait_for_timeout(700)
            assert "3 yours" in pg.inner_text("#pk-info") and len(saved()) == 3, pg.inner_text("#pk-info")
            runs[0].continue_()
            pg.unroute("**/api/project/manualpick/run")
            _wait(pg, lambda: job().status == "finished", why=lambda: (job().status, pg.inner_text("#pk-err"), asked))
            assert len(asked) == 1 and "exactly your 4 picks on 2 micrographs" in asked[0], asked
            out = Project(root).picks(job(), 1)
            assert int(out["keep"].sum()) == 3 and any(near(q, 0.5, 0.5) for q in out["xy_a"]) \
                and any(near(q, 0.8, 0.3) for q in out["xy_a"])
            assert not errors, errors
            b.close()
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


def test_one_job_is_a_manual_and_a_learned_picker(tmp_path):
    _browser()
    flow(tmp_path)


if __name__ == "__main__":                              # python tests/test_manualpick_page.py WORKDIR SHOTS
    import pathlib
    flow(pathlib.Path(sys.argv[1]), sys.argv[2])
