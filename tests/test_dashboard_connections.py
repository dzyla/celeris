# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A job page's connections band (web/connections.js) and the command palette (web/palette.js), in a real browser
(headless Chromium; skipped without playwright), and the job payload's dependents_as (which of a dependent's settings
name the job) without one."""
import os
import socket
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_dashboard_nav import _project  # noqa: E402


def _with_denmod(root):
    """test_dashboard_nav's project (two refinements, a final mark) and a DensityModify on the first one."""
    import celeris as cel
    names = _project(root)
    st = cel.open(root).store
    a = st.job(names[0])
    dm = st.new_job("DensityModify", dict(maps=a.id), [a], "dm")
    st.set_status(dm, "finished", dict(resolution_input_a=8.0, resolution_a=7.5))
    return names, dm.name


def test_names_job_and_dependents_as(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.jobinputs import names_job
    assert names_job(31, 31) == [0] and names_job("31:2", 31) == [2] and names_job("12, 31", 31) == [0]
    assert names_job(True, 1) == [] and names_job(30, 31) == [] and names_job("031_refine3d", 31) == [0]
    root = str(tmp_path / "prj")
    names, dm = _with_denmod(root)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=root))
    j = c.get("/api/project/job", params=dict(job=names[0]), headers={"x-celeris-project": root}).json()
    assert j["dependents"] == [dm] and j["dependents_as"][dm] == {"maps": [0]}   # (its fsc_leakage 1 is not job 1)


def test_no_numeric_setting_reads_as_a_role(tmp_path):
    """Only references give a dependent's role (jobinputs.reference_keys: inputs, job-choice settings, legacy reference
    keys): jobs made with their real settings - a DensityModify's smooth_shells 2 / components 3 / cls 1, an Extract's
    gate_defaults 2, every job's fsc_leakage 1 - named jobs 1, 2 and 3 as roles before."""
    from fastapi.testclient import TestClient
    import celeris as cel
    from celeris import webapp
    from celeris.denmod import DensityModifySettings
    from celeris.jobinputs import reference_keys
    from celeris.jobspec import params_of
    from celeris.pipeline import ExtractSettings
    root = str(tmp_path / "prj")
    names = _project(root)                                   # Refine3D jobs 1 and 2
    st = cel.open(root).store
    made = {}
    for k, a in enumerate(names):
        rj = st.job(a)
        dm = st.new_job("DensityModify", dict(params_of(DensityModifySettings(cls=1 if k == 0 else 0)), maps=rj.id),
                        [rj], f"dm{k}")
        made[a] = dm.name
    root2 = str(tmp_path / "prj2")
    st2 = cel.open(root2, create=True).store
    imp = st2.new_job("Import", {}, [], "imp")               # job 1
    mc = st2.new_job("MotionCtf", dict(apix=1.0, movies=imp.id), [imp], "mc")      # job 2
    ex = st2.new_job("Extract", dict(params_of(ExtractSettings()), micrographs=mc.id, gate_defaults=2), [mc], "ex")
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=root))
    for a, dm in made.items():
        j = c.get("/api/project/job", params=dict(job=a), headers={"x-celeris-project": root}).json()
        assert j["dependents_as"][dm] == {"maps": [0]}, j["dependents_as"]
    c2 = TestClient(webapp.create(str(tmp_path / "web2"), project_dir=root2))
    j = c2.get("/api/project/job", params=dict(job=mc.name), headers={"x-celeris-project": root2}).json()
    assert j["dependents_as"][ex.name] == {"micrographs": [0]}, j["dependents_as"]
    for t in ("DensityModify", "Extract"):                   # (no ordinary setting is a reference)
        assert not {"smooth_shells", "components", "cls", "gate_defaults", "fsc_leakage"} & reference_keys(t)


def test_connections_band_and_palette(tmp_path):
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    root = str(tmp_path / "prj")
    names, dm = _with_denmod(root)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                          "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:
            if "Celeris dashboard on" in line:
                break
        time.sleep(1.0)
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch()
                pg = b.new_page(viewport={"width": 1400, "height": 900})
                errors = []
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(f"http://127.0.0.1:{port}/project#{names[0][:3]}", wait_until="domcontentloaded")
                pg.wait_for_selector(".conn", timeout=30000)
                used = pg.inner_text(".conn .conn-out")
                pg.goto(f"http://127.0.0.1:{port}/project#{dm[:3]}")
                pg.wait_for_selector('.jpage[data-type="DensityModify"] .conn', timeout=30000)
                ins = pg.inner_text(".conn .conn-in")
                made = pg.inner_text(".conn .conn-made")
                pg.click(".conn .conn-in .conn-row")         # the input opens its job
                pg.wait_for_selector('.jpage[data-type="Refine3D"]', timeout=15000)
                back_to = pg.evaluate("location.hash")
                # the palette: Ctrl+K, a job number, Enter
                pg.keyboard.press("ControlOrMeta+k")         # (palette.js: Cmd+K on macOS, Ctrl+K elsewhere)
                pg.wait_for_selector("dialog.pal[open]", timeout=5000)
                pg.keyboard.type(names[1][:3]); pg.keyboard.press("Enter")
                pg.wait_for_timeout(1200)
                jumped = pg.evaluate("location.hash")
                pg.keyboard.press("/"); pg.keyboard.type("new density")
                first = pg.inner_text("#pall .pali.on")
                pg.keyboard.press("Escape")
                closed = not pg.evaluate("!!document.querySelector('dialog.pal[open]')")
                # a job form's summary above Add to the queue: what it reads (with the role), makes, changed settings
                pg.evaluate("jobForm('DensityModify')")
                pg.wait_for_function("() => /Reads/i.test((document.getElementById('fsum') || {}).textContent || '')", timeout=15000)
                fsum = pg.inner_text("#fsum")
                # the tab's title and a notification for a job that ended while the tab was hidden (notify.js)
                tab = pg.evaluate("""() => { window.__n = []; window.Notification = function (t) { window.__n.push(t); };
                    window.Notification.permission = 'granted'; localStorage.setItem('celeris-notify', '1');
                    Object.defineProperty(document, 'hidden', {get: () => true, configurable: true});
                    const js = jobs.map(j => ({...j})); js[0] = {...js[0], status: 'running'};
                    CelerisNotify.update(js, '/x/demo'); const t1 = document.title;
                    js[0] = {...js[0], status: 'finished'}; CelerisNotify.update(js, '/x/demo');
                    return [t1, document.title, window.__n]; }""")
                # the band folds to one line, kept across pages and reloads
                pg.goto(f"http://127.0.0.1:{port}/project#{names[0][:3]}")
                pg.wait_for_selector(".conn .conn-fold", timeout=30000)
                pg.click(".conn .conn-fold")
                pg.reload(); pg.wait_for_selector(".conn", timeout=30000)
                fold = pg.evaluate("[document.querySelector('.conn').classList.contains('folded'), document.querySelector('.conn .conn-sum').innerText]")
                b.close()
        except Exception as ex:                          # noqa: BLE001 - no browser installed
            if "Executable doesn't exist" in str(ex) or "playwright install" in str(ex):
                pytest.skip("needs playwright's Chromium")
            raise
    finally:
        p.terminate()
        p.wait(timeout=30)
    assert "as Half maps" in used and dm[:3] in used, used
    assert "Half maps" in ins and names[0][:3] in ins, ins
    assert "map" in made and "7.50" in made, made
    assert back_to == "#" + names[0][:3]
    assert jumped == "#" + names[1][:3]
    assert first.startswith("New: Density modification") and closed, first
    assert "as Half maps" in fsum and "defaults" in fsum.lower() and "map" in fsum, fsum
    assert tab[0] == "1 running · demo · Celeris" and tab[1] == "(1) demo · Celeris", tab
    assert len(tab[2]) == 1 and tab[2][0].endswith("finished"), tab
    assert fold[0] and "Used by" in fold[1] and dm[:3] in fold[1], fold
    assert not errors, errors


def test_job_payload_holds_what_the_job_made(tmp_path):
    """The Made band lists the job's own outputs: an imported map without half maps, mask or model holds only the map
    (the band listed the type's 'half maps, mask, atomic model' while the page said 'no half maps')."""
    import numpy as np
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.maputil import write_mrc
    root = str(tmp_path / "prj")
    names, _ = _with_denmod(root)
    import celeris as cel
    st = cel.open(root).store
    im = st.new_job("ImportMap", dict(path="x.mrc", emdb_id="", pdb_id="", half1="", half2="", mask=""), [], "nohalves")
    write_mrc(im.out("map.mrc"), np.zeros((8, 8, 8), np.float32), 1.0)
    st.set_status(im, "finished", dict(resolution_a=4.0))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=root))
    j = c.get("/api/project/job", params=dict(job=im.name), headers={"x-celeris-project": root}).json()
    assert "map" in j["holds"] and not {"halves", "mask", "model"} & set(j["holds"])
    r = c.get("/api/project/job", params=dict(job=names[0]), headers={"x-celeris-project": root}).json()
    assert "map" in r["holds"]
