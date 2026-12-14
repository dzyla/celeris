# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The New job form's setters in a real browser (headless Chromium; skipped without playwright): a preset or a pasted
set of settings writing a setting that is off the form (uimeta.HIDDEN_SETTINGS: carried as a hidden input, a bool read
by its value) reaches what the form submits."""
import os

import pytest

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")


def _page(pw, body):
    b = pw.chromium.launch()
    pg = b.new_page()
    pg.set_content(f"<html><body><div class='form2'>{body}</div></body></html>")
    pg.add_script_tag(content="window.$ = s => document.querySelector(s); window.PresetMerge = {same: (a, b) => a === b};")
    pg.add_script_tag(content=open(os.path.join(WEB, "presets.js"), encoding="utf-8").read())
    # what dash.js's Run button reads for one setting (its collector, the same expression)
    pg.add_script_tag(content="window.collect = (f) => { const el = $('#f_' + f.name); return f.kind === 'bool' && "
                              "el.type !== 'hidden' ? el.checked : el.value; };")
    return b, pg

def test_preset_writes_a_hidden_bool_that_the_form_submits():
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    with sync_playwright() as pw:
        try:
            b, pg = _page(pw, '<input type="hidden" id="f_noise_start" value="false">'
                              '<div class="fr"><input type="checkbox" id="f_subpixel"><span>off</span></div>')
        except Exception as e:                          # noqa: BLE001 - no browser installed
            pytest.skip(f"no browser: {e}")
        try:
            f = dict(name="noise_start", kind="bool")
            pg.evaluate("f => presetSetField('Refine3D', f, true)", f)
            assert pg.evaluate("f => collect(f)", f) == "true"          # (not .checked on the hidden input: "false")
            pg.evaluate("f => presetSetField('Refine3D', f, false)", f)
            assert pg.evaluate("f => collect(f)", f) == "false"
            g = dict(name="subpixel", kind="bool")                       # a drawn switch: unchanged
            pg.evaluate("g => presetSetField('Refine3D', g, 'true')", g)
            assert pg.evaluate("g => collect(g)", g) is True
        finally:
            b.close()

def _skip_without_browser(pw):
    try:
        b = pw.chromium.launch()
    except Exception as e:                              # noqa: BLE001
        pytest.skip(f"no browser: {e}")
    return b

def test_pasting_a_hidden_choice_selects_it():
    """A choice off the list (uimeta.HIDDEN_CHOICES) written by a preset or a paste: an option is added, marked, and
    selected (it stayed on the old value before)."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    with sync_playwright() as pw:
        _skip_without_browser(pw).close()
        b, pg = _page(pw, '<select id="f_patch_ctf"><option value="auto">auto</option>'
                          '<option value="off">off</option></select>')
        try:
            f = dict(name="patch_ctf", kind="str", hidden_choices=[["apply", "apply", "Hidden from the list: worse"]])
            pg.evaluate("f => presetSetField('MotionCtf', f, 'apply')", f)
            assert pg.evaluate("f => collect(f)", f) == "apply"
            assert "hidden" in pg.inner_text("#f_patch_ctf option[value=apply]")
        finally:
            b.close()

def test_settings_of_another_mode_are_hidden_and_sent_at_their_default():
    """uimeta.WHEN rows: hidden (display none, with project.html's stylesheet: .fr is a grid) unless the setting they
    depend on has one of their values; shown again when it changes; dash.js sends the default while hidden."""
    import re
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    html = open(os.path.join(WEB, "project.html"), encoding="utf-8").read()
    css = "\n".join(re.findall(r"<style>(.*?)</style>", html, re.S))
    dash = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    fns = dash[dash.index("function whenOn(f)"):]
    with sync_playwright() as pw:
        b = _skip_without_browser(pw)
        try:
            pg = b.new_page()
            pg.set_content(f"<html><head><style>{css}</style></head><body><div class='form2'>"
                           "<div class='fr'><label>Mode</label><div><select id='f_mode'><option value='template'>t"
                           "</option><option value='learned'>l</option></select></div></div>"
                           "<div class='fr' id='row'><label>Steps</label><div><input id='f_steps' value='4000'></div>"
                           "</div></div></body></html>")
            pg.add_script_tag(content=fns)
            t = dict(settings=[dict(name="steps", default=1500, when=dict(setting="mode", values=["learned"]))])
            pg.evaluate("t => { window.T = t; formWhen(t); }", t)
            assert pg.evaluate("getComputedStyle(document.getElementById('row')).display") == "none"
            assert pg.evaluate("whenOn(T.settings[0])") is False      # (the Run button then sends the default)
            pg.select_option("#f_mode", "learned")
            assert pg.evaluate("getComputedStyle(document.getElementById('row')).display") != "none"
            assert pg.evaluate("whenOn(T.settings[0])") is True
        finally:
            b.close()

def _dashboard(tmp_path, extra=None):
    """A dashboard server on a project with two refinements (test_dashboard_nav's), as test_dashboard_connections."""
    import socket
    import subprocess
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_dashboard_nav import _project
    root = str(tmp_path / "prj")
    names = _project(root)
    if extra is not None:                               # (more jobs, before the server reads the project)
        from celeris.project import Project
        names = names + extra(Project(root))
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                          "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "Celeris dashboard on" in line:
            break
    return p, port, root, names

def _run_payload(pg, what="new"):
    """Click Run on the open form; the settings it posted to /api/project/<what> (new, or edit for a form editing a
    job; the request is answered, not made)."""
    pg.route(f"**/api/project/{what}", lambda r: r.fulfill(status=400, content_type="application/json",
                                                           body='{"error": "test: not made"}'))
    with pg.expect_request(lambda r: r.method == "POST" and r.url.endswith(f"/api/project/{what}")) as req:
        pg.click("#frun")
    import json
    return json.loads(req.value.post_data)["settings"]

def test_dashboard_run_posts_a_hidden_bool_from_a_copy_and_from_a_preset(tmp_path):
    """In the real dashboard: a Sharpen form for a copied job holding pocs on (a setting off the form) posts pocs true;
    one where a preset / paste writes pocs posts what was written - not the hidden input's .checked."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import time
    proc, port, root, names = _dashboard(tmp_path)
    try:
        time.sleep(1.0)
        with sync_playwright() as pw:
            b = _skip_without_browser(pw)
            try:
                pg = b.new_page(viewport={"width": 1400, "height": 900})
                pg.goto(f"http://127.0.0.1:{port}/project", wait_until="domcontentloaded")
                pg.wait_for_function("Object.keys(types).length > 0", timeout=30000)
                rid = int(names[0][:3])
                pg.evaluate("rid => jobForm('Sharpen', {refine: rid, pocs: true})", rid)
                pg.wait_for_selector("#frun", timeout=15000)
                assert pg.evaluate("document.getElementById('f_pocs').type") == "hidden"
                assert str(_run_payload(pg)["pocs"]).lower() == "true"
                pg.evaluate("rid => jobForm('Sharpen', {refine: rid})", rid)
                pg.wait_for_selector("#frun", timeout=15000)
                pg.evaluate("presetSetField('Sharpen', types.Sharpen.settings.find(f => f.name === 'pocs'), true)")
                assert str(_run_payload(pg)["pocs"]).lower() == "true"
            finally:
                b.close()
    finally:
        proc.terminate()


def test_dashboard_run_posts_when_rows_refs_and_mask_auto(tmp_path):
    """In the real dashboard, Run's posted settings: Refine3D mask "" is the automatic mask, so mask_tighten is shown
    and sent as set; with a mask that does not take it (mask 12) its row is hidden and its default sent; a TomoPick
    whose mode hides its surfaces (a job reference): a new form does not send them, an edit shows and sends them (the
    job refuses them and says to clear them); TomoMotionCtf flip_y
    "" is shown and sent as no."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import time
    def tomo(p):
        out = []
        for t, lab in (("TomoReconstruct", "tr"), ("MembraneSegment", "seg")):
            j = p.new_job(t, {}, [], lab)
            p.set_status(j, "finished", {})
            out.append(p.job(j.id).name)
        tj, sj = p.job(out[0]), p.job(out[1])
        q = p.new_job("TomoPick", dict(mode="membrane", surfaces=str(sj.id), diameter_a=200.0, tomograms=tj.id),
                      [tj, sj], "q")                    # (a queued job to edit)
        p.set_status(q, "queued", {})
        return out + [p.job(q.id).name]
    proc, port, root, names = _dashboard(tmp_path, tomo)
    try:
        time.sleep(1.0)
        with sync_playwright() as pw:
            b = _skip_without_browser(pw)
            try:
                pg = b.new_page(viewport={"width": 1400, "height": 900})
                pg.goto(f"http://127.0.0.1:{port}/project", wait_until="domcontentloaded")
                pg.wait_for_function("Object.keys(types).length > 0", timeout=30000)
                rid, tid, sid, qname = int(names[0][:3]), int(names[-3][:3]), int(names[-2][:3]), names[-1]

                def form(t, params):
                    pg.evaluate("([t, p]) => jobForm(t, p)", [t, params])
                    pg.wait_for_selector("#frun", timeout=15000)

                def hidden(name):
                    return pg.evaluate("n => document.getElementById('f_' + n).closest('.fr').hidden", name)
                form("Refine3D", {"particles": rid, "mask": "", "mask_tighten": "edges"})
                assert not hidden("mask_tighten")
                assert _run_payload(pg)["mask_tighten"] == "edges"
                form("Refine3D", {"particles": rid, "mask": "12", "mask_tighten": "edges"})
                assert hidden("mask_tighten")
                assert _run_payload(pg)["mask_tighten"] == "off"
                form("TomoPick", {"tomograms": tid, "mode": "blob", "surfaces": sid, "diameter_a": 200})
                assert hidden("surfaces")                       # a new form: a reference its mode hides is not sent
                assert str(_run_payload(pg)["surfaces"]) in ("", "0")
                pg.evaluate("([p, e]) => jobForm('TomoPick', p, e)",
                            [{"tomograms": tid, "mode": "blob", "surfaces": sid, "diameter_a": 200}, qname])
                pg.wait_for_selector("#frun", timeout=15000)
                assert not hidden("surfaces")                   # an edit: shown while it names a job, and sent
                assert str(_run_payload(pg, "edit")["surfaces"]) == str(sid)
                form("TomoMotionCtf", {"flip_y": ""})
                assert pg.evaluate("document.getElementById('f_flip_y').value") == "no"
                form("TomoMotionCtf", {"flip_y": "yes"})        # a paste / preset of "": no, not left as it was
                pg.evaluate("presetSetField('TomoMotionCtf', "
                            "types.TomoMotionCtf.settings.find(f => f.name === 'flip_y'), '')")
                assert pg.evaluate("document.getElementById('f_flip_y').value") == "no"
            finally:
                b.close()
    finally:
        proc.terminate()
