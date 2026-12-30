# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The nodes view's panels (web/jobgraph.js) and the Live stream dialog (web/live.js) in headless Chromium against a
dashboard on an empty temporary project (CPU, ~1 min); the graph and the node routes answered by a stand-in for api():
- a node's settings changed (on the server, or by its panel) are what its panel shows next: the drawing's signature
  held no settings, so a poll with only a setting changed kept the old nodes and the panel opened on them;
- a draft's Run once / All settings / Add to Live whose project was switched while its settings were saved sends
  nothing to the other project;
- an emptied trigger number is sent (null: its usual value), one being typed ("1e") is refused, and a switch the node
  never stored is not sent as changed;
- the stream dialog of a busy job (no default answer) opens without an error and answers on OK;
- a form opened from the command palette ("New: X") while a running Live stream's form was shown is a new job's form:
  its button no longer says "Apply to the running job" and Save does not send its settings to the stream.
Skipped without playwright and its Chromium."""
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
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("jgpanel")
    root = str(tmp / "prj")
    Project(root)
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


# api() for the graph and the node routes: the graph from window.__graph, every call recorded (url, body, project);
# a call to window.__hold.url waits until __hold.go() (the rest of the page talks to the dashboard as usual)
STUB = """() => {
  const real = api;
  window.__calls = [];
  window.__hold = null;
  window.api = async (url, body, o = {}) => {
    if (!/^\\/api\\/project\\/(jobgraph|session\\/branch)/.test(url)) return real(url, body, o);
    __calls.push({url, body: body === undefined ? null : JSON.parse(JSON.stringify(body)), project: o.project === undefined ? PROJECT : o.project});
    if (url === '/api/project/jobgraph') return JSON.parse(JSON.stringify(window.__graph));
    if (window.__hold && window.__hold.url === url) await window.__hold.p;
    if (url === '/api/project/jobgraph/draft/settings') return {draft: body.id, settings: {...body.settings}};
    return {};
  };
  window.api.bound = () => { const at = PROJECT; return (url, body, o = {}) => window.api(url, body, {...o, project: at}); };
  try { localStorage.setItem('celeris.liveview', 'nodes'); } catch (e) {}
  if (!document.getElementById('jgtest')) document.body.insertAdjacentHTML('afterbegin', '<div id="jgtest" style="position:relative;width:1200px"></div>');
  window.__node = (id, extra) => Object.assign({id, type: 'Class2D', name: String(id).padStart(3, '0') + '_Class2D', title: 'Class2D',
    status: 'finished', inputs: [{name: 'particles', kinds: ['particles']}], outputs: ['classes'], settings: []}, extra || {});
}"""


def _page(dash):
    from urllib.parse import quote
    pg = dash["browser"].new_page(viewport={"width": 1400, "height": 900})
    pg.set_default_timeout(60000)
    errs = []
    pg.on("pageerror", lambda e: errs.append(f"{e}\n{e.stack or ''}"))
    pg.goto(f"http://127.0.0.1:{dash['port']}/project?project={quote(dash['root'])}", wait_until="domcontentloaded")
    pg.wait_for_function("typeof jgPanel === 'function' && typeof jobGraphDraw === 'function' && typeof liveStreamAsk "
                         "=== 'function' && !!PROJECT && typeof types === 'object' && !!types && Object.keys(types).length > 0")
    pg.evaluate(STUB)
    return pg, errs


def _draw(pg, graph):
    pg.evaluate("g => { window.__graph = g; return jobGraphDraw(document.getElementById('jgtest')); }", graph)


def test_a_setting_changed_since_the_last_drawing_is_what_the_panel_shows(dash):
    pg, errs = _page(dash)
    g = pg.evaluate("() => ({nodes: [__node('d1', {draft: true, status: 'draft', settings: [{key: 'n_classes', label: 'classes', value: 10}]})], edges: [], kinds: [], modes: {}})")
    _draw(pg, g)
    assert pg.evaluate("jgData.by['d1'].settings[0].value") == 10
    g["nodes"][0]["settings"][0]["value"] = 25                  # (changed on the server: nothing else in the drawing)
    _draw(pg, g)
    assert pg.evaluate("jgData.by['d1'].settings[0].value") == 25
    pg.evaluate("jgPanel(document.getElementById('jgtest'), jgData.by['d1'])")
    assert pg.input_value("#jg-menu [data-s='n_classes']") == "25"
    # the panel's own change, stored by "All settings..." and its form left: the node holds it before the next drawing
    pg.fill("#jg-menu [data-s='n_classes']", "40")
    pg.evaluate("window.__form = []; window.jobForm = (t, v) => { if (v && v.__graph_draft) __form.push([t, v]); }")
    pg.click("#jg-menu [data-form]")
    pg.wait_for_function("__calls.some(c => c.url === '/api/project/jobgraph/draft/settings') && __form.length")
    assert pg.evaluate("__calls.find(c => c.url === '/api/project/jobgraph/draft/settings').body.settings") == {"n_classes": 40}
    t, vals = pg.evaluate("__form[0]")
    assert t == "Class2D" and vals["n_classes"] == 40 and vals["__graph_draft"] == "d1"
    pg.wait_for_function("jgData.by['d1'].settings[0].value === 40")
    pg.evaluate("jgPanel(document.getElementById('jgtest'), jgData.by['d1'])")
    assert pg.input_value("#jg-menu [data-s='n_classes']") == "40"
    assert not errs, errs


@pytest.mark.parametrize("button", ["run", "form", "add"])
def test_a_draft_panel_sends_nothing_to_a_project_switched_to_meanwhile(dash, button):
    pg, errs = _page(dash)
    g = pg.evaluate("() => ({nodes: [__node('d1', {draft: true, status: 'draft', settings: [{key: 'n_classes', label: 'classes', value: 10}]})], edges: [], kinds: [], modes: {}})")
    _draw(pg, g)
    here = pg.evaluate("PROJECT")
    pg.evaluate("""() => { let go; const p = new Promise(r => { go = r; });
      window.__hold = {url: '/api/project/jobgraph/draft/settings', p, go};
      jgPanel(document.getElementById('jgtest'), jgData.by['d1']); }""")
    pg.evaluate("window.__form = []; window.jobForm = (t, v) => { if (v && v.__graph_draft) __form.push([t, v]); }")
    pg.fill("#jg-menu [data-s='n_classes']", "12")
    pg.click(f"#jg-menu [data-{button}]")
    pg.wait_for_function("__calls.some(c => c.url === '/api/project/jobgraph/draft/settings')")
    pg.evaluate("() => { window.__was = PROJECT; PROJECT = '/another/project'; __hold.go(); }")
    pg.wait_for_function("!document.getElementById('jg-menu')")    # (the click's handler past its second step)
    time.sleep(0.2)
    calls, form = pg.evaluate("[__calls.map(c => [c.url, c.project]), __form.length]")
    pg.evaluate("PROJECT = window.__was")
    assert ["/api/project/jobgraph/draft/settings", here] in calls
    sent = [u for u, _ in calls if u not in ("/api/project/jobgraph", "/api/project/jobgraph/draft/settings")]
    assert sent == [] and form == 0, (calls, form)
    assert not errs, errs


def test_an_emptied_trigger_number_is_sent_and_an_unstored_switch_is_not(dash):
    pg, errs = _page(dash)
    node = pg.evaluate("""() => __node('b1', {branch: true, status: 'running', state: 'running', modes: ['every_n'],
      fields: ['n', 'last_at_end'], trigger: {mode: 'every_n', n: 100}, trigger_text: 'every 100 new',
      settings: [{key: 'n_classes', label: 'classes', value: 10}]})""")
    _draw(pg, dict(nodes=[node], edges=[], kinds=[], modes={}))
    host = "document.getElementById('jgtest')"
    pg.evaluate(f"jgPanel({host}, jgData.by['b1'])")
    pg.click("#jg-menu [data-save]")                            # untouched: last_at_end shown on, never stored
    time.sleep(0.5)
    assert not pg.evaluate("__calls.filter(c => c.url === '/api/project/session/branch').length")
    pg.evaluate(f"jgPanel({host}, jgData.by['b1'])")
    pg.fill("#jg-menu [data-f='n']", "")
    pg.click("#jg-menu [data-save]")
    pg.wait_for_function("__calls.some(c => c.url === '/api/project/session/branch')")
    body = pg.evaluate("__calls.find(c => c.url === '/api/project/session/branch').body")
    assert body["action"] == "save" and body["trigger"] == {"n": None} and body["settings"] is None
    # a number being typed ("1e": the field reads empty) is refused, not sent as emptied
    pg.evaluate(f"jgPanel({host}, jgData.by['b1'])")
    pg.click("#jg-menu [data-f='n']")
    pg.keyboard.press("Control+A")
    pg.keyboard.type("1e")
    assert pg.evaluate("document.querySelector(\"#jg-menu [data-f='n']\").validity.badInput")
    pg.click("#jg-menu [data-save]")
    time.sleep(0.5)
    assert pg.evaluate("__calls.filter(c => c.url === '/api/project/session/branch').length") == 1
    assert "not a number" in pg.evaluate("jgMsg && jgMsg.text")
    assert not errs, errs


def test_the_stream_dialog_of_a_busy_job_opens_and_answers(dash):
    pg, errs = _page(dash)
    out = pg.evaluate("""async () => {
      let err = null;
      const p = liveStreamAsk({busy: 'a micrograph is being written', name: '005_Pick', noun: 'micrograph', changed: {x: [1, 2]}, default: null})
        .catch(e => { err = String(e); return 'rejected'; });
      await new Promise(r => setTimeout(r, 100));
      const d = document.querySelector('dialog.lv-streamdlg');
      const focused = document.activeElement && document.activeElement.textContent;
      d.querySelector('button.go').click();
      return {answer: await p, err, focused};
    }""")
    assert out == {"answer": None, "err": None, "focused": "OK"}
    assert not errs, errs


def test_a_palette_form_after_a_live_stream_form_makes_a_new_job(dash):
    pg, errs = _page(dash)
    posts = []
    pg.route("**/api/project/session", lambda r: (posts.append(r.request.post_data or ""), r.continue_())[1])
    pg.evaluate("""() => { liveReturn = 'pick'; liveStream = 'pick';      // (as liveStageSettings opens a running stream's form)
      (typeof liveForm === 'function' ? liveForm : jobForm)('Pick', {}); }""")
    pg.wait_for_function("document.querySelector('#frun') && document.querySelector('#frun').textContent === 'Apply to the running job'")
    pg.evaluate("document.body.focus()")
    pg.keyboard.press("Control+k")
    pg.wait_for_selector("#palin")
    pg.fill("#palin", "sharpen")
    pg.locator(".pali", has_text="New:").first.click()
    pg.wait_for_function("document.querySelector('#frun') && document.querySelector('#frun').textContent !== 'Apply to the running job'")
    assert pg.evaluate("[liveStream, liveReturn, liveTemplate]") == [None, None, False]
    pg.click("#frun")
    time.sleep(1.0)
    assert not [b for b in posts if '"stream"' in b], posts
    assert not errs, errs
