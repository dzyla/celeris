# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live page's stage cards in headless Chromium (web/live.js with the dashboard's globals stubbed, the session
answered by the test): a card drawn again only when its own HTML changed, the card being typed in left as it is
while the others go on, a field typed in after Tab kept, the review box's limits kept while typed in, a hidden tab
asking for nothing. Skipped without playwright."""
import json
import os

import pytest

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch().close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


pytestmark = pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")

STUBS = r"""
let jobs = [], types = {}, pageGen = 0, mountGen = 0, current = null, PROJECT = '/p', liveReturn = null;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const $ = q => document.querySelector(q);
const tidyKey = k => k, laneOptions = () => '', renderList = () => {}, loadLanes = async () => {};
const withProject = u => u, ask = async () => true;
window.calls = []; window.posted = []; window.session = null; window.alerted = [];
window.alert = m => window.alerted.push(m);
window.postWait = null;                      // (a promise a POST waits for: the test answers it)
async function api(path, body) {
  window.calls.push(path);
  if (body) { window.posted.push([path, body]); if (window.postWait) await window.postWait; return {ok: true}; }
  if (path.endsWith('/queue')) return {jobs_per_gpu: 1, n_gpus: 1};
  return JSON.parse(JSON.stringify(window.session));
}
"""


def _stage(stage, name, **kw):
    return dict(dict(stage=stage, name=name, types=["MotionCtf"], state="running", auto=True, options={}, help={},
                     job=f"00{len(stage)}_{stage}", job_status="running", done=1, unit="micrographs"), **kw)


def _session(motion=None, pick=None, review=None):
    return dict(stages=[_stage("motion", "Motion & CTF", **(motion or {})), _stage("pick", "Pick", **(pick or {}))],
                events=[], movies={}, nodes=[], review=review or {}, kind="spa", route="classical")


def _page(p, session):
    b = p.chromium.launch()
    pg = b.new_page()
    pg.set_content('<div id="main"></div>')
    pg.add_script_tag(content=STUBS)
    pg.add_script_tag(content=open(os.path.join(WEB, "live.js"), encoding="utf-8").read())
    pg.evaluate("s => { window.session = s; }", session)
    pg.evaluate("livePage()")
    pg.wait_for_selector(".lv-card")
    return b, pg


def _refresh(pg, session):
    pg.evaluate("async s => { window.session = s; await refresh(); }", session)


def test_a_card_is_drawn_again_only_when_it_changed_and_never_while_typed_in():
    """Any focus in a card (a button after a click: Resume, Not now; a checkbox) froze every card's numbers, and every
    poll rebuilt the whole grid - "last update N s ago" on one card replaced all of them, with their selected text and
    log tail scroll."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        tail = dict(error="failed", log_tail=[f"line {i}" for i in range(40)])
        b, pg = _page(p, _session(motion=dict(resumable=True, job_status="failed", live=None), pick=tail))
        try:
            # a click on Resume leaves the focus on the button: the other card's numbers still move
            pg.evaluate("() => { $('[data-resume]').focus(); window._tail = $('.lv-card[data-s=pick] .lv-tail'); }")
            _refresh(pg, _session(motion=dict(resumable=True, job_status="failed"), pick=dict(tail, done=7)))
            assert "<b>7</b>" in pg.inner_html(".lv-card[data-s=pick]")
            # a card whose HTML did not change is not replaced (its log tail keeps scroll and selection)
            pg.evaluate("() => { window._tail = $('.lv-card[data-s=pick] .lv-tail'); }")
            _refresh(pg, _session(motion=dict(resumable=True, job_status="failed", done=3), pick=dict(tail, done=7)))
            assert pg.evaluate("() => $('.lv-card[data-s=pick] .lv-tail') === window._tail")
            assert "<b>3</b>" in pg.inner_html(".lv-card[data-s=motion]")
            # a field being typed in: its card is left as it is, the other card goes on
            opt = dict(options=dict(stable_s=30), help=dict(stable_s=""))
            _refresh(pg, _session(motion=opt, pick=dict(tail, done=7)))
            pg.focus(".lv-card[data-s=motion] input[data-o=stable_s]")
            pg.keyboard.press("End")
            pg.keyboard.type("5")
            _refresh(pg, _session(motion=dict(opt, done=9), pick=dict(tail, done=8)))
            assert pg.input_value(".lv-card[data-s=motion] input[data-o=stable_s]") == "305"
            assert pg.evaluate("() => document.activeElement.dataset.o") == "stable_s"
            assert "<b>8</b>" in pg.inner_html(".lv-card[data-s=pick]")
            assert "<b>9</b>" not in pg.inner_html(".lv-card[data-s=motion]")
        finally:
            b.close()


def test_a_field_typed_in_after_tab_keeps_what_is_typed():
    """Tab from one option field to the next: the first field's change was sent, and when it came back the page blurred
    whatever had the focus - the second field - and drew the card again, losing what was typed there."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        opt = dict(options=dict(stable_s=30, missing_s=60), help=dict(stable_s="", missing_s=""))
        b, pg = _page(p, _session(motion=opt))
        try:
            pg.evaluate("() => { window.postWait = new Promise(r => { window.answer = r; }); }")
            pg.focus(".lv-card[data-s=motion] input[data-o=stable_s]")
            pg.keyboard.press("End")
            pg.keyboard.type("5")
            pg.keyboard.press("Tab")                 # (the change is sent; its answer waits)
            assert pg.evaluate("() => document.activeElement.dataset.o") == "missing_s"
            pg.keyboard.press("End")
            pg.keyboard.type("77")
            pg.evaluate("async () => { window.postWait = null; window.answer(); await new Promise(r => setTimeout(r, 50)); await refresh(); }")
            assert pg.evaluate("() => window.posted.map(x => JSON.stringify(x[1].options))") == ['{"stable_s":305}']
            assert pg.evaluate("() => window.posted[0][1].brief") is True        # (no status sent back for it)
            assert pg.input_value(".lv-card[data-s=motion] input[data-o=missing_s]") == "6077"
            assert pg.evaluate("() => document.activeElement.dataset.o") == "missing_s"
        finally:
            b.close()


def test_the_review_boxs_limits_are_kept_while_typed_in():
    """The review box's resolution and share fields had no guard: a poll that changed the box (another reason, a flag
    of a node) drew it again and wiped what was being typed."""
    from playwright.sync_api import sync_playwright

    def hold(reasons):
        return dict(hold=dict(kind="selection", name="010_select", key="k", at=1.0,
                              reasons=[dict(text=r) for r in reasons]), flags=[], gate=True)
    with sync_playwright() as p:
        b, pg = _page(p, dict(_session(), review=hold(["few classes"])))
        try:
            pg.focus("#lrvres")
            pg.fill("#lrvres", "7.5")
            _refresh(pg, dict(_session(), review=hold(["few classes", "low contrast"])))
            assert pg.input_value("#lrvres") == "7.5"
            pg.evaluate("() => document.activeElement.blur()")
            _refresh(pg, dict(_session(), review=hold(["few classes", "low contrast"])))
            assert "low contrast" in pg.inner_html("#lreview")
        finally:
            b.close()


def test_a_hidden_tab_in_the_nodes_view_asks_for_nothing():
    """A hidden tab waited without asking only once stage cards were drawn: in the Nodes view (no cards) it asked for
    the session, the queue and the job graph every 5 s."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page()
        try:
            pg.route("http://live.test/", lambda r: r.fulfill(body='<div id="main"></div>', content_type="text/html"))
            pg.goto("http://live.test/")             # (an origin: the view chosen is kept in localStorage)
            pg.add_script_tag(content=STUBS + "window.drawn = 0; function jobGraphDraw() { window.drawn++; }\n"
                                      "localStorage.setItem('celeris.liveview', 'nodes');")
            pg.add_script_tag(content=open(os.path.join(WEB, "live.js"), encoding="utf-8").read())
            pg.evaluate("s => { window.session = s; }", _session())
            pg.evaluate("livePage()")
            pg.wait_for_function("window.drawn > 0")
            pg.evaluate("() => Object.defineProperty(document, 'hidden', {get: () => true, configurable: true})")
            n, drawn = pg.evaluate("() => [window.calls.length, window.drawn]")
            pg.evaluate("refresh()")
            assert pg.evaluate("() => [window.calls.length, window.drawn]") == [n, drawn]
        finally:
            b.close()
