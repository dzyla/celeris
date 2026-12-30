# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a dashboard page leaves behind when it is left (measured in a browser: five rounds of model page -> map view
-> home kept five 120 ms timers, 16 WebGL contexts - the browser's limit - and five marker listeners): Plotly figures
whose div left the page are purged (plots.js sweep), a disposed 3D view gives its WebGL context back once its canvas
is off the page, the Maps panel of a model page closes itself, the model page takes its window / document listeners
back, and the dashboard disposes a view whose page was replaced. node, a second; the page code is read as text where
it cannot run without a browser."""
import json
import os
import re
import shutil
import subprocess

import pytest

import volumejs

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")


def _read(name):
    return open(os.path.join(WEB, name), encoding="utf-8").read()


PLOTS = r"""
const purged = [];
global.window = {Plotly: {newPlot() {}, react() {}, purge(el) { purged.push(el.id); }, Plots: {resize() {}}}};
global.document = {getElementById: () => null};
global.ResizeObserver = class { observe() {} unobserve() {} };
global.getComputedStyle = () => ({});
require(process.argv[1]);
const C = window.CelerisPlots;
(async () => {
  const P = await C.plotly();
  const el = id => ({id, isConnected: true, dataset: {}, style: {}, getAttribute: () => 'x', setAttribute() {}, querySelectorAll: () => [], closest: () => null});
  const a = el('a'), b = el('b'), c = el('c');
  P.newPlot(a, [], {}, {responsive: true}); P.react(b, [], {}, {responsive: true}); P.newPlot(c, [], {}, {});
  const out = {tracked: C.drawn()};
  b.isConnected = false; c.isConnected = false;
  out.first = C.sweep(1000);                 // seen off the page once: kept
  c.isConnected = true;                      // (held out of the page for a moment)
  out.early = C.sweep(1500);
  out.second = C.sweep(1000 + 2000);         // b: off the page twice, two seconds apart
  out.purged = purged.slice(); out.left = C.drawn();
  out.third = C.sweep(9000); out.purgedAfter = purged.slice();
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_figures_whose_div_left_the_page_are_purged():
    p = subprocess.run(["node", "-e", PLOTS, os.path.join(WEB, "plots.js")], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["tracked"] == 3 and out["first"] == 0 and out["early"] == 0, out
    assert out["second"] == 1 and out["purged"] == ["b"] and out["left"] == 2, out      # a on the page, c back on it
    assert out["third"] == 0 and out["purgedAfter"] == ["b"], out


DISPOSE = r"""
const any = () => new Proxy(function () {}, {get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === 'then' ? undefined : any(), apply: () => any()});
let lost = 0;
function fakeGl() {
  const base = {getExtension: n => n === 'WEBGL_lose_context' ? {loseContext() { lost++; }} : null,
    getParameter: k => k === 'RENDERER' ? 'ANGLE (a GPU)' : 4096, getShaderParameter: () => true, getProgramParameter: () => true, isContextLost: () => false};
  return new Proxy(base, {get: (t, k) => k in t ? t[k] : typeof k === 'string' && /^[A-Z0-9_]+$/.test(k) ? k
    : /^create/.test(String(k)) ? () => ({}) : () => null});
}
global.window = new Proxy({}, {get: (t, k) => k in t ? t[k] : undefined, set: (t, k, v) => { t[k] = v; return true; }});
window.addEventListener = () => {}; window.removeEventListener = () => {}; window.devicePixelRatio = 1;
global.document = new Proxy({hidden: false}, {get: (t, k) => k in t ? t[k] : any()});
global.localStorage = {length: 0, key: () => null, getItem: () => null, setItem() {}};
global.navigator = {userAgent: 'node'};
global.ResizeObserver = class { observe() {} disconnect() {} };
global.requestAnimationFrame = () => 0; global.cancelAnimationFrame = () => {};
global.getComputedStyle = () => ({getPropertyValue: () => ''});
require(process.argv[1]);
(async () => {
  const out = {};
  for (const shown of [false, true]) {
    lost = 0;
    const gl = fakeGl();
    const canvas = new Proxy({getContext: () => gl, style: {}, width: 16, height: 16, clientWidth: 16, clientHeight: 16, parentElement: null, dataset: {}, isConnected: shown,
      hasAttribute: () => true, getBoundingClientRect: () => ({left: 0, top: 0, width: 16, height: 16})}, {get: (t, k) => k in t ? t[k] : () => null, set: (t, k, v) => { t[k] = v; return true; }});
    const v = window.CelerisVolume.create(canvas, {quiet: true, warmup: true, rtPrewarm: false});
    v.dispose();
    await new Promise(f => setTimeout(f, 700));
    out[shown ? 'shown' : 'off'] = lost;
  }
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_disposed_view_gives_its_context_back_once_its_canvas_is_off_the_page():
    """dispose() deleted the view's objects and kept the context (a browser holds about 16: the seventeenth view takes
    the oldest away); a canvas still on the page keeps its context - it may get a new view."""
    p = subprocess.run(["node", "-e", DISPOSE, volumejs.bundle()], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out == {"off": 1, "shown": 0}, out


def test_the_maps_panel_closes_itself_and_the_model_page_takes_its_listeners_back():
    mm = _read("modelmap.js")
    tick = mm[mm.index("const timer = setInterval("):mm.index("// ---------------------------------------------------------------- what the rows do")]
    assert "if (!page.isConnected) { self.close(true); return; }" in tick
    close = mm[mm.index("    close(quiet = false) {"):]
    assert "clearInterval(timer)" in close and "removeEventListener('celeris-map-target', onTarget)" in close
    mr = _read("modelreport.js")
    # the Maps panel is closed with the page, and the markers' two listeners are named and removed
    assert "leaving.push(() => mc.close(true))" in mr
    assert "window.addEventListener('celeris-model-autosaved', onSaved)" in mr
    assert "() => window.removeEventListener('celeris-model-autosaved', onSaved)" in mr
    assert "() => document.removeEventListener('keydown', onMkKey)" in mr
    assert "const loadMk = () => { if (gone()) return;" in mr                       # no request for a page that was left
    gone = mr[mr.index("  const gone = () => {"):mr.index("  const watch = setInterval(gone, 2000);")]
    assert "for (const fn of leaving.splice(0))" in gone and "clearInterval(watch)" in gone


def test_the_dashboard_lets_go_of_a_page_that_was_replaced():
    d = _read("dash.js")
    fn = d[d.index("function leftPage() {"):d.index("$('#report').onclick")]
    assert "CelerisPlots.sweepSoon()" in fn and "!cv.isConnected" in fn and "viewer.dispose()" in fn and "viewer = null" in fn
    obs = d[d.index("new MutationObserver(() => {\n  const page = $('#homeoverview')"):d.index("function leftPage() {")]
    assert "leftPage();" in obs and "observe($('#main'), {childList: true})" in obs


def test_the_editor_takes_its_window_listeners_back():
    """modeledit.js closeEditor: every listener the editor put on window (keydown, keyup, blur, resize) and its
    ResizeObserver go with it - each mount left them, holding the editor's whole closure."""
    ed = _read("modeledit.js")
    close = ed[ed.index("  function closeEditor() {"):ed.index("  window.addEventListener('pagehide', pageHide);")]
    added = set(re.findall(r"window\.addEventListener\('(\w+)', (\w+)\)", ed))
    assert {("keydown", "ctrlKey"), ("keyup", "ctrlKey"), ("blur", "ctrlBlur"), ("resize", "placeCard")} <= added, added
    assert not re.search(r"window\.addEventListener\('\w+', (\(|function)", ed), "a window listener without a name cannot be removed"
    for ev, fn in added:
        assert f"window.removeEventListener('{ev}', {fn})" in close, (ev, fn)
    assert "cardRo.disconnect()" in close and "new ResizeObserver(placeCard).observe(host)" not in ed


def test_the_audit_tab_count_is_kept_per_project():
    a = _read("audit.js")
    fn = a[a.index("  async function jobData(j) {"):a.index("  const ST = {ok:")]
    assert "PROJECT || '') + '|' + j.name + '|' + j.status" in fn


HELD = r"""
const purged = [];
global.window = {Plotly: {newPlot() {}, react() {}, purge(el) { purged.push(el.id); }, Plots: {resize() {}}}};
global.document = {getElementById: () => null};
global.ResizeObserver = class { observe() {} unobserve() {} };
global.getComputedStyle = () => ({});
const timers = []; const realSet = setTimeout;
global.setTimeout = (fn, ms) => { timers.push(ms); return 1 + timers.length; };
require(process.argv[1]);
const C = window.CelerisPlots;
(async () => {
  const P = await C.plotly();
  let made = 0, lost = 0;
  const ctx = () => ({getExtension: n => n === 'WEBGL_lose_context' ? {loseContext() { lost++; }} : null});
  const canvas = () => ({getContext() { made++; return ctx(); }});
  const g1 = ctx(), g2 = ctx();
  // a scattergl figure as Plotly keeps it: three canvases, a regl instance (its context) on two, none on the pick layer
  const layers = [{key: 'contextLayer', regl: {_gl: g1}}, {key: 'focusLayer', regl: {_gl: g2}}, {key: 'pickLayer'}];
  const el = {id: 'a', isConnected: true, dataset: {}, style: {}, getAttribute: () => 'x', setAttribute() {}, closest: () => null,
    querySelectorAll: () => [canvas(), canvas(), canvas()], _fullLayout: {_glcanvas: {data: () => layers}}};
  P.newPlot(el, [], {}, {responsive: true});
  const out = {};
  timers.length = 0;
  out.swept = C.sweep(1000); out.again = timers.length;     // the figure is on the page: looked at again later
  C.release(el);
  out.made = made; out.lost = lost; out.purged = purged.slice();
  timers.length = 0;
  C.sweep(5000); out.idle = timers.length;                  // nothing remembered: no timer kept
  out.none = C.heldContexts ? C.heldContexts({}).length : -1;
  // a figure with a 3D scene (scatter3d / surface), as Plotly keeps it: the scene's own context
  const g3 = ctx(), before = lost;
  const el3 = {id: 'b', isConnected: true, dataset: {}, style: {}, getAttribute: () => 'x', setAttribute() {}, closest: () => null,
    querySelectorAll: () => [canvas()], _fullLayout: {_subplots: {gl3d: ['scene', 'scene2']}, scene: {_scene: {glplot: {gl: g3}}}, scene2: {}}};
  P.newPlot(el3, [], {}, {responsive: true});
  out.scene = C.heldContexts(el3).length;
  C.release(el3);
  out.sceneLost = lost - before; out.madeAfter = made;
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_released_figure_loses_only_the_contexts_plotly_holds_and_the_sweep_goes_on():
    """release(): the contexts of the figure's regl instances are lost, and no canvas is asked for a context (the pick
    canvas of a scattergl figure has none: asking made one, which at the browser's limit takes a shown 3D view's
    away). sweep(): looked at again while any figure is remembered - a pane replaced inside the page draws no figure
    and changes nothing the dashboard watches, and its figures stayed."""
    p = subprocess.run(["node", "-e", HELD, os.path.join(WEB, "plots.js")], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["made"] == 0 and out["lost"] == 2 and out["purged"] == ["a"] and out["none"] == 0, out
    assert out["swept"] == 0 and out["again"] == 1 and out["idle"] == 0, out
    # a 3D scene's context goes with its figure too (each visit of a page with one left a context off the page)
    assert out["scene"] == 1 and out["sceneLost"] == 1 and out["madeAfter"] == 0, out


WAITING = r"""
const any = () => new Proxy(function () {}, {get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === 'then' ? undefined : any(), apply: () => any()});
function fakeGl(state) {
  const base = {getExtension: n => n === 'KHR_parallel_shader_compile' ? {COMPLETION_STATUS_KHR: 'COMPLETION_STATUS_KHR'} : n === 'WEBGL_lose_context' ? {loseContext() {}} : null,
    getParameter: k => k === 'RENDERER' ? 'ANGLE (a GPU)' : 4096, getShaderParameter: () => true,
    getProgramParameter: (p, k) => { if (k === 'COMPLETION_STATUS_KHR') return state.compiled; if (!state.compiled) state.early++; return true; },
    isContextLost: () => state.lost,
    createTexture: () => { state.textures++; return {}; }};
  return new Proxy(base, {get: (t, k) => k in t ? t[k] : typeof k === 'string' && /^[A-Z0-9_]+$/.test(k) ? k
    : /^create/.test(String(k)) ? () => ({}) : () => null});
}
global.window = new Proxy({}, {get: (t, k) => k in t ? t[k] : undefined, set: (t, k, v) => { t[k] = v; return true; }});
window.addEventListener = () => {}; window.removeEventListener = () => {}; window.devicePixelRatio = 1;
global.document = new Proxy({hidden: false}, {get: (t, k) => k in t ? t[k] : any()});
global.localStorage = {length: 0, key: () => null, getItem: () => null, setItem() {}};
global.navigator = {userAgent: 'node'};
global.ResizeObserver = class { observe() {} disconnect() {} };
global.requestAnimationFrame = () => 0; global.cancelAnimationFrame = () => {};
global.getComputedStyle = () => ({getPropertyValue: () => ''});
require(process.argv[1]);
function view(opts = {}) {
  const state = {compiled: false, lost: false, textures: 0, early: 0, on: {}};
  const gl = fakeGl(state);
  const canvas = new Proxy({getContext: () => gl, style: {}, width: 16, height: 16, clientWidth: 16, clientHeight: 16, parentElement: null, dataset: {}, isConnected: true,
    addEventListener: (n, fn) => { state.on[n] = fn; }, removeEventListener() {},
    hasAttribute: () => true, getBoundingClientRect: () => ({left: 0, top: 0, width: 16, height: 16})}, {get: (t, k) => k in t ? t[k] : () => null, set: (t, k, v) => { t[k] = v; return true; }});
  return {v: window.CelerisVolume.create(canvas, Object.assign({quiet: true, warmup: true, rtPrewarm: false}, opts)), state};
}
const settled = (p, ms) => Promise.race([p.then(x => x === null ? 'null' : 'value', () => 'error'), new Promise(f => setTimeout(() => f('pending'), ms))]);
(async () => {
  const out = {};
  // the programs never report complete (a context lost while they compile): the load still ends
  let a = view(), w = a.v.load(new ArrayBuffer(64));
  await new Promise(f => setTimeout(f, 60));
  out.lostHandler = typeof a.state.on.webglcontextlost;
  let n0 = a.state.textures;
  a.state.lost = true; a.state.on.webglcontextlost({preventDefault() {}});
  out.lost = [await settled(w, 1500), a.state.textures - n0];      // ... with null, nothing made on the lost context
  // a slow compiler: no link status is read before the programs report complete (such a read holds the page)
  a = view();
  w = a.v.load(new ArrayBuffer(64));
  out.slow = [await settled(w, 1200), a.state.early];
  a.state.compiled = true;
  out.came = await settled(w, 1500);
  // a status that never comes (COMPLETION_STATUS stuck at false): past programsWaitMs the load ends with the reason,
  // no status read; the next load waits again and goes on once the programs report complete
  a = view({programsWaitMs: 200});
  w = a.v.load(new ArrayBuffer(64));
  const why = p => Promise.race([p.then(() => 'value', e => String(e && e.message)), new Promise(f => setTimeout(() => f('pending'), 1500))]);
  out.stuck = [await settled(w, 100), await why(w), a.state.early];
  w = a.v.load(new ArrayBuffer(64));
  await new Promise(f => setTimeout(f, 60));
  a.state.compiled = true;
  out.again = await why(w);
  // a view disposed while its programs compile: each loader ends with null and makes nothing
  for (const name of ['load', 'loadMulti', 'loadFrames']) {
    a = view();
    w = name === 'load' ? a.v.load(new ArrayBuffer(64)) : name === 'loadMulti' ? a.v.loadMulti(new ArrayBuffer(64)) : a.v.loadFrames(new ArrayBuffer(64));
    await new Promise(f => setTimeout(f, 60));
    a.v.dispose();
    n0 = a.state.textures;
    out[name] = [await settled(w, 1500), a.state.textures - n0];
  }
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_load_ends_when_the_context_is_lost_or_the_view_disposed_while_programs_compile():
    """viewPrograms polls the compile status without holding the page: a context lost meanwhile never reports a
    program complete and the load stayed pending for ever; a view disposed meanwhile went on to parse the payload and
    make textures on a view that was gone. Both end with null and nothing made. A slow compiler is waited for with
    no link status read before the programs report complete: that read holds the page until the compiler is done. A
    status that never comes ends the load past programsWaitMs with the reason, nothing read (without the bound it
    stayed pending for ever); the next load waits again."""
    p = subprocess.run(["node", "-e", WAITING, volumejs.bundle()], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["lostHandler"] == "function", out
    assert out["lost"] == ["null", 0], out
    assert out["slow"] == ["pending", 0] and out["came"] != "pending", out
    assert out["stuck"][0] == "pending" and "did not load within" in out["stuck"][1] and out["stuck"][2] == 0, out
    assert out["again"] != "pending" and "did not load within" not in out["again"], out
    for name in ("load", "loadMulti", "loadFrames"):
        assert out[name] == ["null", 0], (name, out)


def test_the_maps_panel_sends_a_waiting_save_when_it_closes():
    """A change is kept 600 ms after it (save); the panel closes itself 120 ms after its page left and cancelled the
    timer: a colour chosen just before leaving was lost. close() sends what waits."""
    mm = _read("modelmap.js")
    assert "const save = (ms = 600) => { clearTimeout(saveT); saveDue = true; saveT = setTimeout(saveNow, ms); };" in mm
    now = mm[mm.index("  const saveNow = async () => {"):mm.index("  const save = (ms = 600)")]
    assert "saveDue = false;" in now and now.index("saveDue = false;") < now.index("if (!loaded || !alive) return;")
    close = mm[mm.index("    close(quiet = false) {"):]
    assert "if (saveDue) saveNow().catch(() => {});" in close
    assert close.index("if (saveDue) saveNow()") < close.index("alive = false;")      # (saveNow sends nothing for a closed panel)
    # ... to the project the panel was opened in (the tab may show another by then: a job of the same name there)
    assert "const apiKept = typeof api.bound === 'function' ? api.bound() : api;" in mm
    assert "saving = apiKept('/api/project/modelzone/mapspanel', body)" in now
    d = _read("dash.js")
    assert "api.bound = () => { const at = PROJECT; return (url, body, o = {}) => api(url, body, {...o, project: at}); };" in d


def test_callers_of_a_load_take_no_map_for_an_answer():
    """load / loadMulti / loadFrames answer null for a view disposed, or its context lost, while the map came: every
    caller that reads the answer looks first (a tomogram's 3D view left for the slices while it compiled read
    hd.shape of null)."""
    for name, after, guard in (
            ("tomoview.js", "const hd = await vw.load(ab);", "if (!hd) return;"),
            ("fulcrum.js", "head = await viewer.load(", "if (!head) return;"),
            ("subvectors.js", "head = await viewer.load(", "if (!head) return;"),
            ("latent.js", "try { h = await viewer.load(", "|| !h) return;"),
            ("view.js", "else head = await viewer.load(", "if (!head) throw new Error("),
            ("dash.js", "const h = await viewer.load(ab);", "if (!h || gotFull || gen !== loadGen) return;"),
            ("dash.js", "fresh = await viewer.load(u); }", "if (!fresh) return;"),
            ("dash.js", "h = await viewer.loadFrames(u); }", "if (!h) {")):
        src = _read(name)
        a = src.index(after)
        b = src.index(guard, a)
        used = re.search(r"\b(hd|head|h|fresh)\.[a-z]", src[a + len(after):b])
        assert used is None, (name, after, used and used.group(0))


def _listener_pairs(text, verb):
    """(target, event, handler) of every `target.<verb>EventListener` call in text: written out, over a list of
    [event, handler] pairs, or over a list of event names."""
    out = set()
    for line in text.splitlines():
        m = re.search(r"(\w+)\." + verb + r"EventListener\((.*)", line)
        if not m:
            continue
        target, rest = m.group(1), m.group(2)
        d = re.match(r"'(\w+)', (\w+)", rest)
        if d:
            out.add((target, d.group(1), d.group(2)))
            continue
        head = line[:m.start()]
        pairs = re.findall(r"\['(\w+)', (\w+)\]", head)
        if pairs:                                       # for (const [ev, f] of [['x', onX], ...]) target.verb(ev, f)
            out.update((target, ev, fn) for ev, fn in pairs)
            continue
        names = re.search(r"for \(const (\w+) of \[([^\]]*)\]\)", head)
        fn = re.match(r"(\w+), (\w+)", rest)
        assert names and fn and fn.group(1) == names.group(1), line
        out.update((target, ev, fn.group(2)) for ev in re.findall(r"'(\w+)'", names.group(2)))
    return out


def test_the_model_view_takes_back_every_listener_it_put_on_the_page():
    """The model view listens on the map's canvas and on the canvas's parent (the view's stage, which outlives the
    view in the Studio and on the view page). The three gesture listeners stayed on the parent after dispose(): each
    held its view, the map's bytes and the model (measured, a 346^3 map with a 37,062-atom model in Chromium: six
    views opened and disposed left six alive and 326 MB; with the listeners removed one and 21 MB)."""
    added = _listener_pairs(_read("mvviewpick.js"), "add")
    hosts = {t for t, _, _ in added}
    assert hosts == {"dblHost", "mapCanvas"} and ("dblHost", "gesturestart", "onGesture") in added, added
    mvj = _read("modelview.js")
    dispose = mvj[mvj.index("      dispose() {"):mvj.index("    function selectResidue(r) {")]
    removed = _listener_pairs(dispose, "remove")
    assert added - removed == set(), sorted(added - removed)
