# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""volume.js prewarm (the 3D view's and the ray tracer's programs compiled while the page is idle, kept by the browser
for its session): nothing is compiled on a software renderer or without KHR_parallel_shader_compile (a status read
there waits for the compile, freezing the page), the context is let go, and one call per page. The gain itself is
measured on a real GPU (Chrome, Direct3D 11: first view 3.3 s -> 23 ms, first switch to ray tracing 10.3 s -> 0.5 s)
and cannot be run here. The ray tracers are warmed in every browser, not only one that has used ray tracing (a new
profile paid the whole compile at its first switch), the variants of the remembered graphics first, and the Studio
page warms as the dashboard does. node, a second."""
import json
import os
import shutil
import subprocess

import pytest

import jsparts
import volumejs

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")

JS = r"""
const made = [];
function fakeGl(renderer, parallel) {
  return {getExtension: n => n === 'KHR_parallel_shader_compile' ? (parallel ? {COMPLETION_STATUS_KHR: 1} : null)
    : n === 'WEBGL_debug_renderer_info' ? {UNMASKED_RENDERER_WEBGL: 7} : n === 'WEBGL_lose_context' ? {loseContext() { made.push('lost'); }} : null,
    getParameter: () => renderer, createShader() { made.push('shader'); return {}; }, createProgram() { made.push('program'); return {}; }};
}
let next = null;
global.window = {};
global.document = {createElement: () => ({getContext: () => next})};
require(process.argv[1]);
(async () => {
  const out = {};
  next = fakeGl('ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)), SwiftShader driver)', true);
  const p = window.CelerisVolume.prewarm();
  out.soft = await p; out.same = window.CelerisVolume.prewarm() === p; out.made = made.slice();
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_prewarm_does_nothing_on_a_software_renderer():
    p = subprocess.run(["node", "-e", JS, volumejs.bundle()], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["soft"]["why"] == "software renderer" and out["same"] and out["made"] == ["lost"], out


def test_the_dashboard_warms_the_view_when_idle():
    src = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "CelerisVolume.prewarm()" in src and "requestIdleCallback" in src


FRESH = r"""
const canvases = [];
function fakeGl(real) {
  const gl = {getExtension: n => n === 'KHR_parallel_shader_compile' ? {COMPLETION_STATUS_KHR: 1}
    : n === 'WEBGL_debug_renderer_info' ? {UNMASKED_RENDERER_WEBGL: 7} : n === 'WEBGL_lose_context' ? {loseContext() {}} : null,
    getParameter: () => 'ANGLE (NVIDIA, a GPU, Direct3D11)', createShader: () => ({}), createProgram: () => ({}),
    getProgramParameter: () => true};
  return new Proxy(gl, {get: (t, k) => k in t ? t[k] : () => { if (!real) throw new Error('not a real context'); }});
}
global.window = {addEventListener() {}, removeEventListener() {}};
global.document = {hidden: false, createElement: () => { const c = {getContext: () => fakeGl(!canvases.indexOf(c))}; canvases.push(c); return c; }};
global.localStorage = {length: 0, key: () => null, getItem: () => null, setItem() {}};   // a new profile: nothing kept
require(process.argv[1]);
const V = window.CelerisVolume;
(async () => {
  const out = {plan: V.warmPlan({variants: [2, 1], model: true, place: true}), plain: V.warmPlan({}),
    kept: V.rememberedVariants({length: 3, key: i => ['celeris-v3-graphics', 'celeris-v3-model-graphics', 'celeris-v3-motion'][i],
      getItem: k => k === 'celeris-v3-graphics' ? JSON.stringify({rtHaze: 'on', rtHazeDensity: 0.5})
        : k === 'celeris-v3-model-graphics' ? JSON.stringify({rtSpecks: 'on', rtSpeckAmount: 0.5}) : 'auto'}),
    none: V.rememberedVariants({length: 1, key: () => 'celeris-v3-graphics', getItem: () => '{}'})};
  out.warm = await V.prewarm();
  out.canvases = canvases.length;
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_new_profile_warms_the_ray_tracers():
    """No celeris-v3-rt-used in the browser's storage: the warm-up still goes on to the ray tracers (the hidden view's
    canvas is asked for; here its context is not a real one, so that stage ends 'failed'), where it stopped at 'view'."""
    p = subprocess.run(["node", "-e", FRESH, volumejs.bundle()], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["warm"]["why"] != "view" and out["canvases"] == 2 and out["warm"]["programs"] >= 5, out
    # per scene the remembered variants first (as given: 2 = media + specks, 1 = media), then the plain tracer
    assert out["plan"] == [dict(scene="map", vol=2), dict(scene="map", vol=1), dict(scene="map", vol=0),
                           dict(scene="model", vol=2), dict(scene="model", vol=1), dict(scene="model", vol=0),
                           dict(scene="place", vol=0)], out["plan"]
    assert out["plain"] == [dict(scene="map", vol=0)] and out["kept"] == [1, 2] and out["none"] == []


def test_no_warm_up_waits_for_a_browser_that_traced_before():
    src = volumejs.source()
    assert "getItem('celeris-v3-rt-used')" not in src
    studio = jsparts.source("studio.js")
    assert "CelerisVolume.prewarm()" in studio and "requestIdleCallback" in studio
    scene = jsparts.source("studioscene.js")
    assert "CelerisModelView.prewarm(scene.viewer)" in scene     # (the scene's viewer, from another part of the script)


CREATE = r"""
const seq = [];
let complete = false, polls = 0;
const any = () => new Proxy(function () {}, {get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === 'then' ? undefined : any(), apply: () => any()});
function fakeGl(parallel) {
  const base = {
    getExtension: n => n === 'KHR_parallel_shader_compile' ? (parallel ? {COMPLETION_STATUS_KHR: 'COMPLETION'} : null) : null,
    getParameter: k => k === 'RENDERER' ? 'ANGLE (a GPU)' : 4096,
    getShaderParameter: () => true,
    linkProgram() { seq.push('L'); },
    getProgramParameter(p, k) { if (k === 'COMPLETION') { polls++; return complete; } if (k === 'LINK_STATUS') seq.push('S'); return true; },
    isContextLost: () => false,
  };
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
  for (const parallel of [true, false]) {
    seq.length = 0; complete = false; polls = 0;
    const gl = fakeGl(parallel);
    const canvas = new Proxy({getContext: () => gl, style: {}, width: 16, height: 16, clientWidth: 16, clientHeight: 16, parentElement: null, dataset: {},
      hasAttribute: () => true, getBoundingClientRect: () => ({left: 0, top: 0, width: 16, height: 16})}, {get: (t, k) => k in t ? t[k] : () => null, set: (t, k, v) => { t[k] = v; return true; }});
    const v = window.CelerisVolume.create(canvas, {quiet: true, warmup: true, rtPrewarm: false});
    const r = {inCreate: seq.join('')};
    let loaded = false;
    const p = v.load(new ArrayBuffer(8)).catch(e => { loaded = true; r.loadError = String(e.message || e).slice(0, 60); });
    await new Promise(f => setTimeout(f, 80));
    r.waiting = !loaded; r.pollsWhileCompiling = polls; r.readsWhileCompiling = seq.filter(x => x === 'S').length;
    complete = true; await p;
    r.after = seq.join('');
    out[parallel ? 'parallel' : 'plain'] = r;
  }
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_views_programs_are_issued_together_and_a_load_waits_for_them():
    """create() links its five programs without reading a link status (the read waits for the compiler: one after each
    link compiled them one by one on the page's thread, 3.3 s on Chrome / Direct3D 11); a load polls COMPLETION_STATUS
    while they compile and reads the statuses after; without the extension the load reads them (it waits, as before).
    A fake context: create() itself runs."""
    p = subprocess.run(["node", "-e", CREATE, volumejs.bundle()], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    par, plain = out["parallel"], out["plain"]
    assert par["inCreate"] == "LLLLL" and plain["inCreate"] == "LLLLL", out
    assert par["waiting"] and par["pollsWhileCompiling"] >= 2 and par["readsWhileCompiling"] == 0, par
    assert par["after"] == "LLLLLSSSSS" and plain["after"] == "LLLLLSSSSS", out
    assert not plain["waiting"] and plain["readsWhileCompiling"] == 5, plain


MODEL = r"""
const seq = [];
const gl = new Proxy({getExtension: () => null, getParameter: () => 32, linkProgram() { seq.push('L'); },
  getProgramParameter() { seq.push('S'); return true; }}, {get: (t, k) => k in t ? t[k] : typeof k === 'string' && /^[A-Z0-9_]+$/.test(k) ? k
    : /^create/.test(String(k)) ? () => ({}) : () => null});
global.window = {};
global.document = {createElement: () => ({getContext: () => null})};
require(process.argv[1]);
window.CelerisModelGeom = require(process.argv[2]);
require(process.argv[3]);
const M = window.CelerisModelView, viewer = {gl, software: false};
const out = {gpu: M.warmSources(gl, false).length, soft: M.warmSources(gl, true).length,
  outline: M.warmSources(gl, true).some(([v, f]) => f.includes('selT'))};
M.prewarm(viewer); out.first = seq.join('');
M.prewarm(viewer); out.again = seq.join('');
M.prewarm(viewer, [['a vertex shader', 'a fragment shader']]); out.extra = seq.join('');
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_model_views_programs_are_issued_before_any_status_is_read():
    """modelview prewarm issues every program of a view's start - with the model lighting's three and the selection
    outline's, which attach compiled one by one - without a status read, once per context, and a trace's own (the
    instanced ones) on top; attach calls it before its first program()."""
    p = subprocess.run(["node", "-e", MODEL, volumejs.bundle(), os.path.join(WEB, "modelgeom.js"),
                        jsparts.bundle("modelview.js")], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["gpu"] == 11 and out["soft"] == 8 and out["outline"], out
    assert out["first"] == "L" * 11 and out["again"] == "L" * 11 and out["extra"] == "L" * 12, out
    src = jsparts.source("modelview.js")
    body = src[src.index("  function attach(viewer, mapCanvas, trace, opts = {}) {"):]
    assert 0 < body.index("prewarm(viewer, ") < body.index("const pCap = program(")


HIDDEN = r"""
const canvases = [], on = {};
function fakeGl(real) {
  const gl = {getExtension: n => n === 'KHR_parallel_shader_compile' ? {COMPLETION_STATUS_KHR: 1}
    : n === 'WEBGL_debug_renderer_info' ? {UNMASKED_RENDERER_WEBGL: 7} : n === 'WEBGL_lose_context' ? {loseContext() {}} : null,
    getParameter: () => 'ANGLE (NVIDIA, a GPU, Direct3D11)', createShader: () => ({}), createProgram: () => ({}),
    getProgramParameter: () => true};
  return new Proxy(gl, {get: (t, k) => k in t ? t[k] : () => { if (!real) throw new Error('not a real context'); }});
}
global.window = {addEventListener() {}, removeEventListener() {}};
global.document = {hidden: true, addEventListener: (n, fn) => { on[n] = fn; }, removeEventListener: n => { delete on[n]; },
  createElement: () => { const c = {getContext: () => fakeGl(!canvases.indexOf(c))}; canvases.push(c); return c; }};
global.localStorage = {length: 0, key: () => null, getItem: () => null, setItem() {}};
require(process.argv[1]);
(async () => {
  const out = {};
  const w = window.CelerisVolume.prewarm();
  await new Promise(f => setTimeout(f, 400));
  out.hidden = canvases.length;                       // a hidden page: no context, nothing compiled
  out.waits = typeof on.visibilitychange;
  document.hidden = false; if (on.visibilitychange) on.visibilitychange();
  out.warm = await Promise.race([w, new Promise(f => setTimeout(() => f({why: 'pending'}), 5000))]);
  out.shown = canvases.length; out.listening = 'visibilitychange' in on;
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_hidden_page_compiles_nothing_until_it_is_shown():
    """prewarm() on a hidden page (the caller's idle callback runs there by its timeout) made its context and compiled
    the view's programs at once; visibility was looked at only before a later tracer was scheduled. Now the warm-up
    starts when the page is shown, and each idle callback looks again before it compiles."""
    p = subprocess.run(["node", "-e", HIDDEN, volumejs.bundle()], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["hidden"] == 0 and out["waits"] == "function", out
    assert out["shown"] >= 1 and out["warm"]["programs"] >= 5 and not out["listening"], out
    src = volumejs.source()
    issue = src[src.index("          const issue = () => {"):src.index("          const wait = () => {")]
    assert issue.index("if (hidden())") < issue.index("const e = plan[k++];")        # (before a tracer is taken)
    go = src[src.index("      const go = () => {\n        prewarmTimer = 0;"):]
    go = go[:go.index("prewarmTimer = typeof requestIdleCallback")]
    assert go.index("document.hidden") < go.index("rayPrograms(")                    # (a view's own warm-up too)
