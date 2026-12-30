# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Browser graphics configuration and adaptive budgets, evaluated with node."""
import json
from pathlib import Path
import shutil
import subprocess
import re

import pytest

import jsparts
import volumejs

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

JS = Path(__file__).resolve().parents[1] / "celeris/web/volume.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

def run(body):
    src = "global.window = {}; require(process.argv[1]); const G = window.CelerisVolume; " + body
    p = subprocess.run(["node", "-e", src, volumejs.bundle()], capture_output=True, text=True, timeout=20, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)

def test_fast_default_has_no_added_model_effects():
    d = run("process.stdout.write(JSON.stringify({g:G.graphicsSettings(), b:G.graphicsBudget(G.graphicsSettings(), false)}));")
    assert d["g"]["quality"] == "fast"
    assert d["b"]["modelSamples"] == 0
    assert d["b"]["scale"] == 1
    assert d["b"]["cones"] == 7

def test_quality_budgets_reduce_work_while_moving():
    d = run("process.stdout.write(JSON.stringify(['fast','high','ultra'].map(quality => [false,true].map(m => G.graphicsBudget(G.graphicsSettings({quality}),m)))));")
    assert d[0][0]["cones"] < d[1][0]["cones"] < d[2][0]["cones"]
    assert d[1][0]["modelSamples"] > 0
    assert d[2][0]["scale"] > 1
    for still, moving in d:
        assert moving["cones"] <= 4
        assert moving["scale"] == 1
        assert moving["modelSamples"] <= still["modelSamples"]

def test_corrupt_settings_are_bounded_and_unknown_fields_ignored():
    d = run("process.stdout.write(JSON.stringify(G.graphicsSettings({quality:'wrong',ao:-10,radius:1000,shadow:Infinity,softness:NaN,azimuth:999,outlineWidth:-5,outlineColor:'<script>',unexpected:1})));")
    assert d["quality"] == "fast"
    assert d["ao"] == 0
    assert d["radius"] == 3
    assert d["shadow"] == 1
    assert d["softness"] == 1
    assert d["azimuth"] == 180
    assert d["outlineWidth"] == 0.5
    assert d["outlineColor"] == "#000000"
    assert "unexpected" not in d

def test_settings_are_copies_and_patches_preserve_choices():
    d = run("const a=G.graphicsSettings({quality:'ultra',ao:0.4}); const b=G.graphicsSettings({shadow:0.5},a); a.ao=2; process.stdout.write(JSON.stringify({b,def:G.graphicsSettings()}));")
    assert d["b"]["quality"] == "ultra"
    assert d["b"]["ao"] == 0.4
    assert d["b"]["shadow"] == 0.5
    assert d["def"]["ao"] == 1


def test_auto_quality_is_explicit_and_preserves_other_choices():
    d = run("const g=G.graphicsSettings({quality:'auto',ao:0.6,azimuth:-25}); process.stdout.write(JSON.stringify({g,still:G.graphicsBudget(g,false),moving:G.graphicsBudget(g,true),soft:G.graphicsBudget(g,false,true)}));")
    assert d["g"]["quality"] == "auto"
    assert d["g"]["azimuth"] == -25
    assert d["still"]["cones"] == 12
    assert d["moving"]["cones"] <= 4
    assert d["moving"]["modelSamples"] <= 4
    assert d["soft"]["scale"] == 1


def test_scene_styles_offer_studio_and_keep_legacy_styles():
    d = run("process.stdout.write(JSON.stringify(G.STYLES));")
    assert d["studio"]["light"] == "full"
    assert d["studio"]["spec"] < d["default"]["spec"]
    assert d["sculpture"]["spec"] == 0
    assert d["cinematic"]["rim"] > 0
    assert all(k in d for k in ["default", "clay", "paper", "depth", "localres"])


def test_figure_effect_defaults_and_bounds():
    d = run("process.stdout.write(JSON.stringify({defaults:G.graphicsSettings(),bounded:G.graphicsSettings({dof:5,focus:-5,focusRange:0,blur:99,fog:5,fogStart:-5,exposure:9,contrast:0,saturation:9}),bad:G.graphicsSettings({dof:NaN,blur:Infinity,fog:'bad'})}));")
    expected = dict(dof=0, focus=0, focusRange=0.2, blur=0, fog=0, fogStart=-0.5, exposure=0, contrast=1, saturation=1)
    for k, v in expected.items():
        assert d['defaults'][k] == v
        assert d['bad'][k] == v
    assert {k:d['bounded'][k] for k in expected} == dict(dof=1, focus=-1, focusRange=0.02, blur=12, fog=1, fogStart=-1, exposure=2, contrast=0.5, saturation=2)


def test_figure_patches_preserve_lens_and_lighting():
    d = run("const a=G.graphicsSettings({dof:0.6,blur:3,fog:0.5,azimuth:-25}); process.stdout.write(JSON.stringify(G.graphicsSettings({exposure:1},a)));")
    assert (d['dof'], d['blur'], d['fog'], d['azimuth'], d['exposure']) == (0.6, 3, 0.5, -25, 1)


def test_raytrace_settings_defaults_and_validation():
    d = run("process.stdout.write(JSON.stringify({d:G.graphicsSettings(),g:G.graphicsSettings({raytrace:'progressive',rtSamples:128,rtBounces:2,rtRoughness:0,rtReflectivity:9,rtLightSize:-1,rtEnvironment:9}),bad:G.graphicsSettings({raytrace:'wrong',rtSamples:33,rtBounces:99,rtRoughness:NaN})}));")
    assert d['d']['raytrace'] == 'off'
    assert d['d']['rtSamples'] == 32
    assert d['d']['rtBounces'] == 1
    assert d['g']['raytrace'] == 'progressive'
    assert d['g']['rtSamples'] == 128
    assert d['g']['rtBounces'] == 2
    assert (d['g']['rtRoughness'],d['g']['rtReflectivity'],d['g']['rtLightSize'],d['g']['rtEnvironment']) == (0.04,1,0,2)
    # any whole sample count 1 - 16384 (exports of 2048+ samples); matte by default (not 0.55 / 0.04)
    assert (d['bad']['raytrace'],d['bad']['rtSamples'],d['bad']['rtBounces'],d['bad']['rtRoughness']) == ('off',33,1,0.8)
    assert d['d']['rtReflectivity'] == 0 and d['d']['rtLights'] == 'studio' and d['d']['rtTone'] == 'filmic'
    e = run("process.stdout.write(JSON.stringify([0, 2.5, 20000, -1, '64'].map(n => G.graphicsSettings({rtSamples: n}).rtSamples)));")
    assert e == [32, 32, 32, 32, 32]


def test_raytrace_quality_lights_lens_settings():
    """rt-quality: a quality preset sets samples / bounces / denoiser (a hand-set count makes it custom), light rigs and
    tone are choices, the lens keeps the framing (eye distance / framing distance = focal / 1.8; orthographic = a long
    lens), and anything unknown falls back."""
    d = run("""const S = G.graphicsSettings;
      process.stdout.write(JSON.stringify({fig: S({rtQuality: 'figure'}), custom: S({rtSamples: 300}, S({rtQuality: 'figure'})),
        bad: S({rtQuality: 'best', rtLights: 'disco', rtTone: 'aces', projection: 'fisheye', fov: 400, rtAoRadius: -3, rtDenoise: 7, rtQmc: 'yes'}),
        lens: [G.lensOf(S()), G.lensOf(S({fov: 30})), G.lensOf(S({projection: 'orthographic'}))], fov0: G.FOV0,
        q: G.RT_QUALITY, lights: Object.keys(G.RT_LIGHTS), looks: G.RT_LOOKS}));""")
    assert (d['fig']['rtSamples'], d['fig']['rtBounces'], d['fig']['rtDenoise'], d['fig']['rtQuality']) == (128, 2, 1, 'figure')
    assert d['custom']['rtSamples'] == 300 and d['custom']['rtQuality'] == 'custom'
    b = d['bad']
    assert (b['rtQuality'], b['rtLights'], b['rtTone'], b['projection']) == ('custom', 'studio', 'filmic', 'perspective')
    assert (b['fov'], b['rtAoRadius'], b['rtDenoise'], b['rtQmc']) == (100, 0, 1, True)
    l0, l30, lo = d['lens']
    assert abs(l0['focal'] - 1.8) < 1e-3 and abs(l0['k'] - 1) < 1e-3 and abs(d['fov0'] - 58.11) < 0.01
    assert abs(l30['focal'] - 3.732) < 1e-3 and abs(l30['k'] - l30['focal'] / 1.8) < 1e-9
    assert lo['focal'] > 100                          # orthographic: about 1 degree from far away
    assert d['q']['poster']['rtSamples'] > d['q']['figure']['rtSamples'] > d['q']['preview']['rtSamples']
    assert set(d['lights']) == {'studio', 'soft', 'sun', 'key_dome'}
    assert d['looks']['classic']['rtTone'] == 'exponential' and d['looks']['classic']['rtDenoise'] == 0



def test_volumetric_settings_default_off_and_are_bounded():
    """studio-volumetric: the density cloud and the haze are off by default (every scene before draws as it did), their
    numbers are clamped to their ranges, unknown choices and malformed colours fall back, the cloud's colour may be ''
    (the map's own); volumetricOf says which medium a view traces (a cloud of density 0 is none, unless alone)."""
    d = run("""const S = G.graphicsSettings;
      process.stdout.write(JSON.stringify({d: S(), on: S({rtCloud: 'alone', rtCloudDensity: 99, rtCloudLo: -1, rtCloudHi: 0, rtCloudG: 5,
        rtCloudColor: '#AABBCC', rtHaze: 'on', rtHazeDensity: -2, rtHazeG: -7, rtHazeColor: '#FFEEDD'}),
        bad: S({rtCloud: 'fog', rtHaze: true, rtCloudDensity: NaN, rtCloudColor: 'red', rtHazeColor: ''}),
        own: S({rtCloudColor: ''}, S({rtCloudColor: '#123456'})),
        of: [G.volumetricOf(S()), G.volumetricOf(S({rtCloud: 'surface', rtCloudDensity: 0})), G.volumetricOf(S({rtCloud: 'alone', rtCloudDensity: 0})),
             G.volumetricOf(S({rtHaze: 'on'})), G.volumetricOf(S({rtHaze: 'on', rtHazeDensity: 0}))].map(o => ({cloud: o.cloud, haze: o.haze}))}));""")
    g = d["d"]
    assert (g["rtCloud"], g["rtHaze"], g["rtCloudColor"]) == ("off", "off", "")
    assert (g["rtCloudDensity"], g["rtCloudLo"], g["rtCloudHi"], g["rtCloudG"]) == (1, 0.4, 1, 0)
    assert (g["rtHazeDensity"], g["rtHazeColor"], g["rtHazeG"]) == (0.4, "#ffffff", 0.4)
    o = d["on"]
    assert (o["rtCloud"], o["rtCloudDensity"], o["rtCloudLo"], o["rtCloudHi"], o["rtCloudG"]) == ("alone", 10, 0, 0.05, 0.9)
    assert (o["rtHaze"], o["rtHazeDensity"], o["rtHazeG"], o["rtCloudColor"], o["rtHazeColor"]) == ("on", 0, -0.9, "#aabbcc", "#ffeedd")
    b = d["bad"]
    assert (b["rtCloud"], b["rtHaze"], b["rtCloudDensity"], b["rtCloudColor"], b["rtHazeColor"]) == ("off", "off", 1, "", "#ffffff")
    assert d["own"]["rtCloudColor"] == ""
    assert d["of"] == [{"cloud": False, "haze": False}, {"cloud": False, "haze": False}, {"cloud": True, "haze": False},
                       {"cloud": False, "haze": True}, {"cloud": False, "haze": False}]
    # none of them is a screen-pass setting: changing one restarts the samples
    src = volumejs.source()
    post = re.search(r"const POST_ONLY = \[([^\]]*)\]", src).group(1)
    assert "rtCloud" not in post and "rtHaze" not in post and "rtSpeck" not in post


def test_speck_settings_default_off_and_are_bounded():
    """studio-specks: the specks are off by default, their numbers clamped, the seed a whole number 0 .. 99999 (else the
    one before), unit / spread / colour checked ('' = the light's); the variant a view needs: 0 none, 1 media, 2 specks."""
    d = run("""const S = G.graphicsSettings, W = g => G.volVariant(G.volumetricOf(g));
      process.stdout.write(JSON.stringify({d: S(), on: S({rtSpecks: 'on', rtSpeckAmount: 9, rtSpeckSize: 0, rtSpeckGlow: 2, rtSpeckBright: -1,
        rtSpeckUnit: 'px', rtSpeckSpread: 'shell', rtSpeckColor: '#AABBCC', rtSpeckSeed: 42}),
        bad: S({rtSpecks: true, rtSpeckUnit: 'mm', rtSpeckSpread: 'cube', rtSpeckColor: 'red', rtSpeckSeed: 1.5}),
        seed: [S({rtSpeckSeed: -1}).rtSpeckSeed, S({rtSpeckSeed: 100000}).rtSpeckSeed, S({rtSpeckSeed: 0}).rtSpeckSeed],
        v: [W(S()), W(S({rtHaze: 'on'})), W(S({rtSpecks: 'on'})), W(S({rtSpecks: 'on', rtHaze: 'on', rtCloud: 'alone'})),
            W(S({rtSpecks: 'on', rtSpeckAmount: 0})), G.volVariant(null)], n: G.SPECK_N}));""")
    g = d["d"]
    assert (g["rtSpecks"], g["rtSpeckAmount"], g["rtSpeckSize"], g["rtSpeckUnit"], g["rtSpeckGlow"], g["rtSpeckBright"]) == ("off", 0.5, 2, "px", 0.5, 1)
    assert (g["rtSpeckColor"], g["rtSpeckSpread"], g["rtSpeckSeed"]) == ("", "haze", 1)
    o = d["on"]
    assert (o["rtSpecks"], o["rtSpeckAmount"], o["rtSpeckSize"], o["rtSpeckGlow"], o["rtSpeckBright"]) == ("on", 4, 0.1, 1, 0)
    assert (o["rtSpeckUnit"], o["rtSpeckSpread"], o["rtSpeckColor"], o["rtSpeckSeed"]) == ("px", "shell", "#aabbcc", 42)
    b = d["bad"]
    assert (b["rtSpecks"], b["rtSpeckUnit"], b["rtSpeckSpread"], b["rtSpeckColor"], b["rtSpeckSeed"]) == ("off", "px", "haze", "", 1)
    assert d["seed"] == [1, 1, 0] and d["v"] == [0, 1, 2, 2, 0, 0] and d["n"] > 0
    # speck light: the light the glowing ones cast, x their glow - 20 by default, 0 .. 50
    l = run("""const S = G.graphicsSettings; process.stdout.write(JSON.stringify([S().rtSpeckLight, S({rtSpeckLight: 80}).rtSpeckLight,
      S({rtSpeckLight: -1}).rtSpeckLight, S({rtSpeckLight: 0}).rtSpeckLight, S({rtSpeckLight: 'x'}).rtSpeckLight]));""")
    assert l == [20, 50, 0, 0, 20], l


def test_volumetric_tracers_compile_and_the_plain_ones_are_unchanged():
    """The VOLUMETRIC variants of the map tracer and of the map + model tracer compile and link (SwiftShader); the model
    tracer still calls sceneHit once (Direct3D inlines every call). The tracers without the media are the programs of
    before: VOLUMETRIC 0, and the volumetric main is not in the model tracer's source."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    web = JS.parent
    html = "<html><body><canvas id=a></canvas>" + "".join(
        f"<script>{(web / n).read_text(encoding='utf-8')}</script>" for n in (*volumejs.PARTS, "sugars.js", "modelgeom.js", *jsparts.parts("modelview.js"))) + "</body></html>"
    body = """() => {
      const gl = document.getElementById('a').getContext('webgl2'), V = window.CelerisVolume, M = window.CelerisModelView, out = {};
      const srcs = {map: V.FS_RAY_OF(false, false), mapV: V.FS_RAY_OF(false, true), model: M.traceSource(), modelV: M.traceSource({volumetric: true}),
                    mapS: V.FS_RAY_OF(false, true, true), modelS: M.traceSource({volumetric: true, specks: true})};
      for (const [k, src] of Object.entries(srcs)) {
        const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); return x; };
        const p = gl.createProgram(), f = sh(gl.FRAGMENT_SHADER, src);
        gl.attachShader(p, sh(gl.VERTEX_SHADER, V.VS)); gl.attachShader(p, f); gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
        out[k] = {ok: !!gl.getProgramParameter(p, gl.LINK_STATUS), log: gl.getShaderInfoLog(f) + gl.getProgramInfoLog(p),
                  calls: src.split('sceneHit(').length - 2, vol: /#define VOLUMETRIC 1/.test(src), vmain: src.includes('vBegin();'),
                  specks: /#define SPECKS/.test(src), speckCalls: src.slice(src.indexOf('void main()')).split('speckHit(').length - 1,
                  // (the map tracer's main: one traceHit and one cloudWalk a loop step - rt-startup's one call per kind)
                  mainCalls: ['traceHit(', 'cloudWalk('].map(c => src.slice(src.indexOf('void main()')).replace(/#if SCENE[\\s\\S]*?#endif/g, '').split(c).length - 1)};
      }
      return out;
    }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page()
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_content(html)
            pg.evaluate("() => { " + TRACE_ON_SCREEN + " }")   # (set_content runs no init script)
            d = pg.evaluate(body)
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
    for k, v in d.items():
        assert v["ok"], (k, v["log"][:2000])
    assert d["model"]["calls"] == 1 and d["modelV"]["calls"] == 1, d
    assert not d["map"]["vol"] and not d["model"]["vol"] and d["mapV"]["vol"] and d["modelV"]["vol"]
    assert not d["model"]["vmain"] and d["modelV"]["vmain"]
    assert d["map"]["mainCalls"][0] == 1 and d["mapV"]["mainCalls"] == [1, 1], d     # (the text: VOLUMETRIC 0 keeps its walk)
    # the specks (studio-specks): their own variant (SPECKS defined), one traceHit / sceneHit and one cloudWalk a step as
    # before, one speckHit; the variant without them does not define SPECKS (its preprocessed text is that of before)
    assert d["mapS"]["specks"] and d["modelS"]["specks"] and not any(d[k]["specks"] for k in ("map", "mapV", "model", "modelV")), d
    assert d["mapS"]["mainCalls"] == [1, 1] and d["modelS"]["calls"] == 1 and d["mapS"]["speckCalls"] == 1 and d["modelS"]["speckCalls"] == 1, d


def test_volumetric_media_trace_and_off_is_unchanged():
    """A small map traced: the settings explicitly off (or a cloud of density 0) give exactly the picture of the defaults
    (the program of before); the cloud alone (no surface) still draws the map as a cloud; the haze greys the white
    background and adds no pixels of the map; the trace says nothing is left out."""
    d = _rt_page("""async (v, a, wait) => {
      const px = """ + PIXELS + """, shot = async g => { v.setGraphics(Object.assign({raytrace: 'progressive', rtQuality: 'preview'}, g));
        const u = await v.snapshotAsync({samples: 6, background: 'shown', supersample: 1}); return {u, p: await px(u), note: v.raytrace.note}; };
      const base = await shot({}), off = await shot({rtCloud: 'off', rtHaze: 'off', rtCloudDensity: 3}), zero = await shot({rtCloud: 'surface', rtCloudDensity: 0});
      const cloud = await shot({rtCloud: 'surface', rtCloudDensity: 3, rtCloudLo: 0.2});
      const alone = await shot({rtCloud: 'alone', rtCloudDensity: 6, rtCloudLo: 0.2, rtCloudHi: 1});
      const haze = await shot({rtCloud: 'off', rtHaze: 'on', rtHazeDensity: 1});
      v.setLevel(1e6); const empty = await shot({rtCloud: 'off', rtHaze: 'off'});
      const corner = async u => new Promise(res => { const im = new Image(); im.onload = () => { const c = document.createElement('canvas');
        c.width = im.width; c.height = im.height; const g = c.getContext('2d'); g.drawImage(im, 0, 0); res(Array.from(g.getImageData(1, 1, 1, 1).data)); }; im.src = u; });
      return {same: off.u === base.u, zero: zero.u === base.u, cloudDiff: cloud.u !== base.u, base: base.p, alone: alone.p, haze: haze.p, empty: empty.p,
              bgBase: await corner(base.u), bgHaze: await corner(haze.u), notes: [cloud.note, haze.note]};
    }""", None)
    assert d["same"] and d["zero"], d
    assert d["cloudDiff"], d
    assert d["alone"]["fg"] > 0.04 * d["alone"]["n"], d          # the cloud draws the map without its surface
    assert d["empty"]["fg"] == 0, d
    assert d["bgBase"][:3] == [255, 255, 255] and max(d["bgHaze"][:3]) < 250, d   # the haze over the white background
    assert d["notes"] == ["", ""], d


def test_specks_trace_as_small_blobs_and_repeat_with_their_seed():
    """studio-specks: a small map traced on a dark background - the specks off give exactly the picture of before they
    were turned on (and after: the programs without SPECKS); on, the picture differs in many small separate blobs (no
    blob over 60 px, the map's own pixels mostly kept), the same seed gives the same picture and another seed another;
    the shell, the A unit and all-reflecting specks trace too; the trace says nothing is left out."""
    d = _rt_page("""async (v, a, wait) => {
      v.setColors({base: '#3ccfe0', bg: '#202830'});
      const img = u => new Promise(res => { const im = new Image(); im.onload = () => { const c = document.createElement('canvas');
        c.width = im.width; c.height = im.height; const g = c.getContext('2d'); g.drawImage(im, 0, 0); res(g.getImageData(0, 0, c.width, c.height)); }; im.src = u; });
      const shot = async g => { v.setGraphics(Object.assign({raytrace: 'progressive', rtQuality: 'preview', rtDenoise: 0}, g));
        return {u: await v.snapshotAsync({samples: 8, background: 'shown', supersample: 1}), note: v.raytrace.note}; };
      const blobs = async (u0, u1) => {               // the pixels that differ, as 8-connected blobs
        const A = await img(u0), B = await img(u1), w = A.width, h = A.height, m = new Uint8Array(w * h);
        for (let i = 0; i < w * h; i++) for (let c = 0; c < 3; c++) if (Math.abs(A.data[4 * i + c] - B.data[4 * i + c]) > 24) m[i] = 1;
        const sizes = [];
        for (let i = 0; i < w * h; i++) if (m[i] === 1) {
          let n = 0; const q = [i]; m[i] = 2;
          while (q.length) { const j = q.pop(); n++; const x = j % w, y = (j - x) / w;
            for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const X = x + dx, Y = y + dy, k = Y * w + X;
              if (X >= 0 && Y >= 0 && X < w && Y < h && m[k] === 1) { m[k] = 2; q.push(k); } } }
          sizes.push(n);
        }
        return {n: sizes.length, max: Math.max(0, ...sizes), sum: sizes.reduce((s, x) => s + x, 0), px: w * h};
      };
      const base = await shot({});
      const s1 = await shot({rtSpecks: 'on', rtSpeckAmount: 0.3, rtSpeckSize: 0.8, rtSpeckGlow: 1, rtSpeckBright: 3, rtSpeckSeed: 1, rtSpeckLight: 0});   // (as seen: their light, test_glowing_specks_...)
      const again = await shot({rtSpeckSeed: 1}), s2 = await shot({rtSpeckSeed: 2});
      const shell = await shot({rtSpeckSeed: 1, rtSpeckSpread: 'shell'}), ang = await shot({rtSpeckSpread: 'haze', rtSpeckUnit: 'A', rtSpeckSize: 2});
      const refl = await shot({rtSpeckUnit: 'px', rtSpeckSize: 0.8, rtSpeckGlow: 0, rtHaze: 'on'});
      const off = await shot({rtSpecks: 'off', rtHaze: 'off'});
      return {blobs: await blobs(base.u, s1.u), same: again.u === s1.u, other: s2.u !== s1.u, off: off.u === base.u,
              shell: shell.u !== s1.u && shell.u !== base.u, ang: ang.u !== base.u, refl: refl.u !== base.u,
              notes: [s1.note, shell.note, refl.note]};
    }""", None)
    b = d["blobs"]
    assert b["n"] >= 8 and b["max"] <= 60 and b["sum"] < 0.2 * b["px"], d
    assert d["same"] and d["other"] and d["off"], d
    assert d["shell"] and d["ang"] and d["refl"], d
    assert d["notes"] == ["", "", ""], d


def test_specks_are_round_soft_glows_alike_in_orthographic_and_perspective():
    """specks-fireflies (path-traced specks must not draw large blurry square tiles with striped / smeared interiors
    but work like small fireflies; orthographic, size 10.5 px, amount 0.2, shell, glow 1, speck light 20): those
    settings on a 320 x 240 view, the pixels the specks change (vs specks off) as 8-connected blobs - the
    single ones round (their area over their bounding box's near pi / 4, a square's 1; no straight run of the blob's
    edge as long as the blob is wide), soft (a bright core: the centre brighter than the blob's mean by a margin), of one
    size in both projections (median equivalent diameter within 20 %), none as large as a cell; specks off: the picture
    of before in both projections"""
    d = _rt_page("""async (v, a, wait) => {
      v.setColors({base: '#3ccfe0', bg: '#000000'});
      const img = u => new Promise(res => { const im = new Image(); im.onload = () => { const c = document.createElement('canvas');
        c.width = im.width; c.height = im.height; const g = c.getContext('2d'); g.drawImage(im, 0, 0); res(Array.from(g.getImageData(0, 0, c.width, c.height).data)); }; im.src = u; });
      const G = {raytrace: 'progressive', rtQuality: 'custom', rtSamples: 16, rtBounces: 1, rtDenoise: 1, rtEnv: 'dome', bloom: 0, fog: 0,
        rtSpecks: 'on', rtSpeckAmount: 0.2, rtSpeckSize: 10.5, rtSpeckGlow: 1, rtSpeckBright: 1, rtSpeckLight: 20, rtSpeckUnit: 'px',
        rtSpeckColor: '', rtSpeckSpread: 'shell', rtSpeckSeed: 1, rtAoRadius: 150, shadow: 0.5, softness: 1.5};
      const shot = async g => { v.setGraphics(Object.assign({}, G, g)); return img(await v.snapshotAsync({samples: G.rtSamples, background: 'shown', supersample: 1})); };
      const out = {};
      for (const pr of ['orthographic', 'perspective']) {
        out[pr] = {on: await shot({projection: pr}), off: await shot({projection: pr, rtSpecks: 'off'})};
        if (pr === 'orthographic') out[pr].none = await shot({projection: pr, rtSpecks: 'off', rtSpeckAmount: 0.5, rtSpeckSize: 2, rtSpeckSpread: 'haze', rtSpeckLight: 0});
      }
      v.setGraphics({rtSpecks: 'off'});
      return out;
    }""", None, size=(320, 240))
    import numpy as np
    from scipy import ndimage
    W, H = 320, 240
    res = {}
    for pr in ("orthographic", "perspective"):
        on, off = (np.array(d[pr][k], float).reshape(H, W, 4)[..., :3] for k in ("on", "off"))
        if "none" in d[pr]:                                           # (off: whatever the specks' settings)
            assert np.array_equal(off, np.array(d[pr]["none"], float).reshape(H, W, 4)[..., :3]), pr
        lum = lambda x: x @ [0.2126, 0.7152, 0.0722]
        bg = lum(off) < 8                                             # (the dark background: blobs over the map merge with its light)
        m = (lum(on) - lum(off) > 12) & bg
        lab, n = ndimage.label(m, np.ones((3, 3)))
        fills, diam, core, runs = [], [], [], []
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            b = lab[sl] == i
            h, w = b.shape
            if b.sum() < 12 or sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W:
                continue
            if not ndimage.binary_erosion(bg, iterations=2)[sl][b].all():
                continue                                              # (touching the map)
            if max(h, w) > 1.6 * min(h, w):
                continue                                              # (two specks run together)
            fills.append(b.sum() / (h * w)); diam.append(2 * np.sqrt(b.sum() / np.pi))
            L = lum(on)[sl]; core.append(L[b].max() - L[b].mean())
            # the longest straight run of the blob's edge: its first / last row and column filled across
            runs.append(max(b[0].sum(), b[-1].sum(), b[:, 0].sum(), b[:, -1].sum()) / max(h, w))
        res[pr] = dict(n=len(fills), fill=float(np.median(fills)) if fills else 0, diam=float(np.median(diam)) if diam else 0,
                       core=float(np.median(core)) if core else 0, run=float(np.max(runs)) if runs else 1, big=int(max(diam, default=0)))
    for pr, r in res.items():
        assert r["n"] >= 6, res
        assert 0.6 < r["fill"] < 0.88, res                            # (pi / 4 = 0.785; the tiles: ~1)
        assert r["run"] < 0.75, res                                   # (a square's edge: 1)
        assert r["core"] > 100, res                                   # (a glow: brighter in the middle; a hard disc ~60)
        assert r["big"] < 40, res
    o, p = res["orthographic"]["diam"], res["perspective"]["diam"]
    assert abs(o - p) < 0.2 * max(o, p), res


def test_glowing_specks_light_the_scene():
    """Speck light (specks added via volumetric light the molecule): a dark map among bright glowing specks, traced - with the specks' light on the map's pixels are brighter
    than with it off (rtSpeckLight 0: the specks seen alone, as before), and more of it is brighter still; the
    background, which no bounce reaches, is the same pixel for pixel; nothing is left out of the trace."""
    d = _rt_page("""async (v, a, wait) => {
      v.setColors({base: '#4a5a70', bg: '#202830'});
      const img = u => new Promise(res => { const im = new Image(); im.onload = () => { const c = document.createElement('canvas');
        c.width = im.width; c.height = im.height; const g = c.getContext('2d'); g.drawImage(im, 0, 0); res(Array.from(g.getImageData(0, 0, c.width, c.height).data)); }; im.src = u; });
      const shot = async g => { v.setGraphics(Object.assign({raytrace: 'progressive', rtQuality: 'preview', rtDenoise: 0, rtBounces: 2,
        rtSpecks: 'on', rtSpeckAmount: 1, rtSpeckSize: 2, rtSpeckGlow: 1, rtSpeckBright: 6, rtSpeckSeed: 3}, g));
        return {p: await img(await v.snapshotAsync({samples: 12, background: 'shown', supersample: 1})), note: v.raytrace.note}; };
      const none = await shot({rtSpecks: 'off'}), off = await shot({rtSpeckLight: 0}), on = await shot({rtSpeckLight: 10}), more = await shot({rtSpeckLight: 40});
      return {none: none.p, off: off.p, on: on.p, more: more.p, notes: [off.note, on.note]};
    }""", None)
    import numpy as np
    P = {k: np.array(d[k], float).reshape(-1, 4)[:, :3] for k in ("none", "off", "on", "more")}
    lum = {k: v @ [0.2126, 0.7152, 0.0722] for k, v in P.items()}
    bg = np.abs(P["none"] - [32, 40, 48]).max(1) <= 2                   # the background without specks
    fg = ~bg & (lum["off"] < 200)                                       # the map's pixels no speck covers
    assert fg.sum() > 250 and bg.sum() > 1000, (fg.sum(), bg.sum())
    m = [lum[k][fg].mean() for k in ("off", "on", "more")]
    assert m[1] > m[0] + 3 and m[2] > m[1] + 3, m
    clear = bg.reshape(72, 96)                                         # (2 px from the map: its pixels' samples)
    for _ in range(2):
        clear = clear & np.roll(clear, 1, 0) & np.roll(clear, -1, 0) & np.roll(clear, 1, 1) & np.roll(clear, -1, 1)
    clear = clear.ravel()
    assert clear.sum() > 1000 and np.array_equal(P["on"][clear], P["off"][clear]), clear.sum()
    assert d["notes"] == ["", ""], d["notes"]


def G_mesh_traces():
    return run("process.stdout.write(JSON.stringify(window.CelerisVolume.raytraceSupport({floatTargets:true,surface:'mesh'})));") == ''


def test_raytrace_fallback_policy_is_explicit():
    d = run("process.stdout.write(JSON.stringify([{}, {floatTargets:false},{combined:true},{comparison:true},{cut:2},{mask:true},{frames:true},{scene:'Slab and section views use the regular renderer.'},{cut:1}].map(o=>G.raytraceSupport({floatTargets:true,...o}))));")
    assert d[0] == '' and G_mesh_traces()
    assert all(isinstance(x,str) and x for x in d[1:-1])
    assert d[-2].startswith('Slab')                 # a traceable page scene says its own reason
    assert d[-1] == ''                              # a map cut open traces (rt-clip); a section does not


def test_raytrace_traces_transparent_maps_and_page_scenes():
    d = run("process.stdout.write(JSON.stringify([G.raytraceSupport({floatTargets:true,surface:'transparent'}), G.raytraceSupport({floatTargets:true,scene:''}), G.raytraceSupport({floatTargets:true,combined:true})]));")
    assert d[0] == '' and d[1] == ''
    assert 'model' in d[2].lower()                  # an overlay that cannot be traced still says so


def test_motion_ladder_keeps_the_still_frame_unless_slow():
    d = run("const L=G.MOTION_LEVELS; process.stdout.write(JSON.stringify({L, fast:G.motionNext(0,16), ok:G.motionNext(0,35), slow:G.motionNext(0,45), slow1:G.motionNext(1,50), veryslow1:G.motionNext(1,80), top:G.motionNext(3,500), jump:G.motionNext(0,120), sharp:G.motionNext(1,500,'sharp'), coarse:G.motionNext(0,5,'coarse'), back:G.motionStart(2,15), stay:G.motionStart(2,30), sharpStart:G.motionStart(3,30,'sharp')}));")
    assert d['L'][0] == {'lite': False, 'scale': 1}  # level 0: the still frame itself
    assert all(x['scale'] == 1 for x in d['L'][:2])  # shading lightens before any pixel is lost
    assert d['L'][-1]['scale'] == 0.5
    assert (d['fast'], d['ok'], d['slow']) == (0, 0, 1)
    assert (d['slow1'], d['veryslow1'], d['top']) == (2, 2, 3)   # fewer pixels when still slow after lighter shading
    assert d['jump'] == 2                            # far over the limit: two steps at once
    assert d['sharp'] == 1 and d['coarse'] == 3 and d['sharpStart'] == 1
    assert (d['back'], d['stay']) == (1, 2)          # a fast drag starts the next one a step lower


def test_drag_starts_lighter_after_a_slow_still_frame():
    # the last still frame's GPU time (0: not measured) decides whether a drag opens at the lighter shading
    d = run("process.stdout.write(JSON.stringify([G.motionFirst(0,0), G.motionFirst(0,30), G.motionFirst(0,45), G.motionFirst(0,45,'sharp'), G.motionFirst(2,45), G.motionFirst(0,5,'coarse'), G.motionFirst(0,120), G.motionFirst(0,120,'sharp')]));")
    assert d == [0, 0, 1, 1, 2, 3, 2, 1]


def test_ultra_draws_as_high_while_the_user_interacts():
    d = run("const u=G.graphicsSettings({quality:'ultra'}), h=G.graphicsSettings({quality:'high'}); process.stdout.write(JSON.stringify([G.graphicsBudget(u,false,false,true), G.graphicsBudget(h,false), G.graphicsBudget(u,false)]));")
    assert d[0] == d[1] and d[2]['scale'] == 1.5 and d[0]['scale'] == 1


def test_ultra_draws_as_auto_on_a_software_renderer():
    """SwiftShader / llvmpipe: Ultra (the Crisp look's quality) draws with Auto's cones and steps, still or moving."""
    d = run("const u=G.graphicsSettings({quality:'ultra'}), a=G.graphicsSettings({quality:'auto'}); process.stdout.write(JSON.stringify([G.graphicsBudget(u,false,true), G.graphicsBudget(a,false,true), G.graphicsBudget(u,true,true), G.graphicsBudget(a,true,true), G.graphicsBudget(u,false,false)]));")
    assert d[0] == d[1] and d[2] == d[3] and d[0]['cones'] < d[4]['cones'] and d[4]['scale'] == 1.5


def test_a_software_renderer_traces_exports_only():
    """SwiftShader without the tests' opt-in: a path-traced look draws the view with the interactive renderer (no
    samples, raytrace.screen false, the note says why; reason stays empty, as pages read it for exports), and the export
    is traced. A GPU traces on screen as before."""
    d = _rt_page("""async (v, a, wait) => {
      window.celerisTraceSoftware = 'off';
      v.setGraphics({raytrace: 'progressive', rtQuality: 'preview'});
      for (let i = 0; i < 12; i++) { v.still(); await wait(40); }
      const r = v.raytrace;
      await v.snapshotAsync({samples: 3, background: 'shown', supersample: 1});
      const e = v.raytrace;
      return {software: !!v.software, screen: r.screen, active: r.active, samples: r.samples, note: r.screenNote, reason: r.reason,
              exported: e.lastExport ? e.lastExport.samples : 0, screenAfter: e.screen};
    }""", None)
    if not d["software"]:
        assert d["screen"] and not d["note"], d
        return
    assert d["screen"] is False and d["screenAfter"] is False and not d["active"] and d["samples"] == 0, d
    assert d["note"].startswith("Traced on export: no GPU") and d["reason"] == "", d
    assert d["exported"] == 3, d


def test_render_modes_match_viewing_and_figure_intents():
    d=run("process.stdout.write(JSON.stringify(Object.fromEntries(['simple','high','manuscript','fancy','build'].map(k=>[k,G.renderMode(k)]))));")
    assert d['simple']['graphics']['quality']=='fast'
    assert d['simple']['graphics']['ao']==0
    assert d['simple']['graphics']['raytrace']=='off'
    for k in ['high','manuscript','build']:
        assert d[k]['light']=='soft'
        assert d[k]['graphics']['shadow']==0
        assert d[k]['graphics']['raytrace']=='off'
    assert d['high']['graphics']['ao']>0
    assert d['high']['graphics']['key']==0
    assert d['manuscript']['outline'] is True
    assert d['manuscript']['colors']['bg']=='#ffffff'
    assert d['manuscript']['graphics']['key']==0
    assert d['fancy']['graphics']['raytrace']=='progressive'
    assert d['fancy']['graphics']['rtSamples']==128 and d['fancy']['graphics']['rtQuality']=='figure'
    assert d['build']['graphics']['ao']==0.25
    for k in ['simple','high','manuscript','build']:
        assert all(d[k]['graphics'][f]==0 for f in ['dof','blur','fog'])


def test_render_mode_recipes_are_independent_copies():
    d=run("const a=G.renderMode('high');a.graphics.ao=99;a.colors.bg='#abcdef';process.stdout.write(JSON.stringify({high:G.renderMode('high'),fallback:G.renderMode('bad')}));")
    assert d['high']['graphics']['ao'] != 99
    assert d['high']['colors']['bg'] != '#abcdef'
    assert d['fallback']==d['high']


def test_coot_by_chain_mode_is_coot_with_chain_carbons():
    """Coot, by chain: the Coot mode (blue mesh on black, matte, no ray tracing) with the model look whose carbons take
    their chain's colour (modelview.js LOOKS.cootchain has no fixed carbon) - all-yellow carbons did not tell chains apart."""
    d=run("process.stdout.write(JSON.stringify([G.renderMode('coot'),G.renderMode('cootchain')]));")
    coot, chain = d
    assert chain['model']['look'] == 'cootchain' and coot['model']['look'] == 'coot'
    assert chain['colors'] == coot['colors'] and chain['graphics'] == coot['graphics'] and chain['model']['material'] == coot['model']['material']
    src = jsparts.source("modelview.js")
    line = next(x for x in src.splitlines() if x.strip().startswith("cootchain:"))
    assert "carbon" not in line and "bg: [0, 0, 0]" in line
    from celeris import viewspec
    assert "cootchain" in viewspec.LOOKS


def test_coot_building_mode_is_soft_blue_on_black_without_ray_tracing():
    d=run("process.stdout.write(JSON.stringify(G.renderMode('coot')));")
    assert d['model']['look']=='coot'
    assert d['model']['material']=='matte'
    assert d['colors']['bg']=='#000000'
    assert d['colors']['base']=='#619eff'
    assert d['light']=='soft'
    assert d['graphics']['shadow']==0
    assert d['graphics']['raytrace']=='off'
    assert d['graphics']['dof']==0


def test_still_frame_is_drawn_again_and_a_lost_context_says_so():
    """The plain view drew one frame per change and kept it: a frame the compositor dropped (the GPU busy with other
    work) left the view empty, while the ray-traced one, which keeps drawing, showed. Now a still frame is drawn again
    right away and once after 500 ms - three frames, then nothing more; the two repeats run the screen pass only (the
    scene target is kept: nothing asked for a redraw since). A lost WebGL context (GPU reset / out of
    memory) puts a notice with a reload button after the canvas, draws nothing, reports the context's return, and
    dispose() removes the notice. Headless Chromium (software WebGL); skipped without playwright."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    html = ("<html><body><div><canvas id=c style='width:300px;height:300px'></canvas></div><script>" + volumejs.source()
            + "</script></body></html>")
    body = """async () => {
      const c = document.getElementById('c');
      const gl = c.getContext('webgl2', {antialias: false, preserveDrawingBuffer: true});
      let draws = 0; const d0 = gl.drawArrays.bind(gl); gl.drawArrays = (...a) => { draws++; return d0(...a); };
      const v = window.CelerisVolume.create(c), wait = ms => new Promise(r => setTimeout(r, ms));
      const m0 = v.motion; v.setMotion('nonsense'); const m1 = v.motion; v.setMotion('sharp');
      let kept = null; try { kept = localStorage.getItem('celeris-v3-motion'); } catch (e) { /* a page without storage */ }
      const motion = [m0, m1, v.motion, kept]; v.setMotion(m0);
      const head = new TextEncoder().encode(JSON.stringify({shape: [16, 16, 16], extent: 1, apix: 1, min: 0, max: 1}));
      const ab = new ArrayBuffer(4 + head.length + 4096); new DataView(ab).setUint32(0, head.length, true);
      new Uint8Array(ab, 4, head.length).set(head);
      const d = new Uint8Array(ab, 4 + head.length, 4096);
      for (let i = 0; i < 4096; i++) d[i] = (i % 16 > 4 && i % 16 < 12) ? 200 : 0;
      // (the mesh, said here: the draw counts below are its; a solid map on SwiftShader draws its scene in strips - the
      // low end after two still frames over 200 ms - 7 / 8 / 8 calls, the same repeats)
      v.setSurface('mesh'); await v.load(ab); await wait(1500);
      draws = 0; v.redraw(); await wait(200); const early = draws; await wait(700); const late = draws;
      await wait(700); const later = draws;
      const strips = v.state.strips;
      const ev = []; c.addEventListener('v3-context', e => ev.push(e.detail.lost));
      const ext = gl.getExtension('WEBGL_lose_context');
      ext.loseContext(); await wait(200);
      const lost = (document.querySelector('.v3-lost') || {}).textContent || '';
      draws = 0; v.redraw(); await wait(300); const afterLost = draws;
      ext.restoreContext(); await wait(300);
      const back = (document.querySelector('.v3-lost') || {}).textContent || '';
      v.dispose();
      return {early, late, later, strips, lost, back, afterLost, ev, motion, gone: !document.querySelector('.v3-lost')};
    }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page()
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.set_content(html)
            pg.evaluate("() => { " + TRACE_ON_SCREEN + " }")   # (set_content runs no init script)
            d = pg.evaluate(body)
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
    assert not errs, errs
    # draw calls: the first frame's scene and screen pass, then a screen pass right away and one after 500 ms
    assert d["early"] == 3 and d["late"] == 4 and d["later"] == d["late"], d
    assert "lost its 3D graphics context" in d["lost"] and "Reload" in d["lost"] and d["afterLost"] == 0, d
    assert "available again" in d["back"] and d["ev"] == [True, False] and d["gone"], d
    # while turning: fewer pixels when slow by default ('auto', a GPU's too: frames on an idle GPU stay
    # at full size); the choice is one of three and is remembered (set_content pages have no storage: None there)
    assert d["motion"][:3] == ["auto", "auto", "sharp"] and d["motion"][3] in ("sharp", None), d


def test_map_is_drawn_when_the_occupancy_levels_stay_empty():
    """Empty-space skipping reads a mip chain of the map's occupancy. On one hardware driver the map loaded and
    nothing was drawn (the ray-traced view, which does not skip, drew it): with the chain's coarse levels empty every
    ray is skipped. The levels are now drawn into a scratch texture and copied, and once per map the skipped frame is
    compared with the plain one - an occupancy that hides the map is made on the CPU instead, and a skip that still
    hides it is switched off. Simulated here by a copy that leaves the levels empty: the check finds it and the map
    is drawn with the CPU's occupancy. Headless Chromium; skipped without playwright."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    html = ("<html><body><canvas id=a style='width:240px;height:240px'></canvas><canvas id=b style='width:240px;"
            "height:240px'></canvas><script>" + volumejs.source() + "</script></body></html>")
    body = """async () => {
      const n = 48, head = new TextEncoder().encode(JSON.stringify({shape: [n, n, n], extent: 1, apix: 1, min: 0, max: 1}));
      const ab = new ArrayBuffer(4 + head.length + n * n * n); new DataView(ab).setUint32(0, head.length, true);
      new Uint8Array(ab, 4, head.length).set(head);
      const d = new Uint8Array(ab, 4 + head.length, n * n * n);
      for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++)
        d[(z * n + y) * n + x] = Math.hypot(x - 24, y - 24, z - 24) < 12 ? 220 : 0;
      const wait = ms => new Promise(r => setTimeout(r, ms)), out = {};
      for (const [id, broken] of [['a', false], ['b', true]]) {
        const c = document.getElementById(id);
        const gl = c.getContext('webgl2', {antialias: false, preserveDrawingBuffer: true});
        // the fault: the copy leaves the level empty (zeros written, as an unwritten level is not reliably zero here)
        if (broken) gl.copyTexSubImage3D = (t, l, x, y, z, sx, sy, w, h) =>
          gl.texSubImage3D(t, l, x, y, z, w, h, 1, gl.RG, gl.UNSIGNED_BYTE, new Uint8Array(h * (Math.ceil(w / 2) * 4)));
        const v = window.CelerisVolume.create(c, {occupancy: 'gpu'});
        await v.load(ab.slice(0)); v.setLevel(0.5);
        for (let i = 0; i < 200 && !v.state.skipCheck; i++) await wait(100);     // (a busy machine: not a fixed time)
        await wait(300);
        const px = new Uint8Array(c.width * c.height * 4);
        gl.readPixels(0, 0, c.width, c.height, gl.RGBA, gl.UNSIGNED_BYTE, px);
        let k = 0; for (let i = 0; i < px.length; i += 4) if (Math.abs(px[i] - px[0]) + Math.abs(px[i + 1] - px[1]) + Math.abs(px[i + 2] - px[2]) > 24) k++;
        out[broken ? 'broken' : 'good'] = {drawn: k, off: !!v.state.noSkip, check: v.state.skipCheck || null};
        v.dispose();
      }
      return out;
    }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page()
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_content(html)
            pg.evaluate("() => { " + TRACE_ON_SCREEN + " }")   # (set_content runs no init script)
            d = pg.evaluate(body)
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
    assert d["good"]["drawn"] > 500 and not d["good"]["off"] and d["good"]["check"] and not d["good"]["check"]["off"], d
    c = d["broken"]["check"]                                # (found, and the occupancy made on the CPU instead)
    assert c["gpu"] is not None and c["gpu"] < 0.5 * c["plain"] and c["path"] == "cpu" and not d["broken"]["off"], d
    assert c["skipped"] > 0.9 * c["plain"] and d["good"]["check"]["path"] == "gpu", d
    assert d["broken"]["drawn"] > 0.8 * d["good"]["drawn"], d


def test_occupancy_verdict_is_kept_for_the_next_view():
    """The check's verdict is kept in the browser per graphics driver: the next view starts on the occupancy that
    worked and draws its first frame without the check (three full frames read back - on a Windows GTX 980 under ANGLE
    with a CPU occupancy after a wasted GPU one, over 2 s before the first move). Headless Chromium; skipped without
    playwright."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    html = ("<html><body><canvas id=a style='width:240px;height:240px'></canvas><canvas id=b style='width:240px;"
            "height:240px'></canvas><script>" + volumejs.source() + "</script></body></html>")
    body = """async () => {
      const n = 48, head = new TextEncoder().encode(JSON.stringify({shape: [n, n, n], extent: 1, apix: 1, min: 0, max: 1}));
      const ab = new ArrayBuffer(4 + head.length + n * n * n); new DataView(ab).setUint32(0, head.length, true);
      new Uint8Array(ab, 4, head.length).set(head);
      const d = new Uint8Array(ab, 4 + head.length, n * n * n);
      for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++)
        d[(z * n + y) * n + x] = Math.hypot(x - 24, y - 24, z - 24) < 12 ? 220 : 0;
      const wait = ms => new Promise(r => setTimeout(r, ms)), out = [];
      Object.keys(localStorage).filter(k => k.startsWith('celeris-v3-occ')).forEach(k => localStorage.removeItem(k));
      for (const id of ['a', 'b']) {
        const c = document.getElementById(id);
        const gl = c.getContext('webgl2', {antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance'});
        gl.copyTexSubImage3D = (t, l, x, y, z, sx, sy, w, h) =>          // the driver whose GPU occupancy stays empty
          gl.texSubImage3D(t, l, x, y, z, w, h, 1, gl.RG, gl.UNSIGNED_BYTE, new Uint8Array(h * (Math.ceil(w / 2) * 4)));
        const v = window.CelerisVolume.create(c, {});
        await v.load(ab.slice(0)); v.setLevel(0.5);
        for (let i = 0; i < 200 && !(id === 'a' ? v.state.skipCheck : v.state.oIso >= 0); i++) await wait(100);     // (a busy machine: not a fixed time)
        await wait(300);
        const px = new Uint8Array(c.width * c.height * 4);
        gl.readPixels(0, 0, c.width, c.height, gl.RGBA, gl.UNSIGNED_BYTE, px);
        let k = 0; for (let i = 0; i < px.length; i += 4) if (Math.abs(px[i] - px[0]) + Math.abs(px[i + 1] - px[1]) + Math.abs(px[i + 2] - px[2]) > 24) k++;
        out.push({drawn: k, check: v.state.skipCheck || null, cpuMips: !!v.state.oCpuMips, off: !!v.state.noSkip,
                  kept: Object.entries(localStorage).filter(([k]) => k.startsWith('celeris-v3-occ')).map(([, x]) => x)});
        v.dispose();
      }
      return out;
    }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page()
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.route("http://celeris.test/**", lambda r: r.fulfill(body=html, content_type="text/html"))
            pg.goto("http://celeris.test/")                 # (an origin: localStorage)
            d = pg.evaluate(body)
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
    first, second = d
    assert first["check"] and first["check"]["gpu"] is not None and first["kept"] == ["cpu"], d   # found, kept
    assert second["check"] is None and second["cpuMips"] and not second["off"], d                # no check: CPU from the start
    assert second["drawn"] > 0.8 * first["drawn"] > 400, d


def test_model_ray_tracer_compiles_with_one_scene_call():
    """The map + model path tracer (modelview.js FS_TRACE) calls sceneHit once: a Direct3D driver inlines every call,
    and six copies of the BVH walk and the map's march made the page wait for the compilation. The program compiles
    and links. Headless Chromium; skipped without playwright."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    web = JS.parent
    html = "<html><body><canvas id=a></canvas>" + "".join(
        f"<script>{(web / n).read_text(encoding='utf-8')}</script>" for n in (*volumejs.PARTS, "sugars.js", "modelgeom.js", *jsparts.parts("modelview.js"))) + "</body></html>"
    body = """() => {
      const gl = document.getElementById('a').getContext('webgl2'), src = window.CelerisModelView.traceSource();
      const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); return x; };
      const p = gl.createProgram(), f = sh(gl.FRAGMENT_SHADER, src);
      gl.attachShader(p, sh(gl.VERTEX_SHADER, window.CelerisVolume.VS)); gl.attachShader(p, f);
      gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
      return {ok: !!gl.getProgramParameter(p, gl.LINK_STATUS), log: gl.getShaderInfoLog(f) + gl.getProgramInfoLog(p),
              calls: src.split('sceneHit(').length - 2, hits: src.split('modelHit(').length - 2};
    }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page()
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_content(html)
            pg.evaluate("() => { " + TRACE_ON_SCREEN + " }")   # (set_content runs no init script)
            d = pg.evaluate(body)
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
    assert d["ok"] and d["calls"] == 1 and d["hits"] == 1, d


def _browser_flags():
    """SwiftShader; CELERIS_TEST_ANGLE=gl / gl-egl / vulkan runs the traced-page tests on the GPU (SwiftShader computes in
    float32 whatever the texture format: the old half-float drift only shows on hardware)"""
    import os
    a = os.environ.get("CELERIS_TEST_ANGLE")
    return (["--use-gl=angle", f"--use-angle={a}", "--ignore-gpu-blocklist", "--enable-gpu"] if a
            else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])


def _rt_page(body, args, opts=None, js=None, size=(96, 72)):
    """volume.js on a page with a synthetic map (blobs and a ring, 48^3), body(viewer, args) evaluated; SwiftShader."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    html = (f"<html><body style='margin:0'><canvas id=c style='width:{size[0]}px;height:{size[1]}px'></canvas><script>" + (js or volumejs.source())
            + "</script></body></html>")
    setup = """async ([body, args, opts]) => {
      const c = document.getElementById('c'), v = window.CelerisVolume.create(c, opts || {}), wait = ms => new Promise(r => setTimeout(r, ms));
      const N = 48, head = new TextEncoder().encode(JSON.stringify({shape: [N, N, N], extent: 1, apix: 1, apix_file: 2, crop: N, min: 0, max: 1}));
      const ab = new ArrayBuffer(4 + head.length + N * N * N); new DataView(ab).setUint32(0, head.length, true);
      new Uint8Array(ab, 4, head.length).set(head);
      const d = new Uint8Array(ab, 4 + head.length, N * N * N);
      for (let z = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const p = [(x + .5) / N - .5, (y + .5) / N - .5, (z + .5) / N - .5];
        const r = Math.hypot(p[0] - 0.08, p[1], p[2]), r2 = Math.hypot(p[0] + 0.15, p[1] - 0.1, p[2] + 0.05);
        const tor = Math.hypot(Math.hypot(p[0], p[2]) - 0.3, p[1]);
        d[(z * N + y) * N + x] = Math.min(255, Math.round(255 * Math.max(Math.exp(-r * r / 0.012), Math.exp(-r2 * r2 / 0.006), Math.exp(-tor * tor / 0.003))));
      }
      await v.load(ab); await wait(300);
      v.setColors({base: '#3ccfe0', bg: '#ffffff'}); v.setLevel(0.5); v.setDist(1.2);
      const f = eval(body); return await f(v, args, wait);
    }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=_browser_flags())
            pg = b.new_page(viewport={"width": size[0], "height": size[1]})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.set_content(html)
            pg.evaluate("() => { " + TRACE_ON_SCREEN + " }")   # (set_content runs no init script)
            pg.set_default_timeout(240000)
            d = pg.evaluate(setup, [body, args, opts])
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
            pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
        raise
    assert not errs, errs
    return d


PIXELS = """(url) => new Promise(res => { const im = new Image(); im.onload = () => { const c = document.createElement('canvas');
  c.width = im.width; c.height = im.height; const g = c.getContext('2d'); g.drawImage(im, 0, 0);
  const px = g.getImageData(0, 0, c.width, c.height).data; let fg = 0, sum = [0, 0, 0];
  for (let i = 0; i < px.length; i += 4) if (px[i] + px[i + 1] + px[i + 2] < 740) { fg++; sum[0] += px[i]; sum[1] += px[i + 1]; sum[2] += px[i + 2]; }
  res({w: c.width, h: c.height, fg, n: px.length / 4, mean: sum.map(s => s / Math.max(fg, 1))}); }; im.src = url; })"""


def test_map_cut_open_traces_with_the_regular_pictures_coverage():
    """rt-clip: a map cut open (setCut 'cut': what lies in front of the plane gone, the cut face closed) path traces -
    before, 'Cut and section views use the regular renderer' - covering the pixels the regular picture covers (its cut
    face included: the traced picture is not the whole map's), and with the cut off again the traced picture is the
    whole map's to the bit; a section still keeps the regular renderer."""
    d = _rt_page("""async (v, a, wait) => {
      v.setGraphics({raytrace: 'progressive', rtQuality: 'preview'});
      const shot = async () => ({u: await v.snapshotAsync({samples: 4, background: 'white', supersample: 1}), e: v.raytrace.lastExport, why: v.raytrace.reason});
      const whole = await shot();
      v.setCut('cut', 0.15); await wait(100);
      const raster = v.snapshot({background: 'white', scale: 1, supersample: 1}), cut = await shot();
      v.setCut('section', 0.15); const sec = v.raytrace.reason;
      v.setCut('surface', 0); await wait(100); const again = await shot();
      return {whole: whole.u, raster, cut: cut.u, why: cut.why, samples: cut.e && cut.e.samples, again: again.u, sec};
    }""", None)
    import base64, io
    import numpy as np
    from PIL import Image
    im = lambda u: np.asarray(Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB"), float)
    mk = lambda u: np.abs(im(u) - 255).sum(2) > 40
    assert not d["why"] and d["samples"] >= 4, d["why"]
    assert d["sec"].startswith("Section"), d["sec"]
    r, c, w = mk(d["raster"]), mk(d["cut"]), mk(d["whole"])
    assert r.shape == c.shape and r.sum() > 150, (r.shape, c.shape, r.sum())
    # (a 96 x 72 picture: the traced edges' antialiased pixels are a large share - 0.84 here; none beyond a pixel of the
    # regular picture's coverage, and the traced one misses none of it)
    from scipy import ndimage
    assert (r & c).sum() / max(1, (r | c).sum()) > 0.75, ((r & c).sum(), (r | c).sum())
    assert (c & ~ndimage.binary_dilation(r)).sum() <= 0.02 * c.sum() and (r & ~c).sum() <= 0.02 * r.sum(), ((c & ~r).sum(), (r & ~c).sum())
    assert d["cut"] != d["whole"] and np.abs(im(d["cut"]) - im(d["whole"])).sum(2).max() > 60
    assert d["again"] == d["whole"]
    assert c.sum() <= w.sum() + 50, (c.sum(), w.sum())          # (the front half gone: no more coverage than the whole map)


def test_path_traced_export_finishes_and_is_not_black():
    """rt-quality: a small map path traced at a few samples (the studio rig, denoised) and at 300 samples (exports above
    256 came back black or hung before: samples now wait on GPU fences, the sums are float32) both finish, draw the
    map (foreground pixels, cyan: green and blue over red, not black) and say how many samples they took; the mesh and
    the transparent surface trace too, and a level above the map's top shows nothing (the stray line)."""
    d = _rt_page("""async (v, a, wait) => {
      const px = """ + PIXELS + """;
      v.setGraphics({raytrace: 'progressive', rtQuality: 'preview'});
      const t0 = performance.now(), u8 = await v.snapshotAsync({samples: 6, background: 'white'}), e8 = v.raytrace.lastExport;
      const u600 = await v.snapshotAsync({samples: 300, background: 'white'}), e600 = v.raytrace.lastExport;
      v.setSurface('mesh'); const mesh = await v.snapshotAsync({samples: 4, background: 'white'}), rMesh = v.raytrace.lastExport;
      v.setSurface('transparent', 0.6); const tr = await v.snapshotAsync({samples: 4, background: 'white'}), rTr = v.raytrace.lastExport;
      v.setSurface('solid'); v.setLevel(1e6); const top = await v.snapshotAsync({samples: 2, background: 'white'});
      return {p8: await px(u8), p600: await px(u600), e8, e600, mesh: await px(mesh), rMesh, tr: await px(tr), rTr, top: await px(top),
              sums: v.raytrace.sums, ms: performance.now() - t0};
    }""", None)
    for k in ("p8", "p600"):
        p = d[k]
        assert p["fg"] > 0.04 * p["n"], d               # the map is there
        r, g, b = p["mean"]
        assert g > r + 40 and b > r + 40 and g > 60, d  # cyan, not black or grey
    assert d["e8"]["samples"] == 6 and d["e600"]["samples"] == 300, d
    if d["sums"]:
        assert d["e8"]["denoised"], d
    assert d["rMesh"]["samples"] == 4 and 0 < d["mesh"]["fg"] < d["p8"]["fg"], d        # lines only: fewer pixels
    assert d["rTr"]["samples"] == 4 and d["tr"]["fg"] > 0.04 * d["tr"]["n"], d
    assert d["top"]["fg"] == 0, d


def test_lens_keeps_the_centre_and_the_pick_follows_it():
    """fov / projection change the camera of both renderers with the framing kept (the eye moves back by focal / 1.8):
    the map's projected size at the centre stays within a few percent, and pick() under the view's centre still finds the
    surface under a narrow or orthographic lens."""
    d = _rt_page("""async (v, a, wait) => {
      const px = """ + PIXELS + """, out = {};
      for (const [k, g] of [['p58', {}], ['p20', {fov: 20}], ['ortho', {projection: 'orthographic'}]]) {
        v.setGraphics(Object.assign({fov: window.CelerisVolume.FOV0, projection: 'perspective'}, g));
        out[k] = await px(v.snapshot({background: 'white', scale: 1}));
        const r = document.getElementById('c').getBoundingClientRect();
        out[k].pick = !!v.pick(r.left + r.width * 0.5, r.top + r.height * 0.5);
        out[k].cam = v.camera();
      }
      return out;
    }""", None)
    base = d["p58"]["fg"]
    for k in ("p20", "ortho"):
        assert abs(d[k]["fg"] - base) < 0.25 * base, d
        assert d[k]["pick"], d
    assert d["ortho"]["cam"]["focal"] > 100 and abs(d["p58"]["cam"]["focal"] - 1.8) < 1e-6, d
    assert d["ortho"]["cam"]["dist"] > 50 * d["p58"]["cam"]["dist"], d


def _accumulation_drift(opts=None, js=None):
    """the traced map's foreground mean at 16 and at 1500 samples (classic look, no denoiser): the sums' precision"""
    return _rt_page("""async (v, a, wait) => {
      const px = """ + PIXELS + """;
      v.setGraphics(Object.assign({raytrace: 'progressive', rtSamples: 32}, window.CelerisVolume.RT_LOOKS ? window.CelerisVolume.RT_LOOKS.classic : {}, {rtDenoise: 0}));
      const lo = await px(await v.snapshotAsync({samples: 16, background: 'white'}));
      const hi = await px(await v.snapshotAsync({samples: 1500, background: 'white'}));
      return {lo, hi, sums: !!(v.raytrace && v.raytrace.sums)};
    }""", None, opts, js)


@pytest.mark.parametrize("opts", [None, {"noFloatBlend": True}], ids=["sums", "running-mean"])
def test_accumulation_does_not_drift(opts):
    """rt-quality review: 1500 samples keep the brightness of 16 (both accumulation paths: float32 sums by blending, and
    the running mean without EXT_float_blend). The tracer before kept a running mean in RGBA16F that drifted dark (scene
    A: -5 % at 1024, -16 % at 4096 samples)."""
    d = _accumulation_drift(opts)
    if opts:
        assert not d["sums"], d
    lo, hi = d["lo"]["mean"], d["hi"]["mean"]
    assert d["hi"]["fg"] > 0.04 * d["hi"]["n"], d
    assert max(abs(x - y) for x, y in zip(lo, hi)) < 2.0, d


def _gl_program(frag_body, setup_js):
    """compile volume.js's VS with a fragment shader, run setup_js(gl, prog, fbo) in a page; SwiftShader"""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    web = JS.parent
    html = "<html><body><canvas id=a></canvas>" + "".join(
        f"<script>{(web / n).read_text(encoding='utf-8')}</script>" for n in (*volumejs.PARTS, "placegeom.js", "placescene.js")) + "</body></html>"
    body = """async ([src, setup]) => {
      const gl = document.getElementById('a').getContext('webgl2'); gl.getExtension('EXT_color_buffer_float');
      const fs = eval(src);
      const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); return x; };
      const p = gl.createProgram(), f = sh(gl.FRAGMENT_SHADER, fs);
      gl.attachShader(p, sh(gl.VERTEX_SHADER, window.CelerisVolume.VS)); gl.attachShader(p, f); gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) return {error: gl.getShaderInfoLog(f) + gl.getProgramInfoLog(p)};
      const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      const U = n => gl.getUniformLocation(p, n);
      const target = (w, h) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, w, h);
        const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
        gl.viewport(0, 0, w, h); return fb; };
      const read = (w, h) => { const o = new Float32Array(4 * w * h); gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, o); return Array.from(o); };
      gl.useProgram(p);
      // every sampler on a unit of its own (samplers of different types on one unit make a draw fail)
      const nU = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS), ST = [gl.SAMPLER_2D, gl.SAMPLER_3D, gl.UNSIGNED_INT_SAMPLER_2D, gl.INT_SAMPLER_2D];
      for (let i = 0, k = 8; i < nU; i++) { const a = gl.getActiveUniform(p, i); if (ST.includes(a.type)) gl.uniform1i(U(a.name), k++ % 16); }
      gl.activeTexture(gl.TEXTURE7);
      return eval(setup)(gl, U, target, read);
    }"""
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page()
        pg.add_init_script(TRACE_ON_SCREEN)
        pg.set_content(html)
        pg.evaluate("() => { " + TRACE_ON_SCREEN + " }")   # (set_content runs no init script)
        d = pg.evaluate(body, [frag_body, setup_js])
        b.close()
    assert "error" not in d, d
    return d


def test_sobol_pairs_are_stratified():
    """random2's numbers (RAY_GLSL sobolPair: Owen-scrambled Sobol) for samples 0..63 of one pixel: every cell of an 8 x 8
    grid, and of 64 x 1 and 1 x 64 strips, holds exactly one point (a (0, 2)-sequence); another scramble seed moves the
    points but keeps that"""
    d = _gl_program("""window.CelerisVolume.RAY_GLSL + `
      uniform uint seedT;
      void main() { o = vec4(sobolPair(uint(gl_FragCoord.x), seedT), 0.0, 1.0); rtAux = vec4(0.0); rtAlb = vec4(0.0); }`""",
      """(gl, U, target, read) => { const out = [];
        for (const seed of [12345, 987654321]) { target(64, 1); gl.uniform1ui(U('seedT'), seed); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); out.push(read(64, 1)); }
        return {pts: out}; }""")
    sets = []
    for flat in d["pts"]:
        pts = [(flat[4 * i], flat[4 * i + 1]) for i in range(64)]
        sets.append(pts)
        for nx, ny in ((8, 8), (64, 1), (1, 64)):
            cells = {(int(x * nx), int(y * ny)) for x, y in pts}
            assert len(cells) == 64, (nx, ny, sorted(pts)[:8])
    assert sets[0] != sets[1]


def test_denoiser_variance_uses_the_colour_samples():
    """FS_RESOLVE's variance of the mean: 64 samples of luminance 1 then 64 of 1.2 (grey, albedo 1) -> the samples' variance
    0.01 over 128 = 7.8e-5. The squared luminance must not stop at 64 samples while the mean goes on (variance 0 there)."""
    d = _gl_program("window.CelerisVolume.RT_SHADERS.resolve", """(gl, U, target, read) => {
      const tex = (unit, v) => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(v));
        for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST); };
      const n = 128, s = 64 * 1 + 64 * 1.2, s2 = 64 * 1 + 64 * 1.44;
      tex(0, [s, s, s, n]); tex(1, [0, 0, n, 0.5 * n]); tex(2, [n, n, n, s2]);
      gl.useProgram(gl.getParameter(gl.CURRENT_PROGRAM));
      gl.uniform1i(U('sum0'), 0); gl.uniform1i(U('sum1'), 1); gl.uniform1i(U('sum2'), 2); gl.uniform1i(U('den'), 1);
      gl.uniform1f(U('count'), n); gl.uniform1f(U('auxN'), 64); gl.activeTexture(gl.TEXTURE7); target(1, 1); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      return {o: read(1, 1)}; }""")
    il, var = d["o"][0], d["o"][3]
    assert abs(il - 1.1) < 1e-3 and abs(var - 0.01 / 128) < 2e-6, d


def test_place_slice_beyond_the_occlusion_reach_is_not_hit():
    """placescene FS_TRACE sceneHit: a bounce ray looks only as far as ambient occlusion's reach; the micrograph slice
    beyond it is not hit (it was: sliceHit got 1e9 when no copy was in the way)"""
    d = _gl_program("""(() => { const s = window.CelerisPlaceScene.traceSource(); return s.slice(0, s.lastIndexOf('  void main() {')) + `
      uniform float tmaxT;
      void main() { rtBegin(); vec3 p, n, c; float tr, g; int k = sceneHit(vec3(0.0, 0.0, 2.0), vec3(0.0, 0.0, -1.0), tmaxT, p, n, c, tr, g);
        o = vec4(float(k), tr, 0.0, 1.0); }`; })()""",
      """(gl, U, target, read) => { const out = [];
        gl.uniform3f(U('ext'), 1, 1, 1); gl.uniform1i(U('pTomo'), 1); gl.uniform1f(U('pAlpha'), 1); gl.uniform1i(U('pAxis'), 2);
        gl.uniform1f(U('pPos'), 0.5); gl.uniform1f(U('pThick'), 0); gl.uniform1f(U('pBoxW'), 0.01); gl.uniform2f(U('contrast'), 0, 1);
        gl.uniform1i(U('nInst'), 0); gl.uniform1i(U('rtQmc'), 0);
        for (const t of [1.0, 5.0]) { target(1, 1); gl.uniform1f(U('tmaxT'), t); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); out.push(read(1, 1)); }
        return {near: out[0], far: out[1]}; }""")
    assert d["far"][0] == 2 and abs(d["far"][1] - 2.0) < 1e-3, d       # the slice at 2 within a reach of 5
    assert d["near"][0] == 0, d                                       # ... not within a reach of 1


def test_display_colour_scenes_trace_again_after_tone_or_exposure():
    """A traced scene that writes display colours through the tone map's inverse (a slice: placescene, FS_RAY's over
    branch) depends on rtTone / exposure: changing them restarts the samples; a plain map keeps its samples (the screen
    pass alone applies them)."""
    d = _rt_page("""async (v, a, wait) => {
      v.setGraphics({raytrace: 'progressive', rtSamples: 64});
      for (let k = 0; k < 400 && v.raytrace.samples < 8; k++) await wait(20);
      const plain0 = v.raytrace.samples; v.setGraphics({exposure: 0.5}); const plain1 = v.raytrace.samples;
      v.state.traceScene = {over: true, reason: () => '', prepare() {}, bind() {}};
      v.redraw(); for (let k = 0; k < 400 && v.raytrace.samples < 8; k++) await wait(20);
      const scene0 = v.raytrace.samples; v.setGraphics({exposure: 1}); const scene1 = v.raytrace.samples;
      v.setGraphics({rtTone: 'exponential'}); const scene2 = v.raytrace.samples;
      return {plain0, plain1, scene0, scene1, scene2};
    }""", None)
    assert d["plain0"] >= 8 and d["plain1"] == d["plain0"], d
    assert d["scene0"] >= 8 and d["scene1"] == 0 and d["scene2"] == 0, d


def test_saved_looks_keep_the_tracer_they_were_made_with():
    """A look saved before rt-quality (graphics without rtLights) is migrated to the classic tracer (its own values kept);
    a new one is left alone; an untraced record gets nothing it did not have"""
    d = run("const M = G.migrateGraphics; process.stdout.write(JSON.stringify([M({raytrace: 'progressive', rtSamples: 128, rtRoughness: 0.4, exposure: 0.3}), M({rtLights: 'sun', rtSamples: 64}), M(null), M({quality: 'high'})]));")
    old, new, none, plain = d
    assert (old["rtLights"], old["rtTone"], old["rtQmc"], old["rtDenoise"]) == ("key_dome", "exponential", False, 0)
    assert (old["rtRoughness"], old["exposure"], old["rtSamples"]) == (0.4, 0.3, 128) and "rtReflectivity" not in old
    assert new == {"rtLights": "sun", "rtSamples": 64} and none is None
    assert plain["rtLights"] == "key_dome"               # (an old full record: its tracer would have been key_dome)


def test_classic_look_keeps_each_tracers_old_estimator():
    """RT look classic is the tracer as it was: the map tracer's 0.12 unshadowed fill, none in the model / place tracers
    (they had none); the studio rig the same everywhere"""
    d = run("const g = G.graphicsSettings(G.RT_LOOKS.classic), s = G.graphicsSettings(); process.stdout.write(JSON.stringify({map: G.rtLightSet(g, false), scene: G.rtLightSet(g, true), smap: G.rtLightSet(s, false), sscene: G.rtLightSet(s, true)}));")
    assert d["map"]["unshadowed"] == 0.12 and d["scene"]["unshadowed"] == 0 and d["map"]["mode"] == 0
    assert d["smap"] == d["sscene"] and d["smap"]["mode"] == 1


def test_composite_samples_without_derivatives_in_its_loops():
    """modelview.js FS_COMP (the map + model composite) marches the map in a 2048-step loop with AO and bisection loops
    inside: a `texture()` (implicit derivatives) there made ANGLE's D3D11 / FXC shader 10 - 50x slower (Edge and Firefox
    on Windows froze with a whole model shown). Every lookup the loops reach uses textureLod / texelFetch."""
    import re
    src = jsparts.source("modelview.js")
    comp = src[src.index("const FS_COMP = "):src.index("// Coot's mesh: ")]
    for fn in ("float visibleOccupancy", "vec3 baseAt", "float dens"):
        body = comp[comp.index(fn):comp.index("}", comp.index(fn))]
        assert not re.search(r"\btexture\(", body), fn
    loop = comp[comp.index("for (int i = 0; i < 2048; i++)"):comp.index("vec3 c = acc + (1.0 - a) * under;")]
    assert not re.search(r"\btexture\(", loop)
    assert "texture(" not in volumejs.source().split("const AO_GLSL")[1].split("`;")[0]


# ---------------------------------------------------------------- the GLSL scan (test_no_shader_samples_with_derivatives_in_a_loop)
# Shaders are the JS scripts' template literals (a lexer finds them: strings, comments, regular expressions and ${...}
# skipped, templates inside ${...} found too). In each: comments stripped (newlines kept), then functions (any return
# type, prototypes skipped), #define macros (function-like ones are call edges) and loops (for / while / do, the header
# and one whole statement as the body) are read; a sampling call with implicit derivatives inside a loop, or in a
# function / macro a loop reaches, is reported.
_SAMPLE = re.compile(r"\b(?:texture|textureProj|textureOffset|textureProjOffset)\s*\(")
_GLSL_HINT = re.compile(r"#version|#\s*define\b|\b(?:uniform|precision)\s+\w|\b[iub]?vec[234]\b|\bmat[234]\b|\bsampler\w+\b"
                        r"|\b(?!(?:if|for|while|switch|return|function|else|catch|async)\b)[A-Za-z_]\w*\s+[A-Za-z_]\w*\s*\([^()]*\)\s*\{")
_NOT_A_TYPE = {"if", "for", "while", "do", "switch", "return", "else", "case", "in", "out", "inout", "uniform", "const",
               "layout", "struct", "precision", "highp", "mediump", "lowp", "flat", "smooth", "centroid", "invariant",
               "discard", "break", "continue", "new", "typeof", "function"}
_REGEX_AFTER = set("(,=:[!&|?{};+-*%<>~^")
_REGEX_WORDS = {"return", "typeof", "case", "in", "of", "new", "delete", "void", "throw", "else", "do", "yield", "await"}


def _js_templates(src):
    """[(offset, text)] of every template literal in a JS source, each ${...} as one space"""
    out, n = [], len(src)

    def template(i):                                    # i: after the opening backtick; returns the index after the closing one
        start, buf = i, []
        while i < n:
            c = src[i]
            if c == "\\":                               # (the template's value: \\ \` \$ \n cooked)
                e = src[i + 1:i + 2]
                buf.append(e if e in ("\\", "`", "$") else "\n" if e == "n" else src[i:i + 2]); i += 2
            elif c == "`":
                out.append((start, "".join(buf)))
                return i + 1
            elif c == "$" and src.startswith("${", i):
                j = code(i + 2, True); buf.append("\n" * src.count("\n", i, j) or " "); i = j   # (its lines kept)
            else:
                buf.append(c); i += 1
        out.append((start, "".join(buf)))
        return n

    def code(i, inner):                                 # JS code; inner: inside ${...}, returns after its closing brace
        depth, prev, word = 0, "", ""
        while i < n:
            c = src[i]
            if c.isspace():
                i += 1; continue
            if c in "'\"":
                j = i + 1
                while j < n and src[j] != c and src[j] != "\n":
                    j += 2 if src[j] == "\\" else 1
                i, prev, word = j + 1, "a", ""; continue
            if c == "`":
                i, prev, word = template(i + 1), "a", ""; continue
            if c == "/" and src.startswith("//", i):
                j = src.find("\n", i); i = n if j < 0 else j; continue
            if c == "/" and src.startswith("/*", i):
                j = src.find("*/", i + 2); i = n if j < 0 else j + 2; continue
            if c == "/" and (prev == "" or prev in _REGEX_AFTER or word in _REGEX_WORDS):
                j, cls = i + 1, False
                while j < n and src[j] != "\n":
                    if src[j] == "\\":
                        j += 2; continue
                    if src[j] == "[":
                        cls = True
                    elif src[j] == "]":
                        cls = False
                    elif src[j] == "/" and not cls:
                        break
                    j += 1
                j += 1
                while j < n and src[j].isalpha():
                    j += 1
                i, prev, word = j, "a", ""; continue
            if c.isalnum() or c in "_$":
                j = i
                while j < n and (src[j].isalnum() or src[j] in "_$"):
                    j += 1
                word, prev, i = src[i:j], "a", j; continue
            if c == "{":
                depth += 1
            elif c == "}":
                if inner and depth == 0:
                    return i + 1
                depth -= 1
            prev, word, i = c, "", i + 1
        return n

    code(0, False)
    return out


def _glsl_strip(t):
    """GLSL comments as spaces (newlines kept)"""
    out, i, n = [], 0, len(t)
    while i < n:
        if t.startswith("//", i):
            j = t.find("\n", i); j = n if j < 0 else j
            out.append(" " * (j - i)); i = j
        elif t.startswith("/*", i):
            j = t.find("*/", i + 2); j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", t[i:j])); i = j
        else:
            out.append(t[i]); i += 1
    return "".join(out)


def _close(t, i, o="{", c="}"):
    d = 0
    for j in range(i, len(t)):
        d += (t[j] == o) - (t[j] == c)
        if d == 0 and t[j] == c:
            return j + 1
    return len(t)


def _ws(t, i):
    while i < len(t) and t[i].isspace():
        i += 1
    return i


def _statement(t, i):
    """the index after the one GLSL statement that starts at i (a block, if / else, for, while, do-while, or up to ';')"""
    i = _ws(t, i)
    if i >= len(t):
        return i
    if t[i] == "{":
        return _close(t, i)
    m = re.compile(r"(if|for|while|switch)\s*\(").match(t, i)
    if m:
        j = _statement(t, _close(t, m.end() - 1, "(", ")"))
        k = _ws(t, j)
        if m.group(1) == "if" and re.compile(r"else\b").match(t, k):
            j = _statement(t, k + 4)
        return j
    if re.compile(r"do\b").match(t, i):
        k = _ws(t, _statement(t, i + 2))
        m = re.compile(r"while\s*\(").match(t, k)
        if m:
            k = _ws(t, _close(t, m.end() - 1, "(", ")"))
            return k + 1 if t[k:k + 1] == ";" else k
        return k
    depth = 0
    for j in range(i, len(t)):
        if t[j] in "({[":
            depth += 1
        elif t[j] in ")}]":
            depth -= 1
            if depth < 0:
                return j
        elif t[j] == ";" and depth == 0:
            return j + 1
    return len(t)


def _glsl_loops(body):
    """each loop's text in a function body: header and its one statement (for / while), body and condition (do)"""
    for m in re.finditer(r"\b(?:for|while)\s*\(|\bdo\b", body):
        if m.group(0) == "do":
            yield body[m.start():_statement(body, m.start())]
        else:
            yield body[m.start():_statement(body, _close(body, m.end() - 1, "(", ")"))]


def _shader_scan(sources):
    """sources: [(name, JS source)] -> (defs, reached, bad)"""
    defs, bad = {}, []
    for fname, src in sources:
        for off, raw in _js_templates(src):
            if not _GLSL_HINT.search(raw):
                continue
            t = _glsl_strip(raw)
            line0 = src.count("\n", 0, off) + 1
            where = lambda i: f"{fname}:{line0 + t.count(chr(10), 0, i)}"     # noqa: E731
            for m in re.finditer(r"#[ \t]*define[ \t]+(\w+)((?:[^\n\\]|\\.)*)", t, re.S):
                defs.setdefault(m.group(1), []).append((where(m.start()), m.group(2)))     # (a function-like macro: a call edge)
                if _SAMPLE.search(m.group(2)):
                    bad.append(f"{where(m.start())} #define {m.group(1)}: a sampling call with derivatives")
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*\(", t):
                if m.group(1) in _NOT_A_TYPE or m.group(2) in _NOT_A_TYPE:
                    continue
                k = _ws(t, _close(t, m.end() - 1, "(", ")"))
                if t[k:k + 1] == "{":                   # (';': a prototype)
                    defs.setdefault(m.group(2), []).append((where(m.start()), t[k:_close(t, k)]))
    call = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
    reached, todo = set(), []
    for name, lst in defs.items():
        for where_, body in lst:
            for lb in _glsl_loops(body):
                if _SAMPLE.search(lb):
                    bad.append(f"{where_} {name}: in a loop")
                todo += [c for c in call.findall(lb) if c in defs]
    while todo:
        c = todo.pop()
        if c not in reached:
            reached.add(c)
            for where_, body in defs[c]:
                if _SAMPLE.search(body):
                    bad.append(f"{where_} {c}: called from a loop")
                todo += [x for x in call.findall(body) if x in defs and x != c]
    return defs, reached, sorted(set(bad))


def test_no_shader_samples_with_derivatives_in_a_loop():
    """Every GLSL function in the web scripts: a sampling call with implicit derivatives (texture, textureProj,
    textureOffset, textureProjOffset) inside a loop (for / while / do, its header too), or in a function or macro a loop
    reaches (any depth, joined by name across shaders), is the ANGLE D3D11 / FXC slowness that froze Edge and Firefox on
    Windows (the composite, then the mesh front layer's FS_SURFZ, the map shader's d() / mk(), the tracers' densZ /
    vx). Loops sample with textureLod / textureGrad / texelFetch; a #define never samples so. The scanner checks itself
    first, each case a JS script with its shader in a template literal - the same path as the real scan (cases:
    do-while, loop headers, macros, comments, struct returns, prototypes, unbraced bodies, the other sampling calls)."""
    def js(glsl, pre=""):
        return pre + "const FS = `#version 300 es\nprecision highp float;\n" + glsl + "\n`;\n"

    bad_cases = {
        "do-while body": js("void main() { int i = 0; do { a += texture(s, q).r; i++; } while (i < 4); }"),
        "do-while unbraced": js("void main() { do a += texture(s, q).r; while (a < 1.0); }"),
        "do-while condition": js("float f(vec3 q) { return texture(s, q).r; }\nvoid main() { do { q += d; } while (f(q) < 0.5); }"),
        "for header": js("void main() { for (int i = 0; texture(s, q).r < 0.5 && i < 9; i++) a += 1.0; }"),
        "while header": js("void main() { while (texture(s, q).r < 0.5) q += d; }"),
        "unbraced if with braces": js("void main() { for (int i = 0; i < 4; i++)\n  if (c) {\n    float k = 1.0;\n    r += texture(s, q).r;\n  }\n}"),
        "unbraced for with braces": js("void main() { for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { float k = 1.0; r += texture(s, q).r; } }"),
        "unbraced if / else": js("void main() { while (a < 1.0) if (c) a += 0.1; else a += texture(s, q).r; }"),
        "textureProj": js("void main() { for (int i = 0; i < 4; i++) a += textureProj(s, p).r; }"),
        "textureOffset": js("void main() { for (int i = 0; i < 4; i++) a += textureOffset(s, q, ivec2(1)).r; }"),
        "textureProjOffset": js("void main() { for (int i = 0; i < 4; i++) a += textureProjOffset(s, p, ivec2(1)).r; }"),
        "called two levels down": js("float g(vec3 q) { return texture(s, q).r; }\nfloat f(vec3 q) { return g(q); }\nvoid main() { for (int i = 0; i < 4; i++) a += f(q); }"),
        "struct return": js("struct Hit { float t; };\nHit march(vec3 ro) { Hit h; for (int i = 0; i < 64; i++) h.t += texture(s, ro).r; return h; }"),
        "brace in a comment": js("void main() { // a } here closes nothing\n  for (int i = 0; i < 4; i++) { a += texture(s, q).r; } }"),
        "paren in a parameter comment": js("float f(vec3 q /* (the point) */) { return texture(s, q).r; }\nvoid main() { for (int i = 0; i < 4; i++) a += f(q); }"),
        "define": js("#define S(p) texture(vol, p).r\nvoid main() { o = vec4(S(q)); }"),
        "# define with spaces": js("#  define S(p) texture(vol, p).r\nvoid main() { o = vec4(S(q)); }"),
        "define continued": js("#define S(p) \\\\\n  texture(vol, p).r\nvoid main() { o = vec4(S(q)); }"),
        "macro calling a function": js("float h(vec3 p) { return texture(s, p).r; }\n#define S(p) h(p)\nvoid main() { for (int i = 0; i < 4; i++) a += S(q); }"),
        "inside ${} and beside a regex": "const re = /`[^`]*`/g; const n = 4 / 2;\nconst FS = (k) => `#version 300 es\n${k ? `#define K` : ''}\n"
                                         "void main() { for (int i = 0; i < 4; i++) a += texture(s, q).r; }`;\n",
        "struct only, no #version": "const FS = `struct Hit { float t; };\nHit march(float x) { Hit h; for (int i = 0; i < 9; i++) h.t += texture(s, x).r; return h; }`;\n",
        "template inside ${}": "const FS = `#version 300 es\n${`float g(vec3 q) { return texture(s, q).r; }`}\nvoid main() { for (int i = 0; i < 4; i++) a += g(q); }`;\n",
    }
    for what, src in bad_cases.items():
        assert _shader_scan([(what, src)])[2], what
    good = js("float f(vec3 q);\nfloat f(vec3 q) { return textureLod(s, q, 0.0).r; }\n"
              "void main() { o = texture(s, q); /* texture( in a comment */\n"
              "  for (int i = 0; i < 4; i++) { a += f(q) + textureGrad(s, q, dx, dy).r + texelFetch(t, ivec2(i), 0).r + float(textureSize(t, 0).x); // texture(\n }\n"
              "  do a += textureLod(s, q, 1.0).r; while (a < 1.0);\n}", pre="// a `template` in a comment\nconst u = 'it`s';\n")
    assert not _shader_scan([("good", good)])[2]
    assert len(_shader_scan([("good", good)])[0]["f"]) == 1                 # (the prototype is no definition)
    defs, reached, bad = _shader_scan([(f.name, f.read_text(encoding="utf-8")) for f in sorted(JS.parent.glob("*.js"))])
    assert len(defs) > 80 and "main" in defs and "dens" in defs
    assert len(reached) > 40 and {"dens", "densZ", "d", "mk", "vx"} <= reached
    assert not bad, bad


def test_opening_style_by_page_kind_and_never_again_solid_after_a_lost_context():
    """A map opens solid (a refinement's or any other job's map), and as the mesh only where a model is shown
    (the model page, Exemplar); each kind of page remembers its own choice, so a mesh picked in Exemplar does not
    become every map's style. After a lost context in solid / transparent a map opens as the mesh until a style is
    chosen again (an Intel GPU died drawing solid maps)."""
    d = run("""const m = new Map(); global.localStorage = {getItem: k => m.has(k) ? m.get(k) : null, setItem: (k, v) => m.set(k, String(v))};
      const out = [G.surfacePref(), G.surfacePref('model')];
      G.rememberSurface('mesh', 0, 'model'); out.push(G.surfacePref(), G.surfacePref('model'));
      G.rememberSurface('transparent', 0.5); out.push(G.surfacePref(), G.surfacePref('model'));
      m.set('celeris-v3-surface-lost', JSON.stringify({t: Date.now() + 1000, shown: false})); out.push(G.surfacePref());
      m.set('celeris-v3-surface-map', JSON.stringify({mode: 'solid', transparency: 0, t: Date.now() + 5000})); out.push(G.surfacePref());
      G.rememberSurface('nonsense'); out.push(G.surfacePref());
      delete global.localStorage; out.push(G.surfacePref(), G.surfacePref('model'));
      process.stdout.write(JSON.stringify(out));""")
    assert [x["mode"] for x in d] == ["solid", "mesh", "solid", "mesh", "transparent", "mesh", "mesh", "solid", "solid",
                                      "solid", "mesh"]
    assert d[0]["chosen"] is False and d[1]["chosen"] is False and d[3]["chosen"] is True and d[4]["transparency"] == 0.5


def test_motion_ladder_goes_back_up_on_fast_frames():
    d = run("process.stdout.write(JSON.stringify([G.motionAdjust(3, 8, 9), G.motionAdjust(1, 15, 18), G.motionAdjust(1, 15, 25), G.motionAdjust(0, 45, 50), G.motionAdjust(2, 30, 35), G.motionAdjust(3, 8, 9, 'coarse'), G.motionAdjust(1, 5, 5, 'sharp')]));")
    assert d == [2, 0, 1, 1, 2, 3, 0]           # up one level only when all fresh frames are under half the limit above


def test_ladder_input_gaps_recovery_snapshots_and_exports_under_a_stream():
    """(1) sparse input on a fast renderer (a move every 60 ms) never lowers the
    quality; (2) a stream at the lowest level climbs back on fast frames, and a fast still frame makes the next drag start
    at full quality; (3) a snapshot within a stream's busy() time is the full-size, full-quality frame; (4) a ray-traced
    export just after an atom update finishes (busy() neither blocks it nor cancels it by its timer's redraw)."""
    import os
    # (whether the machine can judge the timing is decided before any of the test's work: the load average now, and a
    # trivial frame on a canvas and program of its own first in the page - the stream below, spinning 20 s on a ladder
    # that never climbs back, raises the load itself; a regression in the viewer's own passes slows its frames, not this)
    load0 = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0          # (none on Windows)
    d = _rt_page("""async (v, a, wait) => {
      const st = v.state, out = {};
      await wait(500); out.still = [st.stillMs, st.stillLate];
      {                                              // the machine's speed: a clear and one tiny quad, read back, median of 9
        const cv = document.createElement('canvas'); cv.width = 96; cv.height = 72;
        const g = cv.getContext('webgl2'), sh = (t, src) => { const x = g.createShader(t); g.shaderSource(x, src); g.compileShader(x); return x; };
        const pr = g.createProgram();
        g.attachShader(pr, sh(g.VERTEX_SHADER, '#version 300 es\\nvoid main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 0.2, 0.0, 1.0); }'));
        g.attachShader(pr, sh(g.FRAGMENT_SHADER, '#version 300 es\\nprecision mediump float; out vec4 o; void main() { o = vec4(1.0, 0.5, 0.2, 1.0); }'));
        g.linkProgram(pr); g.useProgram(pr);
        const px = new Uint8Array(4), cal = [];
        for (let i = 0; i < 10; i++) {
          const t = performance.now();
          g.clearColor(0.2, 0.3, 0.4, 1); g.clear(g.COLOR_BUFFER_BIT); g.drawArrays(g.TRIANGLE_STRIP, 0, 4); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px);
          if (i) cal.push(performance.now() - t);    // (the first: the program's build)
          await wait(30);
        }
        cal.sort((x, y) => x - y); out.calib = cal[4];
      }
      // settled first: still frames drawn until three in a row finish within 40 ms with none in flight (10 s at most) - the
      // first frames (shader builds, a loaded machine) took 670 ms, and their late fences fed the scrubs below
      let settled = 0;
      for (const t = performance.now(); performance.now() - t < 10000 && settled < 3;) {
        st.stillLate = 1e9; v.redraw(); await wait(120);
        settled = st.stillLate < 40 ? settled + 1 : 0;
      }
      out.settled = settled;
      st.mStart = 0; st.mLevel = 0; st.mDrag = false; st.stillMs = 0; st.stillLate = 0; st.mLast = 0;   // (a fast still frame)
      const lv = [], ms = []; for (let i = 0; i < 20; i++) { v.scrub(); await wait(60); lv.push(st.motionLevel); ms.push(st.lastMs); }
      out.sparse = lv; out.sparseMs = ms; await wait(400);
      st.mLevel = 3; st.mDrag = true; st.mLast = performance.now(); st.mLat = []; st.mIv = [];
      const sl = [], ts = performance.now();      // (until it is back at 0, at most 20 s: a loaded test machine is slow)
      const sms = [];
      while (performance.now() - ts < 20000) { v.busy(); v.redraw(); await wait(33); sl.push(st.motionLevel); sms.push(st.lastMs); if (sl.length > 30 && st.motionLevel === 0) break; }
      out.stream = sl; out.streamMs = sms; await wait(800);
      st.mStart = 3; st.mDrag = false; st.mLast = 0; st.stillMs = 0; v.redraw(); await wait(600);
      out.stillTimes = [st.stillMs, st.stillLate];
      v.scrub(); await wait(60); out.wheel = st.motionLevel; out.mStart = st.mStart; await wait(400);
      st.mLevel = 3; st.mDrag = true; st.mLast = performance.now(); st.mLat = []; st.mIv = []; v.busy(); v.redraw(); await wait(30);
      out.reduced = [v.gl.canvas.width, v.gl.canvas.height];
      const url = v.snapshot(); out.snap = await new Promise(r => { const im = new Image(); im.onload = () => r([im.width, im.height]); im.src = url; });
      out.css = [v.gl.canvas.clientWidth, v.gl.canvas.clientHeight];
      await wait(400);
      v.setGraphics({raytrace: 'progressive', rtQuality: 'preview'}); await wait(300);
      v.busy(); const t0 = performance.now();
      try { await v.snapshotAsync({samples: 6}); out.rt = v.raytrace.lastExport.samples; } catch (e) { out.rt = e.name + ': ' + e.message; }
      out.rtMs = performance.now() - t0;
      return out; }""", None)
    assert d["reduced"][0] < d["css"][0] and d["snap"] == d["css"], d   # (3)
    assert max(d["stream"]) == 3, d                                      # (2) the stream started at the lowest level
    assert d["rt"] == 6, d                                              # (4)
    # (1), (2) need a renderer that is not slowed by the machine. Whether it is comes from the machine, never from the
    # frames under test (a regression to 22 ms frames on a fast machine must fail, not skip): the load average per
    # CPU and the trivial scene's frame time measured first. Busy: the test says so with those numbers (skip); otherwise
    # the timing checks assert.
    # (pytest-xdist workers raise the load themselves: the timing checks are for a serial run, -n judges them busy)
    load = load0 / max(1, os.cpu_count() or 1)
    busy = load > 0.5 or d["calib"] > 12
    why = f"load {load0:.1f} on {os.cpu_count()} CPUs at the start ({load:.2f} per CPU, busy over 0.5), trivial frame {d['calib']:.1f} ms (busy over 12 ms)"
    fast = sum(ms < 20 for ms in d["streamMs"]) / max(1, len(d["streamMs"]))
    if busy:
        pytest.skip(f"machine too loaded to judge the ladder's timing: {why}; measured: settled {d['settled']}, sparse max "
                    f"{max(d['sparseMs']):.1f} ms, stream frames under 20 ms {100 * fast:.0f} %, still frame {max(d['stillTimes']):.1f} ms")
    assert d["settled"] >= 3, (why, d)                                  # still frames settle under 40 ms
    assert max(d["sparseMs"]) < 40 and set(d["sparse"]) == {0}, (why, d)   # (1) sparse input on a fast renderer: level 0
    assert d["stream"][-1] == 0, (why, fast, d)                          # (2) climbed back from 3 within its 20 s
    assert fast >= 0.8, (why, fast, d)                                   # (on fast frames)
    assert max(d["stillTimes"]) < 20 and d["mStart"] == 0 and d["wheel"] == 0, (why, d)   # (2) fast still frame: full quality next


def test_ladder_climbs_on_whole_frame_probes_low_end_recovers_and_ultra_stays_on_an_idle_gpu():
    """(a) a stream whose frames keep most pixels (a page scene reporting partialFrame, as modelview's
    kept pixels) climbs back from level 3 on the whole frames it asks for about every 0.5 s (wantFull); (b) a low end
    found by slow still frames ends after fast ones, and a snapshot draws the full march (st.lowEnd off) even on a
    named low-end GPU; (c) Ultra keeps its supersampling while turning at level 0 (an idle GPU)."""
    d = _rt_page("""async (v, a, wait) => {
      const st = v.state, out = {}, gl = v.gl;
      // (a) a page scene that keeps pixels unless asked for a whole frame
      v.scenePass = (w, h) => { gl.clearColor(0.2, 0.3, 0.4, 1); gl.clear(gl.COLOR_BUFFER_BIT); st.partialFrame = !st.wantFull; };
      await wait(300);
      st.mLevel = 3; st.mDrag = true; st.mLast = performance.now(); st.mLat = []; st.mIv = []; st.mFull = [];
      const sl = [], t0 = performance.now();      // (until it is back at 0, at most 20 s: a loaded test machine is slow)
      while (performance.now() - t0 < 20000) { v.busy(); v.redraw(); await wait(33); sl.push(st.motionLevel); if (sl.length > 30 && st.motionLevel === 0) break; }
      out.stream = sl.filter((x, i) => i % 20 === 0); out.streamLast = sl[sl.length - 1];
      v.scenePass = null; await wait(600);
      // (b) slow-found low end ends on fast still frames
      st.lowEndSlow = true; st.fastStills = 0;
      for (let i = 0; i < 6; i++) { v.redraw(); await wait(150); }
      out.slowAfter = st.lowEndSlow;
      st.lowEndHw = true; const seen = []; const fn = () => seen.push([st.lowEnd, st.strips]); st.frameFns.push(fn);
      v.snapshot(); st.frameFns = st.frameFns.filter(f => f !== fn); out.snapLow = seen[0]; st.lowEndHw = false; v.redraw(); await wait(300);
      // (c) Ultra while turning on an idle GPU
      v.setGraphics({quality: 'ultra'}); await wait(400); out.ultraStill = v.gl.canvas.width;
      st.mStart = 0; st.mLevel = 0; st.mDrag = false; st.stillMs = 0; st.stillLate = 0; st.mLast = 0;
      out.ultraCones = st.budget.cones;
      const w = []; for (let i = 0; i < 8; i++) { v.scrub(); await wait(60); w.push([st.motionLevel, v.gl.canvas.width, st.budget.cones]); }
      out.ultraMoving = w; out.css = v.gl.canvas.clientWidth; out.software = !!v.software;
      return out; }""", None)
    assert d["streamLast"] == 0, d                                   # (a) climbed back on whole-frame probes
    assert d["slowAfter"] is False and d["snapLow"] == [False, True], d   # (b)
    # (c) the still frame's supersampling (none on this software renderer) and Ultra's 24 AO cones while turning at level 0
    # - a software renderer draws Ultra as Auto (12 cones), still or turning
    top = 12 if d["software"] else 24
    assert d["ultraCones"] == top, d
    # (frames the ladder reduced - a loaded test machine - are the contention case: High there)
    assert all(w == d["ultraStill"] and c == top for lv, w, c in d["ultraMoving"] if lv == 0), d
    assert all(c < 24 and c <= top for lv, w, c in d["ultraMoving"] if lv > 0), d


_LOSS_PAGE = """<html><body style='margin:0'><div style='position:relative'><canvas id=c style='width:96px;height:72px'></canvas></div>
<script src='volume.js'></script><script>
(async () => {
  const c = document.getElementById('c'), v = window.CelerisVolume.create(c, {}); window.V = v;
  const N = 24, head = new TextEncoder().encode(JSON.stringify({shape: [N, N, N], extent: 1, apix: 1, min: 0, max: 1}));
  const ab = new ArrayBuffer(4 + head.length + N * N * N); new DataView(ab).setUint32(0, head.length, true);
  new Uint8Array(ab, 4, head.length).set(head);
  const d = new Uint8Array(ab, 4 + head.length, N * N * N);
  for (let i = 0; i < N * N * N; i++) { const x = i % N - N / 2, y = Math.floor(i / N) % N - N / 2, z = Math.floor(i / N / N) - N / 2; d[i] = Math.hypot(x, y, z) < 7 ? 220 : 0; }
  await v.load(ab); v.setSurface('solid');          // (a page spec's style, set again at every load)
  window.READY = true;
})();
</script></body></html>"""


def _serve_loss_page(tmp_path):
    """volume.js and a page that loads a small map and sets solid (a page spec), served over http (storage works)."""
    import http.server
    import threading
    (tmp_path / "volume.js").write_text(volumejs.source(), encoding="utf-8")
    (tmp_path / "index.html").write_text(_LOSS_PAGE, encoding="utf-8")

    class Q(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *x, **k):
            super().__init__(*x, directory=str(tmp_path), **k)

        def log_message(self, *x):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Q)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/index.html"


_LOSE = """() => new Promise(r => { const x = V.gl.getExtension('WEBGL_lose_context'); x.loseContext(); setTimeout(() => { x.restoreContext(); r(); }, 300); })"""


def test_lost_context_reloads_once_and_a_page_spec_cannot_reopen_solid(tmp_path):
    """A context lost while solid reloads the page once per tab session; after it every style a
    page sets (a /view or Studio spec: setSurface('solid') again) is drawn as the mesh, so a second loss does not reload
    (the note with its Reload button instead); with storage that cannot be written there is no automatic reload at all.
    A style the user picks (rememberSurface) ends the fallback."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    srv, url = _serve_loss_page(tmp_path)

    LOSE = _LOSE
    out = {}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=_browser_flags())
            for broken in (False, True):
                ctx = b.new_context()
                if broken:                               # storage that cannot be written
                    ctx.add_init_script("Storage.prototype.setItem = function () { throw new Error('quota'); };")
                pg = ctx.new_page()
                pg.add_init_script(TRACE_ON_SCREEN)
                loads = []
                pg.on("load", lambda *_: loads.append(1))
                pg.goto(url); pg.wait_for_function("() => window.READY", timeout=60000)
                first = pg.evaluate("() => V.surface.mode")
                pg.evaluate(LOSE); pg.wait_for_timeout(2500)
                pg.wait_for_function("() => window.READY", timeout=60000)
                after1 = pg.evaluate("() => [V.surface.mode, !!document.querySelector('.v3-lostnote')]")
                n1 = len(loads)
                if not broken:
                    pg.evaluate(LOSE); pg.wait_for_timeout(2500)
                    note = pg.evaluate("() => (document.querySelector('.v3-lost') || {}).textContent || ''")
                    out["second"] = [len(loads), note]
                    pg.reload(); pg.wait_for_function("() => window.READY", timeout=60000)
                    pg.evaluate("() => { V.state.st = 0; window.CelerisVolume.rememberSurface('solid'); V.setSurface('solid'); }")
                    out["chosen"] = pg.evaluate("() => V.surface.mode")
                out["broken" if broken else "ok"] = [first, n1, after1]
                ctx.close()
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
            pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
        raise
    finally:
        srv.shutdown()
    first, n1, after1 = out["ok"]
    assert first == "solid" and n1 == 2 and after1 == ["mesh", True], out          # one reload, the spec drawn as the mesh
    assert out["second"][0] == 2 and "Reload" in out["second"][1], out             # no second reload: the note
    assert out["chosen"] == "solid", out                                            # the user's pick ends the fallback
    assert out["broken"][1] == 1, out                                               # storage refused: no automatic reload


def test_lost_context_a_pick_cancels_the_reload_and_no_session_storage_still_reopens_in_the_mesh(tmp_path):
    """A style the user picks after a loss (before the context returns, or in the second before the
    reload) cancels the automatic reload; without sessionStorage (no automatic reload) the note says Reload, and the
    reloaded page draws a page spec's solid as the mesh (the loss marker in localStorage); with no storage at all the
    note does not promise the mesh."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    srv, url = _serve_loss_page(tmp_path)
    NOTE = "() => (document.querySelector('.v3-lost') || {}).textContent || ''"
    out = {}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=_browser_flags())
            for case in ("pick_before", "pick_during", "no_session", "no_storage"):
                ctx = b.new_context()
                if case == "no_session":
                    ctx.add_init_script("Object.defineProperty(window, 'sessionStorage', {get() { throw new Error('denied'); }});")
                if case == "no_storage":
                    ctx.add_init_script("Storage.prototype.setItem = function () { throw new Error('quota'); };")
                pg = ctx.new_page()
                pg.add_init_script(TRACE_ON_SCREEN)
                loads = []
                pg.on("load", lambda *_: loads.append(1))
                pg.goto(url); pg.wait_for_function("() => window.READY", timeout=60000)
                if case == "pick_before":
                    pg.evaluate("""() => new Promise(r => { const x = V.gl.getExtension('WEBGL_lose_context'); x.loseContext();
                      setTimeout(() => { window.CelerisVolume.rememberSurface('mesh'); x.restoreContext(); r(); }, 300); })""")
                elif case == "pick_during":
                    pg.evaluate(_LOSE); pg.wait_for_timeout(400)
                    pg.evaluate("() => window.CelerisVolume.rememberSurface('mesh')")
                else:
                    pg.evaluate(_LOSE)
                pg.wait_for_timeout(2500)
                r = {"loads": len(loads), "note": pg.evaluate(NOTE)}
                if case == "no_session":
                    pg.reload(); pg.wait_for_function("() => window.READY", timeout=60000)
                    r["after_reload"] = pg.evaluate("() => V.surface.mode")
                out[case] = r
                ctx.close()
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
            pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
        raise
    finally:
        srv.shutdown()
    assert out["pick_before"]["loads"] == 1 and out["pick_during"]["loads"] == 1, out
    assert out["no_session"]["loads"] == 1 and "show the mesh" in out["no_session"]["note"], out
    assert out["no_session"]["after_reload"] == "mesh", out
    assert out["no_storage"]["loads"] == 1 and "choose Mesh" in out["no_storage"]["note"], out


def test_probes_wait_for_each_other_and_back_off_by_their_cost():
    """A reduced stream's whole-frame probes - one at a time, after the frame before is done, at most
    every max(0.5 s, 4 x a probe's time): with whole frames of ~300 ms (a page scene busy on them), a 4 s stream asks
    for few of them."""
    d = _rt_page("""async (v, a, wait) => {
      const st = v.state, gl = v.gl; let probes = 0;
      v.scenePass = (w, h) => { gl.clearColor(0.2, 0.3, 0.4, 1); gl.clear(gl.COLOR_BUFFER_BIT); st.partialFrame = !st.wantFull;
        if (st.wantFull) { probes++; const t = performance.now(); while (performance.now() - t < 300) {} } };
      await wait(300);
      st.mLevel = 3; st.mDrag = true; st.mLast = performance.now(); st.mLat = []; st.mIv = []; st.mFull = []; st.probeDone = 0; st.probeOut = false;
      const t0 = performance.now(); while (performance.now() - t0 < 4000) { v.busy(); v.redraw(); await wait(33); }
      v.scenePass = null;
      return {probes, cost: st.probeCost}; }""", None)
    assert 1 <= d["probes"] <= 4 and d["cost"] > 250, d                # ~1.5 s apart (4 x 300 ms + the frame), not every 0.5 s


def test_low_end_strips_are_sized_by_their_measured_time():
    """On a low-end GPU the march is drawn in strips sized from their measured time (~50 ms each, at
    most 128 k pixels before a measurement, at least 16 rows), the path tracer's bands too."""
    d = _rt_page("""async (v, a, wait) => {
      const st = v.state; st.lowEndHw = true; v.redraw(); await wait(400);
      for (let i = 0; i < 5; i++) { v.redraw(); await wait(200); }
      v.setGraphics({raytrace: 'progressive', rtQuality: 'preview'}); await v.snapshotAsync({samples: 3}); await wait(300);
      return {log: st.stripLog || [], strips: st.strips}; }""", None)
    keys = {k for k, ms, px in d["log"]}
    assert d["strips"] and "scene" in keys and "ray" in keys, d
    assert all(px <= 131072 for k, ms, px in d["log"]), d


def test_mesh_front_layer_depth_is_drawn_in_the_measured_strips():
    """The mesh front layer's surface-depth pass (FS_SURFZ, a whole march per pixel) was one
    whole-picture draw even on a low-end GPU (2790 x 1988, and 5657 x 3975 for an export, of 1,542 steps on a 257^3
    map). It goes through the measured strips now - interactive frames ('surfz') and captures ('surfz:full') alike."""
    js = (JS.parent / "mapmesh.js").read_text(encoding="utf-8") + "\n" + volumejs.source()
    d = _rt_page("""async (v, a, wait) => {
      const st = v.state; st.lowEndHw = true; v.setSurface('mesh'); v.setGraphics({meshLayers: 'front'}); st.stripLog = [];
      for (let i = 0; i < 4; i++) { v.redraw(); await wait(250); }
      const keys = (st.stripLog || []).map(x => x[0]); st.stripLog = [];
      v.snapshot({scale: 4});
      return {keys: [...new Set(keys.concat((st.stripLog || []).map(x => x[0])))], lines: v.meshLines, rows: (st.stripLog || []).filter(x => x[0] === 'surfz:full').length}; }""",
                 None, js=js)
    assert d["lines"]["own"] and d["lines"]["n"] > 100, d
    assert "surfz" in d["keys"] and "surfz:full" in d["keys"] and d["rows"] >= 2, d


def test_model_composite_uses_the_viewers_contention_gate():
    src = jsparts.source("modelview.js")
    assert "!!vst.act)" not in src and src.count("!!vst.reduce)") == 2       # Ultra as High only under contention, as volume.js


def test_capture_strips_are_timed_one_by_one_and_passes_keep_their_own_cost():
    """(1) a capture on a low-end GPU times each strip (finish) before sizing the next - a first strip of
    32 rows that takes ~150 ms makes the following strips smaller at once; (2) two passes of very different cost keep
    their own costs per pixel (a cheap and a slow pass drawn in the same frames are not averaged together)."""
    d = _rt_page("""async (v, a, wait) => {
      const st = v.state, gl = v.gl, out = {};
      st.lowEndHw = true; v.redraw(); await wait(300);
      // the GPU made slow: each draw of the scene pass waits ~150 ms per 32 rows of 768 px (a busy driver)
      const d0 = gl.drawArrays.bind(gl); let slow = true;
      gl.drawArrays = (...x) => { if (slow && gl.isEnabled(gl.SCISSOR_TEST)) { const b = gl.getParameter(gl.SCISSOR_BOX), ms = 150 * b[2] * b[3] / (768 * 32), t = performance.now(); while (performance.now() - t < ms) {} } return d0(...x); };
      st.stripLog = [];
      v.snapshot({scale: 8});
      out.capture = st.stripLog.filter(x => x[0] === 'scene:full').map(x => [x[1], x[2]]);
      slow = false; gl.drawArrays = d0;
      // (2) two passes in one frame: 'cheap' and 'slow' (a page scene's own passes)
      let busyPass = false;
      gl.drawArrays = (...x) => { if (busyPass) { const t = performance.now(); while (performance.now() - t < 300) {} } return d0(...x); };
      v.scenePass = (w, h) => { busyPass = false; v.drawStrips(0, 0, w, h, 'cheap'); busyPass = true; v.drawStrips(0, 0, w, h, 'slow'); busyPass = false; };
      for (let i = 0; i < 8; i++) { v.redraw(); await wait(250); }
      v.scenePass = null; gl.drawArrays = d0;
      out.cost = {cheap: st.stripCost.cheap, slow: st.stripCost.slow};
      return out; }""", None)
    cap = d["capture"]
    assert cap and cap[0][1] == 768 * 32 and cap[0][0] >= 120, d          # the first strip: 32 rows, timed (~150 ms)
    assert all(px < cap[0][1] for ms, px in cap[1:]), d                    # the rest smaller at once
    assert d["cost"]["slow"] > 2 * d["cost"]["cheap"], d                   # (2) not averaged together


def test_probes_start_with_frames_back_to_back():
    """With a reduced stream drawing a frame every animation frame, fences done but not yet polled no
    longer starve the probes (they are polled before a probe is considered)."""
    d = _rt_page("""async (v, a, wait) => {
      const st = v.state, gl = v.gl; let probes = 0;
      v.scenePass = (w, h) => { gl.clearColor(0.2, 0.3, 0.4, 1); gl.clear(gl.COLOR_BUFFER_BIT); st.partialFrame = !st.wantFull; if (st.wantFull) probes++; };
      await wait(300);
      st.mLevel = 3; st.mDrag = true; st.mLast = performance.now(); st.mLat = []; st.mIv = []; st.mFull = []; st.probeDone = 0; st.probeOut = false;
      const t0 = performance.now();
      await new Promise(r => { const f = () => { v.busy(); v.redraw(); if (performance.now() - t0 < 4000) requestAnimationFrame(f); else r(); }; requestAnimationFrame(f); });
      v.scenePass = null;
      return {probes, level: st.motionLevel}; }""", None)
    assert d["probes"] >= 3, d


def test_inspector_volumetric_controls_show_only_when_they_act():
    """The 3D viewer's inspector (v3tools.js): the density cloud and light shafts selects sit in Ray tracing (shown
    while it is on); a medium's sliders and colour are shown only while that medium is on; they set the viewer's graphics
    (the cloud's "map's colour" box: '')."""
    web = JS.parent
    js = "".join((web / n).read_text(encoding="utf-8") + "\n;\n" for n in ("v3geom.js", "v3tools.js"))
    d = _rt_page("""async (v, a, wait) => {
      const wrap = document.createElement('div'), panel = document.createElement('div');
      document.body.appendChild(wrap); document.body.appendChild(panel); wrap.appendChild(document.getElementById('c'));
      window.CelerisV3Tools.attach(v, {wrap, panel, api: async () => ({}), name: 'map'});
      const q = s => document.querySelector(s), vis = s => { let e = q(s); for (; e; e = e.parentElement) if (e.hidden && e.classList.contains('v3dep')) return false; return true; };   // (shown by its dependency rules; the inspector's tabs aside)
      const pick = (s, val) => { const e = q(s); e.value = val; e.dispatchEvent(new Event('change')); };
      const out = {};
      pick('#v3g-raytrace', 'off'); out.off = [vis('#v3g-rtCloud'), vis('#v3g-rtHaze')];
      pick('#v3g-raytrace', 'progressive'); out.on = [vis('#v3g-rtCloud'), vis('#v3g-rtHaze'), vis('#v3g-rtCloudDensity'), vis('#v3g-rtHazeDensity')];
      pick('#v3g-rtCloud', 'alone'); out.cloud = [vis('#v3g-rtCloudDensity'), vis('#v3g-rtCloudColor'), vis('#v3g-rtHazeDensity'), v.graphics.rtCloud];
      const s = q('#v3g-rtCloudDensity'); s.value = '3'; s.dispatchEvent(new Event('input'));
      const own = q('#v3g-rtCloudOwn'); own.checked = false; own.dispatchEvent(new Event('change'));
      out.colour = v.graphics.rtCloudColor; own.checked = true; own.dispatchEvent(new Event('change'));
      pick('#v3g-rtHaze', 'on');
      out.after = [v.graphics.rtCloudDensity, v.graphics.rtCloudColor, v.graphics.rtHaze, vis('#v3g-rtHazeDensity')];
      out.specks0 = [vis('#v3g-rtSpecks'), vis('#v3g-rtSpeckAmount')];
      pick('#v3g-rtSpecks', 'on'); const am = q('#v3g-rtSpeckAmount'); am.value = '1.5'; am.dispatchEvent(new Event('input'));
      const so = q('#v3g-rtSpeckOwn'); so.checked = false; so.dispatchEvent(new Event('change'));
      out.specks = [vis('#v3g-rtSpeckAmount'), vis('#v3g-rtSpeckSpread'), v.graphics.rtSpecks, v.graphics.rtSpeckAmount, v.graphics.rtSpeckColor];
      return out;
    }""", None, js=volumejs.source() + "\n;\n" + js)
    assert d["off"] == [False, False], d
    assert d["on"] == [True, True, False, False], d
    assert d["cloud"] == [True, True, False, "alone"], d
    assert d["colour"] and d["colour"].startswith("#"), d
    assert d["after"] == [3, "", "on", True], d
    assert d["specks0"] == [True, False] and d["specks"] == [True, True, "on", 1.5, "#ffc98a"], d


# ---------------------------------------------------------------- rt-startup: the path tracer's start
# A fake WebGL2 context for rtPrograms (node): programs complete after `polls` looks at COMPLETION_STATUS_KHR, fences
# signal after `fence` looks; every call is counted
FAKE_GL = """
const fakeGl = ({polls = 2, fence = 2, fail = '', waitFailed = false} = {}) => {
  const n = {programs: 0, shaders: 0, linkReads: 0, completionReads: 0, fences: 0, deleted: 0, syncsDeleted: 0, flushes: 0};
  const gl = {n, FRAGMENT_SHADER: 1, LINK_STATUS: 2, SYNC_GPU_COMMANDS_COMPLETE: 3, SYNC_FLUSH_COMMANDS_BIT: 4, ALREADY_SIGNALED: 5,
    CONDITION_SATISFIED: 6, TIMEOUT_EXPIRED: 7, WAIT_FAILED: 8,
    createProgram() { n.programs++; return {left: polls}; }, createShader() { n.shaders++; return {}; },
    shaderSource(s, src) { s.src = src; }, compileShader() {}, attachShader(p, s) { if (s.src) p.src = s.src; }, bindAttribLocation() {},
    linkProgram() {}, getUniformLocation() { return {}; }, deleteProgram() { n.deleted++; },
    getProgramParameter(p, k) {
      if (k === 99) { n.completionReads++; return --p.left <= 0; }
      n.linkReads++; return !(fail && p.src.includes(fail)); },
    getShaderInfoLog() { return 'bad shader'; }, getProgramInfoLog() { return ''; },
    fenceSync() { n.fences++; return {left: fence}; }, flush() { n.flushes++; },
    clientWaitSync(f) { return waitFailed ? 8 : --f.left <= 0 ? 5 : 7; }, deleteSync() { n.syncsDeleted++; }};
  return gl;
};
const PAR = {COMPLETION_STATUS_KHR: 99};
"""


def test_rt_programs_cache_by_source_and_compile_without_waiting():
    """rtPrograms (rt-startup): one program per source text (the same text again - ray tracing off and on, a page scene set
    again - compiles nothing); with KHR_parallel_shader_compile a program is 'compiling' until COMPLETION_STATUS says
    done (LINK_STATUS is read once, then), 'linked' until warmed by a draw and a fence, 'warming' until the fence
    signals, then 'ready'; one fence for the programs warmed together, deleted once."""
    d = run(FAKE_GL + """
      const gl = fakeGl({polls: 3, fence: 3}), marks = [];
      const P = G.rtPrograms(gl, {}, {parallel: PAR, mark: (s) => marks.push(s)});
      const a = P.get('void main() {} // a', 'a'), a2 = P.get('void main() {} // a', 'again'), b = P.get('void main() {} // b', 'b');
      const seq = [];
      for (let i = 0; i < 4; i++) seq.push([P.state(a), P.state(b)]);
      const linkReadsBefore = gl.n.linkReads;
      P.warm([a, b]);
      for (let i = 0; i < 3; i++) seq.push([P.state(a), P.state(b)]);
      process.stdout.write(JSON.stringify({same: a === a2, size: P.size, programs: gl.n.programs, seq, linkReadsBefore,
        linkReads: gl.n.linkReads, fences: gl.n.fences, syncsDeleted: gl.n.syncsDeleted, marks}));""")
    assert d["same"] and d["size"] == 2 and d["programs"] == 2, d
    assert d["seq"][:2] == [["compiling", "compiling"]] * 2, d
    assert d["seq"][2] == ["linked", "linked"] and d["linkReadsBefore"] == 2, d        # LINK_STATUS read once each
    assert d["seq"][4] == ["warming", "warming"] and d["seq"][5] == ["ready", "ready"], d
    assert d["fences"] == 1 and d["syncsDeleted"] == 1 and d["linkReads"] == 2, d
    assert "warm a, b" in d["marks"] and "issue a" in d["marks"] and "ready a" in d["marks"], d


def test_rt_programs_without_the_extension_or_for_an_export_and_a_failed_link():
    """Without KHR_parallel_shader_compile the first look reads LINK_STATUS (it waits, as before); an export (wait) is
    'ready' without the warming draw; a program that fails to link throws and leaves the cache (the next get compiles
    again)."""
    d = run(FAKE_GL + """
      const gl = fakeGl({polls: 5, fail: 'BAD'});
      const P = G.rtPrograms(gl, {}, {parallel: null});
      const a = P.get('void main() {}', 'a'), first = P.state(a), exp = P.state(a, true);
      const bad = P.get('BAD', 'bad'); let err = '';
      try { P.state(bad); } catch (e) { err = String(e.message || e); }
      const again = P.get('BAD', 'bad again');
      process.stdout.write(JSON.stringify({first, exp, err, newProgram: again !== bad, completionReads: gl.n.completionReads}));""")
    assert d["first"] == "linked" and d["exp"] == "ready" and d["completionReads"] == 0, d
    assert d["err"] == "bad shader" and d["newProgram"], d


def test_rt_out_makes_one_output_tracers_and_sobol_needs_no_loop():
    """rtOut puts RT_OUT after #version; RAY_GLSL then declares rtAux / rtAlb as plain variables (one output: ANGLE's
    Direct3D backend compiles it on its threads at link time) and rtFirstOnly ends the path at the first hit for 1 / 2;
    the map tracer calls traceHit once (Direct3D inlines every call). sobol1 has no loop."""
    d = run("""
      const V = G, src = V.RT_SHADERS.mapRay, s1 = V.rtOut(src, 1);
      const sob = V.RAY_GLSL.slice(V.RAY_GLSL.indexOf('uint sobol1'), V.RAY_GLSL.indexOf('vec2 sobolPair'));
      process.stdout.write(JSON.stringify({head: s1.split('\\n').slice(0, 2), outs: (src.match(/layout\\(location = \\d\\) out/g) || []).length,
        calls: src.replace(/#if SCENE[\\s\\S]*?#endif/g, "").split("traceHit(").length - 2, firstOnly: (src.match(/if \\(rtFirstOnly\\) break;/g) || []).length,
        sobolLoop: /for\\s*\\(/.test(sob)}));""")
    assert d["head"] == ["#version 300 es", "#define RT_OUT 1"], d
    assert d["outs"] == 3 and d["calls"] == 1 and d["firstOnly"] == 1 and not d["sobolLoop"], d


def test_sobol_without_its_loop_gives_the_loops_numbers():
    """sobol1 (five shift-xor steps) = the bit loop it replaced, for 4096 indices 0.. and 4096 hashed ones (SwiftShader)."""
    d = _gl_program("""window.CelerisVolume.RAY_GLSL + `
      uint sobolLoop(uint i) { uint r = 0u, v = 0x80000000u; for (int k = 0; k < 32; k++) { if (i == 0u) break; if ((i & 1u) != 0u) r ^= v; i >>= 1; v ^= v >> 1; } return r; }
      uniform int hashed;
      void main() { uint i = uint(gl_FragCoord.y) * 64u + uint(gl_FragCoord.x); if (hashed == 1) i = hashU(i * 2654435761u);
        o = vec4(sobol1(i) == sobolLoop(i) ? 1.0 : 0.0, 0.0, 0.0, 1.0); rtAux = vec4(0.0); rtAlb = vec4(0.0); }`""",
      """(gl, U, target, read) => { const out = [];
        for (const h of [0, 1]) { target(64, 64); gl.uniform1i(U('hashed'), h); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
          const px = read(64, 64); let bad = 0; for (let i = 0; i < 4096; i++) if (px[4 * i] !== 1) bad++; out.push(bad); }
        return {bad: out}; }""")
    assert d["bad"] == [0, 0], d


def _rt_start(opts, js=None, again=False):
    """turn ray tracing on (and, again: off and on) on the _rt_page map: the timeline, the samples' picture, the page's
    longest main-thread task while the tracer started (a long-task observer)"""
    return _rt_page("""async (v, a, wait) => {
      const px = """ + PIXELS + """, long = [];
      await wait(1500);                              // (the regular view settles first: its occupancy check reads frames back)
      const po = new PerformanceObserver(l => { for (const e of l.getEntries()) long.push(Math.round(e.duration)); }); po.observe({type: 'longtask'});
      const run = async () => {
        v.setGraphics({raytrace: 'progressive', rtQuality: 'preview', rtSamples: 12});
        let note = '', spin = false; const notes = new Set();
        for (let k = 0; k < 3000 && !(v.raytrace.samples >= 12); k++) {
          const el = document.querySelector('.v3-rtload');
          if (el && el.style.display !== 'none') { const t = el.firstChild.textContent; notes.add(t.replace(/\\d+ s$/, 'N s')); if (el.querySelector('.v3-spin')) { spin = true; note = t; } }
          await wait(20);
        }
        await wait(100);
        const el = document.querySelector('.v3-rtload');
        return {timeline: v.raytrace.timeline, samples: v.raytrace.samples, spin, note, notes: [...notes], shownAfter: !!(el && el.style.display !== 'none')};
      };
      const first = await run();
      first.long = long.splice(0);
      let second = null;
      if (a) { v.setGraphics({raytrace: 'off'}); await wait(300); second = await run(); second.long = long.splice(0); }
      po.disconnect();
      const shot = await px(await v.snapshotAsync({samples: 8, background: 'white'}));
      return {first, second, shot};
    }""", again, opts, js)


def test_ray_tracer_starts_without_a_long_task_and_warms_first():
    """rt-startup: turning the path tracer on (SwiftShader) never holds the page's main thread over 200 ms (before: a
    readPixels behind the first sample's strips, 4 - 5 s), the programs are drawn once and fenced ('warm') before the
    first sample, and turning it off and on again compiles nothing and warms nothing (the program cache)."""
    d = _rt_start({}, again=True)
    steps = [m["step"] for m in d["first"]["timeline"]]
    assert d["first"]["samples"] >= 12 and d["second"]["samples"] >= 12, d
    assert max(d["first"]["long"] + d["second"]["long"] + [0]) < 200, d
    w = next(i for i, s in enumerate(steps) if s.startswith("warm "))
    assert w < steps.index("sample 1 submitted"), steps
    again = [m["step"] for m in d["second"]["timeline"]]
    assert not any(s.startswith(("issue ", "ready ", "warm")) for s in again), again
    assert d["shot"]["fg"] > 0.04 * d["shot"]["n"], d
    # while it loads: the note over the view, a spinning ring and the seconds so far; gone once it traces
    assert d["first"]["spin"] and re.match(r"Loading the ray tracer… \d+ s$", d["first"]["note"]), d["first"]
    assert not d["first"]["shownAfter"], d["first"]


def test_rt_load_text_and_made():
    """rtLoadText: the note while the tracer loads (seconds so far; without KHR_parallel_shader_compile it says the view
    stays still), after a give-up past the limit (the regular renderer, and how to try again) and after a failure (the
    reason); rtPrograms.made: a program compiled and its link read - its next look waits for nothing."""
    d = run(FAKE_GL + """
      const gl = fakeGl({polls: 2}), P = G.rtPrograms(gl, {}, {parallel: PAR});
      const made0 = P.made('void main() {} // a'); const a = P.get('void main() {} // a', 'a'); const made1 = P.made('void main() {} // a');
      while (P.state(a) === 'compiling'); const made2 = P.made('void main() {} // a');
      process.stdout.write(JSON.stringify({l: G.rtLoadText('loading', 2600), lf: G.rtLoadText('loading', 0, false),
        s: G.rtLoadText('slow', 0, true, 60000), f: G.rtLoadText('failed', 0, true, 60000, 'link: bad'), none: G.rtLoadText(''),
        max: G.RT_LOAD_MAX_MS, made: [made0, made1, made2]}));""")
    assert d["l"]["spin"] and d["l"]["title"] == "Loading the ray tracer… 2 s" and "regular picture" in d["l"]["sub"], d
    assert "stays still" in d["lf"]["sub"], d
    assert not d["s"]["spin"] and "60 s" in d["s"]["sub"] and "regular renderer" in d["s"]["reason"], d
    assert d["f"]["sub"] == "link: bad" and d["none"] is None and d["max"] == 60000, d
    assert d["made"] == [False, False, True], d


# a KHR_parallel_shader_compile for SwiftShader (which has none): COMPLETION_STATUS_KHR says done `ms` after a link (a
# negative ms: never), so the path that compiles while the regular picture is shown runs in the test browser
FAKE_PARALLEL = """(() => { const ms = %d, C = 0x91B1, gc = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (k, o) { const gl = gc.call(this, k, o); if (!gl || gl.__fake || !gl.getExtension) return gl; gl.__fake = true;   // (WebGL only: not a 2D canvas)
    const ge = gl.getExtension.bind(gl), gp = gl.getProgramParameter.bind(gl), lk = gl.linkProgram.bind(gl);
    gl.getExtension = n => n === 'KHR_parallel_shader_compile' ? {COMPLETION_STATUS_KHR: C, maxShaderCompilerThreadsKHR() {}} : ge(n);
    // (the timing applies to programs linked once window.__fakeArmed is set - the tracer's, set as it is turned on; the
    // view's own programs, linked before, report complete: their wait is test_page_leaks_js's)
    gl.linkProgram = p => { p.__t = performance.now(); p.__armed = !!window.__fakeArmed; return lk(p); };
    gl.getProgramParameter = (p, q) => q === C ? !p.__armed || ms >= 0 && performance.now() - p.__t >= ms : gp(p, q);
    return gl; }; })();
"""


# the times of the WebGL calls that wait for a queued compile in a browser without KHR_parallel_shader_compile (reads,
# draws, fences) - window.__glCalls
GL_CALLS = """(() => { const P = WebGL2RenderingContext.prototype, calls = window.__glCalls = [];
  for (const k of ['getProgramParameter', 'getShaderParameter', 'readPixels', 'getError', 'getParameter', 'fenceSync', 'clientWaitSync',
                   'getQueryParameter', 'drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced']) {
    const f = P[k]; P[k] = function (...a) { calls.push([k, performance.now(), (new Error().stack || '').split('\\n').slice(2, 5).map(x => x.trim().split(' (')[0]).join(' < ')]); return f.apply(this, a); }; } })();
"""


def _rt_loading(opts, ms=None):
    """turn ray tracing on on the _rt_page map (FAKE_PARALLEL(ms) unless None): what the loading note said and when it
    showed and went, the timeline, the samples, the reason, and the page's long tasks (SwiftShader)"""
    js = GL_CALLS + (FAKE_PARALLEL % ms if ms is not None else "") + volumejs.source()
    return _rt_page("""async (v, a, wait) => {
      const long = []; await wait(1500);
      const po = new PerformanceObserver(l => { for (const e of l.getEntries()) long.push(Math.round(e.duration)); }); po.observe({type: 'longtask'});
      window.__fakeArmed = true;
      const t0 = performance.now(); v.setGraphics({raytrace: 'progressive', rtQuality: 'preview', rtSamples: 6});
      const seen = [], subs = []; let shown = null;
      for (let k = 0; k < 1500 && !(v.raytrace.samples >= 6) && !/did not load|could not/.test(v.raytrace.reason); k++) {
        const el = document.querySelector('.v3-rtload'), on = !!(el && el.style.display !== 'none');
        if (on) { const t = el.firstChild.textContent.replace(/\\d+ s$/, 'N s'); if (!seen.includes(t)) seen.push(t); if (!subs.includes(el.lastChild.textContent)) subs.push(el.lastChild.textContent);
          if (shown === null) shown = Math.round(performance.now() - t0); }
        await wait(20);
      }
      const at = Math.round(performance.now() - t0);
      await wait(150);
      const el = document.querySelector('.v3-rtload'), after = !!(el && el.style.display !== 'none');
      const text = el ? el.textContent : '';
      po.disconnect();
      const tl = v.raytrace.timeline, mark = n => { const m = tl.find(x => x.step === n); return m ? t0 + m.at : null; };
      const q0 = mark('issued, read after the estimate'), q1 = mark('read after the background compile');
      const est = (tl.find(x => x.step === 'issued, read after the estimate') || {}).estimateMs || 0;
      const quiet = q0 && q1 ? window.__glCalls.filter(([k, t]) => t > q0 + 5 && t < q0 + est - 5).map(([k, t, w]) => k + ' ' + w + ' @' + Math.round(t - q0)) : null;
      const px = """ + PIXELS + """;
      const shot = v.raytrace.samples ? null : await px(v.snapshot({background: 'white', scale: 1, supersample: 1}));   // (the regular picture after a give-up)
      return {seen, subs, shown, at, after, text, samples: v.raytrace.samples, reason: v.raytrace.reason, raytrace: v.graphics.raytrace,
        steps: tl.map(m => m.step), long, sub: el ? el.lastChild.textContent : '', quiet, est, quietMs: q0 && q1 ? q1 - q0 : 0, shot};
    }""", None, opts, js)


def test_loading_note_shows_while_the_tracer_compiles_and_goes_with_the_first_sample():
    """With KHR_parallel_shader_compile (here a fake one, done 1.2 s after each link): the note 'Loading the ray
    tracer… N s' is over the view from the first frame that waits, the regular picture under it, no task over 200 ms;
    it goes once the first sample is drawn."""
    d = _rt_loading({}, ms=1200)
    assert d["seen"] and d["seen"][0] == "Loading the ray tracer… N s" and d["shown"] < 400, d
    assert d["subs"] == ["The regular picture is shown until it is ready."], d
    assert d["samples"] >= 6 and not d["after"] and not d["reason"], d     # (no reason: it traces)
    assert d["steps"].index("loading note shown") < d["steps"].index("sample 1 submitted"), d["steps"]
    assert max(d["long"] + [0]) < 200, d


def test_a_tracer_that_does_not_load_in_time_falls_back_to_the_regular_renderer():
    """A compile that never ends (the fake extension never says done) past rtLoadMaxMs: the regular renderer, the note
    'The ray tracer did not load' and the reason in the status; the setting stays on (off and on tries again)."""
    d = _rt_loading({"rtLoadMaxMs": 1500}, ms=-1)
    assert d["reason"] and "did not load within 2 s" in d["reason"], d
    assert d["after"] and d["text"].startswith("The ray tracer did not load"), d
    assert d["samples"] == 0 and d["raytrace"] == "progressive" and "gave up loading" in d["steps"], d
    assert d["shot"]["fg"] > 0.04 * d["shot"]["n"], d                       # (the regular picture, not a blank view)
    assert max(d["long"] + [0]) < 200, d


def test_without_the_extension_the_note_is_painted_before_anything_compiles():
    """Without KHR_parallel_shader_compile (SwiftShader, as Firefox): the note is shown and painted, then every program is
    issued, no WebGL call is made (reads, draws, fences: counted) until the estimate (rtBgFirstMs here), then the links
    are read - in that order, before the first sample - with no task over 200 ms."""
    d = _rt_loading({"rtBgFirstMs": 800})
    st = d["steps"]
    order = ["loading note shown", "loading note painted", "issued, read after the estimate", "read after the background compile", "sample 1 submitted"]
    assert all(x in st for x in order), st
    assert [st.index(x) for x in order] == sorted(st.index(x) for x in order), st
    assert d["seen"] == ["Loading the ray tracer… N s"] and d["samples"] >= 6 and not d["after"], d
    assert d["est"] == 800 and d["quietMs"] >= 790 and d["quiet"] == [], d  # (no call on the context while it compiles)
    assert any("stays still" in x for x in d["subs"]), d
    assert max(d["long"] + [0]) < 200, d


def test_split_tracer_draws_the_combined_tracers_picture():
    """The Direct3D path (rtSplit: colour, normal + depth and albedo as three programs of one output, FS_SPLIT adding
    the colour sample to the sums) gives the picture of the tracer with three outputs (denoised, 8 samples: the same
    numbers - the first-hit programs end the same paths at the same first hit)."""
    one = _rt_start({"rtSplit": False})
    split = _rt_start({"rtSplit": True})
    assert any(m["step"] == "issue ray (map) albedo" for m in split["first"]["timeline"]), split
    a, b = one["shot"], split["shot"]
    assert abs(a["fg"] - b["fg"]) <= 0.002 * a["n"], (a, b)
    assert max(abs(x - y) for x, y in zip(a["mean"], b["mean"])) < 1.0, (a, b)


def _media_start(opts, patch=None):
    """the _rt_page map traced, then the cloud and the haze (or patch) turned on while it traces: the new timeline (the
    VOLUMETRIC variant's start), the page's longest task meanwhile, and a picture of the media (SwiftShader)"""
    return _rt_page("""async (v, a, wait) => {
      const px = """ + PIXELS + """, long = [];
      await wait(1500);
      v.setGraphics({raytrace: 'progressive', rtQuality: 'preview', rtSamples: 12});
      for (let k = 0; k < 3000 && !(v.raytrace.samples >= 12); k++) await wait(20);
      const po = new PerformanceObserver(l => { for (const e of l.getEntries()) long.push(Math.round(e.duration)); }); po.observe({type: 'longtask'});
      v.setGraphics(a || {rtCloud: 'surface', rtCloudDensity: 3, rtCloudLo: 0.2, rtHaze: 'on', rtHazeDensity: 1});
      const before = v.raytrace.programs;
      for (let k = 0; k < 3000 && !(v.raytrace.samples >= 12); k++) await wait(20);
      po.disconnect();
      const t = {timeline: v.raytrace.timeline, samples: v.raytrace.samples, programs: [before, v.raytrace.programs], long};
      const shot = await px(await v.snapshotAsync({samples: 8, background: 'white'}));
      return {t, shot};
    }""", patch, opts)


def test_specks_variant_starts_like_any_tracer_program():
    """studio-specks: turning the specks on while the path tracer runs (the haze already on) starts their variant
    (VOLUMETRIC + SPECKS) through the program cache as any tracer program - compiled in the background, warmed before
    its first sample, no task over 200 ms (SwiftShader); turning them off again goes back to the haze's programs without
    compiling (the cache)."""
    d = _rt_page("""async (v, a, wait) => {
      const long = [];
      await wait(1500);
      v.setGraphics({raytrace: 'progressive', rtQuality: 'preview', rtSamples: 12, rtHaze: 'on'});
      for (let k = 0; k < 3000 && !(v.raytrace.samples >= 12); k++) await wait(20);
      const po = new PerformanceObserver(l => { for (const e of l.getEntries()) long.push(Math.round(e.duration)); }); po.observe({type: 'longtask'});
      const n0 = v.raytrace.programs;
      v.setGraphics({rtSpecks: 'on'});
      for (let k = 0; k < 3000 && !(v.raytrace.samples >= 12); k++) await wait(20);
      const on = {timeline: v.raytrace.timeline.map(m => m.step), why: v.raytrace.timeline[0].why, samples: v.raytrace.samples, programs: v.raytrace.programs};
      v.setGraphics({rtSpecks: 'off'});
      for (let k = 0; k < 3000 && !(v.raytrace.samples >= 12); k++) await wait(20);
      const off = {timeline: v.raytrace.timeline.map(m => m.step), why: v.raytrace.timeline[0].why, samples: v.raytrace.samples, programs: v.raytrace.programs};
      po.disconnect();
      return {n0, on, off, long};
    }""", None, {"rtSplit": False})
    on, off = d["on"], d["off"]
    assert on["why"] == "specks on" and "issue ray (map) + media + specks" in on["timeline"], on
    w = next(i for i, s in enumerate(on["timeline"]) if s.startswith("warm "))
    assert w < on["timeline"].index("sample 1 submitted") and on["samples"] >= 12 and on["programs"] > d["n0"], d
    assert off["why"] == "specks off" and not any(s.startswith(("issue ", "ready ")) for s in off["timeline"]), off
    assert off["samples"] >= 12 and off["programs"] == on["programs"], d
    assert max(d["long"] + [0]) < 200, d


def test_volumetric_variant_starts_like_any_tracer_program():
    """Turning a medium on while the path tracer runs compiles the VOLUMETRIC variant through the tracer's program cache
    (rtPrograms, keyed by source: new programs, nothing deleted), warms it before its first sample and never holds the
    page over 200 ms (SwiftShader); on the Direct3D path (rtSplit) its three one-output programs draw the picture of the
    three-output one (the first-hit programs end the same media paths at the same first event)."""
    one = _media_start({"rtSplit": False})
    split = _media_start({"rtSplit": True})
    for d, names in ((one, ["ray (map) + media"]), (split, ["ray (map) + media colour", "ray (map) + media albedo"])):
        steps = [m["step"] for m in d["t"]["timeline"]]
        assert steps[0] == "request" and d["t"]["timeline"][0]["why"] == "media on", steps
        assert all("issue " + n in steps for n in names), steps
        w = next(i for i, s in enumerate(steps) if s.startswith("warm "))
        assert w < steps.index("sample 1 submitted"), steps
        assert d["t"]["samples"] >= 12 and d["t"]["programs"][1] > d["t"]["programs"][0], d["t"]
        assert max(d["t"]["long"] + [0]) < 200, d["t"]
    a, b = one["shot"], split["shot"]
    assert a["fg"] > 0 and abs(a["fg"] - b["fg"]) <= 0.002 * a["n"], (a, b)
    assert max(abs(x - y) for x, y in zip(a["mean"], b["mean"])) < 1.0, (a, b)


def test_console_snippet_reports_the_ray_tracers_start():
    """scripts/rt_startup_snippet.js (pasted by a user into the console of a page with a 3D view) finds the view
    (CelerisVolume.viewers()), starts the path tracer twice and reports both timelines - the second without a compile -
    and restores the setting (SwiftShader)."""
    snippet = (JS.parents[2] / "scripts" / "rt_startup_snippet.js").read_text(encoding="utf-8")
    d = _rt_page("async (v, a, wait) => { const out = await eval(a); return {out, after: v.graphics.raytrace}; }", snippet)
    out = d["out"]
    assert out["first"]["samples"] >= 5 and out["second"]["samples"] >= 5, out
    steps = [m["step"] for m in out["first"]["timeline"]]
    assert "issue ray (map)" in steps and any(s.startswith("warm ") for s in steps), steps
    assert not any(m["step"].startswith("issue ") for m in out["second"]["timeline"]), out["second"]
    assert d["after"] == "off" and out["renderer"], d


def test_rt_programs_end_warming_on_a_failed_or_silent_fence_and_forget_a_lost_context():
    """A warming fence that fails (WAIT_FAILED) ends the warming at once, one that never signals ends it
    after WARM_MAX_MS (10 s) - each sync deleted once; 'Preparing the ray tracer' does not poll every 30 ms for ever.
    forget() (a lost context) empties the cache: a program held from before throws, the same source compiles anew."""
    d = run(FAKE_GL + """
      const failed = fakeGl({polls: 1, waitFailed: true}), P = G.rtPrograms(failed, {}, {parallel: PAR});
      const a = P.get('void main() {} // a', 'a'); const s0 = P.state(a); P.warm([a]);
      const s1 = P.state(a), del1 = failed.n.syncsDeleted;
      let T = 1000; Object.defineProperty(performance, 'now', {value: () => T, configurable: true});
      const silent = fakeGl({polls: 1, fence: 1e9}), Q = G.rtPrograms(silent, {}, {parallel: PAR});
      const b = Q.get('void main() {} // b', 'b'); Q.state(b); Q.warm([b]);
      T += 5000; const s2 = Q.state(b); T += 6000; const s3 = Q.state(b), del2 = silent.n.syncsDeleted;
      Q.forget(); let err = ''; try { Q.state(b); } catch (e) { err = String(e.message); }
      const b2 = Q.get('void main() {} // b', 'b');
      process.stdout.write(JSON.stringify({s0, s1, del1, s2, s3, del2, err, fresh: b2 !== b, size: Q.size, programs: silent.n.programs}));""")
    assert d["s0"] == "linked" and d["s1"] == "ready" and d["del1"] == 1, d
    assert d["s2"] == "warming" and d["s3"] == "ready" and d["del2"] == 1, d
    assert "lost" in d["err"] and d["fresh"] and d["size"] == 1 and d["programs"] == 2, d


def test_a_lost_context_drops_the_tracers_programs_and_stops_its_timers():
    """The context lost while the path tracer runs (WEBGL_lose_context, then restored): the program
    cache is empty (nothing from the lost context is drawn again), no page error, and no timer keeps polling (the
    tracer's 4 / 30 / 200 ms timers counted over 1.5 s after the loss)."""
    d = _rt_page("""async (v, a, wait) => {
      v.setGraphics({raytrace: 'progressive', rtQuality: 'preview', rtSamples: 400});
      for (let k = 0; k < 1500 && !(v.raytrace.samples >= 3); k++) await wait(20);
      const before = v.raytrace.programs, ext = v.gl.getExtension('WEBGL_lose_context');
      const st0 = window.setTimeout; let polls = 0;
      window.setTimeout = (f, ms, ...x) => { if (ms === 4 || ms === 30 || ms === 200) polls++; return st0(f, ms, ...x); };
      ext.loseContext(); await wait(1500);
      const lost = {programs: v.raytrace.programs, polls}; polls = 0;
      ext.restoreContext(); await wait(1000);
      window.setTimeout = st0;
      return {before, lost, after: {programs: v.raytrace.programs, polls}, samples: v.raytrace.samples};
    }""", None, {"noReload": True})
    assert d["before"] >= 4 and d["lost"]["programs"] == 0 and d["after"]["programs"] == 0, d
    assert d["lost"]["polls"] <= 3 and d["after"]["polls"] <= 3, d


def test_export_survives_the_views_background_work_and_a_user_change_cancels_it():
    """surface-default-by-page-2: a solid map's export started at once after loading (the occupancy still to be made)
    finishes - the occupancy finishing and the low-end switch redrew the view with a new epoch, which cancelled the
    export ("Ray-traced export cancelled"); a change of the view by the user during an export still cancels it."""
    d = _rt_page("""async (v, a, wait) => {
      v.setSurface('solid'); v.setGraphics({raytrace: 'progressive', rtQuality: 'preview'});
      v.setLevel(0.45);                                  // (a new level: the occupancy is made again, after ~140 ms)
      let first = 'ok';
      const q = v.snapshotAsync({samples: 24, background: 'white'});
      await wait(40); document.dispatchEvent(new Event('visibilitychange'));   // (a tab switched away and back: not a change)
      try { await q; } catch (e) { first = e.name + ': ' + e.message; }
      let second = 'finished';
      const p = v.snapshotAsync({samples: 400, background: 'white'});
      await wait(150); v.setLevel(0.55);
      try { await p; } catch (e) { second = e.name; }
      return {first, second, made: v.state.oIso};
    }""", None)
    assert d["first"] == "ok" and d["second"] == "AbortError", d


def test_loading_note_ticker_stops_on_dispose_and_context_loss():
    """The 'Loading the ray tracer… N s' note ticks on its own interval (rtLoadNote); a viewer disposed while its tracer
    compiles (a job switch) or a context lost meanwhile must stop it and the background compile's wait (rlReset), else a
    2 Hz interval runs for the life of the page. Source-level, as test_mesh_lines' dispose check: volume.js needs WebGL."""
    src = volumejs.source()
    body = lambda head, end: src[src.index(head):][:src[src.index(head):].index(end)]
    lost = body("    function rtLost() {", "\n    }\n")
    disp = body("      dispose() {\n        for (const r of LIVE)", "\n      },\n")
    note = body("    function rtLoadNote(", "\n    }\n")
    reset = body("    function rlReset() {", "\n    }\n")
    assert "reducedNote(false)" in lost and "rlReset()" in lost
    assert disp.index("rtLoadNote('')") < disp.index("rl.el.remove()")
    assert "clearInterval(rl.timer)" in note and "st.dead" in note             # (the ticker also stops itself)
    assert "st.rtBgUntil = 0" in reset and "BG.queued = 0" in reset and "clearTimeout(ray.wait)" in reset


def test_path_traced_depth_of_field_follows_the_sharp_depth():
    """With path tracing, 'depth of field' and 'sharp depth A' work together as in the regular picture: the lens's aperture is set so its blur at the regular picture's ramp edge is the regular picture's full
    blur - a narrow sharp depth takes the traced picture further from the sharp one (depth of field off) than a wide one
    (before, the aperture was dof x 0.035 and the sharp depth did nothing in the tracer); depth of field off: the same
    picture whatever the sharp depth. Compared on 4 x 4 block means (the samples' noise averaged out)."""
    d = _rt_page("""async (v, a, wait) => {
      await wait(1500);
      const shot = async g => { v.setGraphics(Object.assign({raytrace: 'progressive', rtQuality: 'preview', rtSamples: 48}, g));
        for (let k = 0; k < 4000 && !(v.raytrace.samples >= 48); k++) await wait(20);
        const c = document.createElement('canvas'), u = await v.snapshotAsync({samples: 48, background: 'white'});
        const im = new Image(); im.src = u.url || u; await im.decode(); c.width = im.width; c.height = im.height;
        const x = c.getContext('2d'); x.drawImage(im, 0, 0); const D = x.getImageData(0, 0, c.width, c.height).data;
        const W = Math.floor(c.width / 4), H = Math.floor(c.height / 4), out = new Float32Array(W * H);
        for (let y = 0; y < H * 4; y++) for (let i = 0; i < W * 4; i++) { const o = 4 * (y * c.width + i); out[(y >> 2) * W + (i >> 2)] += (D[o] + D[o + 1] + D[o + 2]) / 48; }
        return Array.from(out); };
      const sharp = await shot({dof: 0, focusRangeA: 1}), sharp2 = await shot({dof: 0, focusRangeA: 120});
      const narrow = await shot({dof: 0.8, focusA: 0, focusRangeA: 1}), wide = await shot({dof: 0.8, focusA: 0, focusRangeA: 120});
      const dist = (p, q) => p.reduce((s, x, i) => s + Math.abs(x - q[i]), 0) / p.length;
      return {narrow: dist(narrow, sharp), wide: dist(wide, sharp), off: dist(sharp2, sharp)};
    }""", None, {})
    assert d["off"] < 1e-6, d
    assert d["narrow"] > 2 * d["wide"] and d["narrow"] > 1.0, d


def _point_page(body, args=None, size=(320, 240), sig=1.2, level=0.5):
    """volume.js on a page with one small blob in a 64^3 map (a bright point of a few px), body(viewer, args, wait, img);
    SwiftShader. img(url) -> RGBA bytes"""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    html = (f"<html><body style='margin:0'><canvas id=c style='width:{size[0]}px;height:{size[1]}px'></canvas><script>"
            + volumejs.source() + "</script></body></html>")
    setup = """async ([body, args, sig, level]) => {
      const c = document.getElementById('c'), v = window.CelerisVolume.create(c, {quiet: true}), wait = ms => new Promise(r => setTimeout(r, ms));
      const N = 64, head = new TextEncoder().encode(JSON.stringify({shape: [N, N, N], extent: 1, apix: 1, apix_file: 1, crop: N, min: 0, max: 1}));
      const ab = new ArrayBuffer(4 + head.length + N * N * N); new DataView(ab).setUint32(0, head.length, true);
      new Uint8Array(ab, 4, head.length).set(head);
      const d = new Uint8Array(ab, 4 + head.length, N * N * N);
      for (let z = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++)
        d[(z * N + y) * N + x] = Math.round(255 * Math.exp(-((x - 31.5) ** 2 + (y - 31.5) ** 2 + (z - 31.5) ** 2) / sig));
      await v.load(ab); await wait(200);
      v.setColors({base: '#ffffff', bg: '#000000'}); v.setLevel(level); v.setDist(1.2);
      const img = u => new Promise(res => { const im = new Image(); im.onload = () => { const cv = document.createElement('canvas');
        cv.width = im.width; cv.height = im.height; const g = cv.getContext('2d'); g.drawImage(im, 0, 0);
        res({w: im.width, h: im.height, px: Array.from(g.getImageData(0, 0, cv.width, cv.height).data)}); }; im.src = u; });
      const f = eval(body); return await f(v, args, wait, img);
    }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=_browser_flags())
            pg = b.new_page(viewport={"width": size[0], "height": size[1]})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.set_content(html)
            pg.evaluate("() => { " + TRACE_ON_SCREEN + " }")   # (set_content runs no init script)
            pg.set_default_timeout(240000)
            d = pg.evaluate(setup, [body, args, sig, level])
            b.close()
    except Exception as e:                              # noqa: BLE001 - no browser installed
        if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
            pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
        raise
    assert not errs, errs
    return d


def _rgb(shot):
    import numpy as np
    return np.array(shot["px"], float).reshape(shot["h"], shot["w"], 4)[..., :3]


def test_bloom_levels_keep_one_size_at_any_pixel_ratio():
    """bloomLevels (bloom-quality): the weights sum to 1 (the light is spread, none made or lost), and their spread over
    the levels' texel sizes in CSS px is the same at any device pixel ratio or export scale (weighted mean of log2 size
    within 0.1 octave, its spread within 0.1); a picture too small for one level below its own has no bloom"""
    d = run("process.stdout.write(JSON.stringify({L: [1, 1.25, 1.5, 2, 3, 4].map(ps => G.bloomLevels(Math.round(1000 * ps), Math.round(800 * ps), ps)),"
            " tiny: G.bloomLevels(3, 3, 1), B: {T: G.BLOOM.T, K: G.BLOOM.K}}));")
    import math
    stats = []
    for L in d["L"]:
        assert abs(sum(x["wt"] for x in L) - 1) < 1e-9 and all(x["wt"] >= 0 for x in L)
        assert all(b["w"] == a["w"] // 2 and b["h"] == a["h"] // 2 for a, b in zip(L, L[1:]))
        m = sum(x["wt"] * math.log2(x["s"]) for x in L)
        stats.append((m, math.sqrt(sum(x["wt"] * (math.log2(x["s"]) - m) ** 2 for x in L))))
    assert max(s[0] for s in stats) - min(s[0] for s in stats) < 0.1, stats
    assert max(s[1] for s in stats) - min(s[1] for s in stats) < 0.1, stats
    assert d["tiny"] == [] and 0 < d["B"]["T"] < 1 and d["B"]["K"] > 0


def test_bloom_spreads_a_point_smoothly_and_keeps_its_light():
    """bloom-quality (a 16-tap ring draws a ring of dots about small bright points): a bright point a few px across on black (SwiftShader). Its glow (bloom 1 - bloom 0) falls off monotonically
    with the distance beyond the core (the mean over each 1 px ring: never up by more than 0.3 grey levels; the ring's
    was up by 0.7), is round (16 sectors of a ring within 25 % of their mean up to 12 px; the ring's: 150 - 390 %) and
    reaches 10 px; the light added at bloom 1 (linear, the composite's soft clip undone; exposure -0.25 keeps the point
    below white) is the source's light past the threshold x BLOOM_K within 15 % (the levels' weights sum to 1; 1.05
    measured). Bloom back to 0 draws the picture of before pixel for pixel."""
    d = _point_page("""async (v, a, wait, img) => {
      const shot = async g => { v.setGraphics(Object.assign({quality: 'fast'}, g)); return img(v.snapshot({background: 'shown', supersample: 1})); };
      const off = await shot({bloom: 0}), on = await shot({bloom: 1}), again = await shot({bloom: 0});
      const offD = await shot({bloom: 0, exposure: -0.25}), lowD = await shot({bloom: 1, exposure: -0.25});
      return {off, on, again, offD, lowD, B: window.CelerisVolume.BLOOM};
    }""")
    import numpy as np
    off, on, again = _rgb(d["off"]), _rgb(d["on"]), _rgb(d["again"])
    assert np.array_equal(off, again)
    H, W = off.shape[:2]
    m = off.max(-1) > 10
    yy, xx = np.mgrid[:H, :W]
    cy, cx = yy[m].mean(), xx[m].mean()
    core = np.sqrt(m.sum() / np.pi)
    assert 1.5 < core < 5, core                                     # (a point: a few px across)
    r, ang = np.hypot(yy - cy, xx - cx), np.arctan2(yy - cy, xx - cx)
    add = (on - off).max(-1)
    prof, spread = [], []
    for k in range(int(core) + 2, 40):
        ring = (r >= k - 0.5) & (r < k + 0.5)
        prof.append(add[ring].mean())
        if k <= 12:
            sec = [add[ring & (ang >= t) & (ang < t + np.pi / 8)].mean() for t in np.linspace(-np.pi, np.pi, 17)[:-1]]
            spread.append(np.std(sec) / np.mean(sec))
    prof = np.array(prof)
    assert (np.diff(prof) <= 0.3).all(), np.round(prof, 2)
    assert max(spread) < 0.25, np.round(spread, 2)
    assert prof[10 - int(core) - 2] > 2, np.round(prof, 2)
    # the light kept: a dimmer point (exposure -0.25: its peak below white, so the soft clip can be undone everywhere)
    dec = lambda x: (x / 255.0) ** 2.2
    A, Bl = dec(_rgb(d["offD"])), dec(_rgb(d["lowD"]))
    assert A.max() < 0.8, A.max()
    T, K = d["B"]["T"], d["B"]["K"]
    br = A.max(-1, keepdims=True)
    kn = 0.5 * T
    rq = np.clip(br - T + kn, 0, 2 * kn) ** 2 / (4 * kn)
    src = A * np.maximum(rq, br - T) / np.maximum(br, 1e-5)
    g = -np.log(np.clip(1 - (Bl - A) / (1 - A), 1e-6, 1))         # (out = 1 - (1 - A)(1 - g), g = 1 - e^-x)
    want, got = K * src.sum(), g.sum()
    assert src.sum() > 1 and abs(got / want - 1) < 0.15, (got, want)


def test_bloom_keeps_its_size_at_any_export_scale():
    """The glow in CSS px of the view: a snapshot at 2 x the size (an export, a device pixel ratio of 2), averaged down
    2 x 2, has the glow of the 1 x one - its radial profile within 2 grey levels at every distance (12 % of its peak)."""
    d = _point_page("""async (v, a, wait, img) => {
      const shot = async (g, scale) => { v.setGraphics(Object.assign({quality: 'fast'}, g)); return img(v.snapshot({background: 'shown', supersample: 1, scale})); };
      return {a0: await shot({bloom: 0}, 1), a1: await shot({bloom: 1}, 1), b0: await shot({bloom: 0}, 2), b1: await shot({bloom: 1}, 2)};
    }""", sig=4, level=0.3)
    import numpy as np
    a0, a1, b0, b1 = (_rgb(d[k]) for k in ("a0", "a1", "b0", "b1"))
    assert b0.shape[0] == 2 * a0.shape[0]
    half = lambda x: x.reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2, 3).mean((1, 3))
    H, W = a0.shape[:2]
    m = a0.max(-1) > 10
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot(yy - yy[m].mean(), xx - xx[m].mean())
    core = np.sqrt(m.sum() / np.pi)
    prof = lambda add: np.array([add[(r >= k - 0.5) & (r < k + 0.5)].mean() for k in range(int(core) + 2, 40)])
    p1, p2 = prof((a1 - a0).max(-1)), prof((half(b1) - half(b0)).max(-1))
    assert p1.max() > 15, np.round(p1, 1)
    assert np.abs(p1 - p2).max() < max(2, 0.12 * p1.max()), (np.round(p1, 1), np.round(p2, 1))


def test_bloom_of_a_traced_picture_only_adds_light():
    """Bloom on a path-traced picture (its source: the radiance before the tone map; glowing specks, HDR): the same
    samples with bloom 0.5 are nowhere darker than with bloom 0 (no NaN / black pixel from the HDR source), brighter
    about the map and the specks, and the dark corners far from everything keep their pixels within 2 grey levels."""
    d = _rt_page("""async (v, a, wait) => {
      v.setColors({base: '#3ccfe0', bg: '#000000'});
      const img = u => new Promise(res => { const im = new Image(); im.onload = () => { const c = document.createElement('canvas');
        c.width = im.width; c.height = im.height; const g = c.getContext('2d'); g.drawImage(im, 0, 0); res(Array.from(g.getImageData(0, 0, c.width, c.height).data)); }; im.src = u; });
      const G = {raytrace: 'progressive', rtQuality: 'custom', rtSamples: 8, rtBounces: 1, rtDenoise: 1, rtSpecks: 'on', rtSpeckAmount: 0.3,
        rtSpeckSize: 3, rtSpeckGlow: 1, rtSpeckBright: 4, rtSpeckSeed: 2};
      const shot = async b => { v.setGraphics(Object.assign({}, G, {bloom: b})); return img(await v.snapshotAsync({samples: 8, background: 'shown', supersample: 1})); };
      return {off: await shot(0), on: await shot(0.5)};
    }""", None, size=(160, 120))
    import numpy as np
    off, on = (np.array(d[k], float).reshape(120, 160, 4)[..., :3] for k in ("off", "on"))
    add = (on - off).max(-1)
    assert (on - off).min() >= -1, (on - off).min()
    assert add.mean() > 2, add.mean()
    corner = np.zeros((120, 160), bool); corner[:6, :6] = corner[:6, -6:] = corner[-6:, :6] = corner[-6:, -6:] = True
    assert np.abs(on - off)[corner].max() <= 2 or (off[corner].max() > 8), (np.abs(on - off)[corner].max(), off[corner].max())
