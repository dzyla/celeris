# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every Studio panel control has its command: a change in the side panels shows the command it executed in the log,
and each option has a command behind it. Node: the Graphics
panel's setter (studiocmd panelSet, which studio.js ctlSet calls) and the command its control logs (panelLine) give the
same spec for every setting and value - the scene's imported raytrace layer included, through the page's own change rule
(layerRules); the panels' new command forms (graphics <name>, light fields, fog unit / centre, set #N, layer, export, close
renumbering, volume / molecules forms) change the scene as the panels did. Browser (SwiftShader): a control of every panel
group is used on the page, the log shows its command, and that command typed on a fresh page gives the same scene."""
import json
import os
import shutil
import subprocess

import pytest

from test_studiocmd import NODE, WEB
from test_studio import _chromium

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")
DATA = os.path.join(os.path.dirname(__file__), "data", "frag_bpti.pdb")

# the page's change (studio.js ctx.change / ctx.graphics): a command's graphics recorded key by key, the raytrace layer
# then cleared by layerRules unless the command keeps it as the panel does (ownLayer)
HARNESS = r"""
const C = require(process.argv[1]);
const clone = x => JSON.parse(JSON.stringify(x));
const canon = x => Array.isArray(x) ? x.map(canon) : x && typeof x === 'object' ? Object.fromEntries(Object.keys(x).sort().map(k => [k, canon(x[k])])) : x;
function pageCtx(sp, calls = []) {
  let touched = null;
  const ctx = {
    spec: () => clone(sp), objects: () => sp.objects.map((o, i) => ({type: o.type, name: 'o' + i, style: o.style, alignment: o.alignment || null})),
    change: async (fn, what, opts = {}) => {
      const next = clone(sp), g0 = clone(next.graphics || {}), was = touched; touched = new Set();
      try { const m = fn(next); if (next.graphics) next.graphics = Object.assign({}, next.graphics); if (!opts.ownLayer) C.layerRules(next, g0, touched);
        for (const k of Object.keys(sp)) delete sp[k]; Object.assign(sp, clone(next)); return m || what; }
      finally { touched = was; }
    },
    graphics: s => { const t = touched, P = new Proxy(Object.assign({}, s.graphics || {}), {
      set(o, k, v) { if (t) t.add(k); o[k] = v; return true; }, deleteProperty(o, k) { if (t) t.add(k); delete o[k]; return true; }});
      s.graphics = P; return P; },
    effective: s => ({lighting: s.lighting || 'full', graphics: Object.assign({ao: 0.7}, s.graphics)}),
    colour: () => null, selection: () => 'A:5-9', select: q => 'sel',
    newLight: (kind, at) => ({kind, on: true, intensity: 1, color: '#ffffff', position: [0, 0, 30], target: [0, 0, 0], radius: 3}),
    screenAxes: () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    exportSettings: ex => { calls.push(['export', ex]); return 'export'; }, copyImage: w => { calls.push(['copy', w]); return 'copied'; },
    sequence: on => { calls.push(['sequence', on]); return 'seq'; }, resetView: () => calls.push(['resetView']),
    openScene: n => { calls.push(['openScene', n]); return 'opened'; }, deleteScene: n => { calls.push(['deleteScene', n]); return 'deleted'; },
    open: (x, f) => { calls.push(['open', x, f]); return 'opened ' + x; }, presets: () => ['crisp', 'matte'],
    resetLook: s => { s.graphics = {}; s.raytrace = false; delete s.lighting; },
    cartoonDefaults: look => ({width: 2, thickness: 0.4, xsection: 'rect', style: look}), defaultAttribute: k => 'plddt',
    placement: k => ({types: [{key: 't1', label: 'ribosome'}], segments: [{key: 's1', label: 'membranes'}], units: ['TS_01']})};
  return ctx;
}
const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));
"""


def node(body, data=None):
    src = HARNESS + f"(async () => {{ const out = await (async () => {{ {body} }})(); process.stdout.write(JSON.stringify(out)); }})();"
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js")], input=json.dumps(data or {}),
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_every_graphics_setting_logs_a_command_that_does_the_same():
    """For every setting of the Graphics panel and a value of each kind (and 'default': the preset's again), the command
    its control logs gives the spec the panel's own setter gives - on a scene with an imported raytrace layer that names
    the same keys (quality, samples, finish, path tracing), where the layer rules differ most."""
    got = node(r"""
      const P = C.panelKeys(), out = [], names = Object.keys(P);
      const layer = {raytrace: 'progressive', rtQuality: 'figure', rtSamples: 128, rtBounces: 2, rtDenoise: 1, rtRoughness: 0.5, rtReflectivity: 0.04,
        rtFill: 3, exposure: 0.4, fov: 30, key: 1.2, outlineWidth: 2, rtEnv: 'cool', rtFloor: 'floor', bloom: 0.2, quality: 'high'};
      const base = {objects: [{type: 'model'}], lighting: 'simple', graphics: {raytrace: 'progressive', ao: 0, rtSamples: 64, rtQuality: 'custom'}, raytrace: layer};
      for (const n of names) {
        const d = P[n], vals = d.num ? [d.num[0], +((d.num[0] + d.num[1]) / 2).toFixed(2), d.num[1]] : d.int ? [d.int[0], d.int[1]] : d.words ? d.words.slice()
          : d.type === 'bool' ? [true, false] : d.type === 'hexnone' ? ['', '#123456'] : ['#123456'];
        for (const v0 of vals.concat([null])) {
          const v = n === 'azimuth' || n === 'elevation' ? (v0 == null ? null : Math.round(v0)) : v0;
          const ref = clone(base); C.panelSet(ref, n, v, pageCtx(ref).effective(ref));
          const sp = clone(base), line = C.panelLine(n, v);
          try { await C.run(line, pageCtx(sp)); } catch (e) { out.push([n, v, line, 'ERR ' + e.message]); continue; }
          if (JSON.stringify(canon(sp)) !== JSON.stringify(canon(ref))) out.push([n, v, line, canon(sp), canon(ref)]);
        }
      }
      return {bad: out, n: names.length, lines: ['key', 'projection', 'rtFloor', 'bgGradient', 'rtFill', 'depthCue'].map(n => C.panelLine(n, P[n].num ? 1 : P[n].words ? P[n].words[1] : '#abcdef'))};""")
    assert not got["bad"], got["bad"][:5]
    assert got["n"] > 70
    assert got["lines"] == ["lighting intensity 1", "camera ortho", "graphics floor catcher", "graphics gradient #abcdef", "graphics rtFill 1", "graphics depthCue 1"]


def test_generic_graphics_command_and_preset():
    """graphics <name> <value> ... in one change: pairs in order, refused names and values, default = the preset's;
    graphics preset NAME resets the scene's own look (the panel's preset menu); quality / bloom keep their own forms."""
    got = node(r"""
      const sp = {objects: [], graphics: {exposure: 1}, lighting: 'full'}, c = pageCtx(sp), out = [];
      for (const l of ['graphics rtFill 1.5 rtRim 2 exposure default', 'graphics lighting soft material matte depthCue 0.3', 'graphics rtSpeckUnit a background white',
                       'graphics nope 1', 'graphics ao 9', 'graphics rtFill', 'graphics quality high', 'graphics bloom 0.4', 'graphics quality default'])
        try { out.push(['ok', await C.run(l, c)]); } catch (e) { out.push(['err', e.message]); }
      const s2 = {objects: [], graphics: {exposure: 1}, raytrace: {rtSamples: 9}, render_mode: 'matte'}; await C.run('graphics preset crisp', pageCtx(s2));
      let bad = ''; try { await C.run('graphics preset nope', pageCtx(s2)); } catch (e) { bad = e.message; }
      return {sp, out, s2, bad};""")
    sp, out = got["sp"], got["out"]
    assert [o[0] for o in out] == ["ok", "ok", "ok", "err", "err", "err", "ok", "ok", "ok"], out
    assert sp["graphics"]["rtFill"] == 1.5 and sp["graphics"]["rtRim"] == 2 and "exposure" not in sp["graphics"]
    assert (sp["lighting"], sp["material"], sp["fog"], sp["graphics"]["rtSpeckUnit"]) == ("soft", "matte", 0.3, "A")
    assert sp["colors"]["bg"] == "#ffffff" and sp["graphics"]["bloom"] == 0.4 and "quality" not in sp["graphics"]
    assert "no setting 'nope'" in out[3][1] and "outside" in out[4][1]
    assert got["s2"]["render_mode"] == "crisp" and got["s2"]["graphics"] == {} and got["s2"]["raytrace"] is False
    assert "crisp, matte or none" in got["bad"]


def test_light_and_fog_commands_of_the_panels():
    """The Lights panel's fields as commands (add with a place, every field, a colour replacing a temperature, distance
    along the line, duplicate, a sun's direction) and the Fog box's (unit A, colour none, end past start, focus at a point,
    the focus kept when only its settings change)."""
    got = node(r"""
      const sp = {objects: [{type: 'model'}], graphics: {}}, c = pageCtx(sp), out = [];
      for (const l of ['light add point position 10,0,30 target 0,0,0', 'light 1 temperature 4000', 'light 1 color #ff0000', 'light 1 distance 15 radius 4 name "key light"',
                       'light add spot position 0,10,10 target 0,0,0 cone 30 blend 0.5', 'light add area position 0,0,20 target 0,0,0 shape disk size 10,20',
                       'light add sun', 'light 4 azimuth 20 elevation -30 angle 5', 'light duplicate 1', 'light 2 off', 'light 5 radius 3', 'light 1 azimuth 3',
                       'light 1 position 1,2,3 target 0,0,1', 'light 1 name ""',
                       'fog depth', 'fog depth unit A', 'fog depth start 10 end 30 color #102030', 'fog depth color none', 'fog depth start 40 end 20',
                       'fog focus /A:10-12', 'fog focus radius 12 fade desaturate', 'fog focus center 1,2,3', 'fog focus softness 4', 'fog off depth'])
        try { out.push(['ok', await C.run(l, c)]); } catch (e) { out.push(['err', e.message]); }
      return {sp, out};""")
    sp, out = got["sp"], got["out"]
    assert [o[0] for o in out] == ["ok"] * 10 + ["err", "err"] + ["ok"] * 6 + ["err"] + ["ok"] * 5, out
    L = sp["lights"]
    assert L[0] == {"kind": "point", "on": True, "intensity": 1, "color": "#ff0000", "radius": 4, "position": [1, 2, 3], "target": [0, 0, 1]}
    d = 15 / (10 ** 2 + 30 ** 2) ** 0.5                       # (distance 15 along the line to its target; the copy 8 Å along x)
    assert "name" not in L[1] and L[1]["on"] is False and "temperature" not in L[1]
    assert L[1]["position"] == pytest.approx([round(10 * d, 2) + 8, 0, round(30 * d, 2)])
    assert (L[2]["kind"], L[2]["cone"], L[2]["blend"]) == ("spot", 30, 0.5) and (L[3]["shape"], L[3]["size"]) == ("disk", [10, 20])
    assert (L[4]["kind"], L[4]["azimuth"], L[4]["elevation"], L[4]["angle"], L[4]["intensity"]) == ("sun", 20, -30, 5, 0.6)
    assert "is a sun" in out[10][1] and "not a direction" in out[11][1]
    assert "depth_fog" not in sp
    assert sp["focus_fog"] == {"radius": 12, "softness": 4, "strength": 0.85, "fade": "desaturate", "center": [1, 2, 3]}


def test_panel_object_and_page_commands():
    """set #N (the model panel), layer (chain rows, the layers list, one-click looks), close keeping the others' layers,
    volume / molecules forms of the map and placement panels, label / distance delete N, the export's settings, and
    the page's own commands (copy, sequence, scene, view reset, open with a map)."""
    got = node(r"""
      const sp = {objects: [{type: 'model', style: 'cartoon', color_by: 'chain'}, {type: 'map', level: 0.1, surface: 'solid', box: true, color_range: [1, 2], color_by: 'localres'},
          {type: 'model', style: 'cartoon'}, {type: 'placement', types: {t1: {outline: false}}}],
        reps: [{select: '#3/A', style: 'sticks', object: 2}, {select: 'A:5', style: 'keep', color: '#ff0000'}], labels: [{select: 'A:5'}, {select: 'B:7'}],
        distances: [{a: 'A:1:CA', b: 'A:2:CA'}], comparisons: [{ref: 0, mob: 2}], graphics: {}}, calls = [], c = pageCtx(sp, calls), out = [];
      for (const l of ['set #1 colorBy coulombic', 'set #1 range 1,5', 'set #1 color #00ff00', 'set #1 nucleotides rings nucleotideColor base', 'set #1 finish glossy',
                       'set #1 roughness 0.3', 'set #2 finish scene', 'set #1 transparency 0',
                       'layer chain #1/A color #0000ff', 'layer chain #1/A style sticks', 'layer chain #1/A shown false', 'layer chain #1/B color #00ff00', 'layer chain #1/B color none',
                       'layer add ligands style sticks name "ligands as sticks"', 'layer add ligands style sticks color #ff0000 name "ligands as sticks"', 'layer 2 up', 'layer 1 name "mine"',
                       'volume #2 style transparent', 'volume #2 level default', 'volume #2 colorBy single', 'volume #2 range auto', 'volume #2 box false', 'volume #2 mask false',
                       'molecules #4 type t1 outline true', 'molecules #4 detail 1', 'molecules #4 box false', 'molecules #4 greys off', 'molecules #4 boundDistance default',
                       'label delete 1', 'distance labels false', 'distance delete 1', 'roving on', 'roving off',
                       'export width 1000 height 500 dpi 600 samples look background white fit false trace true', 'copy image', 'copy export', 'sequence off',
                       'scene open fig 1', 'scene delete old', 'view reset', 'open 7A4M map', 'open job:31 model', 'close #1'])
        try { out.push(['ok', await C.run(l, c)]); } catch (e) { out.push(['err', l, e.message]); }
      return {sp, out, calls};""")
    sp, out, calls = got["sp"], got["out"], got["calls"]
    assert all(o[0] == "ok" for o in out), [o for o in out if o[0] != "ok"]
    # (after close #1: the map is #1, the second model #2 - its layer and the comparison's other end follow)
    m, mp, pl = sp["objects"][1], sp["objects"][0], sp["objects"][2]
    assert mp["surface"] == "transparent" and mp["level"] == "default" and "color_by" not in mp and "color_range" not in mp
    assert "box" not in mp and "mask" not in mp and mp["roughness"] is None and mp["reflectivity"] is None
    assert m["style"] == "cartoon" and pl["types"]["t1"] == {} and "detail" not in pl and "box" not in pl and "tomo" not in pl
    # (the layer of the closed model's chain A goes with it; the second model's layer now names #2)
    assert [e.get("name") for e in sp["reps"]] == ["mine", None, "ligands as sticks"] and sp["reps"][0]["object"] == 1
    assert sp["reps"][0]["select"] == "#2/A"
    assert {"select": "ligands", "style": "sticks", "color": "#ff0000", "name": "ligands as sticks"} in sp["reps"]
    assert sp["labels"] == [{"select": "B:7"}] and sp["distances"] == [] and sp["distance_labels"] is False and "roving" not in sp
    assert sp["comparisons"] == []                                  # (its reference was #1)
    assert ["export", {"width": 1000, "height": 500, "dpi": 600, "samples": None, "background": "white", "fit": False, "trace": True}] in calls
    assert ["copy", "image"] in calls and ["copy", "export"] in calls and ["sequence", False] in calls
    assert ["openScene", "fig 1"] in calls and ["deleteScene", "old"] in calls and ["resetView"] in calls
    assert ["open", "7A4M", "map"] in calls and ["open", "job:31", "model"] in calls


def test_model_panel_set_and_chain_layer_before_close():
    """The model panel's own settings by set #N, and a chain's layer: as the panel set them."""
    got = node(r"""
      const sp = {objects: [{type: 'model', style: 'cartoon', color_by: 'chain', color_range: [0, 1], nucleotides: {style: 'ladder', color: 'base'}}], reps: [], graphics: {}}, c = pageCtx(sp);
      const snaps = [];
      for (const l of ['set #1 colorBy attribute', 'set #1 color #00ff00', 'set #1 alignment kin', 'set #1 nucleotides default', 'set #1 nucleotideColor model',
                       'set #1 finish matte', 'set #1 roughness 0.3', 'layer chain #1/A color #0000ff', 'layer chain #1/A style ball', 'layer chain #1/A shown false', 'layer chain #1/A shown true'])
        { await C.run(l, c); snaps.push(clone(sp)); }
      let err = ''; try { await C.run('set #1 colorBy nope', c); } catch (e) { err = e.message; }
      return {snaps, err};""")
    s = got["snaps"]
    assert s[0]["objects"][0]["color_by"] == "attribute" and s[0]["objects"][0]["attribute"] == "plddt" and "color_range" not in s[0]["objects"][0]
    assert (s[1]["objects"][0]["color_by"], s[1]["objects"][0]["color"]) == ("single", "#00ff00")
    assert (s[2]["objects"][0]["color_by"], s[2]["objects"][0]["alignment"]) == ("conservation", "kin")
    assert s[3]["objects"][0]["nucleotides"] == {"color": "base"} and "nucleotides" not in s[4]["objects"][0]
    assert (s[5]["objects"][0]["roughness"], s[5]["objects"][0]["reflectivity"]) == (1, 0) and s[6]["objects"][0]["roughness"] == 0.3
    assert s[7]["reps"] == [{"select": "#1/A", "style": "keep", "name": "chain #1/A", "color": "#0000ff"}]
    assert s[8]["reps"][0]["style"] == "ball" and s[8]["reps"][0]["cartoon"] is False
    assert s[9]["reps"][0]["style"] == "hidden" and s[10]["reps"][0]["style"] == "keep" and s[10]["reps"][0]["color"] == "#0000ff"
    assert "colorBy" in got["err"]


def test_cartoon_settings_at_their_default_are_none_of_its_own():
    """cartoon style #N width w: a value equal to its look's default is dropped (the model panel's rule), the look equal
    to the scene's is none of the model's own."""
    got = node(r"""
      const sp = {objects: [{type: 'model', style: 'cartoon', cartoon: {width: 3}}], graphics: {}}, c = pageCtx(sp);
      await C.run('cartoon style #1 width 2', c); const a = clone(sp);
      await C.run('cartoon style #1 thickness 0.6 classic', c); const b = clone(sp);
      await C.run('cartoon style #1 modern', c); return {a, b, c: clone(sp)};""")
    assert "cartoon" not in got["a"]["objects"][0]
    assert got["b"]["objects"][0]["cartoon"] == {"thickness": 0.6, "style": "flat_band"}      # (classic: flat_band's old name)
    assert got["c"]["objects"][0]["cartoon"] == {"thickness": 0.6}


# ---------------------------------------------------------------- the page
def _server(tmp_path):
    import socket
    import threading
    import time
    import numpy as np
    import mrcfile
    import uvicorn
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    os.makedirs(os.path.join(prj.root, "maps"))
    shutil.copy(DATA, os.path.join(prj.root, "models", "bpti.pdb"))
    z, y, x = np.mgrid[-16:16, -16:16, -16:16].astype(np.float32)
    with mrcfile.new(os.path.join(prj.root, "maps", "blob.mrc")) as m:
        m.set_data(np.exp(-(x * x + y * y + z * z) / 60).astype(np.float32))
        m.voxel_size = 1.5
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    return prj, app, srv, th, sock.getsockname()[1]


# (a scene for comparing: without the camera, keys in order, none of null value - a quiet change is not normalised by
# the server's resolve, a drawn one is)
SPEC = """() => { const c = x => Array.isArray(x) ? x.map(c) : x && typeof x === 'object' ? Object.fromEntries(Object.keys(x).sort().filter(k => x[k] != null).map(k => [k, c(x[k])])) : x;
  const s = window.celerisStudio.spec(); delete s.camera; return c(s); }"""
LOG = "() => [...document.querySelectorAll('#cmdlog .in')].map(d => d.textContent.replace(/^› /, ''))"
IDLE = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"

# each step: [what, JS that uses the control (fires its events as a user's change does)]; a step's new log lines are run
# on a fresh page with the scene before the step, and must give the scene the control gave
SET = "(sel, v) => { const e = document.querySelector(sel); if (e.type === 'checkbox') e.checked = v; else e.value = v; e.dispatchEvent(new Event('input', {bubbles: true})); e.dispatchEvent(new Event('change', {bubbles: true})); }"
CLICK = "(sel) => document.querySelector(sel).click()"
OPEN = "() => document.querySelectorAll('#rctl details, #lightsbox details').forEach(d => d.open = true)"
ROW = "(k) => '#rctl .rc[data-k=\"' + k + '\"] ' "


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_every_panel_group_logs_its_command_and_the_command_does_the_same(tmp_path):
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import viewspec, webapp
    prj, app, srv, th, port = _server(tmp_path)
    url = f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}"
    base = {"version": viewspec.SPEC_VERSION, "render_mode": "crisp",
            "objects": [{"model": {"path": "models/bpti.pdb"}, "style": "cartoon"}, {"map": {"path": "maps/blob.mrc"}, "level": 0.3, "surface": "transparent"}]}
    rc = lambda k, el="input": f'#rctl .rc[data-k="{k}"] {el}'                                        # noqa: E731
    steps = [
        ("Graphics slider", [(SET, rc("exposure"), "0.6")]),
        ("Graphics select", [(SET, rc("rtLights", "select"), "sun")]),
        ("Graphics check", [(SET, rc("top:outlines"), False)]),
        ("Graphics colour", [(SET, rc("colors:bg"), "#334455")]),
        ("Graphics own value back to the preset", [(CLICK, f'#rctl .rc[data-k="exposure"] .ov')]),
        ("Graphics finish", [(SET, rc("finish:finish", "select"), "satin")]),
        ("Graphics occlusion on", [(SET, rc("aoon:aoon"), False)]),
        ("Graphics depth cue", [(SET, rc("top:fog"), "0.4")]),
        ("key light from the viewer", [(CLICK, "#lpview")]),
        ("lighting preset", [(CLICK, '#rctl [data-lp="rim"]')]),
        ("rig fill", [(SET, '[data-rig="rtFill"]', "2.5")]),
        ("preset menu", [(SET, "#rmode", "matte")]),
        ("light add", [(CLICK, "#ladd")]),
        ("light intensity", [(SET, "#lint", "3")]),
        ("light duplicate", [(CLICK, '[data-ldup="0"]')]),
        ("light off", [(SET, '[data-lon="1"]', False)]),
        ("light delete", [(CLICK, '[data-ldel="1"]')]),
        ("depth fog on", [(SET, "#dfon", True)]),
        ("depth fog start", [(SET, "#dfs", "0.6")]),
        ("model style", [(CLICK, '#objs li[data-i="0"]'), (SET, "#ostyle", "ball")]),
        ("model colour by", [(SET, "#ocby", "single")]),
        ("model finish", [(SET, "#ofin", "glossy")]),
        ("cartoon width", [(SET, "#ostyle", "cartoon"), (SET, "#cw", "3")]),
        ("chain colour", [(SET, '.stchains [data-chc]', "#00aa00")]),
        ("visibility", [(CLICK, '[data-eye="1"]')]),
        ("map level", [(CLICK, '#objs li[data-i="1"]'), (SET, "#mabs", "0.4")]),
        ("map style", [(SET, "#osurf", "mesh")]),
        ("map dust", [(SET, "#mdust", False)]),
        ("label", [(SET, "#labq", "A:17"), (CLICK, "#labadd")]),
        ("lengths", [(SET, "#dlab", False)]),
        ("colour key", [(SET, "#keypos", "top-left")]),
        ("export dpi", [(SET, "#rdpi", "600")]),
        ("export fit", [(SET, "#rfit", False)]),
        ("ortho", [(CLICK, "#vproj")]),
        ("open from the project", [(SET, "#src", "mpath:models/bpti.pdb"), (CLICK, "#add")]),
        ("remove", [(CLICK, '[data-x="2"]')]),
        ("undo", [(CLICK, "#undo")]),
    ]
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg, fresh = (b.new_page(viewport={"width": 1200, "height": 800}) for _ in range(2))
            for page in (pg, fresh):
                page.add_init_script(TRACE_ON_SCREEN)
            errs = []
            for x in (pg, fresh):
                x.on("pageerror", lambda e: errs.append(str(e)))
                x.goto(url)
                x.wait_for_function("() => window.celerisStudio", timeout=60000)
                x.evaluate("async (s) => { await window.celerisStudio.apply(s); }", base)
                x.wait_for_function(IDLE, timeout=180000)
            pg.evaluate("() => document.querySelector('.tabs button[data-t=\"gfx\"]').click()")
            report = []
            for what, acts in steps:
                pg.evaluate(OPEN)
                before, n0 = pg.evaluate(SPEC), len(pg.evaluate(LOG))
                for js, *a in acts:
                    pg.evaluate(js, *a) if len(a) <= 1 else pg.evaluate(f"([a, b]) => ({js})(a, b)", list(a))
                    pg.wait_for_timeout(150)
                    pg.wait_for_function(IDLE, timeout=180000)
                after, lines = pg.evaluate(SPEC), pg.evaluate(LOG)[n0:]
                bad = pg.evaluate("() => [...document.querySelectorAll('#cmdlog .bad')].map(d => d.textContent)")
                assert not bad, (what, bad)
                assert lines, f"{what}: no command in the log"
                if what == "undo":
                    assert lines == ["undo"] and after != before
                    continue
                # (the same lines on the fresh page, from the scene before the step)
                fresh.evaluate("async (s) => { await window.celerisStudio.apply(s); }", before)
                fresh.wait_for_function(IDLE, timeout=180000)
                for line in lines:
                    r = fresh.evaluate("async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }", line)
                    assert not str(r).startswith("ERROR"), (what, line, r)
                fresh.wait_for_function(IDLE, timeout=180000)
                again = fresh.evaluate(SPEC)
                for sp in (after, again):                               # (export: the page's own settings, apart)
                    sp.pop("export", None)
                assert again == after, (what, lines, json.dumps(again)[:3000], json.dumps(after)[:3000])
                report.append((what, lines))
            assert pg.evaluate("() => window.celerisStudio.spec().export.dpi") == 600
            # a slider's drag (several inputs, one change): one log line, one undo step back to the scene before it
            pg.evaluate(OPEN)
            before, n0 = pg.evaluate(SPEC), len(pg.evaluate(LOG))
            pg.evaluate("""(sel) => { const e = document.querySelector(sel);
              for (const v of ['0.1', '0.3', '0.5', '0.9']) { e.value = v; e.dispatchEvent(new Event('input', {bubbles: true})); }
              e.dispatchEvent(new Event('change', {bubbles: true})); }""", rc("contrast"))
            pg.wait_for_timeout(150)
            pg.wait_for_function(IDLE, timeout=180000)
            assert pg.evaluate(LOG)[n0:] == ["graphics contrast 0.9"]
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")
            pg.wait_for_function(IDLE, timeout=180000)
            assert pg.evaluate(SPEC) == before
            print("\n".join(f"{w}: {' | '.join(l)}" for w, l in report))
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
