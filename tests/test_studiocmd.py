# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's command line (web/studiocmd.js, run with node): tokens, atom specifications and their Studio selections,
the commands' effect on a scene spec through a stand-in for the page's functions (the same change(fn) the panels call),
plain errors for what is not supported, Tab completion, and the key light's dome (web/lightpad.js) mapping. The page
itself is checked in a browser (tests/test_studio.py)."""
import json
import os
import shutil
import subprocess

import pytest

from celeris import gallery

WEB = os.path.join(os.path.dirname(gallery.__file__), "web")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

# a stand-in for studio.js's ctx: change(fn) applies fn to the scene and keeps it; the rest record what they were asked
CTX = """
const C = require(process.argv[1]), L = require(process.argv[2]);
const scene = () => ({objects: [{type: 'model', style: 'cartoon', color_by: 'chain', visible: true},
  {type: 'model', style: 'cartoon', color_by: 'chain', visible: true, alignment: 'kin'}, {type: 'map', level: 'default', surface: 'solid', visible: true},
  {type: 'placement', source: {job: '31'}, visible: true}],
  reps: [], labels: [], distances: [], graphics: {}, interface: {object: 0, a: 'A', b: 'B', residues: true, bonds: true, lengths: true}});
// the chosen interface as resolved (studio.js ctx.iface: residues by key, bonds with their atoms)
const IFACE = {object: 0, residues: [{key: 'A:12:LYS', side: 1, bsa: 80}, {key: 'A:13:GLY', side: 1, bsa: 4}, {key: 'B:22:ASP', side: 2, bsa: 60}],
  bonds: [{kind: 'salt_bridge', r1: 'A:12:LYS', r2: 'B:22:ASP', n1: 'NZ', n2: 'OD1', t1: 5, t2: 40, d: 2.9}]};
// a placement's types, membranes and tomograms (studio.js ctx.placement: the resolved frame's)
const PLACED = {types: [{key: 't1', label: 'ribosome'}, {key: 't2', label: 'FAS'}], segments: [{key: 's1', label: 'membranes'}], units: ['TS_01', 'TS_02']};
function ctxOf(sp, calls) {
  return {spec: () => JSON.parse(JSON.stringify(sp)), objects: () => sp.objects.map((o, i) => ({type: o.type, name: 'o' + i, style: o.style, alignment: o.alignment || null})),
    change: async (fn, what) => { const next = JSON.parse(JSON.stringify(sp)); const m = fn(next); for (const k of Object.keys(sp)) if (!(k in next)) delete sp[k]; Object.assign(sp, next); return m || what; },
    open: async x => { calls.push(['open', x]); return 'opened ' + x; }, fit: () => calls.push(['fit']), focus: q => { calls.push(['focus', q]); return 'focus'; },
    turn: (a, d) => calls.push(['turn', a, d]), exportPng: async o => { calls.push(['export', o]); return 'saved'; }, saveScene: async n => { calls.push(['scene', n]); return 'saved ' + n; },
    select: q => { calls.push(['select', q]); return 'sel'; }, selection: () => 'A:5', undo: async () => 'undone', redo: async () => 'redone',
    colour: () => null, lightPreset: k => ({light: 'full', graphics: {azimuth: 45, rtFill: 2}}),
    placement: k => (sp.objects[k] && sp.objects[k].type === 'placement' ? PLACED : null), viewAxis: () => [0, 0.6, 0.8],
    unfocus: () => { calls.push(['unfocus']); return true; },
    resetGraphics: async all => { calls.push(['resetGraphics', all]); return all ? 'reset all' : 'reset'; },
    colourAt: sel => (sel ? '#3ccfe0' : null),          // (studio.js ctx: the colour drawn at a selection's first residue)
    iface: () => IFACE, ifaceGeom: () => ({center: [10, 20, 30], reach: 12}),
    // (the interface's recipes: the camera as one line, the point to centre on; each underlying command said: runLines)
    ifaceCamera: m => { calls.push(['ifaceCamera', m]); return {line: 'view camera rotation 0,0,0,1 center 10,20,30 shift 0,0 distance 100', turned: true}; },
    ifaceCentre: () => { calls.push(['ifaceCentre']); return [10, 20, 30]; }, say: l => calls.push(['say', l]),
    // (clip around: a selection's depth extent along the view - studioscene clipExtent)
    clipExtent: t => { calls.push(['clipExtent', t]); return /999/.test(t || '') ? null : {front: -12.4, back: 9.6}; },
    // (the panels' commands, studio-panel-commands: the export's settings, the clipboard, the sequence strip, scenes, the view)
    exportSettings: ex => { calls.push(['exportSettings', ex]); return 'export settings'; }, copyImage: w => { calls.push(['copy', w]); return 'copied'; },
    sequence: on => { calls.push(['sequence', on]); return 'sequence'; }, scenes: () => ['a'], openScene: n => { calls.push(['openScene', n]); return 'opened ' + n; },
    deleteScene: n => { calls.push(['deleteScene', n]); return 'deleted ' + n; }, resetView: () => calls.push(['resetView']),
    moveView: (x, y) => calls.push(['move', x, y]), zoomView: f => calls.push(['zoom', f]), centreView: c => calls.push(['centre', c]), setView: c => calls.push(['setView', c]),
    presets: () => ['crisp', 'matte'], resetLook: sp => { sp.graphics = {}; sp.raytrace = false; },
    // (the roving detail: page state - studio.js ctx; web/studioanalysis.js roving detail)
    rovingDetail: (o, at) => { calls.push(['detail', o, at]); return o ? 'roving detail on' + (at ? ' at ' + at : '') : 'roving detail off'; },
    rovingDetailNow: () => ({radius: 8, interactions: ['hbonds', 'salt'], fade: false}),
    rovingDetailKeep: () => ({select: 'A:40-50, B:12', n: 12, salt: true, contacts: false}),
    // (a multi-model file's states: studio.js ctx.statesOf - web/studiostates.js; noLive: no play timer in node)
    statesOf: () => ({0: {n: 5, ids: ['1', '2', '3', '4', '5'], shown: 1, missing: 0}}), noLive: true, maxObjects: 32,
    // (the ligand site, web/studioligsite.js: the scene's ligands and a site's extent - studio.js ctx)
    ligands: () => [{object: 0, chain: 'A', num: '401', name: 'ATP', atoms: 31, order: 0, spec: '/A:401', text: 'A:401'}],
    siteOf: q => ({center: [10, 20, 30], reach: 9}),

    // (command scripts, web/studioscript.js: the page's file routes - each line then runs through C.run)
    scriptRead: async w => ({name: String(w).split('/').pop(), path: String(w).includes('/') ? w : 'studio/scripts/' + w + '.cxc', text: '# demo\\ncolor #1 red\\n'}),
    scriptSave: async (n, t) => { calls.push(['scriptSave', n, t]); return {path: 'studio/scripts/' + n + '.cxc', lines: 1}; },
    scriptDelete: async w => calls.push(['scriptDelete', w]), scripts: () => [{name: 'demo.cxc', path: 'studio/scripts/demo.cxc'}],
    sessionLog: () => ['color /A red'], startup: async () => ({path: 'conf/studio_startup.cxc', text: '', on: false}),
    startupSave: async b => { calls.push(['startupSave', b]); return {path: 'conf/studio_startup.cxc', text: b.text || 'lighting soft\\n', on: b.on !== false}; }};
}
async function runAll(lines) {
  const sp = scene(), calls = [], out = [];
  for (const l of lines) { try { out.push(['ok', await C.run(l, ctxOf(sp, calls))]); } catch (e) { out.push(['err', e.message]); } }
  return {sp, calls, out};
}
"""


def node(body, data=None):
    if NODE is None:                     # (this module's pytestmark does not reach the modules that import node)
        pytest.skip("needs node")
    src = CTX + f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); " \
                "process.stdout.write(JSON.stringify(out)); })();"
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js")],
                       input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_tokens_and_specs():
    got = node("""return {t: C.tokens('label /A:5 text "two words" color red'),
      specs: D.specs.map(s => { try { const p = C.parseSpec(s); return [C.toSelect(p), p]; } catch (e) { return ['ERR', e.message]; } }),
      atoms: ['/A:161@NZ', '#2/B:22@OD1'].map(C.toAtom)};""",
               dict(specs=["#1", "#1,3", "#1-2/A", "/A,B", "#1/A:100-120,130", ":ATP", ":10-20", "protein", "all", "#1/A:161@CA", "A:161", "/A:1-x"]))
    assert got["t"] == ["label", "/A:5", "text", "two words", "color", "red"]
    sel = [s[0] for s in got["specs"]]
    assert sel[:9] == ["#1", "#1, #3", "#1/A, #2/A", "A, B", "#1/A:100-120, #1/A:130", "*:ATP", "*:10-20", "protein", ""]
    assert got["specs"][9][1]["atoms"] == ["CA"]
    assert sel[10] == "ERR" and "atom specification" in got["specs"][10][1]      # Studio's own A:161 is not a ChimeraX spec
    assert sel[11] == "ERR" and "residues are numbers" in got["specs"][11][1]
    assert got["atoms"] == ["A:161:NZ", "#2/B:22:OD1"]



def test_selection_grammar_on_the_command_line():
    """The selection language (web/studiosel.js) in commands: one atom keeps its atom name (a colour layer of one
    atom); and / or / not and zones give the grammar's text; two specifications side by side are two arguments (the
    second refused here); a colour word after a specification is still the colour; 'sel' inside a compound layer is
    written out as the selection; a selection that does not read is refused with its reason."""
    got = node("return await runAll(D.lines);", dict(lines=[
        "color /A:161@NZ red", "color /A or /B blue", "color /A and helix orange", "show within 5 of :ATP atoms",
        "color #1 #123", "color element N blue", "select /A:161@NZ,CE", "color (/A or /B) and backbone white",
        "show /A and", "color /A:161@ red", "color /A /B blue", "color sel and backbone green", "select within 5 of :ATP"]))
    sp, calls, out = got["sp"], got["calls"], got["out"]
    reps = sp["reps"]
    assert {"select": "/A:161@NZ", "style": "keep", "color": "#ff0000"} in reps
    assert {"select": "/A or /B", "style": "keep", "color": "#0000ff"} in reps
    assert {"select": "/A and helix", "style": "keep", "color": "#ffa500"} in reps
    assert {"select": "within 5 of :ATP", "atoms": True} in reps
    assert {"select": "(/A or /B) and backbone", "style": "keep", "color": "#ffffff"} in reps
    assert sp["objects"][0]["color"] == "#112233"                               # (#123 is a colour, not a model)
    assert {"select": "element N", "style": "keep", "color": "#0000ff"} in reps
    assert ["select", "/A:161@NZ,CE"] in calls and ["select", "within 5 of :ATP"] in calls
    assert any(r.get("select", "").endswith(" and backbone") and "sel" not in r["select"] and r.get("color") == "#00ff00" for r in reps), reps
    errs = [o for o in out if o[0] == "err"]
    assert len(errs) == 3 and "ends too early" in errs[0][1] and "'/B'" in errs[2][1], errs


def test_commands_change_the_scene():
    got = node("return await runAll(D.lines);", dict(lines=[
        "color #1 byhydrophobicity", "coulombic #2 range -5,5", "color /A:10-20 orange", "show /A:30-40 atoms",
        "style #1 sphere", "hide #3", "surface #1 probeRadius 1.2 perChain true", "transparency #1 50",
        "lighting full intensity 1.5 ambientIntensity 0.8 direction 1,-1,-1", "lighting rim",
        "graphics silhouettes true width 2 color black", "set bgColor white", "camera ortho", "key top-left",
        "raytrace on samples 256", "label /A:5 text \"active site\"", "distance /A:161@NZ /B:22@OD1",
        "volume #3 sdLevel 3 style mesh color #ff8800 show", "turn y 45", "view", "view /A:30", "select /A",
        "save fig.png width 3000 supersample 3 transparentBackground true", "save mine.json", "open 1BRS", "color #2 conservation"]))
    sp, calls, out = got["sp"], got["calls"], got["out"]
    errs = [o for o in out if o[0] == "err"]
    assert not errs, errs
    o1, o2, m, pl = sp["objects"]
    assert o1["color_by"] == "hydrophobicity" and o1["style"] == "surface" and o1["transparency"] == 0.5
    assert o2["color_by"] == "conservation" and o2["alignment"] == "kin" and "color_range" not in o2   # (the last colour wins; its range gone)
    assert sp["molecular_surface"] == {"kind": "ses", "probe": 1.2, "per_chain": True}
    assert {"select": "A:10-20", "style": "keep", "color": "#ffa500"} in sp["reps"] and {"select": "A:30-40", "atoms": True} in sp["reps"]
    assert m["visible"] is True and m["level"] == {"sigma": 3} and m["surface"] == "mesh" and m["color"] == "#ff8800"
    g = sp["graphics"]
    assert sp["lighting"] == "full" and g["key"] == 1.5 and g["ambient"] == 0.8 and g["rtFill"] == 2 and g["azimuth"] == 45
    assert sp["outlines"] is True and g["outlineWidth"] == 2 and g["outlineColor"] == "#000000"
    assert sp["colors"]["bg"] == "#ffffff" and g["projection"] == "orthographic" and sp["legend"] == "top-left"
    assert g["raytrace"] == "progressive" and g["rtSamples"] == 256
    assert sp["labels"] == [{"select": "A:5", "text": "active site"}] and sp["distances"] == [{"a": "A:161:NZ", "b": "B:22:OD1"}]
    assert ["turn", "y", 45] in calls and ["fit"] in calls and ["focus", "A:30"] in calls and ["select", "A"] in calls
    exp = [c for c in calls if c[0] == "export"][0][1]
    assert exp["width"] == 3000 and exp["supersample"] == 3 and exp["transparent"] is True and exp["name"] == "fig.png"
    assert ["scene", "mine"] in calls and ["open", "1BRS"] in calls
    # lighting direction 1,-1,-1 (the way the light travels): the light comes from the upper left, in front
    got2 = node("return await runAll(['lighting direction 1,-1,-1']);")
    g2 = got2["sp"]["graphics"]
    assert g2["azimuth"] == -45 and 30 <= g2["elevation"] <= 40



def test_sd_and_rms_levels_are_chimeraxs():
    """volume sdLevel k = the map file's mean + k sd ({sigma: k}, below the mean too), rmsLevel k = k x its rms about
    zero ({rms: k}) - ChimeraX's two units; before, rmsLevel was read as sdLevel."""
    got = node("return await runAll(D.lines);", dict(lines=["volume #3 rmsLevel 2", "volume #3 sdLevel -1.5"]))
    assert not [o for o in got["out"] if o[0] == "err"], got["out"]
    got1 = node("return await runAll(D.lines);", dict(lines=["volume #3 rmsLevel 2"]))
    assert got1["sp"]["objects"][2]["level"] == {"rms": 2}
    assert got["sp"]["objects"][2]["level"] == {"sigma": -1.5}
    from celeris import viewspec
    assert viewspec.level_of({"rms": 2}) == {"rms": 2.0} and viewspec.level_of("2rms") == {"rms": 2.0}
    assert viewspec.level_of({"sigma": -1.5}) == {"sigma": -1.5} and viewspec.level_of("3sigma") == {"sigma": 3.0}
    errs = []
    assert viewspec.level_of({"rms": -1}, errs=errs) == "default" and errs

def test_plain_errors():
    got = node("return await runAll(D.lines);", dict(lines=[
        "frobnicate", "color #1 purplish", "color /A conservation", "color #1 conservation", "transparency #1 50 target cartoons",
        "volume #3 style image", "volume #1 level 2", "surface /A probeRadius 2", "lighting fillIntensity 1", "save fig.tif", "distance /A:1@CA",
        "turn q", "close /A", "windowsize 800 600", "help color", "help"]))
    out = [o[1] for o in got["out"]]
    assert out[0].startswith("unknown command 'frobnicate'")
    assert "not a colour or a scheme" in out[1]
    assert "colours whole models" in out[2]                         # (a part takes the other schemes, coulombic too: test_studiosentence)
    assert "has no alignment" in out[3]
    assert "only surfaces and maps" in out[4]
    assert "surface or a mesh" in out[5]
    assert "no map matches" in out[6]
    assert "whole models" in out[7]                                  # (a part takes a surface layer: its options are the models')
    assert "fillIntensity is not available" in out[8]
    assert ".png image" in out[9]
    assert "two atoms" in out[10]
    assert "axis x, y or z" in out[11]
    assert "whole models or maps" in out[12]
    assert "not available in the Studio" in out[13]
    assert out[14].startswith("color [spec]") and "Commands:" in out[15]
    assert all(o[0] == "err" for o in got["out"][:14])
    assert got["sp"]["objects"][0]["color_by"] == "chain"        # nothing half-applied


def test_completion():
    got = node("""const sp = scene(), ctx = ctxOf(sp, []);
      return [C.complete('co', ctx), C.complete('color #', ctx), C.complete('color #1 byh', ctx), C.complete('lighting th', ctx), C.complete('graphics sil', ctx)];""")
    assert set(got[0]) >= {"color", "colour", "coulombic", "close"} - {"close"} and "camera" not in got[0]
    assert got[1] == ["#1", "#2", "#3", "#4"]                 # (#4: the stand-in scene's placement)
    assert got[2] == ["byhydrophobicity", "byhetero"][:1] or "byhydrophobicity" in got[2]
    assert got[3] == ["three-point"] and got[4] == ["silhouettes"]


def test_light_dome_mapping():
    got = node("""return D.pts.map(([a, e]) => { const [x, y] = L.toDisc(a, e); return [x, y, L.fromDisc(x, y)]; });""",
               dict(pts=[[0, 30], [90, 45], [-120, 20], [180, 60], [35, 38]]))
    for (a, e), (x, y, back) in zip([[0, 30], [90, 45], [-120, 20], [180, 60], [35, 38]], got):
        assert abs(back[1] - e) <= 1 and (abs(((back[0] - a) + 180) % 360 - 180) <= 1)
    assert got[0][0] == 0 and got[0][1] > 0.8                    # in front: toward the bottom (the viewer)
    assert got[3][1] < 0                                         # behind: the top
    edge = node("return [L.fromDisc(0, 0), L.fromDisc(2, 0)];")
    assert edge[0][1] == 85 and edge[1] == [90, 5]               # (the centre: the highest; outside: the lowest, 5 degrees)


def test_show_hide_displays_apart():
    """ChimeraX's displays (viewspec version 10): show / hide a part's cartoon, atoms or surface as layers that leave the
    others; style shows a part's atoms in a style (the cartoon kept); cartoon [spec] / cartoon hide / ~cartoon; whole models'
    displays as layers on them; hide without a target and show / hide models as before."""
    got = node("return await runAll(D.lines);", dict(lines=[
        "show /B:256 atoms", "style /B:256 stick", "hide /A:5-9 cartoons", "cartoon /A:5-9", "cartoon hide /A:7",
        "~cartoon /A:8", "show /B surface", "hide /B:250-260 surfaces", "hide /A:30 atoms", "show /A:40 atoms cartoons",
        "show #1 atoms", "hide #2 cartoons", "hide /A:60", "show /A:61 models", "show sel atoms", "cartoon", "cartoon frob",
        "show /A:1 models atoms"]))
    sp, out = got["sp"], got["out"]
    assert [o[0] for o in out] == ["ok"] * 16 + ["err", "err"], out
    assert sp["reps"] == [
        {"select": "B:256", "atoms": True}, {"select": "B:256", "style": "sticks"}, {"select": "A:5-9", "cartoon": False},
        {"select": "A:5-9", "cartoon": True}, {"select": "A:7", "cartoon": False}, {"select": "A:8", "cartoon": False},
        {"select": "B", "style": "surface"}, {"select": "B:250-260", "surface": False}, {"select": "A:30", "atoms": False},
        {"select": "A:40", "atoms": True}, {"select": "A:40", "cartoon": True}, {"select": "#1", "atoms": True},
        {"select": "#2", "cartoon": False}, {"select": "A:60", "style": "hidden"}, {"select": "A:61", "style": "cartoon"},
        {"select": "A:5", "atoms": True}, {"select": "#1", "cartoon": True}, {"select": "#2", "cartoon": True}]
    assert [o["style"] for o in sp["objects"][:2]] == ["cartoon", "cartoon"]      # (the models' own styles untouched)


def test_cartoon_and_ss_commands():
    """cartoon style sets the models' cartoon (all models, or #N) and refuses values outside its ranges; ss sets residues'
    secondary structure on the models a specification names; both refuse a scene (or a specification) without models."""
    got = node("""const r = await runAll(D.lines);
      const maps = {objects: [{type: 'map', level: 'default', surface: 'solid', visible: true}], reps: [], labels: [], distances: [], graphics: {}}, out = [];
      for (const l of ['ss reset', 'cartoon style reset', 'ss /A:5 helix']) { try { out.push(await C.run(l, ctxOf(maps, []))); } catch (e) { out.push('ERR ' + e.message); } }
      return {r, maps: out};""", dict(lines=[
        "cartoon style width 3 xsection rect helix tube arrows false", "cartoon style #2 coil 1.2", "cartoon style width 30",
        "cartoon style xsection star", "ss /A:5-9 helix", "ss #2/B:3 strand", "ss #3/A:1 helix", "ss #1 reset"]))
    out, sp = got["r"]["out"], got["r"]["sp"]
    assert [o[0] for o in out] == ["ok", "ok", "err", "err", "ok", "ok", "err", "ok"], out
    assert sp["objects"][0]["cartoon"] == {"width": 3, "xsection": "rect", "helix": "tube", "arrows": False}
    assert sp["objects"][1]["cartoon"] == {"width": 3, "xsection": "rect", "helix": "tube", "arrows": False, "coil": 1.2}
    assert "ss" not in sp["objects"][0]                                     # (ss #1 reset)
    assert sp["objects"][1]["ss"] == [{"select": "A:5-9", "type": "helix"}, {"select": "B:3", "type": "strand"}]
    assert all(x.startswith("ERR") for x in got["maps"]), got["maps"]


def test_cartoon_look_and_short_forms():
    """The modern cartoon's commands: cartoon style modern | flat_band (classic: its old name) without #N is the scene's look (cartoon_style, the
    models' own looks dropped), with #N the model's own; the short forms (cartoon helix tube, cartoon sheet arrows off,
    cartoon profile barbell / piping, cartoon colors blend, cartoon quality high) as cartoon style; bevel, barScale and
    smooth in their ranges; plain errors for a look, a profile or a quality that is not one."""
    got = node("""return await runAll(D.lines);""", dict(lines=[
        "cartoon style #2 flat_band", "cartoon style modern", "cartoon style #1 classic bevel 0.2", "cartoon helix tube",
        "cartoon sheet arrows off", "cartoon profile piping", "cartoon colors blend", "cartoon quality high",
        "cartoon style barScale 0.4 smooth 0.5", "cartoon style fancy", "cartoon profile star", "cartoon quality ultra",
        "cartoon style bevel 3", "cartoon #2 helix tube"]))
    out, sp = got["out"], got["sp"]
    assert [o[0] for o in out] == ["ok"] * 9 + ["err"] * 5, out
    assert sp["cartoon_style"] == "modern"
    assert sp["objects"][0]["cartoon"] == {"style": "flat_band", "bevel": 0.2, "helix": "tube", "arrows": False, "xsection": "barbell",
                                           "colors": "blend", "quality": "high", "bar_scale": 0.4, "smooth": 0.5}
    assert sp["objects"][1]["cartoon"] == {"helix": "tube", "arrows": False, "xsection": "barbell", "colors": "blend",
                                           "quality": "high", "bar_scale": 0.4, "smooth": 0.5}     # (#2's flat_band: dropped by the scene's modern)


def test_roving_command():
    """roving on | off with radius, style and map into the scene's roving; refused values and a scene without models."""
    got = node("""const r = await runAll(D.lines);
      const maps = {objects: [{type: 'map', level: 'default', surface: 'solid', visible: true}], reps: [], labels: [], distances: [], graphics: {}};
      let m; try { m = await C.run('roving on', ctxOf(maps, [])); } catch (e) { m = 'ERR ' + e.message; }
      return {r, m};""", dict(lines=["roving on", "roving radius 12 style ball map true", "roving radius 30", "roving style lines",
                                     "roving off", "roving on radius 5"]))
    out, sp = got["r"]["out"], got["r"]["sp"]
    assert [o[0] for o in out] == ["ok", "ok", "err", "err", "ok", "ok"], out
    assert sp["roving"] == {"radius": 5, "style": "sticks", "map": False}
    assert got["m"].startswith("ERR")


def test_volumetric_commands():
    """graphics cloud / haze (studio-volumetric): the medium on with its options into the scene's graphics (the cloud's
    colour 'map': its own, ''), off again, and plain errors for a mode or a number out of range."""
    got = node("""const r = await runAll(['graphics cloud alone density 2.5 from 0.2 to 1.5 color #ff8800 anisotropy 0.3', 'graphics haze on density 0.6 color #ffeedd anisotropy 0.5',
        'graphics cloud surface color map', 'graphics haze off', 'graphics cloud fog', 'graphics cloud alone density 20', 'graphics haze on anisotropy 2']);
      return {g: r.sp.graphics, out: r.out};""")
    g, out = got["g"], got["out"]
    assert (g["rtCloud"], g["rtCloudDensity"], g["rtCloudLo"], g["rtCloudHi"], g["rtCloudG"], g["rtCloudColor"]) == ("surface", 2.5, 0.2, 1.5, 0.3, "")
    assert (g["rtHaze"], g["rtHazeDensity"], g["rtHazeColor"], g["rtHazeG"]) == ("off", 0.6, "#ffeedd", 0.5)
    assert [o[0] for o in out] == ["ok"] * 4 + ["err"] * 3, out
    assert "off, surface or alone" in out[4][1] and "density" in out[5][1] and "anisotropy" in out[6][1]


def test_specks_commands():
    """graphics specks (studio-specks): on by default with its options into the scene's graphics (color warm / cool /
    light: a tint or the light's own, ''), off again, and plain errors for a mode, a unit, a spread or a number out of
    range."""
    got = node("""const r = await runAll(['graphics specks amount 0.5 size 2 glow 0.7 color warm',
        'graphics specks on spread shell unit px size 3 brightness 4 seed 12 color light', 'graphics specks off',
        'graphics specks sparkle', 'graphics specks amount 9', 'graphics specks unit mm', 'graphics specks spread cube',
        'graphics specks seed 1.5', 'graphics specks color nothing', 'graphics specks light 60']);
      const l = await runAll(['graphics specks on light 4', 'graphics specks light off']);
      return {g: r.sp.graphics, out: r.out, light: [l.out.map(o => o[0]), l.sp.graphics.rtSpeckLight]};""")
    g, out = got["g"], got["out"]
    assert [o[0] for o in out] == ["ok"] * 3 + ["err"] * 7, out
    assert "light" in out[9][1] and got["light"] == [["ok", "ok"], 0], got     # (the light they cast: speck light)
    assert (g["rtSpecks"], g["rtSpeckAmount"], g["rtSpeckGlow"], g["rtSpeckSize"], g["rtSpeckUnit"]) == ("off", 0.5, 0.7, 3, "px")
    assert (g["rtSpeckSpread"], g["rtSpeckBright"], g["rtSpeckSeed"], g["rtSpeckColor"]) == ("shell", 4, 12, "")
    assert "off or on" in out[3][1] and "amount" in out[4][1] and "A or px" in out[5][1] and "haze or shell" in out[6][1]
    assert "whole" in out[7][1] and "colour" in out[8][1]


def test_rainbow_n_to_c():
    """Rainbow colouring: color rainbow = N -> C in each chain, color rainbow model = over the whole
    model; a part takes it as a layer; a sentence 'colour chain B by N to C' translates to it."""
    got = node("return await runAll(D.lines);", dict(lines=["color rainbow", "color #2 rainbow model", "color /B rainbow",
                                                          "color /B rainbow model", "color rainbow frob"]))
    sp, out = got["sp"], got["out"]
    assert [o[0] for o in out] == ["ok"] * 4 + ["err"], out
    assert [o.get("color_by") for o in sp["objects"][:2]] == ["rainbow", "rainbow_model"]
    assert [r.get("color_by") for r in sp["reps"]] == ["rainbow", "rainbow_model"]


def test_results_refuse_or_warn_instead_of_reporting_success():
    """Every command ends done, warning or refused (C.result; the page's log and header show it - studio-p0a): @atom where
    a command acts on whole residues (ss, label) is refused (before, the atom was dropped and its residue taken), while
    colour and select read atoms (studio-p1b); a part or an atom that matches nothing, transparency on a model with no surface and a surface style asked of a map that is not the drawn
    volume are done with a warning; a distance to an atom the model does not have and a map zone of an empty selection
    are refused; style cartoon after style trace draws the cartoon again (before, the thin tube stayed)."""
    got = node("""
      const sp = scene(), calls = [], out = {};
      sp.objects.push({type: 'map', level: 'default', surface: 'mesh', visible: true});
      sp.objects[0].cartoon = {style: 'tube', radius: 0.3};
      let selected = '';
      const c = Object.assign(ctxOf(sp, calls), {selection: () => selected, matches: t => (/\\bQ\\b|:11@NZ|:11 and @NZ/.test(t) ? 0 : 4),
        atomOf: t => (/:11:NZ$/.test(t) ? -1 : 7), residueName: t => 'LEU', volumeFrame: () => ({kind: 'map', object: 2})});
      for (const l of D.lines) out[l] = await C.result(l, c);
      selected = 'A:30-40'; out.zone = await C.result('volume #3 zone sel radius 4', c);
      out.zoneSpec = sp.objects[2].zone; out.cartoon = sp.objects[0].cartoon || null;
      out.plain = await C.result('color /A red', ctxOf(scene(), []));        // (no scene to ask: no warning)
      return out;""", dict(lines=["color /A:10@NZ red", "select /A:10@CA", "ss /A:1-4@CA helix", "label /A:10@NZ", "color /A:11@NZ red",
                                 "ss /A and @CA helix", "label /A:10 and sidechain", "color /A:11 and @NZ red",
                                 "color /Q red", "transparency #1 50", "volume #5 style solid", "volume #3 style solid",
                                 "distance /A:11@NZ /B:20@OD1", "distance /A:10@NZ /B:20@OD1", "volume #3 zone sel radius 4",
                                 "style #1 cartoon", "sculpt #1 barnase"]))
    st = {k: v["status"] for k, v in got.items() if isinstance(v, dict) and "status" in v}
    for line in ["ss /A:1-4@CA helix", "label /A:10@NZ", "ss /A and @CA helix", "label /A:10 and sidechain"]:
        assert st[line] == "refused" and "names atoms" in got[line]["message"], got[line]
    assert st["color /A:10@NZ red"] == "done" and st["select /A:10@CA"] == "done", got
    assert st["color /A:11@NZ red"] == "warning" and "matches no atom" in got["color /A:11@NZ red"]["warnings"][0]
    assert st["color /A:11 and @NZ red"] == "warning" and "matches no atom" in got["color /A:11 and @NZ red"]["warnings"][0]
    assert st["color /Q red"] == "warning" and "matches no residue" in got["color /Q red"]["warnings"][0]
    assert st["transparency #1 50"] == "warning" and "no molecular surface" in got["transparency #1 50"]["warnings"][0]
    assert st["volume #5 style solid"] == "warning" and "drawn as a mesh over #3" in got["volume #5 style solid"]["warnings"][0]
    assert st["volume #3 style solid"] == "done" and got["volume #3 style solid"]["message"] == "map #3: style solid"
    assert st["distance /A:11@NZ /B:20@OD1"] == "refused" and "no atom A:11:NZ" in got["distance /A:11@NZ /B:20@OD1"]["message"]
    assert st["distance /A:10@NZ /B:20@OD1"] == "done"
    assert st["volume #3 zone sel radius 4"] == "refused" and "nothing is selected" in got["volume #3 zone sel radius 4"]["message"]
    assert got["zone"]["status"] == "done" and got["zoneSpec"]["select"] == "A:30-40"      # (sel: the selection now)
    assert st["style #1 cartoon"] == "done" and "tube look dropped" in got["style #1 cartoon"]["message"] and got["cartoon"] is None
    assert st["sculpt #1 barnase"] == "refused" and "unknown command" in got["sculpt #1 barnase"]["message"]
    assert got["plain"]["status"] == "done" and got["plain"]["warnings"] == []
