# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Renamed Studio looks keep their old names (viewspec.py CHOICE_ALIASES / PRESET_ALIASES, studioscene.js PRESET_ALIASES and the
JS tables): a saved scene, a view spec and a command with an old name draw and store the new one; the menus' labels carry
no dates and no history ("before", "first version", "earlier")."""
import json
import os
import re
import shutil
import subprocess

import pytest

from celeris import viewspec
import jsparts
import volumejs

WEB = os.path.join(os.path.dirname(viewspec.__file__), "web")
NODE = shutil.which("node")

PRESETS = {"studio": "soft_outline", "cartoon": "flat_outline", "soft_studio": "satin_grey", "figure": "manuscript_traced"}
OLD = {"look": ("classic", "dim_rim"), "chain_colors": ("classic", "named"), "cartoon_style": ("classic", "flat_band")}


def _scene(**kw):
    return dict({"version": viewspec.SPEC_VERSION, "objects": [{"model": {"path": "models/x.pdb"}}]}, **kw)


@pytest.mark.parametrize("old,new", sorted(PRESETS.items()))
def test_saved_scene_with_an_old_preset_name(old, new):
    """A scene saved with an old preset name reads as the new one, and the result normalises to itself."""
    sp = viewspec.normalize(_scene(render_mode=old))
    assert sp["render_mode"] == new
    assert viewspec.normalize(sp) == sp


def test_view_spec_old_choice_names():
    """look, chain_colors, cartoon_style, a model's cartoon style, graphics rtLights and the raytrace lights / material
    take their old names; the stored value is the new one."""
    src = _scene(render_mode="figure", look="classic", chain_colors="classic", cartoon_style="classic",
                 graphics={"rtLights": "classic"}, raytrace={"lights": "classic", "material": "classic"})
    src["objects"][0]["cartoon"] = {"style": "classic"}
    sp = viewspec.normalize(src)
    for k, (_, new) in OLD.items():
        assert sp[k] == new, (k, sp[k])
    assert sp["objects"][0]["cartoon"]["style"] == "flat_band"
    assert sp["graphics"]["rtLights"] == "key_dome"
    rt = sp["raytrace"]
    assert rt["rtLights"] == "key_dome" and (rt["rtRoughness"], rt["rtReflectivity"]) == (0.55, 0.04)
    assert viewspec.normalize(sp) == sp
    # the new names themselves, and an unknown name still refused
    assert viewspec.normalize(_scene(look="dim_rim", chain_colors="named", cartoon_style="flat_band"))["look"] == "dim_rim"
    with pytest.raises(ValueError):
        viewspec.normalize(_scene(look="vintage"))
    # an old spec (before version 13): its cartoon as it was drawn, under the new name
    assert viewspec.normalize(dict(_scene(), version=12))["cartoon_style"] == "flat_band"


def _node(body, data=None):
    if NODE is None:
        pytest.skip("needs node")
    src = ("global.window = {}; require(process.argv[1]); window.CelerisModelGeom = require(process.argv[2]); "
           "require(process.argv[3]); const V = window.CelerisVolume, G = window.CelerisModelGeom, SS = window.CelerisStudioScene; "
           "const C = require(process.argv[4]), COL = require(process.argv[5]); COL.register(C, null); "
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8')); "
           f"(async () => {{ const out = await (async () => {{ {body} }})(); process.stdout.write(JSON.stringify(out)); }})();")
    files = (os.path.join(WEB, "modelgeom.js"), jsparts.bundle("studioscene.js"), os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "studiocolour.js"))
    r = subprocess.run([NODE, "-e", src, volumejs.bundle(), *files], input=json.dumps(data or {}),
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# a page's command context: the spec changed in place, the Studio's preset names and aliases (studio.js ctx)
CTX = r"""
const clone = x => JSON.parse(JSON.stringify(x));
function ctxOf(sp) {
  return {spec: () => clone(sp), objects: () => sp.objects.map((o, i) => ({type: 'model', name: 'o' + i, style: 'cartoon'})),
    change: async (fn, what) => { const next = clone(sp); const m = fn(next); for (const k of Object.keys(sp)) delete sp[k]; Object.assign(sp, next); return m || what; },
    graphics: s => (s.graphics = s.graphics || {}), effective: s => SS.effective(s), selection: () => '', select: q => q,
    presets: () => SS.presets(true).map(p => p.name), presetAliases: () => SS.PRESET_ALIASES,
    resetLook: s => { s.graphics = {}; s.raytrace = false; for (const k of ['look', 'chain_colors', 'lighting']) delete s[k]; },
    cartoonDefaults: look => G.cartoonOf({style: look})};
}
async function run(line, sp) { const c = ctxOf(sp); try { await C.run(line, c); return ['ok', clone(sp)]; } catch (e) { return ['err', e.message]; } }
"""


def test_old_names_in_commands_and_drawing():
    """graphics preset <old> stores the new name; graphics look / finish / chainColors / rtLights, cartoon style and
    palette take the old words; an old preset name draws as the new one (modeOf / effective), and the JS tables read
    the old names as the new ones."""
    got = _node(CTX + r"""
      const base = () => ({version: 20, objects: [{type: 'model', model: {path: 'x.pdb'}}], reps: [], graphics: {}, render_mode: 'crisp'});
      const out = {presets: {}, words: {}};
      for (const old of Object.keys(D.presets)) {
        const r = await run(`graphics preset ${old}`, base());
        out.presets[old] = r[0] === 'ok' ? r[1].render_mode : r;
      }
      for (const line of ['graphics look classic', 'graphics finish classic', 'graphics chainColors classic', 'graphics rtLights classic',
                          'cartoon style classic', 'palette classic', 'color palette classic']) {
        const r = await run(line, base()); out.words[line] = r[0] === 'ok' ? {look: r[1].look, chain: r[1].chain_colors, g: r[1].graphics,
          cart: r[1].cartoon_style, objCart: (r[1].objects[0].cartoon || {}).style, pal: r[1].objects[0].chain_colors, col: r[1].coloring} : r;
      }
      const eff = n => { const e = SS.effective({render_mode: n, objects: []}); return {g: e.graphics, m: e.material, l: e.look, c: e.chain_colors, s: e.style, bg: e.background}; };
      out.same = Object.entries(D.presets).map(([o, n]) => JSON.stringify(eff(o)) === JSON.stringify(eff(n)));
      out.mode = Object.entries(D.presets).map(([o, n]) => !!SS.modeOf(o) && SS.modeOf(o).label === SS.modeOf(n).label);
      out.key = SS.presetKey('figure');
      out.rt = V.graphicsSettings({rtLights: 'classic'}).rtLights;
      out.rig = [V.rtLightSet({rtLights: 'classic'}, false), V.rtLightSet({rtLights: 'key_dome'}, false)];
      out.cart = [G.cartoonOf({style: 'classic'}).style, G.cartoonOf({style: 'classic'}).thickness === G.CARTOON.thickness];
      out.pal = [COL.PALETTES.classic === COL.PALETTES.named, Object.keys(COL.PALETTES).includes('classic'), COL.palKey('classic')];
      return out;""", {"presets": PRESETS})
    assert got["presets"] == PRESETS, got["presets"]
    w = got["words"]
    assert w["graphics look classic"]["look"] == "dim_rim"
    assert (w["graphics finish classic"]["g"]["rtRoughness"], w["graphics finish classic"]["g"]["rtReflectivity"]) == (0.55, 0.04)
    assert w["graphics chainColors classic"]["chain"] == "named"
    assert w["graphics rtLights classic"]["g"]["rtLights"] == "key_dome"
    assert w["cartoon style classic"]["cart"] == "flat_band", w["cartoon style classic"]
    assert "named" in json.dumps(w["palette classic"]) and "classic" not in json.dumps(w["palette classic"]), w["palette classic"]
    assert "named" in json.dumps(w["color palette classic"]), w["color palette classic"]
    assert all(got["same"]) and all(got["mode"]) and got["key"] == "manuscript_traced"
    assert got["rt"] == "key_dome" and got["rig"][0] == got["rig"][1] and got["rig"][0]["mode"] == 0
    assert got["cart"] == ["flat_band", True]
    assert got["pal"] == [True, False, "named"]


DATED = re.compile(r"\b(19|20)\d\d-\d\d(-\d\d)?\b|\bbefore\b|first version|\bearlier\b|\bclassic\b", re.I)


def test_menu_labels_carry_no_history():
    """Every preset, viewer look, lighting preset, style and palette label (and a preset's description) is free of dates
    and history words; the Studio's menu has the groups Drawn at once / Path traced / Dashboard viewer looks and lists
    no second Crisp."""
    got = _node(r"""
      const P = SS.presets();
      return {presets: P, all: SS.presets(true).map(p => p.name),
        modes: Object.values(V.RENDER_MODES).map(m => [m.label, m.description]),
        lights: Object.values(V.LIGHT_PRESETS).map(m => m.label),
        styles: Object.values(V.STYLES).map(s => [s.label, s.title]),
        lib: COL.LIBRARY.map(x => x.slice(1).join(' '))};""")
    texts = [x for p in got["presets"] for x in (p["label"], p["description"])] + [x for m in got["modes"] for x in m] \
        + got["lights"] + [x for s in got["styles"] for x in s] + got["lib"]
    bad = [t for t in texts if t and DATED.search(t)]
    assert not bad, bad
    assert [g for g in dict.fromkeys(p["group"] for p in got["presets"])] == ["Drawn at once", "Path traced", "Dashboard viewer looks"]
    names = [p["name"] for p in got["presets"]]
    assert names.count("crisp") == 1 and [p for p in got["presets"] if p["name"] == "crisp"][0]["group"] == "Drawn at once"
    assert not set(PRESETS) & set(names) and set(PRESETS.values()) <= set(names)
    assert "crisp" in got["all"]
    # the Graphics panel's option labels (studio.js opt(value, label)) and the 3D viewer's light rig and tone menus
    src = jsparts.source("studio.js")
    rg = src[src.index("const RG = "):src.index("const FINISH = ")]
    labels = re.findall(r"opt\('[^']*', '((?:[^'\\]|\\.)*)'\)", rg)
    assert len(labels) > 40
    bad = [t for t in labels if DATED.search(t)]
    assert not bad, bad
    v3 = open(os.path.join(WEB, "v3tools.js"), encoding="utf-8").read()
    opts = re.findall(r'<select id="v3g-rt(?:Lights|Tone)"[^>]*>(.*?)</select>', v3)
    assert len(opts) == 2 and not [o for o in opts if DATED.search(re.sub(r'value="[^"]*"', "", o))], opts

