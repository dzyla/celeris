# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The colour scale in saved pictures of 3D views (web/colourscale.js, run with node): the bar's colours are the renderer's
(volume.js ramp(): its stops, the turbo polynomial, a reversed map, the range's clamping), its ticks and ends, its size
following the picture's, its placement (a free corner, never over the picture's content, else a band below), the viewer's
colouring read as a scale, the inks of the theme (plotstyle tokens), and the view spec's switch (colour_scale)."""
import json
import os
import re
import shutil
import subprocess

import pytest

import volumejs
from celeris import plotstyle, viewspec

WEB = os.path.join(os.path.dirname(plotstyle.__file__), "web")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    # (the data goes in by a file: Node 24 on a hosted macOS runner failed reading a piped stdin with EFAULT)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        dp = os.path.join(d, "data.json")
        with open(dp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        src = ("global.window = {}; require(process.argv[1]); const C = require(process.argv[2]); const V = window.CelerisVolume;"
               "const D = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));"
               f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
        # node itself killed by a signal on a hosted macOS runner (return code -11, no output, the same input passing on
        # a rerun) is not the scale's result: such a run is repeated, up to 3 times; any other failure counts
        for _ in range(3):
            r = subprocess.run([NODE, "-e", src, volumejs.bundle(), os.path.join(WEB, "colourscale.js"), dp],
                               capture_output=True, text=True, timeout=60, encoding="utf-8")
            if r.returncode >= 0:
                break
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _hex(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def test_inks_are_the_theme_tokens():
    src = open(os.path.join(WEB, "colourscale.js"), encoding="utf-8").read()
    for theme in ("dark", "light"):
        m = re.search(theme + r": \{(.*?)\}", src)
        got = dict(re.findall(r"(\w+): '(#[0-9a-f]{6})'", m.group(1)))
        assert got == {k: plotstyle._TOKENS[theme][k] for k in ("ink", "ink2", "surface", "line")}


@needs_node
def test_bar_colours_are_the_shaders():
    # rdylbu: the shader's constants (volume.js rdylbu(), parsed from RAMP_GLSL) at its seven stops
    got = run("""const g = V.RAMP_GLSL.slice(V.RAMP_GLSL.indexOf('vec3 rdylbu'));
                 const cs = [...g.matchAll(/c(\\d) = vec3\\(([^)]*)\\)/g)].slice(0, 7).map(m => m[2].split(',').map(x => Math.round(255 * +x)));
                 const it = C.item({range: [0, 6], cmap: 'rdylbu'});
                 return {glsl: cs, bar: [0, 1, 2, 3, 4, 5, 6].map(v => C.colourOf(it, v))};""")
    for a, b in zip(got["glsl"], got["bar"]):
        assert max(abs(x - y) for x, y in zip(a, b)) <= 1
    # turbo: the polynomial (the shader's) - RAMPS.turbo samples it at i / 8; reversed (cmap + 32: name_r) runs back
    t = run("""const it = C.item({range: [2, 10], cmap: 'turbo'}), r = C.item({range: [2, 10], cmap: 'turbo_r'});
               return {bar: [0, 1, 2, 3, 4, 5, 6, 7, 8].map(i => C.colourOf(it, 2 + i)), rev: [0, 8].map(i => C.colourOf(r, 2 + i)), ramp: V.RAMPS.turbo};""")
    assert t["bar"] == [_hex(h) for h in t["ramp"]]
    assert t["rev"] == [t["bar"][8], t["bar"][0]]
    # the range's ends clamp; a range given high to low runs the colours the other way (the shader's crange)
    c = run("""const it = C.item({range: [3, 8], cmap: 'rdylbu'}), d = C.item({range: [8, 3], cmap: 'rdylbu'});
               return [C.colourOf(it, 1), C.colourOf(it, 3), C.colourOf(it, 20), C.colourOf(it, 8), C.colourOf(d, 3), C.colourOf(d, 8), V.RAMPS.rdylbu];""")
    lo, hi = _hex(c[6][0]), _hex(c[6][-1])
    assert c[0] == c[1] == lo and c[2] == c[3] == hi and c[4] == hi and c[5] == lo
    # a page's own ramp function (the model's score ramp) and plain stops
    s = run("return [C.colourOf(C.item({range: [0, 1], colourAt: t => [255 * t, 0, 0]}), 0.5), C.colourOf(C.item({range: [0, 2], stops: ['#000000', '#ffffff']}), 1)];")
    assert s == [[128, 0, 0], [128, 128, 128]]


@needs_node
def test_ticks_and_labels():
    got = run("""const m = t => 7 * String(t).length;
                 return {t: [C.ticks(2.6, 6.0), C.ticks(0.1, 0.8), C.ticks(-10, 10), C.ticks(5, 5)],
                   lr: C.labels(C.item({range: [2.6, 6.0], cmap: 'rdylbu', decimals: 1, lowPrefix: '≤ '}), 300, m),
                   b: C.labels(C.item({range: [85, 20], stops: ['#000000', '#ffffff'], decimals: 0}), 200, m),
                   nc: C.labels(C.item({range: [0, 1], stops: ['#000000', '#ffffff'], ends: ['N', 'C']}), 200, m),
                   tight: C.labels(C.item({range: [2.6, 6.0], cmap: 'rdylbu', decimals: 1}), 40, m)};""")
    assert got["t"] == [[3, 4, 5], [0.2, 0.4, 0.6], [-5, 0, 5], []]
    lr = got["lr"]
    assert [x["text"] for x in lr] == ["≤ 2.6", "4", "5", "6.0"]          # (3 crowds the low end's label)
    assert lr[0]["x"] == 0 and lr[-1]["x"] == 300 and abs(lr[1]["x"] - (4 - 2.6) / 3.4 * 300) < 1e-9
    # a range high to low (B-factor: high at the left, as the pages' bars): the bar runs range[0] -> range[1]
    assert [x["text"] for x in got["b"]] == ["85", "60", "40", "20"] and got["b"][1]["x"] < got["b"][2]["x"]
    assert [x["text"] for x in got["nc"]] == ["N", "C"]
    assert [x["text"] for x in got["tight"]] == ["2.6", "6.0"]            # no room: the ends only


@needs_node
def test_size_follows_the_picture():
    got = run("""const it = C.item({title: 'Local resolution', unit: 'Å', range: [2.6, 6], cmap: 'rdylbu'});
                 return [C.layout([it], 900, 700), C.layout([it], 3600, 2800), C.layout([it, it], 900, 700), C.layout([it], 200, 150)];""")
    a, b, two, small = got
    assert 12 <= a["u"] <= 16 and abs(b["u"] / a["u"] - 4) < 1e-9          # legible at 1x, the same share at 4x
    assert abs(b["len"] / a["len"] - 4) < 0.02 and abs(b["h"] / a["h"] - 4) < 0.05
    assert a["rows"][0]["title"] == "Local resolution (Å)"
    assert two["h"] > a["h"] and two["rows"][1]["y"] > two["rows"][0]["y"]
    assert small["u"] == 10 and small["len"] <= 0.8 * 200                  # a small picture: still legible


def _picture(w, h, bg=(0, 0, 0, 255), boxes=(), alpha=False):
    """RGBA bytes of a w x h picture: a background and filled rectangles (x0, y0, x1, y1, rgba)."""
    px = [list(bg) for _ in range(w * h)]
    for x0, y0, x1, y1, c in boxes:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[y * w + x] = list(c)
    return [v for p in px for v in p]


@needs_node
def test_placement_never_covers_the_picture():
    W, H = 200, 150
    body = """const box = {w: 60, h: 20, margin: 10};
              return D.map(p => C.place(200, 150, box, {data: p.data, w: 200, h: 150, sx: 1}, p.o));"""
    map_ = (60, 40, 140, 110, (200, 120, 60, 255))
    cases = [
        {"data": _picture(W, H, boxes=[map_]), "o": {}},                                      # a map in the middle
        {"data": _picture(W, H, boxes=[map_, (125, 115, 200, 150, (90, 90, 200, 255))]), "o": {}},   # one corner taken
        {"data": _picture(W, H, boxes=[(x, 0, x + 1, 150, (90, 90, 200, 255)) for x in range(0, 200, 2)]), "o": {}},   # drawn all over
        {"data": _picture(W, H, boxes=[map_]), "o": {"prefer": "top-left"}},
        {"data": _picture(W, H, boxes=[map_]), "o": {"prefer": "bottom-right", "forbid": ["bottom-right"]}},
        {"data": _picture(W, H, bg=(0, 0, 0, 0), boxes=[map_]), "o": {"transparent": True}},
        {"data": _picture(W, H, bg=(0, 0, 0, 0), boxes=[(0, 0, 200, 150, (9, 9, 9, 40))]), "o": {"transparent": True}},
    ]
    # a background gradient (top to bottom, as bgGradient draws it) with a map: its corners are still free
    grad = _picture(W, H, boxes=[map_])
    for y in range(H):
        for x in range(W):
            if not (60 <= x < 140 and 40 <= y < 110):
                i = 4 * (y * W + x)
                grad[i:i + 3] = [y * 200 // H, y * 200 // H, 255 - y * 200 // H]
    cases.append({"data": grad, "o": {"bg": "#0000ff", "bgBottom": "#c8c837"}})
    # the same gradient with faint content (30 levels brighter) filling the bottom-right corner up to the edge
    faint = list(grad)
    for y in range(100, H):
        for x in range(120, W):
            i = 4 * (y * W + x)
            faint[i:i + 3] = [min(255, c + 30) for c in grad[i:i + 3]]
    cases.append({"data": faint, "o": {"bg": "#0000ff", "bgBottom": "#c8c837"}})
    # a map reaching both side edges across the bottom (no row there has a background pixel at its ends): the top
    cases.append({"data": _picture(W, H, boxes=[map_, (0, 100, 200, 150, (200, 120, 60, 255))]), "o": {"bg": "#000000"}})
    # a faint transparent haze (alpha 8) is content too
    cases.append({"data": _picture(W, H, bg=(0, 0, 0, 0), boxes=[(100, 0, 200, 150, (9, 9, 9, 8))]), "o": {"transparent": True}})
    got = run(body, cases)
    assert [g["where"] for g in got] == ["bottom-right", "bottom-left", "band", "top-left", "bottom-left", "bottom-right", "band",
                                         "bottom-right", "bottom-left", "top-right", "bottom-left"]
    assert got[2]["band"] == 20 + 2 * 10 and got[2]["y"] == 150 + 10      # the band below the picture: its height added
    r = got[0]
    assert r["x"] + 60 <= 200 - 10 and r["y"] + 20 <= 150 - 10 and r["share"] == 0


class _Ctx:
    """JS source of a 2D context that records fillRect colours and fillText calls."""
    SRC = """function ctx() { const o = {rects: [], texts: [], fillStyle: '', font: '', textAlign: 'left'};
      return Object.assign(o, {save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fill() {}, rect() {},
        roundRect() {}, strokeRect() {}, fillRect(x, y, w, h) { o.rects.push([x, y, w, h, o.fillStyle]); },
        fillText(t, x, y) { o.texts.push([t, x, y, o.fillStyle, o.textAlign]); }}); }"""


@needs_node
def test_draw_paints_the_renderers_colours():
    got = run(_Ctx.SRC + """
      const it = C.item({title: 'Local resolution', unit: 'Å', range: [2.6, 6.0], cmap: 'turbo', decimals: 1});
      const L = C.layout([it], 900, 700), g = ctx(); C.draw(g, [it], L, {x: 20, y: 30}, {theme: 'light'});
      const cols = g.rects.filter(r => r[2] === 1);
      const want = cols.map((r, i) => C.colourOf(it, 2.6 + (i + 0.5) / L.len * 3.4));
      return {n: cols.length, len: L.len, x0: cols[0][0], pad: L.pad, cols: cols.map(r => r[4]), want: want.map(c => `rgb(${c.join(',')})`),
              texts: g.texts, ink: C.THEMES.light.ink, labels: L.rows[0].labels};""")
    assert got["n"] == got["len"] and got["cols"] == got["want"]
    assert got["x0"] == 20 + got["pad"]
    texts = [t[0] for t in got["texts"]]
    assert texts[0] == "Local resolution (Å)" and texts[1:] == [l["text"] for l in got["labels"]]
    assert all(t[3] == got["ink"] for t in got["texts"])


@needs_node
def test_the_viewers_colouring_as_a_scale():
    got = run("""
      const head = {name: 'j012_map.mrc', color: {lo: 2, hi: 10, min: 3, max: 8, nyquist: 2.8}};
      const v = (o) => ({state: Object.assign({useCol: true, head, crange: [(3 - 2) / 8, (8 - 2) / 8], cmap: 0, multi: null}, o)});
      const pick = s => s && {title: s.title, unit: s.unit, range: s.range, cmap: s.cmap, lowPrefix: s.lowPrefix, decimals: s.decimals};
      const w = v({cmap: 33});
      C.provide(w, 'model', () => ({title: 'Q-score', range: [0.1, 0.8], stops: ['#000000', '#ffffff']}));
      return {lr: pick(C.fromVolume(v({}))), off: C.fromVolume(v({useCol: false})), multi: C.fromVolume(v({multi: {}})),
              regions: C.fromVolume(v({cmap: 8})), field: pick(C.fromVolume({state: {useCol: true, head: {color: {lo: 0, hi: 50, field: 'radial'}}, crange: [0, 1], cmap: 2}}, {title: 'Distance from the centre', unit: 'Å'})),
              all: C.collect(w).map(pick), none: C.collect(v({useCol: false}))};""")
    assert got["lr"] == {"title": "Local resolution", "unit": "Å", "range": [3, 8], "cmap": "rdylbu", "lowPrefix": "≤ ", "decimals": 1}
    assert got["off"] is None and got["multi"] is None and got["regions"] is None and got["none"] == []
    assert got["field"]["cmap"] == "rainbow" and got["field"]["range"] == [0, 50] and got["field"]["lowPrefix"] == ""
    assert [s["title"] for s in got["all"]] == ["Local resolution", "Q-score"] and got["all"][0]["cmap"] == "turbo_r"


def test_spec_switch():
    assert viewspec.normalize({"maps": ["1"]})["colour_scale"] is True
    assert viewspec.normalize({"maps": ["1"], "color_scale": False})["colour_scale"] is False
    with pytest.raises(ValueError, match="colour_scale"):
        viewspec.normalize({"maps": ["1"], "colour_scale": "no"})
    assert "colour_scale" in viewspec.help_text()


def test_every_exporting_page_loads_it():
    for page in ("project.html", "studio.html", "view.html", "placemol.html"):
        src = open(os.path.join(WEB, page), encoding="utf-8").read()
        assert src.index("/web/volume.js") < src.index("/web/colourscale.js"), page   # (the viewer's last file: test_volume_parts)


def test_render_writes_the_scale(tmp_path):
    """render.py (server side, headless Chromium): a map coloured by local resolution gets the scale - in a free corner, or
    a band that makes the PNG taller (info colour_scale says which) - whose bar is the ramp the map is coloured with;
    colour_scale false and a plain map get none."""
    import numpy as np
    from test_render import _chromium, _project
    if not _chromium():
        pytest.skip("needs playwright and its Chromium")
    from PIL import Image
    from celeris import render
    prj, j, _ = _project(tmp_path)
    z = np.mgrid[:48, :48, :48][0].astype(np.float32)
    prj.write_mrc(j.out("localres.mrc"), 3.0 + 3.0 * z / 47, 2.0)          # 3 - 6 A along z
    try:
        info = {}
        # (a picture too small for the scale in a corner - 160 x 120: the band; raster and path traced)
        for name, (w, h), kw in (("corner", (480, 360), {}), ("band", (160, 120), {}), ("traced", (160, 120), {"samples": 2})):
            out = render.render(prj.root, {"maps": [str(j.id)], "localres": True, "background": "white", "camera": {"axis": "z"}},
                                out=str(tmp_path / f"{name}.png"), width=w, height=h, browser="software", info=info, **kw)
            cs = info["colour_scale"]
            im = np.asarray(Image.open(out).convert("RGB")).astype(int)
            assert im.shape == (h + cs["band"], w, 3), (name, cs)
            assert (cs["where"] == "band") == (name != "corner") and cs["theme"] == "light"
            # the bar's middle row: from the finest (blue, rdylbu's low end) to the coarsest (red)
            x0, y = cs["x"] + round(0.75 * cs["u"]), int(cs["y"] + round(0.75 * cs["u"]) + 1.75 * cs["u"])
            row = im[y, x0 + 3:x0 + cs["len"] - 3]
            assert row[0][2] > row[0][0] + 60 and row[-1][0] > row[-1][2] + 60, (name, row[0], row[-1])
            if cs["band"]:
                assert (im[h:].sum(2) == 765).mean() > 0.5                 # the band: white, as the background
        for spec in ({"localres": True, "colour_scale": False}, {"localres": False}):
            render.render(prj.root, dict({"maps": [str(j.id)], "background": "white"}, **spec), out=str(tmp_path / "none.png"),
                          width=240, height=180, browser="software", info=(info := {}))
            assert "colour_scale" not in info and Image.open(tmp_path / "none.png").size == (240, 180)
    finally:
        render.close()


@needs_node
def test_edge_cases():
    """A range at a magnitude where the tick step is lost to rounding ends (no endless loop); a picture narrower than the
    scale gets none; the viewer's shown range narrower than the shader's floor (1e-4) is widened as the shader widens it;
    a constant colouring (both ends equal) has no scale; the preference holds without browser storage."""
    got = run("""
      const head = {color: {lo: 0, hi: 10, min: 0, max: 10}};
      const v = {state: {useCol: true, head, crange: [0.5, 0.5 + 1e-6], cmap: 0, multi: null}};
      window.localStorage = {getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); }};
      const before = C.enabled(); C.setEnabled(false); const after = C.enabled();
      return {ticks: C.ticks(1e17, 1e17 + 16).length, place: C.place(40, 400, {w: 60, h: 20, margin: 4}, null, {}),
              lr: C.fromVolume(v).range, flat: C.usable(C.item({range: [5, 5]})), ok: C.usable(C.item({range: [5, 6]})),
              ends: C.usable(C.item({range: [0, 0], ends: ['N', 'C']})), before, after};""")
    assert got["ticks"] <= 64 and got["place"] is None
    assert got["lr"][0] == pytest.approx(5) and got["lr"][1] - got["lr"][0] == pytest.approx(1e-3)
    assert not got["flat"] and got["ok"] and got["ends"]
    assert got["before"] is True and got["after"] is False


def test_place_molecules_levels_share_one_local_resolution_range():
    """Every level of detail of a Place molecules mesh codes its local resolution against one range (placemol.py), so the
    scale a saved picture gets means the same values whichever level is drawn or traced."""
    import numpy as np
    from celeris import placemol
    V = np.zeros((3, 3), np.float32); T = np.array([[0, 1, 2]], np.uint32); N = np.tile([0, 0, 1], (3, 1)).astype(np.float32)
    m = dict(V=V, T=T, N=N, lr=np.array([3.0, 4.0, 5.0], np.float32), lr_range=[2.5, 6.0], grid=8, level=0.1)
    head = placemol.read_mesh_bytes(placemol.mesh_bytes(m))["head"]
    assert head["lr_range"] == [2.5, 6.0]
    del m["lr_range"]
    assert placemol.read_mesh_bytes(placemol.mesh_bytes(m))["head"]["lr_range"] == [3.0, 5.0]
