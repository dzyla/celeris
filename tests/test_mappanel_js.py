# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model page's Maps panel state (web/mappanel.js, run with node): a new job opens with its map alone as the view
and the target; maps are added up to the limit with colours not used yet; the target and the last map the view holds
are never removed; one surface at a time; the difference map is never the target nor the view; a use_half job takes
only its own half; the editor's record of its target (undo / redo, a reopened session) is followed, adding the map
when no row holds it; draw order is the list from the bottom up; levels convert between sigma and map values; the
browser's state from before the panel converts once; the panel's normalisation agrees with the server's
(modelmaps.panel_clean) on the same input."""
import json
import os
import shutil
import subprocess

import pytest

JS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web", "mappanel.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body):
    r = subprocess.run([NODE, "-e", "const M = require(process.argv[1]);"
                        f"process.stdout.write(JSON.stringify((() => {{ {body} }})()));", JS],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_default_is_the_job_map_alone():
    p = run("return M.defaults();")
    assert p["maps"] == [dict(id="m1", key="job", b=0, visible=True, style="surface", colour="coot", sigma=None, label="")]
    assert p["view"] == p["active"] == p["target_id"] == "m1" and p["sampling"] == 1


def test_add_up_to_the_limit_with_new_colours():
    t = run("""let p = M.defaults(); const ids = [], cols = [];
      for (let k = 0; k < 9; k++) { const x = M.add(p, {key: 'maps/a' + k + '.mrc', b: 20 * k}); if (x.error) { ids.push(x.error); break; } p = x.panel; ids.push(x.id); }
      return {ids, cols: p.maps.map(r => r.colour), styles: p.maps.map(r => r.style), active: p.active, n: p.maps.length};""")
    assert t["n"] == 8 and t["ids"][:7] == [f"m{k}" for k in range(2, 9)] and "8 maps" in t["ids"][7]
    assert len(set(t["cols"])) == 8 and t["styles"] == ["surface"] + ["mesh"] * 7 and t["active"] == "m8"


def test_remove_keeps_the_target_and_one_view_map():
    t = run("""let p = M.defaults(); p = M.add(p, {key: 'x.mrc'}).panel; p = M.add(p, {key: '__diff'}).panel;
      const a = M.remove(p, 'm1').error;                       // the target
      const s = M.setTarget(p, 'm2'); p = s.panel;
      const d = M.setTarget(p, 'm3').error;                    // the difference map
      const r = M.remove(p, 'm1'); p = r.panel;               // the view's map (not the target now): the view moves
      const last = M.remove(p, 'm2').error;                    // the target, and the last map the view can hold
      const diff = M.remove(p, 'm3');
      return {a, d, view: p.view, vc: r.viewChanged, style: p.maps[0].style, last, after: diff.panel.maps.map(x => x.id)};""")
    assert "stays" in t["a"] and "never refined" in t["d"] and t["view"] == "m2" and t["vc"] and t["style"] == "surface"
    assert "stays" in t["last"] and t["after"] == ["m2"]


def test_one_surface_and_the_view():
    t = run("""let p = M.defaults(); p = M.add(p, {key: 'x.mrc'}).panel; p = M.add(p, {key: '__diff'}).panel;
      const x = M.setStyle(p, 'm2', 'surface'); p = x.panel;
      const e = M.setStyle(p, 'm3', 'surface').error, v = M.setView(p, 'm3').error;
      const m = M.setStyle(p, 'm2', 'mesh');
      const w = M.setView(m.panel, 'm1');
      return {load: x.loadView, view: p.view, styles: p.maps.map(r => r.style), e, v, mview: m.panel.view, mload: m.loadView,
              wview: w.panel.view, wstyles: w.panel.maps.map(r => r.style)};""")
    assert t["load"] and t["view"] == "m2" and t["styles"] == ["mesh", "surface", "mesh"] and t["e"] and t["v"]
    assert t["mview"] == "m2" and not t["mload"] and t["wview"] == "m1" and t["wstyles"] == ["mesh", "mesh", "mesh"]


def test_use_half_takes_its_own_half_only():
    t = run("""const p = M.defaults(), o = {workHalf: 1};
      const a = M.add(p, {key: 'Refine3D/map.mrc'}, o).error, b = M.add(p, {key: 'job', b: -40}, o);
      const n = M.normalize({maps: [{id: 'm1', key: 'job'}, {id: 'm2', key: 'x.mrc'}], target_id: 'm2'}, o);
      return {a, bid: b.id, bt: M.setTarget(b.panel, b.id, o).panel.target_id, nt: n.target_id,
              other: M.setTarget(M.add(p, {key: 'x.mrc'}).panel, 'm2', o).error};""")
    assert "half" in t["a"] and t["bid"] == "m2" and t["bt"] == "m2" and t["nt"] is None and "half" in t["other"]


def test_follow_the_editors_target():
    t = run("""let p = M.defaults(); p = M.add(p, {key: 'x.mrc', b: -30}).panel;
      const a = M.followTarget(p, {map: 'x.mrc', b: -30}); const b = M.followTarget(a.panel, {map: 'job', b: 0});
      const c = M.followTarget(b.panel, {map: 'y.mrc', b: 50}, 'y');
      let f = M.defaults(); for (let k = 0; k < 7; k++) f = M.add(f, {key: 'z' + k}).panel;
      const full = M.followTarget(f, {map: 'q.mrc', b: 0});
      return {a: [a.id, a.added], b: [b.id, b.added], c: [c.id, c.added, c.panel.maps[2].key, c.panel.maps[2].b, c.panel.target_id],
              full: [full.error || '', full.panel.target_id], same: M.same({map: 'job', b: 0.4}, {map: 'job', b: 0})};""")
    assert t["a"] == ["m2", False] and t["b"] == ["m1", False] and t["c"] == ["m3", True, "y.mrc", 50, "m3"]
    assert "8 maps" in t["full"][0] and t["full"][1] is None and t["same"]


def test_draw_order_levels_and_wheel():
    t = run("""let p = M.defaults(); p = M.add(p, {key: 'a'}).panel; p = M.add(p, {key: 'b'}).panel;
      p.maps[1].visible = false; p = M.move(p, 'm3', -1);
      return {ids: p.maps.map(r => r.id), order: M.drawOrder(p), up0: M.move(p, 'm1', -1).maps.map(r => r.id),
              L: M.levelOf(1.5, {mean: 0.2, rms: 2}), s: M.sigmaFrom(3.2, {mean: 0.2, rms: 2}), Ld: M.levelOf(null, {rms: 3}),
              w: [M.wheelSigma(1.0, 3), M.wheelSigma(null, -2), M.wheelSigma(49.9, 5)]};""")
    assert t["ids"] == ["m1", "m3", "m2"] and t["order"] == ["m3", "__main"] and t["up0"] == ["m1", "m3", "m2"]
    # (k x sd from zero, as the view's map, the Studio and view specs: a map's mean is not added)
    assert abs(t["L"] - 3.0) < 1e-9 and abs(t["s"] - 1.6) < 1e-9 and t["Ld"] == 3
    assert t["w"] == [1.3, 0.8, 50]


def test_legacy_browser_state_once():
    t = run("""return [M.fromLegacy({key: 'job', b: -40, s: 2, k2: '__self', b2: 60, s2: 1.4}), M.fromLegacy({key: 'job', b: 0}), M.fromLegacy(null)];""")
    a, b, c = t
    assert [r["key"] for r in a["maps"]] == ["job", "job", "job"] and [r["b"] for r in a["maps"]] == [-40, 60, 0]
    assert a["maps"][2]["visible"] is False and a["target_id"] == "m3" and a["sampling"] == 2 and a["maps"][1]["sigma"] == 1.4
    assert b["target_id"] == "m1" and len(b["maps"]) == 1 and c is None


def test_normalize_agrees_with_the_server(tmp_path):
    """The same messy state through mappanel.js normalize and modelmaps.panel_clean (keys allowed as they are)."""
    from celeris import modelmaps
    raw = dict(maps=[dict(id="m1", key="job", b=12.6, style="mesh", colour="coot", sigma="1.25"),
                     dict(id="m1", key="a.mrc", b=999, style="surface", colour="pink", sigma=None, visible=False),
                     dict(id="bad id!", key="__diff", b=40, style="surface", colour="red", sigma=90),
                     dict(id="m9", key="b.mrc", style="surface")],
               view="m9", active="zz", target_id="m3", sampling=2.5, target_pending=True)
    js = run(f"return M.normalize({json.dumps(raw)});")

    class P:                                                   # (keys taken as they are: no files behind them here)
        def job(self, j):
            return j

    class J:
        type, name, data_path = "RefineModel", "001_x", str(tmp_path)

    mp = pytest.MonkeyPatch()
    mp.setattr(modelmaps, "_job", lambda project, job: job)
    mp.setattr(modelmaps, "_panel_key", lambda project, j, key: str(key or "job"))
    mp.setattr(modelmaps, "work_half", lambda project, j: 0)
    try:
        py = modelmaps.panel_clean(P(), J(), raw)
    finally:
        mp.undo()
    py.pop("target_pending")
    for r in py["maps"]:
        r["b"] = int(r["b"])
    assert js["maps"] == py["maps"] and {k: js[k] for k in ("view", "active", "target_id", "sampling")} == \
        {k: py[k] for k in ("view", "active", "target_id", "sampling")}


def test_mesh_cut_at_rest_and_while_moving():
    """The mesh's extraction about the view's centre (meshCut): at rest the contours cut exactly at the map radius (its
    centre, the radius in the file's voxels, stray pieces under DUST_A left out); while the centre moves the cells
    within the radius + margin about the box's centre (the line pass cuts per pixel); Fine = half-voxel grid on the
    file's planes (planes 2); the key changes with the cut, not while the centre moves; centreRests: held still."""
    t = run("""const B = {centre: [40, 41, 42], r: 10, step: 1}, ap = 1.25;
      const rest = M.meshCut(B, {centre: [40.5, 41, 42], rest: true, apix: ap, radius_a: 10, margin_a: 6});
      const rest2 = M.meshCut(B, {centre: [40.6, 41, 42], rest: true, apix: ap, radius_a: 10, margin_a: 6});
      const mov = M.meshCut(B, {centre: [40.5, 41, 42], rest: false, apix: ap, radius_a: 10, margin_a: 6});
      const mov2 = M.meshCut(B, {centre: [44, 41, 42], rest: false, apix: ap, radius_a: 10, margin_a: 6});
      const fine = M.meshCut(B, {fine: true, centre: [40.5, 41, 42], rest: true, apix: ap, radius_a: 10});
      const none = M.meshCut(B, {centre: [40.5, 41, 42], rest: true, apix: ap, radius_a: 0});
      const tiny = M.meshCut(B, {centre: [40.5003, 41, 42], rest: true, apix: ap, radius_a: 10, margin_a: 6});
      const sampled = M.meshCut({centre: [1, 2, 3], r: 8, step: 0.5}, {centre: [1, 2, 3], rest: true, apix: 1, radius_a: 8});
      return {rest, mov, fine, none, sampled, same: rest.key === rest2.key, tiny: tiny.key === rest.key, pad: M.PAD_A, movSame: mov.key === mov2.key, restMov: rest.key === mov.key,
              fineKey: fine.key === rest.key, dust: M.DUST_A,
              r: [M.centreRests(null, [1, 2, 3]), M.centreRests([1, 2, 3], [1, 2, 3.005]), M.centreRests([1, 2, 3], [1, 2, 3.05])]};""")
    assert t["rest"]["opts"] == {"style": "triangles", "step": 1, "planes": 1, "clip": {"centre": [40.5, 41, 42], "radius": 8, "pad": t["pad"] / 1.25, "dust": t["dust"] / 1.25}}
    assert 1.5 <= t["dust"] <= 5 and 0.5 <= t["pad"] <= 3
    assert not t["tiny"]                                   # (any move of the centre at rest cuts again: no stale lines)
    assert t["mov"]["opts"] == {"style": "triangles", "step": 1, "planes": 1, "centre": [40, 41, 42], "radius": 16 / 1.25}
    # (Fine: triangles on the half-voxel grid - the finer triangle mesh, planes 1; the grid style's planes 2 below)
    assert t["fine"]["opts"]["step"] == 0.5 and t["fine"]["opts"]["planes"] == 1 and "clip" in t["fine"]["opts"]
    assert "clip" not in t["none"]["opts"] and t["sampled"]["opts"]["step"] == 0.5 and t["sampled"]["opts"]["planes"] == 1
    assert not t["same"] and t["movSame"] and not t["restMov"] and not t["fineKey"]
    assert t["r"] == [False, True, False]


def test_mesh_cut_styles_and_cells():
    """The style drawn goes into the extraction and its key (a style switched: the lines made again); grid's Fine
    contours the file's planes (planes 2), triangles' Fine is the finer triangle mesh (planes 1), anything but 'grid'
    is triangles. meshCells - what Automatic weighs - is the drawn sphere's (radius + PAD_A) cells of the extraction
    grid: the same at rest and moving, wherever the centre is, 8 x with Fine, finer with a sampled box, 0 at radius 0."""
    t = run("""const B = {centre: [40, 41, 42], r: 10, step: 1}, ap = 1.25, c = [40.5, 41, 42];
      const cut = (o) => M.meshCut(B, Object.assign({centre: c, rest: true, apix: ap, radius_a: 10, margin_a: 6}, o));
      const tri = cut({style: 'triangles'}), grid = cut({style: 'grid'}), def = cut({}), odd = cut({style: 'auto'});
      const ftri = cut({style: 'triangles', fine: true}), fgrid = cut({style: 'grid', fine: true}), mgrid = cut({style: 'grid', rest: false});
      const cells = o => M.meshCells(Object.assign({}, B, o.B || {}), Object.assign({apix: ap, radius_a: 10}, o));
      return {tri: tri.opts.style, grid: grid.opts.style, def: def.opts.style, odd: odd.opts.style, keys: [tri.key === grid.key, tri.key === def.key, grid.key === mgrid.key],
              fplanes: [ftri.opts.planes, fgrid.opts.planes, ftri.opts.step, fgrid.opts.step], mgrid: mgrid.opts,
              cells: [cells({}), cells({fine: true}), cells({B: {step: 0.5}}), cells({radius_a: 0}), cells({B: {centre: [1, 2, 3]}})], pad: M.PAD_A};""")
    assert t["tri"] == "triangles" and t["grid"] == "grid" and t["def"] == "triangles" and t["odd"] == "triangles"
    assert t["keys"] == [False, True, False]
    assert t["fplanes"] == [1, 2, 0.5, 0.5] and t["mgrid"]["style"] == "grid" and t["mgrid"]["planes"] == 1
    c0 = 4 / 3 * 3.141592653589793 * ((10 + t["pad"]) / 1.25) ** 3
    assert abs(t["cells"][0] - c0) < 1e-6 * c0 and abs(t["cells"][1] - 8 * c0) < 1e-5 * c0 and abs(t["cells"][2] - 8 * c0) < 1e-5 * c0
    assert t["cells"][3] == 0 and t["cells"][4] == t["cells"][0]

