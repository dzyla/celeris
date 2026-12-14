# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Studio defects, each with the case that showed it (docs/studio.md).

Node runs the page's modules where the defect is in the browser; the Python ones call the server's functions.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")


def node(js: str) -> dict:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, cwd=os.path.abspath(WEB), timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ browser

def test_fit_result_follows_its_model_and_cancel_ends_the_command():
    """A local fit's result goes to the model it was started on (closed: nothing moves), and fitmap cancel ends the
    fitmap command that started the fit instead of leaving it pending."""
    r = node(r"""
      const F = require('./studiofit.js'), C = require('./studiocmd.js');
      F.register(C);
      const mk = () => ({objects: [{type: 'model', source: 'a.pdb'}, {type: 'model', source: 'b.pdb'}, {type: 'map', source: 'm.mrc'}], reps: [], graphics: {}});
      let sp = mk(), state = 'running', cancelled = 0;
      const T = [1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0];
      const P = {S: {}, vp: null, spec: () => JSON.parse(JSON.stringify(sp)),
        resolved: () => ({objects: sp.objects.map(o => ({path: o.source}))}),
        change: async fn => { const n = JSON.parse(JSON.stringify(sp)); const m = fn(n); sp = n; return m; },
        api: async (url, body) => {
          if (url.endsWith('/fit')) return {id: 'x'};
          if (url.includes('/fit/cancel')) { cancelled++; return {}; }
          if (url.includes('/fit/status')) return state === 'running' ? {state: 'running', stage: 'fit'} :
            {state: 'finished', result: {transform: T, cc: 0.9, mean_value: 1, shift_a: 5, rotation_deg: 0, seconds: 1, device: 'cpu'}};
          throw new Error(url);
        }};
      F.mount(P);
      const ctx = {spec: P.spec, objects: () => sp.objects.map(o => ({type: o.type})), change: P.change};
      const wait = ms => new Promise(ok => setTimeout(ok, ms));
      const out = {};
      (async () => {
        // 1. #2 fitted; #1 closed while it runs: the result goes to the model now #1 (the same file)
        let p = C.run('fitmap #2 in #3', ctx).then(m => 'ok ' + m, e => 'ERROR ' + e.message);
        await wait(350); sp.objects.splice(0, 1); state = 'done';
        out.moved = await p; out.t = sp.objects.map(o => o.transform || null);
        // 2. the fitted model closed: nothing moves, the command says so
        sp = mk(); state = 'running';
        p = C.run('fitmap #2 in #3', ctx).then(m => 'ok ' + m, e => 'ERROR ' + e.message);
        await wait(350); sp.objects.splice(1, 1); state = 'done';
        out.closed = await p; out.t2 = sp.objects.map(o => o.transform || null);
        // 3. cancel: both commands end
        sp = mk(); state = 'running';
        p = C.run('fitmap #1 in #3', ctx).then(m => 'ok ' + m, e => 'ERROR ' + e.message);
        await wait(350);
        out.cancel = await C.run('fitmap cancel', ctx);
        out.first = await Promise.race([p, wait(3000).then(() => 'still pending')]);
        out.cancelled = cancelled; out.t3 = sp.objects.map(o => o.transform || null);
        console.log(JSON.stringify(out));
      })();""")
    assert r["moved"].startswith("ok #1 fitted"), r
    assert r["t"][0] == [1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0] and r["t"][1] is None
    assert r["closed"].startswith("ERROR") and "closed" in r["closed"] and r["t2"] == [None, None]
    assert r["cancel"] == "fit cancelled" and r["first"] == "ok fit cancelled" and r["cancelled"] == 1 and r["t3"] == [None, None, None]


def _cmd(lines, setup=""):
    """Lines through studiocmd.js with test_studiocmd's stand-in page; -> [[ok | err, message]], the scene after."""
    from test_studiocmd import CTX
    js = CTX + f"""
      (async () => {{ const sp = scene(), calls = []; const c = ctxOf(sp, calls); {setup}
        const out = [];
        for (const l of {json.dumps(lines)}) {{ try {{ out.push(['ok', await C.run(l, c)]); }} catch (e) {{ out.push(['err', e.message]); }} }}
        console.log(JSON.stringify({{out, sp}})); }})();"""
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    r = subprocess.run(["node", "-e", js, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js")],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_show_all_after_hide_all_and_colour_by_clears_a_zone():
    """show all brings back every object hide all hid (the map too) and adds no atoms layer; a new map colouring
    (volume #N colorBy ...) colours by every model's atoms - the panel's emptied Atoms of field - not the old zone;
    color #rrggbb with the selection left out is a colour, not an atom specification."""
    r = _cmd(["hide all", "show all", "volume #3 colorBy model", "color #ff0000"],
             setup="sp.objects[2].color_by = 'model'; sp.objects[2].model_select = '#1/A';")
    assert all(x[0] == "ok" for x in r["out"]), r["out"]
    assert [o["visible"] for o in r["sp"]["objects"]] == [True, True, True, True]
    assert not any(x.get("atoms") for x in r["sp"]["reps"]), r["sp"]["reps"]
    assert r["sp"]["objects"][2]["color_by"] == "model" and "model_select" not in r["sp"]["objects"][2]


def test_dots_give_a_ligand_its_centre_beside_c_alphas():
    """Dots at a selection of protein residues and a ligand: a C-alpha per protein residue and the ligand's centre (the
    centre is used only for residues without a C-alpha; before, a mixed selection dropped the ligand)."""
    from test_studiogeom import TRACE, node as geom
    got = geom(TRACE + """
      const rl = R.key.length; R.key.push('B:11'); R.chain0.push('B'); R.num.push('11'); R.name.push('ATP'); R.obj.push(0);
      atom([30, 0, 0], rl, 'C1'); atom([32, 0, 0], rl, 'C2'); T.n_atoms = name.length;
      const got = A.resolve([{id: 'd', kind: 'dots', select: 'B:10-11'}], env);
      return got.byId.get('d').points;""")
    assert len(got) == 2
    assert np.allclose(got[0], [20, 10 + 3.8 * 9, 5]) and np.allclose(got[1], [31, 0, 0])


def test_residue_numbers_with_insertion_codes():
    """A:100A is that residue alone; A:100 is 100 and its insertions; a range takes its ends as given."""
    from test_studio import _studio_js
    got = _studio_js("""
      const nums = ['99', '100', '100A', '100B', '101', '102'], pick = (...a) => nums.filter(SS.numRange(...a));
      return {one: pick('100', 'A'), plain: pick('100', ''), range: pick('100', 'A', '101', ''), back: pick('101', '', '100', 'B'), neg: pick('-5', '')};""")
    assert got["one"] == ["100A"] and got["plain"] == ["100", "100A", "100B"]
    assert got["range"] == ["100A", "100B", "101"] and got["back"] == ["100B", "101"] and got["neg"] == []


def test_morph_method_keeps_the_recipe():
    """The Movie panel's method menu sets up the same morph - chains, states, align, maps - with the other method."""
    r = node("""
      const M = require('./studiomovie.js');
      console.log(JSON.stringify({line: M.morphLine({models: [0, 1], states: [null, 3], chains: [['A'], ['A', 'B']], method: 'corkscrew',
        align: false, same: true, core: 0.4, maps: [2, 3], position: 0.5}, 'linear'),
        back: M.morphArgs(M.morphLine({models: [0, 1], chains: [['A'], null], method: 'corkscrew', align: false}, 'linear').split(' ').slice(1))}));""")
    assert r["line"] == "morph #1/A #2.3/A,B method linear same true core 0.4 align false maps #3,#4 frames 0"
    assert r["back"]["recipe"] == {"models": [0, 1], "method": "linear", "chains": [["A"], None], "align": False} and r["back"]["frames"] == 0


# ------------------------------------------------------------------ server

def test_protein_identity_counts_asparagine():
    """N is asparagine in a protein (counted) and any base in a nucleic acid (not counted)."""
    from celeris.studio_seq import _identity
    assert _identity("NNAL", "NNAL", np.arange(4))[0] == 1.0
    assert _identity("NNAG", "NNAG", np.arange(4), nucleic=True)[0] == 0.5


def test_sequence_chains_per_model():
    """sequence align #1/A #2/B: A of model 1 and B of model 2; plain ids for every model; none named: all."""
    from celeris.studio_seq import chains_for, check_view
    ch = ["#1/A", "#2/B"]
    assert chains_for(ch, 0) == {"A"} and chains_for(ch, 1) == {"B"} and chains_for(ch, 2) is None
    assert chains_for(["C", "#2/B"], 1) == {"B", "C"} and chains_for(["C"], 0) == {"C"} and chains_for(None, 0) is None
    errs = []
    assert check_view({"chains": ch}, 3, errs) == {"chains": ch} and not errs


def test_strong_sharpening_stays_finite():
    """Sharpen B -1000 A^2 at 1 A/voxel: the shown map and the live weights stay finite (the cut frequencies were
    inf x 0 = NaN)."""
    from celeris import gallery, studio_maps
    v = np.random.default_rng(0).normal(size=(16, 16, 16)).astype(np.float32)
    out = gallery.display_filter(v, 1.0, -1000.0)
    assert np.isfinite(out).all() and np.abs(out).max() > 0
    w = studio_maps._filter_weights((16, 16, 16), 1.0, -1000.0, 0.0, 0.0, 1.0)
    assert np.isfinite(w).all()


def test_symmetry_copies_about_the_scene_axis_of_a_moved_model():
    """A model moved 10 A along x, C2 about the map's centre (0, 0, 0): its atom at x = 1 A in the file is at 11 A in
    the scene, and its copy at -11 A (about the scene's axis), not at 9 A (about the file's)."""
    from celeris.studio_symmetry import symmetry_plan
    u = np.array([10.0, 0, 0])
    plan = symmetry_plan([0], "C2", [0, 0, 0], frame=(np.eye(3), u))
    x = np.array([1.0, 0, 0])
    scene = [c["R"] @ x + c["t"] + u for c in plan]
    assert np.allclose(scene[0], [11, 0, 0], atol=1e-4) and np.allclose(scene[1], [-11, 0, 0], atol=1e-4)   # (float32 operators)
    # a turned model: the copy is still the scene's C2 image of the moved atom
    th = np.radians(30)
    M = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    plan = symmetry_plan([0], "C2", [2, 3, 0], frame=(M, u))
    y = M @ x + u
    S = np.diag([-1.0, -1, 1])
    assert np.allclose(M @ (plan[1]["R"] @ x + plan[1]["t"]) + u, S @ (y - [2, 3, 0]) + [2, 3, 0], atol=1e-4)


def test_oversized_expansion_refused_before_it_is_built(tmp_path, monkeypatch):
    """An expansion whose copies would pass the scene's atom limit is refused from its plan (an I expansion of a large
    model was built in full first)."""
    from celeris import studio, studio_symmetry as ss
    p = tmp_path / "two.pdb"
    p.write_text("ATOM      1  CA  ALA A   1      11.000  10.000  10.000  1.00 20.00           C\n"
                 "ATOM      2  CA  ALA A   2      14.800  10.000  10.000  1.00 20.00           C\nEND\n")
    m = studio.read_model(str(p))
    assert ss.planned_atoms(ss.symmetry_plan(m, "I", [0, 0, 0])) == 60 * len(m)
    monkeypatch.setattr(studio, "MAX_ATOMS", 100)
    with pytest.raises(ValueError, match="more than the 100"):
        ss.expanded(str(tmp_path / "cache"), str(p), m, {"symmetry": {"group": "I"}}, [0, 0, 0])


def test_export_trace_is_kept_with_the_scene():
    """export.trace (the panel's Path trace the export) is a scene key: kept when true, left out when false."""
    from celeris import viewspec
    base = {"objects": [{"model": {"path": "models/x.pdb"}}], "version": viewspec.SPEC_VERSION}
    assert viewspec.normalize(dict(base, export={"trace": True, "width": 800}))["export"] == {"trace": True, "width": 800}
    assert "trace" not in viewspec.normalize(dict(base, export={"trace": False}))["export"]
    with pytest.raises(ValueError, match="export.trace"):
        viewspec.normalize(dict(base, export={"trace": "yes"}))


def test_zone_copy_wide_zone_by_tree_equals_the_cube(tmp_path, monkeypatch):
    """Copy within a zone: the k-d tree used for wide zones of many atoms keeps the same voxels as the per-atom cube."""
    from celeris import studio_maps
    from celeris.maputil import read_mrc, write_mrc
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "uploads"), exist_ok=True)
    v = np.random.default_rng(1).normal(size=(40, 36, 32)).astype(np.float32)
    write_mrc(os.path.join(prj.root, "uploads", "m.mrc"), v, 1.5, origin_a=[0.0, 0.0, 0.0])
    atoms = np.random.default_rng(2).uniform(8, 40, size=(30, 3))
    a = studio_maps.zone_copy(prj, "uploads/m.mrc", atoms, 6.0, name="cube")
    monkeypatch.setattr(studio_maps, "ZONE_CUBE_MAX", 0)
    b = studio_maps.zone_copy(prj, "uploads/m.mrc", atoms, 6.0, name="tree")
    assert a["voxels_kept"] == b["voxels_kept"] > 0
    va, _ = read_mrc(os.path.join(prj.root, a["path"]))
    vb, _ = read_mrc(os.path.join(prj.root, b["path"]))
    assert np.array_equal(va, vb)


def test_closing_a_model_renumbers_what_names_later_ones():
    """close #1 with a colour layer and a label on #2/A: they follow that model (now #1/A); a layer of the closed model
    alone goes; a morph through the closed model goes, one through later models is renumbered."""
    r = _cmd(["color #2/A red", "label #2/A:10", "color #1/B blue", "close #1"],
             setup="sp.morph = {models: [1, 0], method: 'linear', position: 0};")
    assert all(x[0] == "ok" for x in r["out"]), r["out"]
    sp = r["sp"]
    assert [e["select"] for e in sp["reps"]] == ["#1/A"] and [e["select"] for e in sp["labels"]] == ["#1/A:10"]
    assert "morph" not in sp
    r = _cmd(["close #1"], setup="sp.objects.splice(2, 0, {type: 'model', style: 'cartoon', visible: true}); sp.morph = {models: [1, 2], method: 'linear', position: 0};")
    assert r["sp"]["morph"]["models"] == [0, 1]


def test_lighting_key_light_is_the_soft_key_light_preset():
    """lighting key-light (the Soft key light preset's word) sets the scene as lighting studio-soft (its older word)."""
    a = _cmd(["lighting key-light"])
    b = _cmd(["lighting studio-soft"])
    assert a["out"][0][0] == "ok" and b["out"][0][0] == "ok", (a["out"], b["out"])
    assert a["sp"] == b["sp"]
    assert a["sp"] != _cmd([])["sp"]


def test_zone_revision_moves_only_when_the_zone_changes():
    """A restyle with the same zone residues and trace keeps the zone's revision (no new texture); other residues, another
    trace or a morph's frame give a new one."""
    from test_studio import _studio_js
    out = _studio_js("""const T = {}, T2 = {}, a = Uint8Array.from([0, 1, 1, 0]), b = Uint8Array.from([0, 1, 0, 1]);
      const s1 = SS.zoneStep(null, a, 'zone', T, false), s2 = SS.zoneStep(s1, Uint8Array.from(a), 'zone', T, false);
      const s3 = SS.zoneStep(s2, b, 'zone', T, false), s4 = SS.zoneStep(s3, b, 'zone', T2, false), s5 = SS.zoneStep(s4, b, 'zone', T2, true);
      const s6 = SS.zoneStep(s5, b, 'surface', T2, false);
      return [s1.rev, s2.rev, s3.rev, s4.rev, s5.rev, s6.rev];""")
    assert out == [1, 1, 2, 3, 4, 5], out
