# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""States of multi-model files in the Studio (modelval.read_model_states / write_states, studio.py resolve's states,
web/studiostates.js, the morph between states in web/studiomorph.js, the timed `state` command of web/studiomovie.js):
an NMR ensemble opens as one object of N states on one topology - read from mmCIF (pdbx_PDB_model_num) and PDB
(MODEL / ENDMDL), atoms matched by chain, number, name and alternate location; the trace of the shown state and every
state's places sent once; all states overlaid as one trace (chains A, A-s2 ... with chain0 A); the shown state's
analyses and interfaces; the commands (node) and the page (SwiftShader): the row's slider and buttons, state commands
logged, the scene keeping its state, a morph between two states, a timed state command in a movie, split states.
Fixtures: tests/data/studio_states (heavy atoms of the deposited 1D3Z, ubiquitin by NMR: models 1-5 as mmCIF, 1-3 as
PDB)."""
import gzip
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import modelval as mv
from celeris import studio, viewspec

DATA = os.path.join(os.path.dirname(__file__), "data", "studio_states")
NODE = shutil.which("node")
CIF, PDB = os.path.join(DATA, "1d3z_m5.cif.gz"), os.path.join(DATA, "1d3z_m3.pdb.gz")


def _project(tmp_path):
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    d = os.path.join(prj.root, "models")
    os.makedirs(d, exist_ok=True)
    for src, name in ((CIF, "1d3z.cif"), (PDB, "1d3z.pdb")):
        with gzip.open(src, "rb") as fi, open(os.path.join(d, name), "wb") as fo:
            fo.write(fi.read())
    return prj


def test_read_states_cif_and_pdb():
    """Both formats: the first model as read_model reads it, every model's places on its atoms (the same in both
    files), the model numbers; a single-model file has no states."""
    m, st = mv.read_model_states(CIF)
    m0 = mv.read_model(CIF)
    assert len(m) == len(m0) == 602 and np.array_equal(m.xyz, m0.xyz)
    assert st.xyz.shape == (5, 602, 3) and st.ids == ["1", "2", "3", "4", "5"] and st.missing == st.extra == 0
    assert np.allclose(st.xyz[0], m.xyz, atol=1e-6)
    p, sp = mv.read_model_states(PDB)
    assert len(p) == 602 and sp.xyz.shape == (3, 602, 3) and sp.ids == ["1", "2", "3"]
    assert np.allclose(sp.xyz, st.xyz[:3], atol=1e-3)                  # (the same models in both formats)
    # the models differ (an ensemble): CA RMSD between models 1 and 2 over the ordered core 1 - 70
    ca = (m.name == "CA") & np.isin(m.resseq.astype(int), np.arange(1, 71))
    d = np.sqrt(((st.xyz[0][ca] - st.xyz[1][ca]) ** 2).sum(1).mean())
    assert 0.2 < d < 2.0, d
    one, none = mv.read_model_states(os.path.join(os.path.dirname(__file__), "data", "frag_bpti.pdb"))
    assert none is None and len(one) > 100


def test_states_matched_by_atom_and_written_back(tmp_path):
    """A later model missing atoms keeps the first model's places for them (counted), atoms only a later model has are
    left out (counted); write_states -> read_model_states round trip (several candidate models on one topology)."""
    m, st = mv.read_model_states(CIF)
    lines = gzip.open(CIF, "rt").read().split("\n")
    # model 2 without its Lys 6 side chain and with one atom of its own (auth_atom_id QQ)
    tok = lambda ln: ln.split()                                         # noqa: E731
    lys2 = lambda t: len(t) == 21 and t[0] == "ATOM" and t[-1] == "2" and t[17] == "LYS" and t[16] == "6" and t[19] not in ("N", "CA", "C", "O")   # noqa: E731
    out = [ln for ln in lines if not lys2(tok(ln))]
    t = tok(next(ln for ln in out if tok(ln)[:1] == ["ATOM"] and tok(ln)[-1] == "2"))
    t[1], t[3], t[19] = "99999", "QQ", "QQ"
    k = max(i for i, ln in enumerate(out) if ln.startswith("ATOM"))
    out.insert(k + 1, " ".join(t))
    p = tmp_path / "m.cif"
    p.write_text("\n".join(out), encoding="utf-8")
    m2, s2 = mv.read_model_states(str(p))
    lys = (m2.resseq == "6") & ~np.isin(m2.name, ("N", "CA", "C", "O"))
    assert s2.missing == int(lys.sum()) and s2.extra == 1
    assert np.allclose(s2.xyz[1][lys], s2.xyz[0][lys]) and not np.allclose(s2.xyz[1][~lys], s2.xyz[0][~lys])
    q = tmp_path / "cands.cif"
    mv.write_states(str(q), m, st.xyz[[0, 2, 4]])
    m3, s3 = mv.read_model_states(str(q))
    assert len(m3) == len(m) and s3.xyz.shape == (3, 602, 3) and s3.ids == ["1", "2", "3"]
    assert np.allclose(s3.xyz, st.xyz[[0, 2, 4]], atol=1e-3)
    with pytest.raises(ValueError):
        mv.write_states(str(q), m, [st.xyz[0][:10]])
    # the Studio's own: a set of coordinate arrays on one topology saved in the project as one object of states
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    rel = studio.states_file(prj, "candidates", m, [st.xyz[0], st.xyz[3]])
    assert rel == "studio/states/candidates.cif" and studio.n_states(os.path.join(prj.root, rel)) == 2
    assert studio.states_file(prj, "candidates", m, [st.xyz[1]]) == "studio/states/candidates_2.cif"     # (never replaces one)
    with pytest.raises(ValueError):
        studio.states_file(prj, "../x", m, [st.xyz[0]])


def test_spec_state_and_morph_states():
    """objects[i].state: 1 dropped, 2 / 'all' kept, others refused; morph.states per model, one object twice only at two
    states."""
    sp = viewspec.normalize({"objects": [{"model": {"path": "models/1d3z.cif"}, "state": 3}, {"model": {"path": "models/1d3z.cif"}, "state": 1},
                                         {"model": {"path": "models/1d3z.cif"}, "state": "all"}]})
    assert sp["objects"][0]["state"] == 3 and "state" not in sp["objects"][1] and sp["objects"][2]["state"] == "all"
    for bad in (0, -1, "two", True, 1.5):
        with pytest.raises(ValueError, match="state"):
            viewspec.normalize({"objects": [{"model": {"path": "m.cif"}, "state": bad}]})
    sp = viewspec.normalize({"objects": [{"model": {"path": "m.cif"}}], "morph": {"models": [0, 0], "states": [1, 5]}})
    assert sp["morph"]["models"] == [0, 0] and sp["morph"]["states"] == [1, 5]
    with pytest.raises(ValueError, match="once"):
        viewspec.normalize({"objects": [{"model": {"path": "m.cif"}}], "morph": {"models": [0, 0]}})
    with pytest.raises(ValueError, match="once"):
        viewspec.normalize({"objects": [{"model": {"path": "m.cif"}}], "morph": {"models": [0, 0], "states": [2, 2]}})
    assert viewspec.normalize(viewspec.normalize({"objects": [{"model": {"path": "m.cif"}, "state": 4}]}))["objects"][0]["state"] == 4


def test_resolve_states(tmp_path):
    """resolve: the object's states (n, shown, ids), the trace at the shown state (= model_trace of that state), every
    state's places in the trace's units; a state past the last clamped and said; all states as one trace (chains A,
    A-s2 ..., chain0 A, bonds per state, residues tagged by state); a transform moves every state."""
    prj = _project(tmp_path)
    cache = os.path.join(prj.root, studio.CACHE)
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/1d3z.cif"}, "state": 3}]}, cache)
    o, T = r["objects"][0], r["trace"]
    assert o["states"]["n"] == 5 and o["states"]["shown"] == 3 and o["states"]["ids"] == ["1", "2", "3", "4", "5"]
    X = np.asarray(r["states"]["0"])
    assert X.shape == (5, 3 * T["n_atoms"]) and np.allclose(X[2], T["xyz"], atol=0.006)
    t3 = studio.model_trace(studio.model_at(os.path.join(prj.root, "models", "1d3z.cif"), 3), r["frame"]["apix"], r["frame"]["origin"], "")
    assert np.allclose(t3["xyz"], T["xyz"], atol=0.006) and t3["residues"]["key"] == T["residues"]["key"]
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/1d3z.pdb"}, "state": 9}]}, cache)
    assert r["objects"][0]["states"]["shown"] == 3 and any("state 9" in w for w in r["warnings"])
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/1d3z.cif"}, "state": "all"}]}, cache)
    T, R = r["trace"], r["trace"]["residues"]
    assert T["n_atoms"] == 5 * 602 and "states" not in r
    assert set(R["chain"]) == {"A", "A-s2", "A-s3", "A-s4", "A-s5"} and set(R["chain0"]) == {"A"} and sorted(set(R["state"])) == [1, 2, 3, 4, 5]
    nb = len(T["bonds"]) // 2
    assert nb % 5 == 0 and len(T["ca"]) == 5 * 76
    xyz = np.asarray(T["xyz"]).reshape(5, 602, 3)
    assert not np.allclose(xyz[0], xyz[1])
    # moved: every state by the object's transform
    tr = [1, 0, 0, 10.0, 0, 1, 0, 0, 0, 0, 1, 0]
    r2 = studio.resolve(prj, {"objects": [{"model": {"path": "models/1d3z.cif"}, "transform": tr}]}, cache)
    r1 = studio.resolve(prj, {"objects": [{"model": {"path": "models/1d3z.cif"}}]}, cache)
    a = np.asarray(r1["states"]["0"]).reshape(5, -1, 3) * r1["frame"]["apix"] + r1["frame"]["origin"]
    b = np.asarray(r2["states"]["0"]).reshape(5, -1, 3) * r2["frame"]["apix"] + r2["frame"]["origin"]
    assert np.allclose(b - a, [10, 0, 0], atol=0.05)


def test_analysis_on_the_shown_state(tmp_path):
    """Hydrogen bonds of the shown state: counts per state from the analysis route equal interfaces' rules on that
    model alone; all states: the page's trace's atom count."""
    from celeris import studio_analysis as sa
    prj = _project(tmp_path)
    counts = []
    for st in (1, 2, 5):
        spec = {"objects": [{"model": {"path": "models/1d3z.cif"}, "state": st}]}
        r = sa.run(prj, {"spec": spec, "n_atoms": 602, "kind": "hbonds", "a": [[0, 602]]})
        counts.append(r["n"])
        S, _ = sa.scene_atoms(prj, spec)
        assert np.allclose(S.A.xyz[:5], studio.model_at(os.path.join(prj.root, "models", "1d3z.cif"), st).xyz[~np.isin(studio.read_model(os.path.join(prj.root, "models", "1d3z.cif")).element, ("H", "D"))][:5])
    assert len(set(counts)) > 1, counts                      # (the models differ: so do their H-bonds)
    S, _ = sa.scene_atoms(prj, {"objects": [{"model": {"path": "models/1d3z.cif"}, "state": "all"}]})
    assert S.n == 5 * 602


def _node(body, data=None):
    web = os.path.join(os.path.dirname(studio.__file__), "web")
    src = ("const C = require(process.argv[1]), ST = require(process.argv[2]), M = require(process.argv[3]), MV = require(process.argv[4]);\n"
           "ST.register(C, null, MV);\n"
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"(async () => {{ const out = await (async () => {{ {body} }})(); process.stdout.write(JSON.stringify(out)); }})();")
    r = subprocess.run([NODE, "-e", src, os.path.join(web, "studiocmd.js"), os.path.join(web, "studiostates.js"),
                        os.path.join(web, "studiomorph.js"), os.path.join(web, "studiomovie.js")],
                       input=json.dumps(data or {}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


CTX = """
const sp = {objects: [{type: 'model', style: 'cartoon', color_by: 'chain', visible: true, source: {path: 'models/1d3z.cif'}, name: '1D3Z'},
  {type: 'model', style: 'cartoon', color_by: 'chain', visible: true, source: {path: 'models/x.cif'}, name: 'x'}], reps: []};
const INFO = {0: {n: 5, ids: ['1', '2', '3', '4', '5'], shown: 1, missing: 0}};
const ctx = {spec: () => JSON.parse(JSON.stringify(sp)), objects: () => sp.objects.map((o, i) => ({type: o.type, name: o.name})), noLive: true,
  change: async (fn, what) => { const n = JSON.parse(JSON.stringify(sp)); const m = fn(n); for (const k of Object.keys(sp)) if (!(k in n)) delete sp[k]; Object.assign(sp, n); return m || what; },
  statesOf: () => INFO, cartoonDefaults: () => ({}), say: l => said.push(l), maxObjects: 8};
const said = [];
const run = async l => { try { return [l, 'ok', await C.run(l, ctx)]; } catch (e) { return [l, 'err', e.message]; } };
"""


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_state_commands_set_the_spec():
    """state k / next / prev / first / last / all (thin trace by the style command) / a-b / play refused without
    states; split states; the timed form parsed for movies; morph #1.1 #1.5."""
    got = _node(CTX + """
      const out = [], specs = [];
      for (const l of ['state #1 3', 'state #1 next', 'state #1 next', 'state #1 next', 'state next', 'state #1 prev', 'state #1 first', 'state #1 last',
                       'state #1 6', 'state #2 2', 'state #1 all', 'state #1', 'state #1 1', 'state #1 2-4', 'state #1 3 4', 'state #1 sideways']) { out.push(await run(l)); specs.push(JSON.parse(JSON.stringify(sp.objects[0]))); }
      const spl = await run('split states #1 2-4');
      const after = JSON.parse(JSON.stringify(sp.objects));
      const big = await run('split states #1');
      const timed = [ST.parseTimed(['#1', '1-5']), ST.parseTimed(['#1', '5-1', 'frames', '20', 'rate', 'sinusoidal']), ST.parseTimed(['#1', '3']), MV.parse('state #1 1-5 frames 8')];
      const steps = [1, 2, 4, 8].map(k => ST.stateAt(timed[3], k));
      const morph = MV.morphArgs(['#1.1', '#1.5', 'frames', '0']);
      let bad = ''; try { MV.morphArgs(['#1.0', '#1.5']); } catch (e) { bad = e.message; }
      return {out, specs, spl, after, big, timed: timed.slice(0, 3), steps, morph: morph.recipe, bad, said};""")
    out = {l: (s, m) for l, s, m in got["out"]}
    seq = [s.get("state", 1) for s in got["specs"]]
    assert seq[:8] == [3, 4, 5, 1, 2, 1, 1, 5], seq                  # (next wraps; 'state next' alone: every model with states)
    assert out["state #1 6"][0] == "err" and "1 - 5" in out["state #1 6"][1]
    assert out["state #2 2"][0] == "err" and "one state" in out["state #2 2"][1]
    assert got["specs"][10]["state"] == "all" and got["specs"][10]["cartoon"] == {"style": "tube", "radius": 0.3}
    assert got["said"][-2:] == ["state #1 all thin false", "style #1 trace"]
    assert out["state #1"][1] == "#1: all 5 states"
    assert "state" not in got["specs"][12] and got["specs"][13]["state"] == 4              # (2-4 without a movie: to its end)
    assert out["state #1 3 4"][0] == "err" and out["state #1 sideways"][0] == "err"
    names = [o["name"] for o in got["after"]]
    assert got["spl"][1] == "ok" and names[2:] == ["1D3Z state 2", "1D3Z state 3", "1D3Z state 4"], names
    assert [o.get("state") for o in got["after"][2:]] == [2, 3, 4] and got["after"][0]["visible"] is False
    assert got["big"][1] == "err" and "more than the 8" in got["big"][2]
    assert got["timed"][0] == {"spec": "#1", "from": 1, "to": 5, "frames": 4, "rate": "linear"} and got["timed"][1]["frames"] == 20 and got["timed"][2] is None
    assert got["steps"] == [2, 2, 3, 5]                                 # (8 frames over 4 steps: a state every second frame)
    assert got["morph"]["models"] == [0, 0] and got["morph"]["states"] == [1, 5] and "count from 1" in got["bad"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_morph_between_states(tmp_path):
    """morph #1.1 #1.5 on the resolved trace: position 0 = state 1's places, 1 = state 5's (align false: exactly, the
    symmetric twins named as the nearer; align true: superposed on state 1 by its core), the same atoms (no extras,
    nothing hidden), bonds kept along the corkscrew path."""
    prj = _project(tmp_path)
    r = studio.resolve(prj, {"objects": [{"model": {"path": "models/1d3z.cif"}}]}, os.path.join(prj.root, studio.CACHE))
    got = _node("""
      const T = D.r.trace, R = D.r.ranges, S = D.r.states['0'];
      const sx = (k, s) => S[s - 1];
      const out = {};
      for (const align of [false, true]) {
        const p = M.plan(T, R, [0, 0], {states: [1, 5], stateXyz: sx, align});
        const a = M.coords(p, 0), b = M.coords(p, 1), h = M.coords(p, 0.5);
        // (state 5's places: each atom on one of its residue's - symmetric twins, Asp OD1 / OD2, take the nearer name)
        const byRes = new Map(); for (let i = 0; i < T.n_atoms; i++) { const q = T.res[i]; if (!byRes.has(q)) byRes.set(q, []); byRes.get(q).push(i); }
        const near = (X, Y, i) => Math.min(...byRes.get(T.res[i]).map(j => Math.hypot(X[3 * i] - Y[3 * j], X[3 * i + 1] - Y[3 * j + 1], X[3 * i + 2] - Y[3 * j + 2])));
        const d0 = Math.max(...Array.from(a.xyz, (v, i) => Math.abs(v - S[0][i])));
        let d1 = 0; for (let i = 0; i < T.n_atoms; i++) d1 = Math.max(d1, near(b.xyz, S[4], i));
        const st = M.stats(p, T.bonds, 10);
        out[align] = {d0, d1, extras: p.extras.flat().length, hidden: Array.from(h.alpha).filter(x => x < 0.999).length, worst: st.worst, mean: st.mean};
      }
      let err = ''; try { M.plan(T, R, [0, 0], {states: [2, 2], stateXyz: sx}); } catch (e) { err = e.message; }
      return {out, err};""", {"r": {"trace": r["trace"], "ranges": r["ranges"], "states": r["states"]}})
    a, b = got["out"]["false"], got["out"]["true"]
    assert a["d0"] < 1e-6 and a["d1"] < 1e-6 and a["extras"] == 0 and a["hidden"] == 0, a
    assert b["d0"] < 1e-6 and b["extras"] == 0
    assert a["worst"] < 0.05 and a["mean"] < 0.005, a                   # (bond lengths along the path: relative change)
    assert "once" in got["err"]


LOG = "() => [...document.querySelectorAll('#cmdlog .in, #cmdlog .tr')].map(d => d.textContent.replace(/^[›→] /, ''))"


def _chromium_ok():
    from test_studio import _chromium
    return _chromium()


@pytest.mark.skipif(NODE is None or not _chromium_ok(), reason="needs playwright and its Chromium")
def test_states_in_a_browser(tmp_path):
    """The Studio page with SwiftShader on 1D3Z models 1-5: the row's ▶ and slider run state commands (logged) and the
    atoms take that state's places; hydrogen bonds of the shown state; all states (one trace of 5 x 602 atoms, a thin
    trace by the style command) and back in one undo; a morph between states; a timed state command recorded in a movie
    and played to its last frame; split states; the log replayed on a second page gives the same spec."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris import studio_analysis as sa
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    port = sock.getsockname()[1]
    idle = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"
    spec = "() => window.celerisStudio.spec()"
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    # the drawn atoms against state k's places (the trace's units)
    at_state = """(k) => { const sc = window.celerisStudio.scene, X = sc.model.trace.xyz, S = sc.resolved.states['0'][k - 1];
      let d = 0; for (let i = 0; i < S.length; i++) d = Math.max(d, Math.abs(X[i] - S[i])); return d; }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 800})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))

            def settle(fn=idle):
                pg.wait_for_timeout(150)
                pg.wait_for_function(fn, timeout=120000)
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/1d3z.cif")
            settle()
            start = pg.evaluate(spec)
            assert pg.evaluate("() => document.querySelector('#objs .stbar .stn').textContent") == "1 / 5"
            assert pg.evaluate(at_state, 1) < 1e-3
            pg.click('[data-stn="0"]')
            settle("() => !window.celerisStudio.busy && window.celerisStudio.spec().objects[0].state === 2")
            assert pg.evaluate(at_state, 2) < 1e-3 and pg.evaluate(at_state, 1) > 0.1
            pg.eval_on_selector('[data-sts="0"]', "el => { el.value = '4'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }")
            settle("() => !window.celerisStudio.busy && window.celerisStudio.spec().objects[0].state === 4")
            pg.wait_for_timeout(300)
            assert pg.evaluate(at_state, 4) < 1e-3
            assert pg.evaluate("() => document.querySelector('#objs .stbar .stn').textContent") == "4 / 5"
            log = pg.evaluate(LOG)
            assert log[-2:] == ["state #1 next", "state #1 4"], log
            # hydrogen bonds of the shown state: the server's count for that state
            want = {k: sa.run(prj, {"spec": {"objects": [{"model": {"path": "models/1d3z.cif"}, "state": k}]}, "n_atoms": 602,
                                    "kind": "hbonds", "a": [[0, 602]]}) for k in (2, 4)}
            r4 = pg.evaluate(cmd, "hbonds #1")
            assert not r4.startswith("ERROR"), r4
            pg.evaluate(cmd, "state #1 2")
            settle()
            r2 = pg.evaluate(cmd, "hbonds #1")
            n4, n2 = (sum(x["kind"] == "hbond" for x in want[k]["pairs"]) for k in (4, 2))
            assert n4 != n2 and f"{n4} hydrogen bonds" in r4 and f"{n2} hydrogen bonds" in r2, (r4, r2, n4, n2)
            # all states overlaid (a thin trace), one undo step back
            before = pg.evaluate(spec)
            r = pg.evaluate(cmd, "state #1 all")
            settle("() => !window.celerisStudio.busy && window.celerisStudio.scene.model.trace.n_atoms === 3010")
            o = pg.evaluate(spec)["objects"][0]
            assert o["state"] == "all" and o["cartoon"] == {"style": "tube", "radius": 0.3}, (r, o)
            assert pg.evaluate(LOG)[-3:] == ["state #1 all", "state #1 all thin false", "style #1 trace"]
            pg.evaluate(cmd, "undo")
            settle("() => !window.celerisStudio.busy && window.celerisStudio.scene.model.trace.n_atoms === 602")
            strip = lambda s: {k: v for k, v in s.items() if k not in ("camera",)}      # noqa: E731
            assert strip(pg.evaluate(spec)) == strip(before)
            pg.wait_for_timeout(300)
            assert pg.evaluate(at_state, 2) < 1e-3
            # a morph between two states
            r = pg.evaluate(cmd, "morph #1.1 #1.5 frames 0")
            assert not r.startswith("ERROR") and "#1.1 → #1.5" in r, r
            pg.evaluate(cmd, "morph position 0")
            pg.wait_for_timeout(300)
            assert pg.evaluate(at_state, 1) < 1e-3
            assert pg.evaluate(cmd, "morph off") == "morph off"
            settle()
            pg.wait_for_timeout(300)
            assert pg.evaluate(at_state, 2) < 1e-3                  # (the state shown again)
            # a timed state command in a movie: to state 5 at its last frame
            for line in ("movie record", "state #1 1-5 frames 8", "movie stop"):
                r = pg.evaluate(cmd, line)
                assert not r.startswith("ERROR"), (line, r)
            settle()
            assert pg.evaluate("() => window.CelerisStudioMovie.state.script") == ["state #1 1-5 frames 8"]
            r = pg.evaluate(cmd, "movie frame 8")
            settle()
            assert pg.evaluate(spec)["objects"][0]["state"] == 5, r
            # split states: two objects of their own
            r = pg.evaluate(cmd, "split states #1 1-2")
            settle("() => !window.celerisStudio.busy && window.celerisStudio.spec().objects.length === 3 && window.celerisStudio.scene.resolved.objects.length === 3")
            objs = pg.evaluate(spec)["objects"]
            assert [x.get("state", 1) for x in objs[1:]] == [1, 2] and objs[0]["visible"] is False, objs
            # play: the states in turn (no undo step a frame), stopped where it is; one undo to the state before it
            pg.evaluate(cmd, "state #1 3")
            settle()
            r = pg.evaluate(cmd, "state #1 play fps 20")
            assert "playing" in r, r
            assert pg.evaluate("() => document.querySelector('[data-stl=\"0\"]').getAttribute('aria-pressed')") == "true"
            pg.wait_for_function("() => window.celerisStudio.spec().objects[0].state !== 3", timeout=20000)
            pg.wait_for_timeout(400)
            assert pg.evaluate(cmd, "state stop") == "state play stopped"
            settle()
            s1 = pg.evaluate(spec)["objects"][0].get("state", 1)
            pg.wait_for_timeout(300)
            assert pg.evaluate(spec)["objects"][0].get("state", 1) == s1 and pg.evaluate(at_state, s1) < 1e-3
            pg.evaluate(cmd, "undo")
            settle()
            assert pg.evaluate(spec)["objects"][0]["state"] == 3
            assert not errs, errs
            # replayed on a second page from the same start: the same spec (the state lines)
            lines = ["state #1 3", "state #1 next", "state #1 all", "state #1 2"]
            for line in lines:
                assert not pg.evaluate(cmd, line).startswith("ERROR")
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", start)
            settle()
            for line in lines:
                assert not pg.evaluate(cmd, line).startswith("ERROR"), line
            settle()
            got1 = pg.evaluate(spec)
            pg2 = b.new_page(viewport={"width": 1200, "height": 800})
            pg2.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/1d3z.cif")
            pg2.wait_for_function(idle, timeout=120000)
            for line in lines:
                assert not pg2.evaluate(cmd, line).startswith("ERROR"), line
            pg2.wait_for_timeout(150)
            pg2.wait_for_function(idle, timeout=120000)
            assert strip(pg2.evaluate(spec)) == strip(got1)
            assert pg2.evaluate("() => document.querySelector('#objs .stbar .stn').textContent") == "2 / 5"
            pg2.close()
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def test_pdb_models_unnumbered_or_first_without_record(tmp_path):
    """MODEL records without a number, and a file whose first model has no MODEL record: three states either way."""
    src = gzip.open(PDB, "rt").read().split("\n")
    first = next(i for i, ln in enumerate(src) if ln.startswith("MODEL"))
    want = mv.read_model_states(PDB)[1].xyz
    for name, lines in (("a.pdb", ["MODEL" if ln.startswith("MODEL") else ln for ln in src]), ("b.pdb", src[:first] + src[first + 1:])):
        p = tmp_path / name
        p.write_text("\n".join(lines), encoding="utf-8")
        m, st = mv.read_model_states(str(p))
        assert len(m) == 602 and st.ids == ["1", "2", "3"] and np.allclose(st.xyz, want), name
