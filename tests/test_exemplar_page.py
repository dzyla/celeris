# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar's page (web/exemplar.js on web/modelreport.js and web/modeledit.js): its arithmetic in node (web/exgeom.js:
the deposition targets, the sequence viewer's alignment columns with a gap and an insertion, motifs, the fix queue's
order, the whole-model steps' rule), and the parts the browser checks (scripts/modeledit_check.py,
scripts/model_page_check.py, scripts/dashboard_layout.py --tab exemplar) rely on.

    pytest -q tests/test_exemplar_page.py
"""
import json
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(HERE), "celeris", "web")


def node(code: str):
    js = os.path.join(WEB, "exgeom.js")
    out = subprocess.run(["node", "-e", f"const G = require({json.dumps(js)});\n{code}"], capture_output=True, text=True, check=True, encoding="utf-8")
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@needs_node
def test_checklist_targets():
    """Live numbers over the report's; each target met / not met / not measured, with the Fix filter of its kind."""
    N = dict(bond_rmsd=0.006, angle_rmsd=0.94, clash_score=0.0, rama_outliers_pct=0.56, rama_outliers=14, rotamer_outliers_pct=1.3,
             rotamer_outliers=20, cc_mask=0.81, q=0.48)
    RS = dict(q_expected=0.46, bond_rmsd=0.5, work_minus_free_mean=0.01, work_half=1)
    seq = dict(chains=[dict(identity=1.0, mismatches=[]), dict(identity=0.98, mismatches=[{}, {}])])
    L = node(f"console.log(JSON.stringify(G.checklist({json.dumps(N)}, {json.dumps(RS)}, {json.dumps(dict(sequence=seq, residues=1000, outside=8))})))")
    got = {x["label"].split(" ")[0]: (x["ok"], x.get("kind")) for x in L}
    assert got["Bond"] == (True, "bond") and got["Clashscore"] == (True, "clash")            # the live value wins over RS
    assert "Rama-Z" not in got                                                                # (no Rama-Z measured)
    rz = node("console.log(JSON.stringify(G.checklist({}, {rama_z_whole: -2.6}, {}).concat(G.checklist({}, {rama_z_whole: -2.6}, {model: []}))"
              ".filter(x => x.label.startsWith('Rama-Z')).map(x => [x.ok, x.kind])))")
    assert rz == [[False, "model"], [True, "model"]]           # the report's value, or the fix queue's edited model (nothing out)
    assert got["Ramachandran"] == (False, "rama") and got["Rotamer"] == (False, "rotamer")
    assert got["Map–model"][0] is True and got["Sequence"][0] is False and got["Residues"][0] is True
    assert got["FSC"][0] is True
    none = node("console.log(JSON.stringify(G.checklist({}, {}, {})))")
    assert all(x["ok"] is None for x in none)                                                 # nothing measured: not graded
    # before any edit (no live numbers): the job's rotamer count as for the Ramachandran row
    J = node("console.log(JSON.stringify(G.checklist({}, {rotamer_outliers_pct: 2.1, rotamer_outliers: 7, rama_outliers: 3}, {})))")
    row = next(x for x in J if x["label"].startswith("Rotamer"))
    assert row["v"].endswith("· 7") and row["ok"] is False


@needs_node
def test_alignment_columns_gap_and_insertion():
    """Reference ABCDEFGH; the model has A B (insertion) C, skips D E, then F G H, the H a mismatch."""
    ch = dict(reference_sequence="ABCDEFGH", residues=[dict(one="A", ref_pos=1), dict(one="B", ref_pos=2), dict(one="X", ref_pos=None),
                                                       dict(one="C", ref_pos=3), dict(one="F", ref_pos=6), dict(one="G", ref_pos=7),
                                                       dict(one="K", ref_pos=8)])
    cols = node(f"console.log(JSON.stringify(G.columns({json.dumps(ch)})))")
    assert [c["p"] for c in cols] == [1, 2, None, 3, 4, 5, 6, 7, 8]
    assert [c["x"]["one"] if c["x"] else "-" for c in cols] == ["A", "B", "X", "C", "-", "-", "F", "G", "K"]
    trail = node("console.log(JSON.stringify(G.columns({reference_sequence: 'ABCDE', residues: [{one: 'B', ref_pos: 2}]})))")
    assert [c["p"] for c in trail] == [1, 2, 3, 4, 5] and [bool(c["x"]) for c in trail] == [False, True, False, False, False]
    alone = node("console.log(JSON.stringify(G.columns({residues: [{one: 'A'}, {one: 'B'}]})))")
    assert [c["p"] for c in alone] == [None, None]


@needs_node
def test_motif_order_and_rule():
    assert node("console.log(JSON.stringify([...G.motifHits('AANPLLYKNPAAY', 'NPxxY')]))") == [2, 3, 4, 5, 6, 8, 9, 10, 11, 12]
    assert node("console.log(JSON.stringify([...G.motifHits('AAAA', '')]))") == []
    L = [dict(r=5, q=0.4, kinds=["q"]), dict(r=1, q=0.1, kinds=["q"]), dict(r=3, q=None, kinds=["rama"]), dict(r=2, q=0.1, kinds=["q", "clash"]),
         dict(r=4, q=0.05, kinds=["ramaa"]), dict(r=6, q=0.6, kinds=["cis"])]
    worst = node(f"console.log(JSON.stringify(G.orderQueue({json.dumps(L)}, 'worst').map(e => e.r)))")
    assert worst == [6, 2, 3, 1, 5, 4]           # summed severity (a cis peptide first, a minor kind last), then lowest Q
    assert node(f"console.log(JSON.stringify(G.orderQueue({json.dumps(L)}, 'seq').map(e => e.r)))") == [1, 2, 3, 4, 5, 6]
    gain = dict(open=True, model=dict(change=dict(cc_mask=0.004, q=0.002, rama_outliers=0), after=dict(bond_rmsd=0.008, angle_rmsd=1.1)))
    loss = dict(open=True, model=dict(change=dict(cc_mask=-0.002, q=0.0, rama_outliers=1), after=dict(bond_rmsd=0.008, angle_rmsd=1.1)))
    torn = dict(open=True, model=dict(change=dict(cc_mask=0.01), after=dict(bond_rmsd=0.04, angle_rmsd=1.1)))
    assert node(f"console.log(JSON.stringify([{json.dumps(gain)}, {json.dumps(loss)}, {json.dumps(torn)}, {{open: false}}].map(G.helps)))") == [True, False, False, False]


def test_page_parts():
    """What the browser checks and the dashboard's route rely on."""
    js = open(os.path.join(WEB, "exemplar.js"), encoding="utf-8").read()
    for part in ("Whole model", "Deposition check", "'To fix'", "'Fixed'", "worse", 'id="exhealth"', 'id="exq"', 'id="excard"',
                 'id="exseq"', 'id="exdisp"', 'id="exchips"', "data-exm", "data-exrt", "data-exch", "setMode", "_lastStepMs",
                 "/api/project/modelzone/sequence", "'queue'", "'effect'", "restore_residues", "save_version", "Rigid fit", "Morph", "Refine",
                 "Rotamer", "exemplar-full", "ex-on", "ex-full"):
        assert part in js, part
    dash = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "window.CelerisRoute" in dash and "parseHash" in dash and "route: window.CelerisRoute" in dash
    html = open(os.path.join(WEB, "project.html"), encoding="utf-8").read()
    assert html.index("/web/exgeom.js") < html.index("/web/exemplar.js") and html.index("/web/modeledit.js") < html.index("/web/exemplar.js")
    mr = open(os.path.join(WEB, "modelreport.js"), encoding="utf-8").read()
    for part in ("jobPage", "ex5open", "Open in Exemplar", "EX.mount", "ex.extend", "ex.ramaNow", "ex.viewerReady", "ex.editorReady", "ex.chosen", "ex.stats", "ex.problems", "onRun"):
        assert part in mr, part
    me = open(os.path.join(WEB, "modeledit.js"), encoding="utf-8").read()
    for part in ("c.root", "c.onRun", "rotamerAt", "applied:", "rotamerList", 'id="mzt-swg"', 'id="mzt-swn"', 'id="mzt-swh"',
                 "call('swing'", "z: () => Q('#mzt-swg').click()", "live.swing"):
        assert part in me, part
    from celeris import exemplar
    assert "exemplar-full" in open(exemplar.__file__, encoding="utf-8").read()


def test_mesh_controls_and_defaults():
    """The mesh's controls keep their names and ids (Coot blue first, Mesh lines, Mesh depth cue, Fine mesh, Radius) and
    gain Mesh style (Automatic - the default -, Triangles, Grid contours; kept with the other mesh settings in
    celeris-mr-mesh, given to mapmesh.js setStyle, Automatic naming the grid contours when it draws them, a change making
    the page's lines again at once - modelmap.js _meshRestyle -, the tooltip saying which map views draw grid lines whatever
    the setting); the Display
    panel's defaults are the model view's own (width 1.25 px, depth cue 85 %), the mesh is described in both styles, and
    the line pass fades across the visible slab (the sphere within the slab cuts)."""
    import re
    mr = open(os.path.join(WEB, "modelreport.js"), encoding="utf-8").read()
    for part in ('id="mmw"', 'id="mmq"', 'id="mmf"', 'id="mmc"', 'id="mmrad"', ">Mesh lines<", ">Mesh depth cue<", "Fine mesh (half-voxel sampling)",
                 "['coot', 'Coot blue', [0.38, 0.62, 1.0]]", "celeris-mr-mesh", "_meshFine",
                 'id="mmst"', ">Mesh style<", '<option value="auto">Automatic</option><option value="triangles">Triangles</option><option value="grid">Grid contours</option>',
                 "ms.s = CelerisMapMesh.setStyle(ms.s)", "Q('#mmst').onchange = e => { ms.s = e.target.value; meshApply(); };",
                 "'Automatic (grid contours: large region)'", "st._meshShown", "st._meshRestyle();",
                 "A map view with a cut, local-resolution colours or a mask shell draws contours on the grid planes whatever the setting"):
        assert part in mr, part
    ms = re.search(r"let ms = \{w: ([\d.]+), c: 'coot', q: (\d+), f: false, s: 'auto'\};", mr)
    w = re.search(r'id="mmw" min="0.5" max="3" step="0.25" value="([\d.]+)"><span id="mmwv">([\d.]+) px', mr)
    q = re.search(r'id="mmq" min="0" max="100" step="5" value="(\d+)"><span id="mmqv">(\d+) %', mr)
    assert ms and w and q
    assert float(ms[1]) == float(w[1]) == float(w[2]) == 1.25 and int(ms[2]) == int(q[1]) == int(q[2]) == 85
    mv = open(os.path.join(WEB, "modelview.js"), encoding="utf-8").read()
    lines = re.search(r"lines: \{n: 0, ok: false, coming: false, width: ([\d.]+), cue: ([\d.]+), coot: \[0.38, 0.62, 1.0\]", mv)
    assert lines and float(lines[1]) == 1.25 and float(lines[2]) == 0.85
    assert "triangle edges, or its contours on the grid planes" in mr
    # the view's and the other maps' lines (modelmap.js) and every whole-map mesh (volume.js, modelview.js autoLines,
    # Studio's overlays) are made in the page's style, Automatic by the region's cells (mapmesh.js autoStyle)
    mm = open(os.path.join(WEB, "modelmap.js"), encoding="utf-8").read()
    assert "window.CelerisMapMesh.autoStyle(set, cells)" in mm and "PM.meshCells(" in mm and "style});" in mm and "page._meshShown(" in mm
    # (Automatic by the region's cells alone: no history, no counts, no commit machinery, no stillness)
    pm = open(os.path.join(WEB, "mappanel.js"), encoding="utf-8").read()
    mesh = open(os.path.join(WEB, "mapmesh.js"), encoding="utf-8").read()
    for gone in ("stillness", "QUIET_MS", "restSig", "chooser", "drawer(", "onCommit", ".seen("):
        assert gone not in mm + pm + mesh, gone
    assert "addEventListener" not in mesh and "document" not in mesh.split("No DOM, no GL")[1]     # (no global listeners)
    # (a style change: the page's lines made again in the same task, each buffer tagged with the setting it was made under)
    assert "page._meshRestyle = () =>" in mm and mm.count("{setting: set}") == 3 and "{setting: out.set}" in mm
    vol = open(os.path.join(WEB, "volume.js"), encoding="utf-8").read()
    assert "meshStyleFor(shape)" in vol and "meshLinesOf(st.data, shape, st.iso, cap, why, sty)" in vol and "MLN.set = a.setting" in vol
    assert "V.meshLinesOf(vst.data, vst.head.shape, vst.iso, cap, why, sty)" in mv and "meshFor(st.auto, vst.data, vst.iso, vst.head.shape, a.style, a.setting)" in mv
    sc = open(os.path.join(WEB, "studioscene.js"), encoding="utf-8").read()
    assert "{maxSegments: 3e6, style: sty}" in sc and "MM.autoStyle(set, sh[0] * sh[1] * sh[2])" in sc
    fs = mv[mv.index("const FS_LINE"):mv.index("const FS_AA")]
    assert "min(msph.w, cnear)" in fs and "max(-msph.w, cfar)" in fs and "mix(c0, bg, cue * k)" in fs
    assert "s > cnear || s < cfar" in fs and "distance(vb, msph.xyz) > msph.w" in fs


def test_page_styles_balanced():
    """The page's own CSS (one string in exemplar.js): every block closed. An unclosed @container block swallowed every
    rule after it (the folded job list among them) and nothing failed."""
    js = open(os.path.join(WEB, "exemplar.js"), encoding="utf-8").read()
    i = js.index("const STYLE = `") + len("const STYLE = `")
    css = js[i:js.index("`;", i)]
    depth = 0
    for k, ch in enumerate(css):
        depth += (ch == "{") - (ch == "}")
        assert depth >= 0, css[max(0, k - 80):k + 1]
    assert depth == 0
    for rule in ("body.ex-on .wrap > nav.rail", ".ex-grip", ".ex-spop", "#exresr"):
        assert rule in css, rule



def test_editor_tool_cards_divs_balanced():
    """The Edit tab's Tools and Build cards (modeledit.js, folded in sections): every <div> closed and no </div> left
    over (each section closes its own grid, so a card ending in '</div></div>' closes one too many;
    innerHTML ignores the stray end tags today, a wrapper div would not)."""
    import re
    me = open(os.path.join(WEB, "modeledit.js"), encoding="utf-8").read()
    for start in ('<div class="mr-card mz-tools"><h4>Tools', '<div class="mr-card mz-tools mz-build">'):
        i = me.index(start)
        end = me.index('\n    <div class="mr-card', i + 1)
        depth = 0
        for m in re.finditer(r"<div\b|</div>", me[i:end]):
            depth += 1 if m.group(0) == "<div" else -1
            assert depth >= 0, (start, me[i:end][max(0, m.start() - 120):m.end()])
            if depth == 0:
                assert not me[i:end][m.end():].strip(), (start, "text after the card closed", me[i:end][m.end():][:120])
        assert depth == 0, (start, depth)


def test_water_panel_in_a_browser(tmp_path):
    """Find waters in a real browser (scripts/modeledit_check.py --only waters) on an Exemplar session of a fragment whose
    map has waters its model lacks: the sliders follow a drag without being made again, a site's add keeps the panel
    (the site leaves the list, the next is chosen), the residues in sticks follow the view's centre (a site, a
    middle-drag); "not water" keeps a site out after Find again; Add all N and Remove all N that break a rule are one
    edit each; Check placed's list follows a slider without a request; the Find waters and Blobs panels collapse
    (summary and ◀ ▶ kept) and close. Then (--only chainend) Add residue at both chain ends takes the Sequence box's types,
    an alanine with the reason when the sequence does not match; (--only swing) Swing on the chain's last residues: Shift+Z
    starts placement 1, ▶ the next, Enter keeps it, Ctrl+Z takes it back; (--only clicks) with a zone refining, clicks
    and pulls on residues outside it change nothing and say why, a Ctrl-drag on a zone atom pulls every time (in a row,
    while another request is busy, macOS's right-button Ctrl+click, right after Refine started). Needs python playwright with chromium (CELERIS_PLAYWRIGHT_PYTHON, CELERIS_CHROMIUM as test_model_page)."""
    import sys
    import time
    import urllib.request
    sys.path.insert(0, HERE)
    from test_model_page import _free_port, _playwright
    py = _playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    import numpy as np
    from scipy.spatial import cKDTree
    from celeris import modelval as mv
    from celeris import modelzone as mz
    from celeris.maputil import write_mrc
    from test_modelrefine import APIX, frag, synth
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    g, tree, pts = np.random.default_rng(1), cKDTree(m.xyz), []
    for a in g.permutation(np.flatnonzero(np.isin(m.element.astype(str), ("O", "N")))):
        u = g.normal(size=3)
        p = m.xyz[a] + 2.8 * u / np.linalg.norm(u)
        if tree.query(p)[0] >= 2.7 and all(np.linalg.norm(p - q) > 3.0 for q in pts):
            pts.append(p)
        if len(pts) == 20:
            break
    k = len(pts)
    w = mv.Model(xyz=np.array(pts), element=np.array(["O"] * k), b=np.full(k, 20.0), occ=np.ones(k), name=np.array(["O"] * k),
                 resname=np.array(["HOH"] * k), chain=np.array(["A"] * k), resseq=np.array([str(900 + i) for i in range(k)]),
                 het=np.ones(k, bool))
    v, o = synth(mz.cat_models([m, w]))
    write_mrc(str(tmp_path / "map.mrc"), v, APIX)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    mv.write_cif(str(tmp_path / "frag.cif"), y)
    port = _free_port()
    repo = os.path.dirname(HERE)
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off", CELERIS_ACCEPT_LICENSE="1",
               CELERIS_CONFIG_DIR=str(tmp_path / "config"), PYTHONPATH=repo + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "exemplar.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.exemplar", str(tmp_path / "map.mrc"), str(tmp_path / "frag.cif"), "-r", "3",
                            "--port", str(port), "--no-browser", "--dir", str(tmp_path / "sessions")],
                           cwd=str(tmp_path), env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                if srv.poll() is not None:
                    break
                time.sleep(0.5)
        else:
            pytest.fail("Exemplar did not start: " + open(tmp_path / "exemplar.log", encoding="utf-8").read()[-2000:])
        for only in ("waters", "chainend", "swing", "numbers", "clicks"):
            cmd = [py, os.path.join(repo, "scripts", "modeledit_check.py"), "--url", url, "--job", "002", "--browsers", "chromium", "--only", only]
            if chromium:
                cmd += ["--chromium", chromium]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
            assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:] + open(tmp_path / "exemplar.log", encoding="utf-8").read()[-2000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()

def test_fix_all_in_a_browser(tmp_path):
    """Fix all in a real browser (scripts/modeledit_check.py --only fixall) on an Exemplar session of a fragment moved off
    its map (0.4 A rms): the run's review list, a row centring its residue, Accept one (one edit, Ctrl+Z back), Accept all
    improved (one edit each), Keep as is on a queue row (the row and the Deposition check say so) and off again. Needs
    python playwright with chromium (CELERIS_PLAYWRIGHT_PYTHON, CELERIS_CHROMIUM as test_model_page)."""
    import sys
    import time
    import urllib.request
    sys.path.insert(0, HERE)
    from test_model_page import _free_port, _playwright
    py = _playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    import numpy as np
    from celeris import modelval as mv
    from celeris.maputil import write_mrc
    from test_modelrefine import APIX, frag, perturbed, synth
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    write_mrc(str(tmp_path / "map.mrc"), v, APIX)
    y = perturbed(m, 0.4)
    y.xyz = y.xyz - o
    mv.write_cif(str(tmp_path / "frag.cif"), y)
    port = _free_port()
    repo = os.path.dirname(HERE)
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off", CELERIS_ACCEPT_LICENSE="1",
               CELERIS_CONFIG_DIR=str(tmp_path / "config"), PYTHONPATH=repo + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "exemplar.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.exemplar", str(tmp_path / "map.mrc"), str(tmp_path / "frag.cif"), "-r", "3",
                            "--port", str(port), "--no-browser", "--dir", str(tmp_path / "sessions"), "--place", "none"],
                           cwd=str(tmp_path), env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                if srv.poll() is not None:
                    break
                time.sleep(0.5)
        else:
            pytest.fail("Exemplar did not start: " + open(tmp_path / "exemplar.log", encoding="utf-8").read()[-2000:])
        cmd = [py, os.path.join(repo, "scripts", "modeledit_check.py"), "--url", url, "--job", "002", "--browsers", "chromium", "--only", "fixall"]
        if chromium:
            cmd += ["--chromium", chromium]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, env=env)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:] + open(tmp_path / "exemplar.log", encoding="utf-8").read()[-2000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()


@needs_node
def test_checklist_lists_intended_outliers():
    """Residues kept as is (fixall.py) are listed in the Deposition check as intended outliers; none: no row."""
    last, none = node("""const L = G.checklist({}, {}, {kept: [{key: 'A:12', kinds: ['rotamer'], note: ''}, {key: 'B:7', kinds: [], note: ''}]});
      const none = G.checklist({}, {}, {kept: []});
      console.log(JSON.stringify([L[L.length - 1], none.some(x => /Intended/.test(x.label))]));""")
    assert last["label"].startswith("Intended outliers") and last["ok"] is True and "A 12 (rotamer)" in last["v"] and "2 residues" in last["v"]
    assert none is False


@needs_node
def test_fix_queue_by_chain():
    """The To fix list's chain menu: chains in natural order with their To fix counts, lists and counts of one chain."""
    QD = dict(to_fix=[dict(r=1, key="B1:186:GLY", kinds=["rama", "cablam"]), dict(r=2, key="A0:185:LYS", kinds=["cablam"]),
                      dict(r=3, key="A0:574:ASP", kinds=["cablam", "cageom"]), dict(r=4, key="AA:5:ALA", kinds=["q"])],
              fixed=[dict(r=5, key="H0:84:GLU", kinds=[])], made_worse=[],
              model=[dict(kind="rama_z", residues=[dict(r=1, key="B1:186:GLY"), dict(r=2, key="A0:185:LYS")])])
    ch = node(f"console.log(JSON.stringify(G.queueChains({json.dumps(QD)})))")
    assert ch == [dict(chain="A0", to_fix=2), dict(chain="AA", to_fix=1), dict(chain="B1", to_fix=1), dict(chain="H0", to_fix=0)]
    one = dict(to_fix=[dict(r=i, key=f"{c}:1:ALA", kinds=[]) for i, c in enumerate("BAZ")] + [dict(r=9, key="AA:1:ALA", kinds=[])])
    assert [x["chain"] for x in node(f"console.log(JSON.stringify(G.queueChains({json.dumps(one)})))")] == ["A", "B", "Z", "AA"]
    assert node(f"console.log(JSON.stringify(G.inChain({json.dumps(QD['to_fix'])}, 'A0').map(e => e.r)))") == [2, 3]
    assert node(f"console.log(JSON.stringify(G.inChain({json.dumps(QD['to_fix'])}, '').length))") == 4
    cc = node(f"console.log(JSON.stringify(G.chainCounts({json.dumps(QD)}, 'A0')))")
    assert cc == dict(counts=dict(to_fix=2, fixed=0, made_worse=0), kinds=dict(cablam=2, cageom=1), start=None)
    QD["kinds_by_chain"] = {"A0": {"cablam": 2, "cageom": 1, "ramaa": 5}}
    cc = node(f"console.log(JSON.stringify(G.chainCounts({json.dumps(QD)}, 'A0')))")
    assert cc["kinds"] == {"cablam": 2, "cageom": 1, "ramaa": 5}
    assert node("console.log(JSON.stringify([G.kindCount(2, 7), G.kindCount(7, 7), G.kindCount(3, null), G.kindCount(0, 4), G.kindCount(5, 3)]))") \
        == ["2 (was 7)", "7", "3", "0 (was 4)", "5 (was 3)"]


def test_open_from_new_job_in_a_browser(tmp_path):
    """Exemplar from the New job list (web/exemplaropen.js; scripts/exemplar_open_check.py): an empty project, New job ->
    Atomic models -> Exemplar · open a model and a map, a model file and a map file typed, Open in Exemplar - an Import a
    map job (the file linked) and a Refine model in map job of the model as given (score only, the quick report) are made
    and run by the queue, and Exemplar opens on that job with the model drawn and its fix queue loaded; no JavaScript
    error. Needs python playwright with chromium (CELERIS_PLAYWRIGHT_PYTHON, CELERIS_CHROMIUM as test_model_page)."""
    import sys
    import time
    import urllib.request
    sys.path.insert(0, HERE)
    from test_model_page import _free_port, _playwright
    py = _playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    from celeris import modelval as mv
    from celeris.maputil import write_mrc
    from celeris.project import Project
    from test_modelrefine import APIX, frag, synth
    m = frag("protein")
    v, o = synth(m)
    write_mrc(str(tmp_path / "map.mrc"), v, APIX)
    y = mv.subset(m, list(range(len(m))))
    y.xyz = m.xyz - o
    p = Project(str(tmp_path / "prj"))
    os.makedirs(os.path.join(p.root, "models"), exist_ok=True)
    mv.write_cif(os.path.join(p.root, "models", "frag.cif"), y)
    port = _free_port()
    repo = os.path.dirname(HERE)
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off", CELERIS_ACCEPT_LICENSE="1",
               CELERIS_WEB_NO_PASSWORD="1", CELERIS_CONFIG_DIR=str(tmp_path / "config"),
               PYTHONPATH=repo + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "web.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", p.root, "--workdir",
                            str(tmp_path / "web")], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                if srv.poll() is not None:
                    break
                time.sleep(0.5)
        else:
            pytest.fail("the dashboard did not start: " + open(tmp_path / "web.log", encoding="utf-8").read()[-2000:])
        cmd = [py, os.path.join(repo, "scripts", "exemplar_open_check.py"), "--url", url, "--model", "models/frag.cif",
               "--map", str(tmp_path / "map.mrc"), "--resolution", "3", "--timeout", "420"]
        if chromium:
            cmd += ["--chromium", chromium]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:] + open(tmp_path / "web.log", encoding="utf-8").read()[-2000:]
        out = json.loads(r.stdout[r.stdout.index("{"):])
        assert out["marks"].get("queue") and out["marks"]["hash"].endswith("/exemplar-full")
        rows = Project(p.root).jobs()
        assert sorted(rows["type"]) == ["ImportMap", "RefineModel"], rows[["name", "type", "status"]]
        rj = Project(p.root).job(int(rows[rows["type"] == "RefineModel"]["id"].iloc[0]))
        assert rj.status == "finished" and rj.params.get("score_only") is True and rj.params.get("all_atom") is False
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
