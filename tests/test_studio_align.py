# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's alignments and attributes (studio_align.py, studio_attr.py, web/studioalign.js, web/studioattr.js):
two conformations of adenylate kinase (PDB 4AKE open, 1AKE closed; chain A, C-alpha atoms, tests/data) aligned through
the Studio against pdb_align's own numbers (skipped without pdb_align), the fallback without it (RMSD only, said so),
flexible domains, DockQ of a two-chain complex, the per-residue deviation and lDDT, a model's transform in a scene
(the trace moved, older scenes unchanged), attribute files (CSV, defattr-like, errors), the pLDDT palette's bins
(Python and the page's), the commands (node) and - with playwright and its Chromium - the page."""
import importlib.util
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import studio, studio_align, studio_attr, viewspec

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")
WEB = os.path.join(os.path.dirname(studio.__file__), "web")
OPEN, CLOSED = os.path.join(DATA, "adk_4ake_a_ca.pdb"), os.path.join(DATA, "adk_1ake_a_ca.pdb")
PDB_ALIGN = importlib.util.find_spec("pdb_align") is not None
needs_pdb_align = pytest.mark.skipif(not PDB_ALIGN, reason="needs pdb_align")
NODE = shutil.which("node")


def _project(tmp_path):
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    for f in (OPEN, CLOSED):
        shutil.copy(f, os.path.join(prj.root, "models", os.path.basename(f)))
    return prj


SCENE = {"objects": [{"model": {"path": "models/adk_4ake_a_ca.pdb"}}, {"model": {"path": "models/adk_1ake_a_ca.pdb"}}],
         "version": 10}


# ---------------------------------------------------------------------------------------------- the engine
@needs_pdb_align
def test_alignment_matches_pdb_align():
    """The Studio's numbers are pdb_align's: RMSD 7.13 A over 214 C-alphas, TM-score 0.684 (by the reference's 214
    residues), GDT_TS 32.9, lDDT-CA 0.844, coverage 100 % (4AKE / 1AKE chain A); the transform is pdb_align's; the
    per-residue deviation is its per-residue RMSD and the per-residue lDDT pooled is its lDDT-CA."""
    import pdb_align
    r = studio_align.compare(OPEN, CLOSED)
    p = pdb_align.align(OPEN, CLOSED)
    s = p.summary_stats()
    m = {x["name"]: x for x in r["metrics"]}
    assert r["engine"]["name"] == "pdb_align" and r["engine"]["full"]
    assert m["RMSD"]["value"] == pytest.approx(s["rmsd"], abs=1e-3) == pytest.approx(7.131, abs=2e-3)
    assert m["TM-score"]["value"] == pytest.approx(s["tm_score"], abs=1e-4) == pytest.approx(0.684, abs=1e-3)
    assert m["GDT_TS"]["value"] == pytest.approx(s["gdt_ts"], abs=0.01) == pytest.approx(32.94, abs=0.02)
    assert m["lDDT-Cα"]["value"] == pytest.approx(s["lddt_ca"], abs=1e-4) == pytest.approx(0.844, abs=1e-3)
    assert m["Coverage"]["value"] == pytest.approx(100.0)
    assert "214 residues" in m["TM-score"]["normalised_by"] and "214 matched" in m["RMSD"]["normalised_by"]
    R, t = studio_align.as_matrix(r["transform"])
    assert np.allclose(R, p.rotation_matrix, atol=1e-5) and np.allclose(t, p.translation_vector, atol=1e-4)
    pr = r["per_residue"]
    dev = p.get_rmsd_df()["RMSD"].to_numpy()
    assert len(pr["ref"]["keys"]) == 214 and np.allclose(pr["ref"]["deviation"], dev, atol=1e-3)
    assert pr["mob"]["deviation"] == pr["ref"]["deviation"]
    # lDDT per residue: pooled over every residue it is pdb_align's lDDT-CA
    P = np.array([studio_align._ca(studio.read_model(OPEN))[tuple(k)] for k in pr["ref"]["keys"]])
    Q = np.array([studio_align._ca(studio.read_model(CLOSED))[tuple(k)] for k in pr["mob"]["keys"]])
    per, pooled = studio_align.lddt_per_residue(P, Q)
    assert pooled == pytest.approx(s["lddt_ca"], abs=1e-9)
    assert np.allclose([x for x in per], pr["ref"]["lddt"], atol=1e-4)
    assert r["chain_mapping"] == [dict(ref="A", mob="A", identity=100.0, n=214, rmsd=pytest.approx(7.131, abs=2e-3), tm=None)]


@needs_pdb_align
def test_flexible_moves_by_the_largest_domain():
    """Flexible: pdb_align's rigid domains listed; the model moved by the largest one's fit, so that domain's residues
    deviate by its own RMSD, and each residue carries its domain."""
    r = studio_align.compare(OPEN, CLOSED, {"mode": "flexible"})
    assert len(r["domains"]) >= 2 and "largest" in r["notes"][0]
    big = max(r["domains"], key=lambda d: d["n"])
    pr = r["per_residue"]["ref"]
    d = [x for k, x, dm in zip(pr["keys"], pr["deviation"], pr["domain"]) if dm == big["id"]]
    assert len(d) == big["n"] and np.sqrt(np.mean(np.square(d))) == pytest.approx(big["rmsd"], abs=0.01)
    assert set(x for x in pr["domain"] if x is not None) == {d_["id"] for d_ in r["domains"]}


@needs_pdb_align
def test_fit_on_part_deviation_on_whole_chains():
    """Fitted on adenylate kinase's CORE (A:1-29, 60-121, 160-214): RMSD 1.98 A over those 146 C-alphas, and the
    deviation drawn covers all 214 residues - the LID (122-159) and NMP (30-59) domains, which close, deviate most."""
    core = ["A:1-29", "A:60-121", "A:160-214"]
    r = studio_align.compare(OPEN, CLOSED, {"ref_chains": core, "mob_chains": core})
    assert r["metrics"][0]["value"] == pytest.approx(1.975, abs=2e-3) and "146 matched" in r["metrics"][0]["normalised_by"]
    pr = r["per_residue"]["ref"]
    d = {int(k[1]): x for k, x in zip(pr["keys"], pr["deviation"])}
    assert len(d) == 214 and "whole chains" in r["notes"][-1]
    core_d = [d[k] for k in list(range(1, 30)) + list(range(60, 122)) + list(range(160, 215))]
    assert np.sqrt(np.mean(np.square(core_d))) == pytest.approx(1.975, abs=2e-3)
    assert np.mean([d[k] for k in range(122, 160)]) > 10 and np.mean([d[k] for k in range(30, 60)]) > 7


@needs_pdb_align
def test_dockq_of_a_two_chain_complex(tmp_path):
    """A two-chain reference: DockQ without naming the sides, = pdb_align.compute_dockq's."""
    import pdb_align
    from celeris.modelval import write_pdb
    from test_interfaces import _pair
    a, b = str(tmp_path / "ref.pdb"), str(tmp_path / "mob.pdb")
    write_pdb(a, _pair())
    write_pdb(b, _pair(shift=1.5))
    r = studio_align.compare(a, b)
    want = pdb_align.compute_dockq(a, b, ["A"], ["B"]).to_dict()
    f = r["interface"]
    assert f["auto"] and f["receptor"] == ["A"] and f["ligand"] == ["B"]
    assert (f["dockq"], f["capri"], f["fnat"], f["irmsd"], f["lrmsd"]) == (want["dockq"], want["capri"], want["fnat"],
                                                                         want["irmsd"], want["lrmsd"])
    assert [(m["ref"], m["mob"]) for m in r["chain_mapping"]] == [("A", "A"), ("B", "B")]


def test_without_pdb_align_rmsd_only(monkeypatch):
    """No pdb_align: superpose.py's sequence pairing and one fit - the same RMSD (identical sequences), the metrics
    RMSD alone, and the note says so; modes it cannot do are refused."""
    monkeypatch.setattr(studio_align, "have_pdb_align", lambda: False)
    studio_align._cache.clear()
    r = studio_align.compare(OPEN, CLOSED)
    assert [m["name"] for m in r["metrics"]] == ["RMSD"] and r["metrics"][0]["value"] == pytest.approx(7.131, abs=2e-3)
    assert r["engine"]["name"] == "superpose" and "RMSD only" in r["notes"][0]
    assert r["chain_mapping"][0]["identity"] == 100.0 and r["chain_mapping"][0]["n"] == 214
    assert len(r["per_residue"]["ref"]["deviation"]) == 214
    with pytest.raises(ValueError, match="needs pdb_align"):
        studio_align.compare(OPEN, CLOSED, {"mode": "flexible"})
    studio_align._cache.clear()


def test_cdr_without_anarci_is_said(monkeypatch):
    """Antibody chains without ANARCI / HMMER: no CDR RMSD, the note says what to install."""
    if not PDB_ALIGN:
        pytest.skip("needs pdb_align")
    eng = dict(studio_align.engine(), cdr=False, note="CDR RMSD needs ANARCI and HMMER 3.3")
    monkeypatch.setattr(studio_align, "engine", lambda: eng)
    notes = []
    assert studio_align._cdr(OPEN, CLOSED, {"antibody": ["A"]}, notes) is None and "ANARCI" in notes[0]


# ---------------------------------------------------------------------------------------------- the scene
def test_transform_checked_and_applied():
    errs = []
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    T = studio_align.as_list(R, [1, 2, 3])
    assert studio_align.check_transform(T, "t", errs) == T and not errs
    assert studio_align.check_transform(studio_align.IDENTITY, "t", errs) is None          # (identity: none kept)
    for bad in ([1, 2, 3], studio_align.as_list(np.diag([1, 1, -1]), [0, 0, 0]), studio_align.as_list(2 * np.eye(3), [0, 0, 0])):
        e = []
        assert studio_align.check_transform(bad, "t", e) is None and e
    m = studio.read_model(OPEN)
    m2 = studio_align.moved(m, T)
    assert np.allclose(m2.xyz, m.xyz @ R.T + [1, 2, 3], atol=1e-3) and studio_align.moved(m, None) is m
    assert studio_align.compose(T, studio_align.IDENTITY) == T


def test_spec_round_trip_and_old_scenes():
    """Version 7: transform, colour / size by attribute, comparisons and attribute files normalise to themselves; a
    version-9 scene gains none of them; bad values are listed."""
    T = studio_align.as_list(np.eye(3), [5, 0, 0])
    sp = dict(json.loads(json.dumps(SCENE)), comparisons=[{"ref": 0, "mob": 1, "mode": "flexible", "ref_chains": "A", "receptor": ["A"], "ligand": ["B"]}],
              attributes=[{"name": "hdx", "object": 1, "rows": [[None, "A", "12", 0.5], [None, "A", "13A", 1]]}])
    sp["objects"][1] = dict(sp["objects"][1], transform=T, color_by="attribute", attribute="deviation", palette="magma",
                            size_by={"attribute": "lddt", "target": "cartoon", "scale": [2, 0.5]})
    n = viewspec.normalize(sp)
    assert n["version"] == viewspec.SPEC_VERSION and viewspec.normalize(n) == n and viewspec.normalize(studio.compact(n)) == n
    o = n["objects"][1]
    assert (o["transform"], o["attribute"], o["palette"]) == (T, "deviation", "magma")
    assert o["size_by"] == {"attribute": "lddt", "target": "cartoon", "scale": [2.0, 0.5]}
    assert n["comparisons"] == [{"ref": 0, "mob": 1, "mode": "flexible", "ref_chains": ["A"], "receptor": ["A"], "ligand": ["B"]}]
    assert n["attributes"][0]["rows"][1] == [None, "A", "13A", 1.0]
    old = viewspec.normalize(dict(SCENE, version=9))
    assert old["comparisons"] == [] and old["attributes"] == [] and "transform" not in old["objects"][1]
    assert viewspec.normalize(dict(SCENE, comparisons=[{"ref": 0, "mob": 5}]))["comparisons"] == []   # (closed since)
    for bad, why in (({"color_by": "attribute"}, "needs an attribute"), ({"palette": "nope"}, "palette"),
                     ({"transform": [1] * 12}, "rotation"), ({"size_by": {"attribute": "b", "scale": [0, 9]}}, "scale")):
        s2 = json.loads(json.dumps(SCENE))
        s2["objects"][0].update(bad)
        with pytest.raises(ValueError, match=why):
            viewspec.normalize(s2, strict=True)
    with pytest.raises(ValueError, match="built-in"):
        viewspec.normalize(dict(SCENE, attributes=[{"name": "plddt", "rows": [[None, "A", "1", 1]]}]), strict=True)
    with pytest.raises(ValueError, match="mode"):
        viewspec.normalize(dict(SCENE, comparisons=[{"ref": 0, "mob": 1, "mode": "x"}]), strict=True)


def test_resolve_moves_the_model_and_gives_attributes(tmp_path, monkeypatch):
    """A scene with a comparison and the mobile's transform: its trace drawn moved (the matched C-alphas then lie
    within the deviation of each other), the deviation / lDDT attributes on both models (the alignment's per-residue
    values), B and occupancy on each, a file's values where its rows say; the reference's own transform composes."""
    prj = _project(tmp_path)
    cache = str(tmp_path / "cache")
    r = studio_align.align_objects(prj, SCENE, 0, 1)
    sp = json.loads(json.dumps(SCENE))
    sp["objects"][1]["transform"] = r["scene_transform"]
    sp["comparisons"] = [r["comparison"]]
    sp["attributes"] = [{"name": "hdx", "object": 1, "rows": [[None, "A", "12", 0.5], [None, "A", "13", 2.0], [None, "B", "1", 9]]}]
    out = studio.resolve(prj, sp, cache)
    T, A = out["trace"], out["attributes"]
    assert A["of"][0][:2] == ["bfactor", "occupancy"] and {"deviation", "lddt"} <= set(A["of"][0]) and "hdx" in A["of"][1]
    rng = out["ranges"]
    ca = {(T["residues"]["obj"][T["res"][a]], T["residues"]["num"][T["res"][a]]): np.array(T["xyz"][3 * a:3 * a + 3]) * T["apix"]
          for a in T["ca"]}
    dev = A["values"]["deviation"]
    for num in ("1", "50", "150"):
        d = np.linalg.norm(ca[(0, num)] - ca[(1, num)])
        assert d == pytest.approx(dev[rng[1]["res0"] + int(num) - 1], abs=0.02)
    assert dev[rng[0]["res0"]:rng[0]["res0"] + 214] == dev[rng[1]["res0"]:rng[1]["res0"] + 214]
    hdx = A["values"]["hdx"]
    assert hdx[rng[1]["res0"] + 11] == 0.5 and hdx[rng[1]["res0"] + 12] == 2.0 and hdx[rng[0]["res0"] + 11] is None
    assert A["defs"]["deviation"]["unit"] == "Å" and A["defs"]["deviation"]["range"][0] == 0.0
    assert out["comparisons"][0]["moved"] and out["comparisons"][0]["result"]["metrics"][0]["name"] == "RMSD"
    # the reference moved too: the mobile's place in the scene follows it
    sp["objects"][0]["transform"] = studio_align.as_list(np.eye(3), [10, 0, 0])
    out2 = studio.resolve(prj, sp, cache)
    assert not out2["comparisons"][0]["moved"]
    want = studio_align.compose(sp["objects"][0]["transform"], r["transform"])
    assert out2["comparisons"][0]["scene_transform"] == want


def test_attribute_file_lists_only_the_models_it_reaches(tmp_path):
    """A file's attribute for every model (object null) whose rows reach model #1 alone is listed for #1 only: #2 has
    none to colour by (every model listed it, and #2 coloured by it was all grey)."""
    prj = _project(tmp_path)
    sp = json.loads(json.dumps(SCENE))
    sp["attributes"] = [{"name": "hdx", "object": None, "rows": [[0, "A", "12", 0.5], [0, "A", "13", 2.0]]}]
    A = studio.resolve(prj, sp, str(tmp_path / "cache"))["attributes"]
    assert "hdx" in A["of"][0] and "hdx" not in A["of"][1] and A["defs"]["hdx"]["objects"] == [0]


def test_plddt_of_a_prediction(tmp_path):
    """A file named as an AlphaFold DB entry is a prediction: its B column is pLDDT (on 0 .. 1: times 100), with the
    AlphaFold palette; a deposited model has no pLDDT."""
    from celeris.modelval import write_pdb
    prj = _project(tmp_path)
    m = studio.read_model(OPEN)
    b = np.linspace(0.3, 0.95, len(m))
    from dataclasses import replace
    write_pdb(os.path.join(prj.root, "models", "af-p69441-f1.pdb"), replace(m, b=b))
    sp = {"objects": [{"model": {"path": "models/af-p69441-f1.pdb"}, "color_by": "attribute", "attribute": "plddt"},
                      {"model": {"path": "models/adk_4ake_a_ca.pdb"}}], "version": 10}
    out = studio.resolve(prj, sp, str(tmp_path / "c"))
    A = out["attributes"]
    assert "plddt" in A["of"][0] and "plddt" not in A["of"][1]
    v = A["values"]["plddt"][:214]
    assert v[0] == pytest.approx(30.0, abs=0.01) and v[-1] == pytest.approx(95.0, abs=0.01)
    assert A["defs"]["plddt"]["palette"] == "alphafold" and A["defs"]["plddt"]["range"] == [0.0, 100.0]


def test_plddt_palette_bins():
    """The AlphaFold DB's bins: >= 90 dark blue, 70 - 90 light blue, 50 - 70 yellow, < 50 orange - Python and page."""
    vals = [100, 90, 89.99, 70, 69.99, 50, 49.99, 0]
    want = ["#0053D6", "#0053D6", "#65CBF3", "#65CBF3", "#FFDB13", "#FFDB13", "#FF7D45", "#FF7D45"]
    assert [studio_attr.plddt_colour(v) for v in vals] == want
    if NODE:
        got = _node("return D.v.map(x => A.plddtColour(x)).concat(D.v.map(x => A.colourOf(x, {palette: 'alphafold'}).map(c => c.toString(16).padStart(2, '0')).join('')));", {"v": vals})
        assert got[:8] == want and got[8:] == [w[1:].lower() for w in want]


# ---------------------------------------------------------------------------------------------- attribute files
def test_attribute_files():
    """CSV with a header (its value column names the attribute), without one, with a model column; a defattr-like file
    with ranges, models and atoms (the mean per residue); the built-in names kept apart."""
    a = studio_attr.parse("chain,residue,hdx\nA,12,0.5\nA,13A,1.5\n# a comment\nB,-2,3\n", "uptake.csv")
    assert a["name"] == "hdx" and a["rows"] == [[None, "A", "12", 0.5], [None, "A", "13A", 1.5], [None, "B", "-2", 3.0]]
    b = studio_attr.parse("A\t12\t0.5\nA\t13\t1e-2\n", "my values.tsv")
    assert b["name"] == "my_values" and b["rows"][1] == [None, "A", "13", 0.01]
    c = studio_attr.parse("model,chain,residue,value\n#2,A,5,1\n1,B,6,2\n", "x.csv")
    assert c["rows"] == [[1, "A", "5", 1.0], [0, "B", "6", 2.0]] and c["name"] == "x"
    d = studio_attr.parse("attribute: conservation\nmatch mode: 1-to-1\nrecipient: residues\n\t/A:10-12\t0.25\n\t#2/B:7\t1\n", "f.defattr")
    assert d["name"] == "conservation" and d["rows"] == [[None, "A", "10", 0.25], [None, "A", "11", 0.25], [None, "A", "12", 0.25],
                                                          [1, "B", "7", 1.0]]
    e = studio_attr.parse("attribute: bfactor\nrecipient: atoms\n\t/A:1@CA\t2\n\t/A:1@CB\t4\n", "g.defattr")
    assert e["name"] == "bfactor_file" and e["rows"] == [[None, "A", "1", 3.0]] and any("mean" in n for n in e["notes"])


@pytest.mark.parametrize("text, name, why", [
    ("", "a.csv", "empty"),
    ("chain,residue,value\n", "a.csv", "no data lines"),
    ("A,12,high\n", "a.csv", "line 1: 'high' is not a number"),
    ("A,12,1\nA,x1,2\n", "a.csv", "line 2: residue 'x1'"),
    ("A,12,1\nA,12,2\n", "a.csv", "listed again"),
    ("A,12\n", "a.csv", "3 columns expected"),
    ("A,12,inf\n", "a.csv", "not a finite number"),
    ("0,A,12,1\n", "a.csv", "not a model number"),
    ("attribute: x\nfoo: bar\n\t/A:1\t1\n", "a.defattr", "unknown header"),
    ("attribute: x\n\tA:1\t1\n", "a.defattr", "is not a residue"),
    ("attribute: x\nrecipient: chains\n\t/A:1\t1\n", "a.defattr", "recipient"),
    ("attribute: x\n\t/A:20-10\t1\n", "a.defattr", "runs backwards"),
])
def test_attribute_file_errors(text, name, why):
    with pytest.raises(ValueError, match=why):
        studio_attr.parse(text, name)


# ---------------------------------------------------------------------------------------------- the page's code (node)
CTX = """
const C = require(process.argv[1]), S = require(process.argv[2]), A = require(process.argv[3]), L = require(process.argv[4]);
A.register(C, S); L.register(C, S);
const scene = () => ({objects: [{type: 'model', style: 'cartoon', color_by: 'chain', visible: true},
  {type: 'model', style: 'cartoon', color_by: 'chain', visible: true}, {type: 'map', level: 'default', surface: 'solid', visible: true}],
  reps: [], labels: [], distances: [], graphics: {}});
const attrs = {of: [['bfactor', 'plddt'], ['bfactor', 'deviation'], []], defs: {bfactor: {kind: 'continuous', min: 10, max: 80, unit: 'Å²'}, plddt: {kind: 'continuous', min: 30, max: 98}}};
function ctxOf(sp, calls) {
  return {spec: () => JSON.parse(JSON.stringify(sp)), objects: () => sp.objects.map((o, i) => ({type: o.type, name: 'o' + i, style: o.style})),
    change: async (fn, what) => { const next = JSON.parse(JSON.stringify(sp)); const m = fn(next); Object.assign(sp, next); return m || what; },
    attributes: () => attrs, align: async o => { calls.push(['align', o]); return 'aligned'; }, alignReset: async k => { calls.push(['reset', k]); return 'reset'; },
    selection: () => '', colour: () => null};
}
async function runAll(lines) {
  const sp = scene(), calls = [], out = [];
  for (const l of lines) { try { out.push(['ok', await C.run(l, ctxOf(sp, calls))]); } catch (e) { out.push(['err', e.message]); } }
  return {sp, calls, out};
}
"""


def _node(body, data=None):
    if NODE is None:
        pytest.skip("needs node")
    src = CTX + f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); " \
                "process.stdout.write(JSON.stringify(out)); })();"
    r = subprocess.run([NODE, "-e", src, *(os.path.join(WEB, f) for f in ("studiocmd.js", "studiosuggest.js", "studioattr.js", "studioalign.js"))],
                       input=json.dumps(data or {}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_align_and_attribute_commands():
    got = _node("""return await runAll(D.lines);""", {"lines": [
        "align #2/A to #1/B:10-150 mode flexible color true",       # 0
        "mm #2 to #1 receptor A,B ligand C",                         # 1
        "align #2 reset",                                            # 2
        "align #2 #1",                                               # 3 err
        "align #3 to #1",                                            # 4 err: a map
        "align #2 to #1 mode fast",                                  # 5 err
        "align #2 to #1 receptor A",                                 # 6 err
        "color #1 byattribute plddt palette alphafold",              # 7
        "color #2 byattribute deviation range 0,5",                  # 8
        "color #2 byattribute plddt",                                # 9 err: not on #2
        "color /A byattribute bfactor",                              # 10 err: a part
        "size #2 byattribute deviation target cartoon scale 2,0.5",  # 11
        "size #1 byattribute bfactor",                               # 12 (drawn as spheres)
        "size #1 reset",                                             # 13
        "attribute list",                                            # 14
        "color #1 byattribute plddt palette nope",                   # 15 err
        "help align",                                                # 16
    ]})
    out, sp, calls = got["out"], got["sp"], got["calls"]
    assert calls[0] == ["align", {"ref": 0, "mob": 1, "ref_chains": ["B:10-150"], "mob_chains": ["A"], "mode": "flexible", "move": True, "colour": True}]
    assert calls[1][1]["receptor"] == ["A", "B"] and calls[1][1]["ligand"] == ["C"] and calls[2] == ["reset", 1]
    for k, why in ((3, "align #2 to #1"), (4, "is a map"), (5, "mode auto"), (6, "go together"), (9, "no attribute 'plddt'"),
                   (10, "whole models"), (15, "palette: one of")):
        assert out[k][0] == "err" and why in out[k][1], (k, out[k])
    o1, o2 = sp["objects"][0], sp["objects"][1]
    assert (o1["color_by"], o1["attribute"], o1["palette"]) == ("attribute", "plddt", "alphafold")
    assert (o2["attribute"], o2["color_range"]) == ("deviation", [0, 5])
    assert o2["size_by"] == {"attribute": "deviation", "target": "cartoon", "scale": [2, 0.5]}
    assert "spheres" in out[12][1] and "size_by" not in o1 and o1["style"] == "spheres"
    assert out[14][1].startswith("#1: bfactor (10 – 80 Å²), plddt (30 – 98) · #2: bfactor (10 – 80 Å²), deviation") and "align #M" in out[16][1]


def test_recipes_and_completion():
    got = _node("""
      const ctx = ctxOf(scene(), []), lines = [...A.RECIPES, ...L.RECIPES].map(r => r.line), res = [];
      for (const l of lines) { const sp = scene(), calls = []; try { res.push([l, 'ok', await C.run(l, ctxOf(sp, calls))]); } catch (e) { res.push([l, 'err', e.message]); } }
      const info = {objects: [{type: 'model'}, {type: 'model'}], kinds: new Set(['protein']), selection: false, raytrace: false, prev: ''};
      return {res, sug: S.suggest('superpose two models', S.empty(), info, 3).map(s => s.line),
        one: S.suggest('superpose', S.empty(), {objects: [{type: 'model'}], kinds: new Set(), prev: ''}, 9).map(s => s.line),
        comp: C.complete('align #2 to #1 mo', ctx), usage: S.usage('align', C.COMMANDS, info)};""")
    bad = [r for r in got["res"] if r[1] != "ok" and "no attribute" not in r[2]]
    assert not bad, bad
    assert got["sug"][0].startswith("align #2 to #1") and not any(x.startswith("align") for x in got["one"])
    assert "mode" in got["comp"] and got["usage"]["examples"][0] == "align #2 to #1"


def test_palettes_and_sizes():
    got = _node("""
      const def = {kind: 'continuous', range: [0, 10], min: 0, max: 10, title: 'Cα deviation', unit: 'Å', palette: 'deviation'};
      const cat = {kind: 'categorical', categories: [1, 2, 3], title: 'Rigid domain', palette: 'domains'};
      return {lo: A.colourOf(0, def), hi: A.colourOf(10, def), none: A.colourOf(null, def), mid: A.colourOf(5, def, 'viridis'),
        bar: A.legendItem('deviation', def), sw: A.legendItem('domain', cat), bins: A.legendItem('plddt', {palette: 'alphafold', title: 'pLDDT'}).entries.length,
        f: Array.from(A.sizeFactors([0, 5, 10, null], def, {scale: [0.5, 2]})),
        rad: Array.from(A.radiusScale({objects: [{type: 'model', size_by: {attribute: 'x', target: 'atoms', range: [0, 2]}}, {type: 'model'}]},
          {attributes: {values: {x: [0, 1, 2, 2]}, defs: {x: {range: [0, 2]}}}}, 4, [0, 0, 0, 1])),
        worm: (w => [w.styles.length, Array.from(w.idx), Array.from(w.coil)])(A.cartoonSizes({objects: [{type: 'model', size_by: {attribute: 'x', target: 'cartoon'}}]},
          {attributes: {values: {x: [0, 1, 2]}, defs: {x: {range: [0, 2]}}}}, 3, [0, 0, 0]))};""")
    assert got["lo"] == [47, 110, 186] and got["hi"] == [192, 57, 43] and got["none"] == [138, 145, 158]
    assert got["mid"] == [33, 145, 140]
    assert got["bar"]["stops"][0] == "#2F6EBA" and got["bar"]["range"] == [0, 10] and got["bar"]["unit"] == "Å"
    assert got["sw"]["kind"] == "swatches" and [e["label"] for e in got["sw"]["entries"]] == ["domain 1", "domain 2", "domain 3"]
    assert got["bins"] == 4 and got["f"] == [0.5, 1.25, 2, 1]
    assert got["rad"] == [0.5, 1.25, 2, 1]                     # (#2 has no size_by: 1)
    assert got["worm"] == [12, [0, 6, 11], [1, 1, 1]]


# ---------------------------------------------------------------------------------------------- the page
def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch().close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_align_in_the_browser(tmp_path):
    """align #2 to #1 color true: the mobile moves (its C-alphas onto the reference's within the deviation), the Compare
    tab lists the metrics and the mapping, the colour key shows the deviation; undo puts the model back; a scene saved
    and opened again keeps the move and the comparison; a CSV attribute colours its model."""
    from test_studio import _serve
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    prj = _project(tmp_path)
    port, stop = _serve(prj, tmp_path)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    gap = """() => { const T = window.celerisStudio.scene.trace, R = T.residues, at = {};
      for (const a of T.ca) at[R.obj[T.res[a]] + ':' + R.num[T.res[a]]] = [0, 1, 2].map(i => T.xyz[3 * a + i] * T.apix);
      let s = 0, n = 0; for (const k of Object.keys(at)) if (k.startsWith('0:') && at['1:' + k.slice(2)]) { const p = at[k], q = at['1:' + k.slice(2)]; s += (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2; n++; }
      return Math.sqrt(s / n); }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1300, "height": 800})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/adk_4ake_a_ca.pdb,models/adk_1ake_a_ca.pdb")
            pg.wait_for_function(idle, timeout=120000)
            before = pg.evaluate(gap)
            msg = pg.evaluate("async () => window.celerisStudio.command('align #2 to #1 color true')")
            pg.wait_for_function(idle, timeout=120000)
            after = pg.evaluate(gap)
            assert "RMSD" in msg and before > 20 and after == pytest.approx(7.13, abs=0.05)
            key = pg.evaluate("() => window.celerisStudio.scene.legend")
            assert any(k["title"] == "Cα deviation" for k in key)
            pg.click('.tabs button[data-t="cmp"]')
            txt = pg.inner_text("#alout")
            # (TM-score as a metric of its own line; without pdb_align the note names it as what installing it adds)
            metrics = [ln.strip() for ln in txt.splitlines() if "pip install" not in ln]
            assert "RMSD" in metrics and ("TM-score" in metrics) == PDB_ALIGN and "CHAIN MAPPING" in txt.upper(), metrics
            # saved and opened again: the same move
            spec = pg.evaluate("() => window.celerisStudio.spec()")
            assert spec["objects"][1]["transform"] and spec["comparisons"][0]["mob"] == 1
            pg.evaluate("async () => { await window.celerisStudio.undo(); }")
            pg.wait_for_function(idle, timeout=120000)
            assert pg.evaluate(gap) == pytest.approx(before, abs=0.01)
            pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
            pg.wait_for_function(idle, timeout=120000)
            assert pg.evaluate(gap) == pytest.approx(after, abs=0.01)
            # an attribute file for #1 (its rows kept in the scene)
            got = pg.evaluate("""async () => { const r = await fetch('/api/project/studio/attribute/parse?project=' + encodeURIComponent(new URLSearchParams(location.search).get('project')),
              {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text: 'chain,residue,uptake\\nA,10,1\\nA,11,3\\n', filename: 'hdx.csv'})}); return r.json(); }""")
            assert got["name"] == "uptake" and len(got["rows"]) == 2
            pg.evaluate("""async r => { await window.celerisStudio.change(s => { s.attributes = [{name: r.name, object: 0, rows: r.rows}];
              s.objects[0].color_by = 'attribute'; s.objects[0].attribute = r.name; }); }""", got)
            pg.wait_for_function(idle, timeout=120000)
            key = pg.evaluate("() => window.celerisStudio.scene.legend")
            assert any(k["title"] == "uptake" for k in key)
            assert not errs, errs
            b.close()
    finally:
        stop()
