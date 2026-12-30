# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's object traces (studio.py pack_trace / object_trace / empty_grid, studio_api /studio/trace, the page's
ssviewload.js unpackTrace / joinTraces, web/studiotree.js): a trace packed and read back unchanged; the grid of a scene
with no surface shown the same as the hidden surface's (apix, origin, n) without the surface, and the page's occluder on
it the hidden surface; a binary resolve's traces,
joined by the page's code in node, the same trace as the JSON resolve's (two models, the second moved and its chains
renamed); the trace route; formal charges equal to the per-atom loop they replaced; the model tree's commands."""
import base64
import gzip
import json
import os
import re
import subprocess

import numpy as np
import pytest

from celeris import studio
from test_modelgeom import NODE
from test_studio import _project

WEB = os.path.join(os.path.dirname(studio.__file__), "web")
MOVE = [0.0, -1.0, 0.0, 12.5, 1.0, 0.0, 0.0, -3.25, 0.0, 0.0, 1.0, 7.0]       # (a 90-degree turn about z and a shift)


def _model_path(prj):
    return os.path.join(prj.root, "models", "pair.pdb")


def test_pack_trace_round_trip(tmp_path):
    prj = _project(tmp_path)
    t = studio._arrays(studio.model_trace(studio.read_model(_model_path(prj)), 1.0, [0.0, 0.0, 0.0], "x.mrc"))
    b = studio.pack_trace(t)
    head_len = int.from_bytes(b[4:8], "little")
    assert b[:4] == b"CTR1" and (8 + head_len) % 8 == 0
    u = studio.unpack_trace(b)
    assert u["n_atoms"] == t["n_atoms"] == 25
    assert np.allclose(u["xyz"], t["xyz"], atol=1e-5) and u["res"] == t["res"].tolist()
    assert u["ca"] == t["ca"].tolist() and u["bonds"] == t["bonds"].tolist()
    assert u["element"] == list(t["element"]) and u["name"] == list(t["name"])
    for k, v in t["residues"].items():
        if v is None:
            assert k not in u["residues"]
        else:
            assert u["residues"][k] == list(v), k                 # (a residue's numbers exact: float64, nulls kept)


def test_empty_frame_has_the_surface_grid(tmp_path):
    """The frame of models with no surface shown: the grid `surface` would make (one model, two with one moved, each
    surface kind), its key not a surface's, and the viewer's payload of zeros that spans the whole grid."""
    prj = _project(tmp_path)
    cache = os.path.join(prj.root, studio.CACHE)
    p = _model_path(prj)
    for paths, tfs, opts in (([p], None, None), ([p, p], [None, MOVE], None), ([p], None, {"per_chain": True}),
                             ([p], None, {"kind": "ses"})):
        s = studio.surface(prj, cache, paths, [True] * len(paths), opts=opts, transforms=tfs)
        e = studio.empty_grid(prj, cache, paths, transforms=tfs, opts=opts)
        assert e["empty"] and e["n"] == s["n"] and e["apix"] == pytest.approx(s["apix"]), opts
        assert np.allclose(e["origin"], s["origin"], atol=1e-9), opts
        assert e["key"] != s["key"] and studio.surface_file(cache, e["key"]) is None and studio.empty_file(cache, e["key"])
    payload = studio.empty_payload(studio.empty_file(cache, e["key"]), 64)
    n = int.from_bytes(payload[:4], "little")
    head = json.loads(payload[4:4 + n])
    m = head["shape"][0]
    assert len(payload) == 4 + n + m ** 3 and not any(payload[4 + n:]) and head["box"] == e["n"] and head["crop_size"] == [e["n"]] * 3
    assert head["apix_file"] == pytest.approx(e["apix"]) and head["origin"] == [round(x, 4) for x in e["origin"]]
    assert head["apix"] * m == pytest.approx(e["apix"] * e["n"], rel=1e-3)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_page_occluder_is_the_hidden_surface(tmp_path):
    """The page's occluder of an empty frame (ssviewload.js occluderField on the trace, the payload's header) is the
    hidden surface `surface` made of every atom on the same grid (one model, two with one moved; the trace's voxels
    rounded to 0.01); its radii are interfaces.surface_radius's."""
    from celeris import interfaces
    prj = _project(tmp_path)
    cache = os.path.join(prj.root, studio.CACHE)
    p = _model_path(prj)
    for objs in ([{"model": "models/pair.pdb"}], [{"model": "models/pair.pdb"}, {"model": "models/pair.pdb", "transform": MOVE}]):
        r = studio.resolve(prj, {"objects": objs}, cache)
        f = r["frame"]
        assert f["empty"]
        s = studio.surface(prj, cache, [p] * len(objs), [True] * len(objs), transforms=[o.get("transform") for o in objs])
        import mrcfile
        with mrcfile.open(s["path"]) as m_:
            want = np.asarray(m_.data, np.float32)
        payload = studio.empty_payload(studio.empty_file(cache, f["key"]), 256)
        head = json.loads(payload[4:4 + int.from_bytes(payload[:4], "little")])
        assert head["shape"][0] == head["box"] == want.shape[0]          # (a small grid: shown whole)
        T = r["trace"]
        src = r"""
          globalThis.window = {CelerisStudioSceneParts: {V: {}, G: {}, sleep: () => 0, rmsOf: () => 0}};
          require(process.argv[1]);
          const P = window.CelerisStudioSceneParts, inp = JSON.parse(require('fs').readFileSync(0, 'utf8'));
          const T = Object.assign({}, inp.T, {xyz: Float32Array.from(inp.T.xyz)});
          const F = P.occluderField(T, inp.head, inp.head.apix_file);
          const radii = inp.triples.map(([e, n, r]) => P.surfaceRadius(e, n, r));
          process.stdout.write(JSON.stringify({F: Array.from(F), radii}));
        """
        triples = [("C", "C", "ALA"), ("C", "CA", "ALA"), ("C", "CG", "PHE"), ("C", "C1'", "A"), ("C", "C2", "A"),
                   ("N", "N", "GLY"), ("O", "O", "HOH"), ("S", "SG", "CYS"), ("ZN", "ZN", "ZN"), ("FE", "FE", "HEM"),
                   ("B", "B", "BOR"), ("X", "X", "UNK"), ("SE", "SE", "MSE"), ("K", "K", "K"), ("W", "W", "WO4")]
        out = subprocess.run([NODE, "-e", src, os.path.join(WEB, "ssviewload.js")],
                             input=json.dumps(dict(T=T, head=head, triples=triples)), capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        got = json.loads(out.stdout)
        assert got["radii"] == pytest.approx([interfaces.surface_radius(*t) for t in triples])
        F = np.asarray(got["F"], np.float32).reshape(want.shape)
        assert np.abs(F - want).max() < 0.1 and np.mean((F > 1) == (want > 1)) > 0.995, objs


def _join_in_node(r, packs):
    """ssviewload.js joinTraces on a binary resolve's answer and its packed traces (base64) -> the joined trace."""
    src = r"""
      globalThis.window = {CelerisStudioSceneParts: {V: {}, G: {}, sleep: () => 0, rmsOf: () => 0}};
      require(process.argv[1]);
      const P = window.CelerisStudioSceneParts, inp = JSON.parse(require('fs').readFileSync(0, 'utf8'));
      const list = inp.r.traces.map(e => (e ? P.unpackTrace(Uint8Array.from(Buffer.from(inp.packs[e.key], 'base64')).buffer) : null));
      const r = P.joinTraces(inp.r, list), T = r.trace;
      process.stdout.write(JSON.stringify(Object.assign({}, T, {xyz: Array.from(T.xyz), res: Array.from(T.res), ca: Array.from(T.ca),
        bonds: Array.from(T.bonds), placed: r.placed})));
    """
    out = subprocess.run([NODE, "-e", src, os.path.join(WEB, "ssviewload.js")], input=json.dumps(dict(r=r, packs=packs)),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_binary_resolve_joins_as_the_json_trace(tmp_path):
    prj = _project(tmp_path)
    cache = os.path.join(prj.root, studio.CACHE)
    for spec in ({"objects": [{"model": "models/pair.pdb"}]},
                 {"objects": [{"model": "models/pair.pdb"}, {"model": "models/pair.pdb", "transform": MOVE},
                              {"map": "uploads/pair_map.mrc", "visible": False}]}):
        rj = studio.resolve(prj, spec, cache)
        rb = studio.resolve(prj, spec, cache, binary=True)
        assert "trace" not in rb and rb["frame"] == rj["frame"] and rb["ranges"] == rj["ranges"]
        n_model = sum(o.get("model") is not None for o in spec["objects"])
        assert sum(e is not None for e in rb["traces"]) == n_model and not any(e and e["moved"] for e in rb["traces"])
        packs = {}
        for e in rb["traces"]:
            if e:
                with open(studio.trace_file(cache, e["key"]), "rb") as fh:
                    packs[e["key"]] = base64.b64encode(gzip.decompress(fh.read())).decode()
        T, J = _join_in_node(rb, packs), rj["trace"]
        assert T["n_atoms"] == J["n_atoms"] and T["map"] == J["map"] and T["origin"] == J["origin"]
        assert np.abs(np.asarray(T["xyz"]) - np.asarray(J["xyz"])).max() <= 0.0101      # (both rounded to 0.01 voxel)
        for k in ("element", "name", "res", "ca", "bonds"):
            assert T[k] == J[k], k
        assert set(T["residues"]) == set(J["residues"])
        for k, v in J["residues"].items():
            assert T["residues"][k] == v, k
        placed = {int(k): json.loads(v) for k, v in T["placed"].items()}      # (the transform each object is drawn with)
        assert placed == {i: o.get("transform") for i, o in enumerate(spec["objects"]) if o.get("model")}
    # the empty frame: no surface made (its key finds no surface file), the same key on the next resolve
    assert rb["frame"]["kind"] == "map" and studio.resolve(prj, {"objects": [{"model": "models/pair.pdb"}]}, cache,
                                                           binary=True)["frame"].get("empty")


def test_trace_route(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj = _project(tmp_path)
    H = {"x-celeris-project": prj.root}
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    try:
        c = TestClient(app)
        r = c.post("/api/project/studio/resolve", json={"spec": {"objects": [{"model": "models/pair.pdb"}]}, "binary": 1},
                   headers=H).json()
        assert "trace" not in r and r["frame"].get("empty")
        g = c.get("/api/project/studio/trace", params={"key": r["traces"][0]["key"]}, headers=H)
        assert g.status_code == 200 and studio.unpack_trace(g.content)["n_atoms"] == 25     # (gzip undone by the client)
        assert c.get("/api/project/studio/trace", params={"key": "../../x"}, headers=H).status_code == 404
        assert c.get("/api/project/studio/trace", params={"key": "0" * 20}, headers=H).status_code == 404
        v = c.get("/api/project/studio/volume", params=dict(key=r["frame"]["key"], size=64), headers=H)
        assert v.status_code == 200 and json.loads(v.content[4:4 + int.from_bytes(v.content[:4], "little")])["empty"]
        # without binary: the joined trace as before
        assert c.post("/api/project/studio/resolve", json={"spec": {"objects": [{"model": "models/pair.pdb"}]}},
                      headers=H).json()["trace"]["n_atoms"] == 25
    finally:
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def _formal_charges_loop(resname, name, chain, resseq, his=0.0, xyz=None):
    """molcolor.formal_charges as it was (an atom at a time): the reference its faster form must equal."""
    from celeris.molcolor import AMINO, CAPS, ION_CHARGES, NUCLEIC, PEPTIDE_BOND, PHOSPHATE, SIDE_CHARGES
    rn = np.char.upper(np.char.strip(np.asarray(resname).astype(str)))
    an = np.char.upper(np.char.strip(np.asarray(name).astype(str)))
    ch, rs = np.asarray(chain).astype(str), np.asarray(resseq).astype(str)
    X = None if xyz is None else np.asarray(xyz, np.float64)
    q = np.zeros(len(rn))
    for i in range(len(rn)):
        r, a = rn[i], an[i]
        v = SIDE_CHARGES.get((r, a))
        q[i] = v if v is not None else his / 2.0 if r == "HIS" and a in ("ND1", "NE2") else -0.5 if r in NUCLEIC and a in PHOSPHATE else 0.0
    keys = np.char.add(np.char.add(ch, "|"), rs)
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    for f, c in zip(first, counts):
        if c == 1 and rn[f] in ION_CHARGES:
            q[f] = ION_CHARGES[rn[f]]
    prot, caps = np.isin(rn, list(AMINO)), np.isin(rn, list(CAPS))

    def closed(i, names, nb):
        if X is None:
            return bool(len(nb)) and bool(caps[nb].all())
        other = np.isin(an, list(names)) & (keys != keys[i])
        return bool(other.any()) and bool((((X[other] - X[i]) ** 2).sum(-1) < PEPTIDE_BOND ** 2).any())

    def number(s):
        m = re.match(r"\s*(-?\d+)", s)
        return int(m.group(1)) if m else None
    for c in dict.fromkeys(ch[prot].tolist()):
        idx, inchain = np.nonzero(prot & (ch == c))[0], np.nonzero(ch == c)[0]
        at0, at1 = idx[keys[idx] == keys[idx[0]]], idx[keys[idx] == keys[idx[-1]]]
        before, after = inchain[inchain < at0[0]], inchain[inchain > at1[-1]]
        prev = before[keys[before] == keys[before[-1]]] if len(before) else before
        nxt = after[keys[after] == keys[after[0]]] if len(after) else after
        nn = at0[an[at0] == "N"]
        start = bool(np.isin(an[at0], ("H1", "H2", "H3")).any()) or (number(rs[at0[0]]) is not None and number(rs[at0[0]]) <= 1)
        if len(nn) and start and not closed(nn[0], ("C",), prev):
            q[nn[0]] += 1.0
        oxt, o, cc = at1[an[at1] == "OXT"], at1[an[at1] == "O"], at1[an[at1] == "C"]
        if len(oxt) and len(o) and not (len(cc) and closed(cc[0], ("N",), nxt)):
            q[oxt[0]] += -0.5
            q[o[0]] += -0.5
    return q


def test_formal_charges_equal_the_atom_loop():
    """Chains with and without termini, caps bonded and not, interleaved chains, ions, histidines and a nucleic acid:
    the per-name and k-d tree form gives the loop's charges, with coordinates and without."""
    from celeris import molcolor as mc
    rng = np.random.default_rng(3)
    rows = []                                       # (resname, name, chain, resseq, xyz)

    def residue(rn, names, ch, num, at):
        for k, a in enumerate(names):
            rows.append((rn, a, ch, str(num), at + np.array([0.3 * k, 0.1 * k, 0.0])))
    bb = ["N", "CA", "C", "O"]
    for ci, ch in enumerate("ABCD"):
        x0 = np.array([0.0, 40.0 * ci, 0.0])
        start = 1 if ch in "AC" else 7
        if ch == "B":
            residue("ACE", ["C", "O", "CH3"], ch, start - 1, x0 - [1.4, 0, 0])
        for j, rn in enumerate(["LYS", "ASP", "HIS", "GLU", "ARG", "ALA"]):
            extra = {"LYS": ["NZ"], "ASP": ["OD1", "OD2"], "HIS": ["ND1", "NE2"], "GLU": ["OE1", "OE2"], "ARG": ["NH1", "NH2", "NE"]}.get(rn, [])
            names = bb + extra + (["OXT"] if j == 5 and ch != "D" else [])
            residue(rn, names, ch, start + j, x0 + [3.8 * j, 0, 0])
        if ch == "C":
            residue("NME", ["N", "C"], ch, start + 6, x0 + [3.8 * 5 + 1.5, 0, 0])
    residue("NA", ["NA"], "E", 1, np.array([50.0, 0, 0]))
    residue("MG", ["MG"], "E", 2, np.array([55.0, 0, 0]))
    for j in range(3):
        residue("DA", ["P", "OP1", "OP2", "O5'", "C1'"], "F", j + 1, np.array([0.0, -30.0, 3.0 * j]))
    res, nm, ch, seq, xyz = (list(x) for x in zip(*rows))
    xyz = np.asarray(xyz) + rng.normal(0, 0.01, (len(xyz), 3))
    for his in (0.0, 0.5):
        for X in (None, xyz):
            a = mc.formal_charges(res, nm, ch, seq, his=his, xyz=X)
            b = _formal_charges_loop(res, nm, ch, seq, his=his, xyz=X)
            assert np.array_equal(a, b), (his, X is None)
    nan = xyz.copy()                                # (a place not known: it bonds nothing, as in the loop)
    nan[[0, 9, len(nan) - 1]] = np.nan
    assert np.array_equal(mc.formal_charges(res, nm, ch, seq, xyz=nan), _formal_charges_loop(res, nm, ch, seq, xyz=nan))
    # interleaved chains (a chain's atoms not contiguous in the file)
    k = len(rows) // 2
    mix = list(range(0, k, 2)) + list(range(1, k, 2)) + list(range(k, len(rows)))
    args = [[v[i] for i in mix] for v in (res, nm, ch, seq)]
    assert np.array_equal(mc.formal_charges(*args, xyz=xyz[mix]), _formal_charges_loop(*args, xyz=xyz[mix]))
    assert len(mc.formal_charges([], [], [], [])) == 0


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_model_tree_commands():
    """rename / group (web/studiotree.js) run on a scene: names set, groups made, renamed, left and taken apart, and the
    list's rows (a group at its first member's place)."""
    src = r"""
      const C = require(process.argv[1]), T = require(process.argv[2]); T.register(C);
      let sp = {objects: [{type: 'model', name: 'a'}, {type: 'model', name: 'b'}, {type: 'map', name: 'm'}, {type: 'placement', name: 'p'}]};
      const ctx = {objects: () => sp.objects.map(o => ({type: o.type, name: o.name})), spec: () => JSON.parse(JSON.stringify(sp)), change: async fn => { const n = JSON.parse(JSON.stringify(sp)); const m = fn(n); sp = n; return m; }};
      (async () => {
        const out = [];
        for (const l of ['rename #2 Fab heavy', 'group #1,3 Membrane part', 'group', 'group Membrane part rename Mem',
                         'group #2 Mem', 'group #1 none', 'group Mem delete', 'rename /A x', 'group #9 g', 'group Nope delete', 'group #4 g']) {
          try { out.push([l, await C.run(l, ctx), JSON.parse(JSON.stringify(sp.objects))]); } catch (e) { out.push([l, '!' + e.message]); }
        }
        out.push(T.rows([{group: 'g'}, {}, {group: 'g'}, {group: 'h'}]));
        process.stdout.write(JSON.stringify(out));
      })();
    """
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "studiotree.js")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out[0][2][1]["name"] == "Fab heavy"
    assert [o.get("group") for o in out[1][2]] == ["Membrane part", None, "Membrane part", None]
    assert out[2][1] == "groups: Membrane part (#1, #3)"
    assert [o.get("group") for o in out[3][2]] == ["Mem", None, "Mem", None]
    assert [o.get("group") for o in out[4][2]] == ["Mem", "Mem", "Mem", None]
    assert [o.get("group") for o in out[5][2]] == [None, "Mem", "Mem", None]
    assert [o.get("group") for o in out[6][2]] == [None, None, None, None]
    assert out[7][1].startswith("!rename:") and out[8][1].startswith("!group: #9") and out[9][1].startswith("!group: no group Nope")
    assert out[10][1].startswith("!group: #4 is placed molecules")
    assert out[11] == [{"group": "g", "members": [0, 2]}, {"object": 1}, {"group": "h", "members": [3]}]


def test_group_in_the_scene_spec():
    from celeris import viewspec
    s = viewspec.normalize({"objects": [{"model": "models/a.pdb", "group": "  two   words "}, {"model": "models/b.pdb"}]})
    assert s["objects"][0]["group"] == "two words" and "group" not in s["objects"][1]
    with pytest.raises(ValueError, match="group"):
        viewspec.normalize({"objects": [{"model": "models/a.pdb", "group": 3}]})


def test_surface_constants_and_cif_tokens():
    """The Studio's copies of the surface constants are interfacejob's; the tokens of quoted words split fast are the
    tokens the full pattern gives (names with primes, empty and inner quotes, values with spaces)."""
    import io
    from celeris import interfacejob, modelval
    assert studio._MAX_SURFACE_VOX == interfacejob.MAX_SURFACE_VOX
    lines = ["ATOM 1 P \"O5'\" A 1 1.0 2.0 3.0", "ATOM 2 O 'O3\"' A 2 1 2 3", "x '' \"\" 'a'b' end", "x 'two words' y",
             "x \"a' b\" c", "x ' y", "_t 'it''s'", "plain words only"]
    for ln in lines:
        got = next(modelval._cif_token_lines(io.StringIO(ln + "\n")))[1]
        want = [q1 or q2 or w for q1, q2, w in modelval._CIF_TOKEN.findall(ln)]
        assert got == want, ln


def test_read_cif_plain_lines_and_handed_back_ones(tmp_path):
    """read_cif's straight reading of plain atom lines hands back a quoted line, a comment and the next loop: every
    atom read, in order, with its quoted name."""
    from celeris import modelval
    rows = ["ATOM 1 N N . ALA A 1 1 ? 1.0 2.0 3.0 1.0 10.0 1 A",
            "ATOM 2 C CA . ALA A 1 1 ? 2.0 2.0 3.0 1.0 11.0 1 A",
            "ATOM 3 O \"O5'\" . DA B 1 2 ? 3.0 2.0 3.0 1.0 12.0 1 B",
            "ATOM 4 C C . ALA A 1 1 ? 4.0 2.0 3.0 1.0 13.0 1 A",
            "ATOM 5 O O . ALA A 1 1 ? 5.0 2.0 3.0 1.0 14.0 1 A"]
    cols = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
            "B_iso_or_equiv", "auth_seq_id", "auth_asym_id"]
    text = "data_x\n#\nloop_\n" + "".join(f"_atom_site.{c}\n" for c in cols) + "\n".join(rows) + \
        "\n#\nloop_\n_other.a\n_other.b\n1 2\n"
    p = tmp_path / "x.cif"
    p.write_text(text)
    m = modelval.read_cif(str(p))
    assert len(m.xyz) == 5 and [float(x) for x in np.asarray(m.xyz)[:, 0]] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert list(np.asarray(m.name).astype(str)) == ["N", "CA", "O5'", "C", "O"]
    assert [float(b) for b in m.b] == [10.0, 11.0, 12.0, 13.0, 14.0]


def test_read_cif_gemmi_engine_reads_as_the_tokenizer(tmp_path, monkeypatch):
    """A large file's atom_site loop read by gemmi (READ_CIF_GEMMI_BYTES) gives the Model and later models the
    tokenizer gives: quoted names with primes, quoted values with spaces, missing values ('?', '.', quoted too), two
    models, upper-case tag names, a deposited fragment; a loop with a text field, a carriage return or a quoted tag is
    read by the tokenizer (gemmi's engine refuses it, the automatic choice falls back)."""
    import dataclasses
    from celeris import modelval
    cols = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
            "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv",
            "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num"]
    rows = ["ATOM 1 N N . ALA A 1 ? 1.0 2.0 3.0 1.0 10.0 1 A 1",
            "ATOM 2 O \"O5'\" A DA B 2 ? 3.0 2.0 3.0 0.5 12.0 2 ? 1",
            "HETATM 3 C 'C1 X' . LIG C . A 4.0 2.0 3.0 1.0 13.0 '?' C 1",
            "ATOM 4 O 'O3\"' . DA B 2 ? 5.0 2.0 3.0 1.0 14.0 . B 1",
            "ATOM 5 N N . ALA A 1 ? 1.5 2.0 3.0 1.0 10.0 1 A 2",
            "ATOM 6 O \"O5'\" A DA B 2 ? 3.5 2.0 3.0 0.5 12.0 2 ? 2"]
    head = "data_x\n#\nloop_\n" + "".join(f"_ATOM_SITE.{c}\n" for c in cols)
    files = {"plain": head + "\n".join(rows) + "\n#\nloop_\n_other.a\n1\n",
             "fragment": open(os.path.join(os.path.dirname(__file__), "data", "frag_precision.cif")).read()}
    for name, text in files.items():
        p = tmp_path / f"{name}.cif"
        p.write_text(text)
        oa, ob = {}, {}
        a = modelval.read_cif(str(p), oa, engine="text")
        b = modelval.read_cif(str(p), ob, engine="gemmi")
        for f in dataclasses.fields(a):
            va, vb = getattr(a, f.name), getattr(b, f.name)
            if isinstance(va, np.ndarray):
                assert va.dtype.kind == vb.dtype.kind and np.array_equal(va, vb), (name, f.name, va, vb)
            else:
                assert va == vb, (name, f.name)
        assert oa.get("first") == ob.get("first")
        assert [(n, k, x.tolist()) for n, k, x in oa.get("models", [])] == [(n, k, x.tolist()) for n, k, x in ob.get("models", [])]
    assert list(a.name) and modelval.read_cif(str(tmp_path / "plain.cif"), engine="gemmi").name.tolist()[:4] == ["N", "O5'", "C1 X", 'O3"']
    # the automatic choice from READ_CIF_GEMMI_BYTES takes gemmi's engine
    calls = []
    real = modelval._cif_columns_gemmi
    monkeypatch.setattr(modelval, "_cif_columns_gemmi", lambda path: calls.append(path) or real(path))
    monkeypatch.setattr(modelval, "READ_CIF_GEMMI_BYTES", 1)
    names = modelval.read_cif(str(tmp_path / "plain.cif")).name.tolist()
    assert calls and names[:4] == ["N", "O5'", "C1 X", 'O3"']
    # a text field (one line, two lines), a carriage return, a quoted tag: refused by gemmi's engine, read by the
    # tokenizer when the choice is automatic
    text = head + "\n".join(rows[:2]) + "\nATOM 3 C\n;C\n;\n. ALA A 1 ? 4.0 2.0 3.0 1.0 13.0 1 A 1\n" \
        "ATOM 4 C\n;C\nD\n;\n. ALA A 1 ? 5.0 2.0 3.0 1.0 13.0 1 A 1\n"
    cases = {"text": (text, ["N", "O5'", "C", "C\nD"]),
             "quoted_tag": (head + "\n".join(rows[:2]) + "\nATOM 3 C '_x' . ALA A 1 ? 4.0 2.0 3.0 1.0 13.0 1 A 1\n", None)}
    for name, (body, want) in cases.items():
        p = tmp_path / f"{name}.cif"
        p.write_text(body)
        with pytest.raises(ValueError):
            modelval.read_cif(str(p), engine="gemmi")
        try:
            got = modelval.read_cif(str(p), engine="text").name.tolist()
        except ValueError:
            got = "refused"
        try:
            auto = modelval.read_cif(str(p)).name.tolist()
        except ValueError:
            auto = "refused"
        assert auto == got and (want is None or got == want), (name, auto, got)
    p = tmp_path / "crlf.cif"
    p.write_bytes((head + "\n".join(rows) + "\n").replace("\n", "\r\n").encode())
    assert modelval.read_cif(str(p)).name.tolist() == modelval.read_cif(str(p), engine="text").name.tolist()
