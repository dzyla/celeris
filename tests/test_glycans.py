# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Glycans (glycans.py, the sugar tools of modelbuild.py, the Edit tab's glycan requests) on deposited glycans in their
synthetic maps, on the CPU: the sugars' chemistry read from the restraint library, the glycosidic link restraints, every
link rebuilt where it was deposited, the trees followed from a bare Asn / Thr, the tree walked, the page's requests.

Fragments (tests/data/frag_glycan_*.pdb, the glycan and the residues within 5 A): 4BYH chain A Asn 297 (complex: core
fucose, bisecting-free biantennary with GAL and an alpha2-6 sialic acid), 5AOG Asn 234 (plant: alpha1-3 fucose, beta1-2
xylose), 7YX8 Thr 5 (mucin core 1: GalNAc alpha-O-Thr, Gal beta1-3), 9EJW Asn 66 (oligomannose).

    CELERIS_DEVICE=cpu pytest -q tests/test_glycans.py
"""
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import glycans as gl
from celeris import modelbuild as mb
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import restraints as rs

from test_modelrefine import APIX, RES, SILENT, synth

torch.set_num_threads(2)
DATA = os.path.join(os.path.dirname(__file__), "data")
RING = ("C1", "C2", "C3", "C4", "C5", "O5")
PAIRS = (("NAG", "NDG"), ("BMA", "MAN"), ("GAL", "GLA"), ("BGC", "GLC"), ("FUC", "FUL"), ("SIA", "SLB"), ("XYP", "XYS"), ("NGA", "A2G"))


def frag(name):
    m = mv.read_model(os.path.join(DATA, f"frag_glycan_{name}.pdb"))
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


@pytest.fixture(scope="module")
def cases():
    out = {}
    for name in ("complex", "plant", "mucin", "mannose"):
        m = frag(name)
        v, o = synth(m, dev=torch.device("cpu"))    # (on a GPU the map's atomic adds differ run to run in the last bits)
        out[name] = (m, v, o)
    return out


def keys(m):
    return np.char.add(np.char.add(m.chain.astype(str), ":"), m.resseq.astype(str))


def engine(m, v, o, tmp=None):
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    if tmp is not None:
        eng.edit_path = str(tmp)
    return eng


def res_of(eng, key):
    rows = np.flatnonzero(keys(eng.model) == key)
    return int(eng.T.atom_res[rows[0]])


def ring(name):
    return ("C2", "C3", "C4", "C5", "C6", "O6") if name in ("SIA", "SLB") else RING


def ring_rmsd(eng, r, ref):
    at = eng.T.res_atoms[r]
    q = [a for a in ring(str(eng.T.res_name[r])) if a in at and a in ref]
    return float(np.sqrt(np.mean([np.sum((eng.x[at[a]] - ref[a]) ** 2) for a in q])))


def deposited(m):
    """The fragment's glycan: (topology, glycan dict, {residue: key}, {key: {atom: xyz}})."""
    T = rs.build(m)
    par, ch = gl.graph(T)
    root = next(r for r in ch if T.res_kind[r] != "sugar")
    g = gl.glycan(T, root)
    k = keys(T.model)
    rkey = {r: k[np.flatnonzero(T.atom_res == r)[0]] for r in g["residues"]}
    xyz = {rkey[r]: {str(T.names[i]): T.x0[i].astype(float) for i in np.flatnonzero(T.atom_res == r)} for r in g["residues"]}
    return T, g, rkey, xyz


def accept_refined(eng, residues):
    """As the page after a build: the new residue and every residue within 4 A of it refined, then accepted."""
    new = np.flatnonzero(eng.T.atom_res == residues[0])
    rr = set(int(r) for r in residues) | set(np.unique(eng.T.atom_res[eng._near_points(eng.x[new], 4.0)]).tolist())
    eng.refine(sorted(rr), None, 0.0)
    eng.accept()


# ------------------------------------------------------------------------------------------------- the chemistry
def _vol(x, c, a, b, d):
    return float(np.dot(x[a] - x[c], np.cross(x[b] - x[c], x[d] - x[c])))


def test_sugars_anomers_follow_the_library():
    """Each sugar's anomeric C, ring O and leaving O come from the library's bonds (C2 / O6 / O2 for sialic acid); the
    anomeric centre's handedness in the ideal residue sorts the sugars by alpha / beta and D / L as SUGARS says."""
    sign = {}
    for name, (anomer, series, _common) in gl.SUGARS.items():
        a = gl.anomeric(name)
        assert a is not None, name
        assert (a["c"], a["ring"], a["leave"]) == (("C2", "O6", "O2") if name in ("SIA", "SLB") else ("C1", "O5", "O1")), (name, a)
        idl = mb.ideal(name)
        nb = gl.heavy_neighbours(name)
        ring_c = next(q for q in nb[a["c"]] if q[0] == "C" and sum(p[0] == "C" for p in nb[q]) >= 2)
        sign[name] = np.sign(_vol(idl, a["c"], a["ring"], a["leave"], ring_c))
    for x, y in PAIRS:                                        # the two anomers of one sugar: opposite hands at the anomeric C
        assert sign[x] == -sign[y], (x, y)
    # alpha-D and beta-L share a hand, beta-D and alpha-L the other
    for name, (anomer, series, _c) in gl.SUGARS.items():
        assert sign[name] == sign["MAN"] * (1 if (anomer == "alpha") == (series == "D") else -1), name
        assert gl.exo_phi(name) == (80.0 if (anomer == "alpha") == (series == "D") else -80.0)
    assert gl.link_name("FUC", "O6", "NAG") == "alpha1-6" and gl.link_name("SIA", "O3", "GAL") == "alpha2-3"
    assert gl.link_name("NAG", "ND2", "ASN") == "beta1-N" and gl.short_name("A2G", "OG1", "THR") == "A2G α1-O"
    for p, atom, c in gl.LINKS:                               # every listed linkage names a sugar and an atom the parent has
        assert c in gl.SUGARS
        assert atom in (gl.heavy_neighbours(p) or {atom: ()}), (p, atom)


def test_link_restraints_on_deposited_glycans(cases):
    """Every glycosidic bond of the fragments is restrained (sialic acid's C2 too), named by its linkage, and the restrained
    anomeric chirality agrees with the deposited one (alpha-L-fucose included: geostd's alpha link put alpha-D's hand on it)."""
    seen = {}
    for name, (m, _v, _o) in cases.items():
        T = rs.build(m)
        for k, n in T.links.items():
            seen[k] = seen.get(k, 0) + n
        x = T.x0.astype(float)
        bonds = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in T.bonds}
        par, _ch = gl.graph(T)
        for r, (p, atom) in par.items():
            A = gl.anomeric(str(T.res_name[r]))
            c, k = T.res_atoms[r][A["c"]], T.res_atoms[p][atom]
            assert (min(c, k), max(c, k)) in bonds
            assert abs(np.linalg.norm(x[c] - x[k]) - 1.44) < 0.1
        n_link_chir = 0
        for (c, a, b, d), v0, ab in zip(T.chir, T.chir_v, T.chir_abs):
            rc = T.atom_res[c]
            if T.res_kind[rc] != "sugar" or len({T.atom_res[a], T.atom_res[b], T.atom_res[d]} - {rc}) == 0:
                continue
            n_link_chir += 1
            if not ab:
                assert np.sign(_vol(x, c, a, b, d)) == np.sign(v0), (name, str(T.res_name[rc]))
        assert n_link_chir == len(par)
    for k in ("NAG-ASN", "BETA1-4", "ALPHA1-6", "ALPHA1-3", "BETA1-2", "ALPHA2-6", "ALPHA1-2", "A2G-THR", "BETA1-3"):
        assert seen.get(k), (k, seen)


def test_tree_matched_and_walked(cases):
    """The complex glycan lies on the complex tree; parent / child / next branch walk it."""
    m = cases["complex"][0]
    T, g, rkey, _xyz = deposited(m)
    assert gl.trees_for(T, g) == ["complex"]
    p = gl.place_on_tree("complex", T, g)
    assert not p["off"] and len(p["assign"]) == len(g["residues"]) - 1
    by_node = {v: k for k, v in p["assign"].items()}
    assert {"1", "2", "3", "4", "4'", "F6", "A1", "A2"} <= set(by_node)
    assert str(T.res_name[by_node["F6"]]) == "FUC" and str(T.res_name[by_node["S1"] if "S1" in by_node else by_node["S2"]]) == "SIA"
    assert gl.navigate(T, by_node["2"], "parent") == by_node["1"]
    assert gl.navigate(T, by_node["1"], "parent") == g["root"]
    assert gl.navigate(T, by_node["1"], "child") == by_node["2"]               # O4 before O6: the core first
    assert gl.navigate(T, by_node["2"], "next") == by_node["F6"]               # the next branch on NAG 1
    assert gl.navigate(T, by_node["4"], "next") == by_node["4'"]
    with pytest.raises(ValueError):
        gl.navigate(T, g["root"], "parent")
    rows = gl.describe(T, g)
    assert rows[0]["residue"] == g["root"] and max(r["depth"] for r in rows) >= 5


# ------------------------------------------------------------------------------------------------- building
def _links(case):
    m, v, o = case
    T, g, rkey, xyz = deposited(m)
    out = []
    for r in g["residues"][1:]:
        p, atom = g["parent"][r]
        sub, k = [r], 0
        while k < len(sub):
            sub += [c for _a, c in g["children"].get(sub[k], [])]
            k += 1
        out.append((rkey[r], str(T.res_name[r]), rkey[p], atom, [rkey[x] for x in sub]))
    return out


def link_kind(row) -> str:
    """'N' for an Asn link (its label ends in -N), else 'O': the key of glycans.LINK_BOND / LINK_ANGLE."""
    return "N" if row[1].endswith("-N") else "O"


def test_every_link_rebuilt_where_it_was(cases):
    """Each deposited sugar taken out (with the sugars beyond it) and added again by name and atom: its ring within 1 A of
    where it was after the refinement, the link at its restraints (bond glycans.LINK_BOND O 1.406 / N 1.432 A, angle
    113 / 122 deg), the anomer kept."""
    rows, bonds = [], []                                 # (bonds: unrounded, for the check against the target)
    for name, case in cases.items():
        m, v, o = case
        T, g, rkey, xyz = deposited(m)
        mk = keys(m)
        for key, sugar, pkey, atom, drop in _links(case):
            eng = engine(mv.subset(m, np.flatnonzero(~np.isin(mk, drop))), v, o)
            p = res_of(eng, pkey)
            d = mb.add_sugar(eng, p, sugar=sugar, atom=atom)
            eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
            for a_, pos in (d.get("start_moves") or {}).items():
                eng.x[int(a_)] = pos
            rn = d["residue"]
            accept_refined(eng, [rn, p])
            err = ring_rmsd(eng, rn, xyz[key])
            A = gl.anomeric(sugar)
            at, pa = eng.T.res_atoms[rn], eng.T.res_atoms[p]
            c, k = eng.x[at[A["c"]]], eng.x[pa[atom]]
            b = eng.x[pa[mb._neighbours(eng, p, atom)[0]]]
            u, w = b - k, c - k
            ang = float(np.degrees(np.arccos(u @ w / np.linalg.norm(u) / np.linalg.norm(w))))
            bonds.append(float(np.linalg.norm(c - k)))
            rows.append((name, gl.short_name(sugar, atom, str(eng.T.res_name[p])), round(err, 2), round(bonds[-1], 3), round(ang, 1)))
            assert str(eng.T.res_name[rn]) == sugar
            pn = str(eng.T.res_name[p])
            assert eng.T.links.get(f"{sugar}-{pn}" if eng.T.res_kind[p] == "protein" else gl.link_name(sugar, atom).upper()), (sugar, atom, pn)
    print("\n" + "\n".join(str(r) for r in rows))
    errs = np.array([r[2] for r in rows])
    assert np.mean(errs < 1.0) >= 0.9 and np.median(errs) < 0.5, rows
    # the bond within its restraint's sigma of the target. Measured (25 links; 20 runs on GPU-made maps, 12 CPU runs at
    # 1-8 threads): -0.57 to +0.35 sigma, complex FUC alpha1-6 the lowest (1.3896-1.3922 A on GPU maps, 1.3908 on the
    # CPU at every thread count), N-links within 0.0005 A; one link's run-to-run spread at most 0.005 A; 1000 more
    # iterations move no bond by more than 0.0035 A: converged, the spread small. (1.44 +- 0.05 was centred on the
    # older 1.439 target: FUC alpha1-6 sat 0.001 A inside its edge and failed 2 of the 20 GPU runs.)
    assert all(abs(b - gl.LINK_BOND[link_kind(r)][0]) < gl.LINK_BOND[link_kind(r)][1] for r, b in zip(rows, bonds)), rows
    assert all(abs(r[4] - gl.LINK_ANGLE[link_kind(r)][0]) < 9.0 for r in rows), rows


@pytest.mark.parametrize("name, at_least", [("complex", 6), ("plant", 6), ("mucin", 2)])
def test_tree_followed_from_the_bare_residue(cases, name, at_least):
    """Every sugar of the glycan taken out; Next sugar again and again from the Asn / Thr: the sugars come back in tree
    order within 1 A of where they were, and it stops with a reason where the map supports nothing more. Measured: plant
    6 / 6, mucin 2 / 2, complex 6 / 10 - the core, core fucose and the alpha1-3 arm's GlcNAc; 4BYH's alpha1-6 arm (MAN
    on BMA O6, with its antenna) lands 1-2 A off in its children's density and the sugars after it follow it."""
    m, v, o = cases[name]
    T, g, rkey, xyz = deposited(m)
    sug = [rkey[r] for r in g["residues"][1:]]
    eng = engine(mv.subset(m, np.flatnonzero(~np.isin(keys(m), sug))), v, o)
    root = res_of(eng, rkey[g["root"]])
    names = {k: str(T.res_name[r]) for r, k in rkey.items()}
    ok, built, why = 0, [], None
    for _ in range(len(sug) + 3):
        try:
            d = mb.next_sugar(eng, root, whole=True)
        except ValueError as e:
            why = str(e)
            break
        eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
        for a_, pos in (d.get("start_moves") or {}).items():
            eng.x[int(a_)] = pos
        accept_refined(eng, [d["residue"], d["sugar"]["parent"]])
        best = min(ring_rmsd(eng, d["residue"], xyz[k]) for k in sug if names[k] == d["sugar"]["name"]) if d["sugar"]["name"] in names.values() else 9.0
        built.append((d["sugar"]["link"], round(best, 2)))
        ok += best < 1.0
    print(f"\n[{name}] {ok}/{len(sug)} within 1 A: {built}; stopped: {why}")
    assert ok >= at_least, built
    assert why is not None and ("supports none" in why or "complete" in why)


def test_page_requests_next_sugar_build_tree_walk_undo(cases, tmp_path):
    """The Edit tab's requests (modelzone._handle): Next sugar runs live and Accept keeps it with its refinement; Build tree
    is one edit that Undo takes back whole; glycan / glycan_nav describe and walk the tree."""
    m, v, o = cases["plant"]
    T, g, rkey, xyz = deposited(m)
    sug = [rkey[r] for r in g["residues"][1:]]
    eng = engine(mv.subset(m, np.flatnonzero(~np.isin(keys(m), sug))), v, o, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)
    root = res_of(eng, rkey[g["root"]])
    n0 = eng.T.n
    info = h("glycan", residue=root)
    assert info["glycan"][0]["residue"] == root and any(e["sugar"] == "NAG" for e in info["expected"])
    out = h("next_sugar", residue=root)
    assert out["live"] and out["sugar"]["name"] == "NAG" and out["residue"] == eng.nres - 1
    time.sleep(0.3)
    acc = h("accept")
    assert acc["edits"] == 1 and eng.T.n == n0 + 14
    out = h("build_glycan", residue=root)
    assert out["live"] and len(out["built"]) >= 3 and out["stopped"]
    time.sleep(0.3)
    acc = h("accept")
    assert acc["edits"] == 2
    n2 = eng.T.n
    info = h("glycan", residue=root)
    assert len(info["glycan"]) == 2 + len(out["built"]) and info["trees"]
    first = info["glycan"][1]["residue"]
    nav = h("glycan_nav", residue=first, way="child")
    assert nav["residue"] != first and nav["glycan"]
    assert h("glycan_nav", residue=nav["residue"], way="parent")["residue"] == first
    u = h("undo")
    assert eng.T.n == n0 + 14 and u["edits"] == 1 and "trace" in u
    r = h("redo")
    assert eng.T.n == n2 and r["edits"] == 2
    other = next(i for i in range(eng.nres) if eng.T.res_kind[i] == "protein" and str(eng.T.res_name[i]) not in ("ASN", "SER", "THR"))
    with pytest.raises(ValueError):
        h("next_sugar", residue=other)
    assert eng.T.n == n2
