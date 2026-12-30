# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Build here's corridor pieces and its clash rule before refinement (celeris/modelgrow.py) on the synthetic helix of
test_modelgrow: Structor's corridor residues in register placed at their numbers when they touch no anchor, the short
holes closed by Fill gap; a piece off the chain's reach dropped; a new N at an H-bond partner and a new O on another
residue do not stop a step, a new C-alpha on another atom does.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelgrow_pieces.py
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from celeris import modelgrow as mg

from test_modelgrow import _ca, _engine, case  # noqa: F401


def _gap(case, tmp_path):
    from celeris import modelstretch as ms
    eng, h = _engine(case, tmp_path)
    ca0 = _ca(eng)
    h("delete_residues", residues=list(range(4, 12)))              # A 5-12: a gap of 8 between A 4 and A 13
    G = ms.gap_ends(eng, 3)
    part = dict(residue=G["a"], b=G["b"], m=G["m"], chain=G["chain"], types=case["seq"][4:12])
    return eng, h, ca0, part


def _structor_gives(case, eng, monkeypatch, numbers, shift=(0.0, 0.0, 0.0)):
    """structor.build answers with the deposited residues `numbers` (A 7-10 ...) numbered by their place in the gap (A 5
    = 1), named by the sequence, moved by shift (A)."""
    from celeris import modelval as mv, structor as so
    m = case["m"]
    sel = mv.subset(m, np.isin(np.asarray(m.resseq).astype(str), [str(n) for n in numbers]))
    built = replace(sel, xyz=sel.xyz - eng.origin + np.asarray(shift, float),
                    resseq=(np.asarray(sel.resseq).astype(str).astype(int) - 4).astype(str))
    rows = [dict(chain="A", number=n - 4, named_by="sequence") for n in numbers]
    monkeypatch.setattr(so, "build", lambda *a, **k: dict(built=built, rows=rows))


def test_a_piece_away_from_the_anchors_is_placed_and_its_holes_closed(case, tmp_path, monkeypatch):
    """Structor builds the gap's residues 3-6 (A 7-10) and not the two next to either anchor: before, no run started
    one link from an anchor and nothing was kept; now the piece goes in at its numbers and Fill gap closes the two
    2-residue holes - the whole gap in one corridor call, the piece where it was built."""
    eng, h, ca0, part = _gap(case, tmp_path)
    _structor_gives(case, eng, monkeypatch, [7, 8, 9, 10])
    out = mg.corridor_gap(None, SimpleNamespace(data_path=str(tmp_path)), eng, part, partial=True)
    assert out["ok"] and out["pieces"] == 1 and out["how"].startswith("corridor (pieces)"), out
    assert "Fill gap" in out["how"] and eng.nres == 16 and out["built"] == 8, out
    nums = np.asarray(eng.model.resseq).astype(str)[eng.res_start].astype(int)
    assert list(nums) == list(range(1, 17))
    assert np.linalg.norm(_ca(eng)[6:10] - ca0[6:10], axis=1).max() < 1.0


def test_a_piece_out_of_the_chains_reach_is_dropped(case, tmp_path, monkeypatch):
    """The same residues 12 A away: the anchors cannot reach them in the gap's residues - nothing is built."""
    eng, h, ca0, part = _gap(case, tmp_path)
    _structor_gives(case, eng, monkeypatch, [7, 8, 9, 10], shift=(12.0, 0.0, 0.0))
    n0 = eng.edit_count()
    out = mg.corridor_gap(None, SimpleNamespace(data_path=str(tmp_path)), eng, part, partial=True)
    assert not out["ok"] and "fits the sequence" in out["why"], out
    assert eng.nres == 8 and eng.edit_count() == n0


def test_corridor_first_keeps_the_pieces(case, tmp_path, monkeypatch):
    """Build here at an end facing the 8-residue gap: the corridor's piece and its closed holes are the step (before:
    the corridor was kept only as one chain joining both anchors, and the walk went on)."""
    eng, h, ca0, part = _gap(case, tmp_path)
    _structor_gives(case, eng, monkeypatch, [7, 8, 9, 10])
    n0 = eng.edit_count()
    out = h("grow_step", residue=3, sequence=case["seq"], step=5)
    assert out["built"] == 8 and out["corridor"]["how"].startswith("corridor (pieces)"), out
    assert out["stopped"] in ("the gap closed", "the gap filled, its junction open") and eng.nres == 16
    assert eng.edit_count() == n0 + 1                                 # (one undo)


def _saved_like_engine(eng, tmp_path):
    """The autosave (current.pdb) and state.json hold what the engine holds: its residues, its history."""
    import json
    import os
    d = os.path.join(str(tmp_path), "model_edit")
    st = json.load(open(os.path.join(d, "state.json")))
    assert len(st["history"]) == len(eng.history), (len(st["history"]), len(eng.history))
    pdb = open(os.path.join(d, "current.pdb")).read().splitlines()
    assert sum(1 for x in pdb if x.startswith(("ATOM", "HETATM")) and x[12:16].strip() == "CA") == eng.nres


def _open_fill(monkeypatch):
    from celeris import modelstretch as ms
    real = ms.fill_gap

    def open_fill(*a, **k):
        out = real(*a, **k)
        return dict(out, closed=False, remaining=0, c_n_a=5.0)
    monkeypatch.setattr(ms, "fill_gap", open_fill)


def test_build_missing_takes_back_an_open_fill_too(case, tmp_path, monkeypatch):
    """Build missing parts' Structor path refills the holes between pieces (_rest_by_fill_gap): an open fill with every
    residue placed is not kept there either, on the model or on disk."""
    eng, h, ca0, part = _gap(case, tmp_path)
    _structor_gives(case, eng, monkeypatch, [7, 8, 9, 10])
    _open_fill(monkeypatch)
    j = SimpleNamespace(data_path=str(tmp_path))
    cres = mg.corridor_gap(None, j, eng, part, partial=True)
    assert cres["ok"] and eng.nres == 12, cres
    out = mg._rest_by_fill_gap(None, j, eng, part, cres)
    assert eng.nres == 12 and "Fill gap" not in str(out["how"]), out
    _saved_like_engine(eng, tmp_path)


def test_walk_side_fill_takes_back_an_open_fill(case, tmp_path, monkeypatch):
    """The walk stopping 3 short of the next piece hands the hole to Fill gap: a fill that places every residue and
    leaves its junction open is not kept, on the model or on disk."""
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=[7, 8, 9])                     # A 8-10: a gap of 3 after A 7 (index 6)
    monkeypatch.setattr(mg, "_grow_step", lambda *a, **k: dict(built=0, stopped="a test stop", end=6, side=1, residues=[]))
    _open_fill(monkeypatch)
    n0, h0 = eng.nres, len(eng.history)
    out = h("grow_step", residue=6, sequence=case["seq"], step=5)
    assert out["closed_gap"]["remaining"] == 3 and not out.get("joined") and out["built"] == 0, out
    assert out["closed_gap"]["taken_back"] and out["closed_gap"]["c_n_a"] is None, out
    assert eng.nres == n0 and len(eng.history) == h0
    _saved_like_engine(eng, tmp_path)


def test_corridor_first_without_a_side_continues_from_the_end_given(case, tmp_path, monkeypatch):
    """grow_step on the gap's N-side end (A 4) with no side (the API's build_here): the corridor's step goes on from
    that end's side (before: from the gap's far side)."""
    from celeris import modelstretch as ms

    def refuse(*a, **k):
        raise ValueError("not now")
    eng, h, ca0, part = _gap(case, tmp_path)
    _structor_gives(case, eng, monkeypatch, [7, 8, 9, 10])
    monkeypatch.setattr(ms, "fill_gap", refuse)
    out = h("grow_step", residue=3, sequence=case["seq"], step=5)
    assert out["built"] == 4 and out["side"] == 1, out


def test_pieces_clear_the_anchors_and_each_other(case, tmp_path, monkeypatch):
    """A piece's backbone on the anchor's atoms (the anchor not the one it joins) is cut there; two pieces whose
    backbones overlap are not both kept; a piece's end closer to its neighbour than a peptide allows is dropped."""
    eng, h, ca0, part = _gap(case, tmp_path)
    a = int(part["residue"])
    at = eng.T.res_atoms[a]
    P = np.array([eng.x[at["O"]] + [0.0, 0.0, 0.3 + 3.8 * t] for t in range(4)])
    seg = [dict(ca=p, n=p - [1.2, 0.0, 0.0], c=p + [1.2, 0.0, 0.0]) for p in P]
    n, why = mg._clash_trim(eng, mg._backbone(P, np.array([x["n"] for x in seg]), np.array([x["c"] for x in seg])), set())
    assert n == 0 and why, why                                  # (anchor a's atoms count unless the piece joins it)
    bb = mg._backbone(P, np.array([x["n"] for x in seg]), np.array([x["c"] for x in seg]))
    assert mg._pieces_clear(bb, [3, 4, 5, 6], [(9, np.array(bb[0][:3]))]) == 0
    assert mg._pieces_clear(bb, [3, 4, 5, 6], [(4, np.array(bb[0][:3]) + 50.0)]) == 4
    pa, pb = ca0[3], ca0[12]
    runs = [[dict(number=str(k), named_by="sequence", ca=pa + [0.5, 0.0, 0.0] if k == 1 else ca0[3 + k]) for k in (1, 2, 3, 4)]]
    kept = mg._corridor_pieces(runs, 8, pa, pb)
    assert kept and kept[0][0] == 2, kept                       # (residue 1 0.5 A from the anchor's C-alpha: dropped)


def test_clash_relaxation_only_for_an_acceptor_oxygen(case, tmp_path):
    """The new N 1.5 A from a protein O stops; 1.9 A from another N, or 2.0 A from a carbon, stops; 1.9 A from a water
    or ion O stops (no relaxation); 1.9 A from a protein O does not."""
    eng, _ = _engine(case, tmp_path)
    at = eng.T.res_atoms[8]
    for name, dist, stops in (("O", 1.5, True), ("N", 1.9, True), ("CB", 2.0, True), ("O", 1.9, False)):
        B = _far_backbone(eng)
        B[0] = eng.x[at[name]] + np.array([dist, 0.0, 0.0])
        k, why = mg._clash_trim(eng, [B], set())
        assert (k == 0) == stops, (name, dist, k, why)
    acc = mg._acceptor_o(eng)
    o = at["O"]
    assert acc[o]
    rn = np.asarray(eng.T.res_name).astype(object)
    rn[8] = "HOH"
    eng.T.res_name = rn
    assert not mg._acceptor_o(eng)[o]
    B = _far_backbone(eng)
    B[0] = eng.x[o] + np.array([1.9, 0.0, 0.0])
    assert mg._clash_trim(eng, [B], set())[0] == 0


def test_a_refined_backbone_on_another_residue_is_a_clash(case, tmp_path):
    """After refinement: a new residue's O 1.5 A from a residue three along's C-alpha is a clash, 2.05 A from its N (an
    H-bond pair a little short) is not, 1.4 A is; chain neighbours are not."""
    eng, _ = _engine(case, tmp_path)
    assert mg._backbone_clash(eng, [5, 6]) is None
    at5, at8 = eng.T.res_atoms[5], eng.T.res_atoms[8]
    eng.x[at5["O"]] = eng.x[at8["CA"]] + np.array([1.5, 0.0, 0.0])
    assert mg._backbone_clash(eng, [4, 5]) == 1
    far = np.asarray(eng.x, float).max(0) + 50.0                       # (the pair alone, away from the model)
    eng.x[at8["N"]] = far
    eng.x[at5["O"]] = far + np.array([0.0, 0.0, 2.05])                 # (O to N 2.05 A: a short hydrogen bond, no clash)
    ok = mg._backbone_clash(eng, [5]) is None
    eng.x[at5["O"]] = far + np.array([0.0, 0.0, 1.4])                  # (1.4 A: a clash)
    assert ok and mg._backbone_clash(eng, [5]) == 0


def test_whole_gap_and_new_piece_refuse_a_refined_backbone_clash(case, tmp_path, monkeypatch):
    """The whole-gap splice (Structor's path / the corridor joining both anchors) and a new piece at a point pass the
    refined backbone through _backbone_clash: refused, nothing kept, when it reports a clash."""
    eng, h, ca0, part = _gap(case, tmp_path)
    _structor_gives(case, eng, monkeypatch, list(range(5, 13)))
    monkeypatch.setattr(mg, "_backbone_clash", lambda e, new, why=None: why.update(text="O of A 5 1.00 A from GLY A 9 O") or 0)
    n0, h0 = eng.nres, len(eng.history)
    out = mg.corridor_gap(None, SimpleNamespace(data_path=str(tmp_path)), eng, part, partial=False)
    assert not out["ok"] and "clashes" in out["why"] and "GLY A 9 O" in out["why"], out
    assert eng.nres == n0 and len(eng.history) == h0
    eng2, h2 = _engine(case, tmp_path / "b")
    h2("delete_residues", residues=list(range(4, 16)))
    out = h2("grow_step", point=ca0[12].tolist(), vox=False, radius=8.0)
    assert out["built"] == 0 and "clashes" in str(out["stopped"]) and "GLY A 9 O" in str(out["stopped"]) and eng2.nres == 4, out


def test_refined_backbone_relaxes_only_complementary_hbond_pairs(case, tmp_path):
    """After refinement a new O 1.8 A from another O, or a new N 1.8 A from another N, is a clash (named in why); a new N
    and an O, or a new O and a backbone N, HBOND_CLASH_A + 0.05 apart pass, - 0.05 apart do not."""
    eng, _ = _engine(case, tmp_path)
    at5, at8 = eng.T.res_atoms[5], eng.T.res_atoms[8]
    assert str(eng.T.res_name[5]) != "PRO" and str(eng.T.res_name[8]) != "PRO"
    far = np.asarray(eng.x, float).max(0) + 50.0
    x0 = eng.x.copy()

    def pair(a, b, d):
        eng.x[:] = x0
        eng.x[at8[b]] = far
        eng.x[at5[a]] = far + np.array([0.0, 0.0, d])
        why = {}
        return mg._backbone_clash(eng, [5], why), why.get("text", "")
    t, text = pair("O", "O", 1.8)
    assert t == 0 and text.startswith("O of A") and text.endswith(f"{eng.T.res_name[8]} A {mg._num(eng, 8)} O"), text
    assert pair("N", "N", 1.8)[0] == 0
    lim = mg.HBOND_CLASH_A
    assert pair("N", "O", lim + 0.05)[0] is None and pair("O", "N", lim + 0.05)[0] is None
    assert pair("N", "O", lim - 0.05)[0] == 0 and pair("O", "N", lim - 0.05)[0] == 0


def test_backbone_clash_spares_metals_and_tests_unbonded_index_neighbours(case, tmp_path):
    """A backbone O 2.1 A from a Mg (metal coordination) is no clash; the residue after a hole (next by index, not by
    number, its N far from the C) is not a chain neighbour, so a new O on it is a clash; a bonded next residue whose
    number skips one is."""
    eng, h = _engine(case, tmp_path)
    at5, at9 = eng.T.res_atoms[5], eng.T.res_atoms[9]
    el = np.asarray(eng.model.element).astype(object)
    mg_atom = at9["CB"]
    el[mg_atom] = "MG"
    eng.model.element = el
    eng.x[mg_atom] = eng.x[at5["O"]] + np.array([2.1, 0.0, 0.0])
    assert mg._backbone_clash(eng, [5]) is None
    eng2, h2 = _engine(case, tmp_path / "b")
    h2("delete_residues", residues=[6, 7, 8])                      # (A 7-9 gone: index 6 is now A 10)
    a5, a6 = eng2.T.res_atoms[5], eng2.T.res_atoms[6]
    eng2.x[a6["CA"]] = eng2.x[a5["O"]] + np.array([1.5, 0.0, 0.0])
    assert mg._backbone_clash(eng2, [5]) == 0
    eng3, _ = _engine(case, tmp_path / "c")
    rs = np.asarray(eng3.model.resseq).astype(object)
    rs[eng3.res_start[6]:] = [str(int(str(v).strip()) + 1) for v in rs[eng3.res_start[6]:]]
    eng3.model.resseq = rs                                          # (A 7 onward renumbered: 6 to 8, still bonded)
    assert mg._num(eng3, 6) - mg._num(eng3, 5) == 2
    assert mg._backbone_clash(eng3, [5]) is None


def _far_backbone(eng):
    return np.asarray(eng.x, float).max(0) + 50.0 + np.arange(15, dtype=float).reshape(5, 3)


def test_clash_rule_before_refinement(case, tmp_path):
    """A new N 1.9 A from another residue's O (an H-bond pair) and a new O 1.0 A from another atom do not stop a step; a
    new C-alpha 1.9 A from another residue's C-beta does."""
    eng, _ = _engine(case, tmp_path)
    at = eng.T.res_atoms[8]
    o, cb = eng.x[at["O"]], eng.x[at["CB"]]
    B = _far_backbone(eng)
    B[0] = o + np.array([1.9, 0.0, 0.0])
    assert mg._clash_trim(eng, [B], set()) == (1, None)
    B = _far_backbone(eng)
    B[3] = eng.x[at["CA"]] + np.array([1.0, 0.0, 0.0])
    assert mg._clash_trim(eng, [B], set()) == (1, None)
    B = _far_backbone(eng)
    B[1] = cb + np.array([1.9, 0.0, 0.0])
    k, why = mg._clash_trim(eng, [B], set())
    assert k == 0 and "a clash with A" in why, why


def test_pieces_with_holes_left_go_on_from_a_free_end(case, tmp_path, monkeypatch):
    """Fill gap refusing the holes: the step keeps the piece, stops nowhere (stopped None) and names a free chain end to
    go on from; the next step from there runs."""
    from celeris import modelbuild as mb, modelstretch as ms
    eng, h, ca0, part = _gap(case, tmp_path)
    _structor_gives(case, eng, monkeypatch, [7, 8, 9, 10])
    real = ms.fill_gap

    def refuse(*a, **k):
        raise ValueError("not now")
    monkeypatch.setattr(ms, "fill_gap", refuse)
    out = h("grow_step", residue=3, sequence=case["seq"], step=5)
    assert out["built"] == 4 and out["stopped"] is None and mb.terminus(eng, out["end"]) != 0, out
    monkeypatch.setattr(ms, "fill_gap", real)
    h("grow_step", residue=out["end"], sequence=case["seq"], step=5)


def test_an_open_fill_with_every_residue_placed_is_taken_back(case, tmp_path, monkeypatch):
    """Fill gap places a hole's residues but its junction stays open (C - N 5 A): that fill is undone (no redo left),
    the piece stays, the hole is reported open."""
    from celeris import modelstretch as ms
    eng, h, ca0, part = _gap(case, tmp_path)
    _structor_gives(case, eng, monkeypatch, [7, 8, 9, 10])
    real = ms.fill_gap

    def open_fill(*a, **k):
        out = real(*a, **k)
        return dict(out, closed=False, remaining=0, c_n_a=5.0)
    monkeypatch.setattr(ms, "fill_gap", open_fill)
    n0, u0 = eng.edit_count(), getattr(eng, "undos", 0)
    out = mg.corridor_gap(None, SimpleNamespace(data_path=str(tmp_path)), eng, part, partial=True)
    assert out["ok"] and "Fill gap" not in out["how"] and eng.nres == 12 and out["built"] == 4, out
    assert not eng.future and eng.edit_count() == n0 + 1 and getattr(eng, "undos", 0) == u0
    _saved_like_engine(eng, tmp_path)
    nums = np.asarray(eng.model.resseq).astype(str)[eng.res_start].astype(int)
    at = [list(nums).index(n) for n in (7, 8, 9, 10)]
    assert np.linalg.norm(_ca(eng)[at] - ca0[6:10], axis=1).max() < 1.0
