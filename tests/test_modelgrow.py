# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar's Build here (celeris/modelgrow.py) on the CPU: an ideal 16-residue helix in its synthetic map, Structor's
candidates given (the true C-alphas, N, C and types; the tests' linker joins them in order), parts of the helix deleted
and built again through the editor's ops: a fully built region adds nothing, a half-built one builds only its empty half
(within 1 A, the sequence's types, one undo per step), another chain's density is never built over, sequence-free types
(the network's guesses / poly-Ala), a new piece at a point, Build missing parts (a gap and a missing end), and the
detector's tiles run piece by piece giving the whole map's peaks.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelgrow.py
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import modelgrow as mg
from celeris import modelzone as mz

from test_modelbuild import _helix_case
from test_modelrefine import APIX, RES, SILENT
from test_structor import candidates_of, tiny_weights

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    w = tiny_weights(tmp_path_factory.mktemp("w") / "w.pt")
    seq, m, v, o = _helix_case()
    return dict(seq=seq, m=m, v=v, o=o, w=w)


def _engine(case, tmp_path, model=None):
    m = case["m"] if model is None else model
    eng = mz.ZoneEngine(m, case["v"], APIX, case["o"], RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    eng._grow_source = dict(weights=case["w"], candidates=candidates_of(case["m"], shift=case["o"], stray=False))
    j = SimpleNamespace(data_path=str(tmp_path))
    return eng, (lambda op, **q: mz._handle(None, j, eng, op, q))


def _ca(eng):
    return np.array([eng.x[eng.T.res_atoms[r]["CA"]] for r in range(eng.nres)])


def test_fully_built_region_adds_nothing(case, tmp_path):
    eng, h = _engine(case, tmp_path)
    for r in (15, 0):
        out = h("grow_step", residue=r, sequence=case["seq"])
        assert out["built"] == 0 and out["stopped"] == "nothing unbuilt here", out
        assert out["scan"]["unbuilt"] == 0 and out["scan"]["dropped_built"] > 0
    out = h("grow_step", point=_ca(eng)[8].tolist(), vox=False)
    assert out["built"] == 0 and out["stopped"] == "nothing unbuilt here"
    assert eng.nres == 16 and eng.edit_count() == 0


def test_half_built_builds_only_the_empty_half(case, tmp_path):
    eng, h = _engine(case, tmp_path)
    ca0, names0 = _ca(eng), np.asarray(eng.T.res_name).astype(str).copy()
    h("delete_residues", residues=list(range(8, 16)))
    kept = _ca(eng).copy()
    r, steps = 7, 0
    while True:
        n0 = eng.edit_count()
        out = h("grow_step", residue=r, sequence=case["seq"], step=4)
        steps += 1
        if not out["built"]:
            break
        assert eng.edit_count() == n0 + 1 and out["named_by"] == ["sequence"] * out["built"]
        r = out["end"]
        assert steps < 6
    assert out["stopped"] == "nothing unbuilt here", out
    assert eng.nres == 16 and (np.asarray(eng.T.res_name).astype(str) == names0).all()
    d = np.linalg.norm(_ca(eng) - ca0, axis=1)
    assert d[8:].max() < 1.0 and np.linalg.norm(_ca(eng)[:8] - kept, axis=1).max() < 1.0, np.round(d, 2)
    n = eng.nres
    h("undo")                                                    # one step = one undo
    assert eng.nres == n - 4


def test_another_chains_density_is_not_built_over(case, tmp_path):
    """Chain A = the helix's residues 1-8, chain B = its residues 11-16: from A's end the two residues between are built
    and the step stops at B's free N end; B's density is never built over (a second chain, as a symmetry copy would be)."""
    from dataclasses import replace
    from celeris import modelval as mv
    m = case["m"]
    num = np.asarray(m.resseq).astype(str).astype(int)
    rows = np.flatnonzero((num <= 8) | (num >= 11))
    two = mv.subset(m, rows)
    two = replace(two, chain=np.where(np.asarray(two.resseq).astype(str).astype(int) >= 11, "B", "A"))
    eng, h = _engine(case, tmp_path, model=two)
    ca0 = _ca(_engine(case, tmp_path / "f")[0])
    xb = eng.x[np.asarray(eng.model.chain).astype(str) == "B"].copy()
    out = h("grow_step", residue=7, sequence=case["seq"])
    assert out["built"] == 2 and out["stopped"] == "another chain end reached", out
    assert not out.get("joined")                                 # (B 11 follows A 10 by number, but it is another chain:
    assert np.array_equal(eng.x[np.asarray(eng.model.chain).astype(str) == "B"], xb)   # never moved, never joined)
    assert eng.nres == 16 and [str(eng.model.chain[eng.res_start[r]]) for r in (8, 9, 10)] == ["A", "A", "B"]
    d = np.linalg.norm(_ca(eng)[8:10] - ca0[8:10], axis=1)
    # residue 10 is not bonded to B's N end, so the contact term holds its C 3.3 A from that N (1.33 A in the helix):
    # it lies 0.93 - 1.01 A from its helix place (CPU / GPU map, sigmas 1.5 x / 1.0 x), residue 9 0.46 - 0.53 A
    assert d[0] < 1.0 and d[1] < 1.25, np.round(d, 3)
    out = h("grow_step", residue=9, sequence=case["seq"])
    assert out["built"] == 0 and eng.nres == 16, out


def test_sequence_free_types(case, tmp_path):
    eng, h = _engine(case, tmp_path)
    names0 = np.asarray(eng.T.res_name).astype(str).copy()
    h("delete_residues", residues=list(range(12, 16)))
    out = h("grow_step", residue=11, types="predicted", step=4)
    assert out["built"] == 4 and out["named_by"] == ["network guess"] * 4
    assert list(np.asarray(eng.T.res_name).astype(str)[12:16]) == list(names0[12:16])
    h("undo")
    out = h("grow_step", residue=11, types="ala", step=3)
    assert out["built"] == 3 and list(np.asarray(eng.T.res_name).astype(str)[12:15]) == ["ALA"] * 3


def test_n_end_and_new_piece(case, tmp_path):
    eng, h = _engine(case, tmp_path)
    ca0 = _ca(eng)
    h("delete_residues", residues=list(range(0, 4)))
    out = h("grow_step", residue=0, sequence=case["seq"], step=5)  # (the N end: 4 residues before it)
    assert out["built"] == 4 and out["side"] == -1, out
    assert np.linalg.norm(_ca(eng) - ca0, axis=1).max() < 1.0
    eng2, h2 = _engine(case, tmp_path / "b")
    h2("delete_residues", residues=list(range(4, 16)))
    out = h2("grow_step", point=ca0[12].tolist(), vox=False, radius=8.0)
    assert out["new_chain"] == "B" and out["built"] >= mg.NEW_MIN, out
    got = _ca(eng2)[4:]
    d = np.linalg.norm(got[:, None] - ca0[None], axis=2).min(1)
    assert d.max() < 1.0, np.round(d, 2)


def test_missing_parts_and_build_missing(case, tmp_path):
    eng, h = _engine(case, tmp_path)
    ca0, names0 = _ca(eng), np.asarray(eng.T.res_name).astype(str).copy()
    h("delete_residues", residues=[5, 6, 7, 8, 14, 15])
    mp = h("missing_parts", sequence=case["seq"])
    got = {(p["kind"], p["m"], p["types"]) for p in mp["parts"]}
    assert got == {("gap", 4, case["seq"][5:9]), ("c_end", 2, case["seq"][14:])}, mp
    n0 = eng.edit_count()
    out = h("build_missing", sequence=case["seq"], which="A:gap:6-9", compare=False)
    assert eng.edit_count() == n0 + 1 and eng.nres == 14             # (a gap built: one undo)
    h("undo")
    assert eng.nres == 10
    out = h("build_missing", sequence=case["seq"], compare=False)
    assert not out["left"] and all(d["built"] == d["part"]["m"] for d in out["done"]), out["done"]
    gap = next(d for d in out["done"] if d["part"]["kind"] == "gap")
    assert gap["how"] == "structor" and gap["measure"]["closed"], gap
    assert eng.nres == 16 and (np.asarray(eng.T.res_name).astype(str) == names0).all()
    assert np.linalg.norm(_ca(eng) - ca0, axis=1).max() < 1.0
    # the newest model files go with the answer (the editor's download links name their revision)
    assert out["autosaved"] and out["autosaved"]["revision"] == eng.files_revision
    assert all("autosaved" not in d for d in out["done"])


def test_tiles_piece_by_piece_equal_the_whole_map(case, tmp_path):
    """structor_nets.Tiles: the tiles run box by box give the whole map's peaks, a box's peaks are the whole map's in
    it, and dense() is one whole pass."""
    from celeris import structor as so
    from celeris import structor_nets as sn
    W = so.load_weights(case["w"], "cpu", log=SILENT)
    v = np.pad(case["v"], 20)
    vv, sp = sn.prepare(v, (APIX,) * 3, "cpu")
    st = W.settings
    a = sn.dense(vv, W.detector, st["thr"], "cpu", st["halo"])
    T = sn.Tiles(vv, W.detector, st["thr"], "cpu", st["halo"])
    n = np.asarray(vv.shape)
    box = (n // 4, n // 2 + 8)
    T.run(box=box)
    b = T.peaks(box=box)
    inside = np.all((a["vox"] >= box[0]) & (a["vox"] < box[1]), 1)
    assert {tuple(x) for x in a["vox"][inside]} == {tuple(x) for x in b["vox"]}
    T.run(box=(np.zeros(3, int), n // 2))
    T.run()
    c = T.peaks()
    for k in a:
        assert np.array_equal(a[k], c[k]), k


def test_short_leftover_gap_closed_by_fill_gap(case, tmp_path):
    eng, h = _engine(case, tmp_path)
    ca0 = _ca(eng)
    c = eng._grow_source["candidates"]
    n = len(c["ca"])
    keep = np.ones(n, bool)
    keep[[7, 8]] = False                                         # no Structor node for residues 8-9: the chain stops at 7
    eng._grow_source["candidates"] = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in c.items()}
    h("delete_residues", residues=[6, 7, 8, 9])
    n0 = eng.edit_count()
    r, total = 5, 0
    for _ in range(4):                                           # (the step that finds no further node closes the rest)
        out = h("grow_step", residue=r, sequence=case["seq"])
        total += out["built"]
        if out.get("stopped"):
            break
        r = out["end"]
    out["built"] = total
    assert eng.edit_count() == n0 + 2                            # (a step, then the step with the hand-over: one undo each)
    assert "closed_gap" in out, {k: out.get(k) for k in ("built", "stopped", "end", "side", "joined", "meets", "note")}
    assert out["closed_gap"]["gap"] <= mg.CLOSE_LEFT and out["closed_gap"]["closed"], out
    assert out["built"] == 4 and out["stopped"] == "the gap closed" and eng.nres == 16
    assert np.linalg.norm(_ca(eng)[6:10] - ca0[6:10], axis=1).max() < 1.5
    h("undo")
    assert eng.nres == 13                                        # (the hand-over step taken back whole)


def _walk_to_stop(case, tmp_path, seq, limit=None):
    eng, h = _engine(case, tmp_path)
    c = eng._grow_source["candidates"]
    n = len(c["ca"])
    keep = np.ones(n, bool)
    keep[[7, 8]] = False
    eng._grow_source["candidates"] = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in c.items()}
    h("delete_residues", residues=[6, 7, 8, 9])
    r = 5
    for _ in range(4):
        out = h("grow_step", residue=r, sequence=seq, **({} if limit is None else dict(limit=limit)))
        if out.get("stopped"):
            break
        r = out["end"]
    return eng, out


def test_hand_over_keeps_the_sequence_register(case, tmp_path):
    """The hand-over closes a gap only when both anchors' places in the sequence leave exactly the gap's residues
    between them: one residue more in the sequence than the numbering has room for is not closed (a residue would be
    lost); a sequence that starts earlier than the numbering (the same residues between the anchors) is."""
    eng, out = _walk_to_stop(case, tmp_path, case["seq"][:8] + "G" + case["seq"][8:])
    assert not out.get("closed_gap") and "not closed" in out.get("gap_note", ""), out.get("gap_note")
    assert eng.nres < 16
    eng, out = _walk_to_stop(case, tmp_path / "b", "MKP" + case["seq"])
    assert out.get("closed_gap", {}).get("closed"), {k: out.get(k) for k in ("built", "stopped", "closed_gap", "gap_note")}
    names = np.asarray(eng.T.res_name).astype(str)
    from celeris.modelgeom import ONE
    assert "".join(ONE.get(x, "X") for x in names[:16]) == case["seq"][:16]


def test_hand_over_respects_the_limit(case, tmp_path):
    """A walk under a residue budget does not hand over a gap larger than what is left of it."""
    eng, out = _walk_to_stop(case, tmp_path, case["seq"], limit=1)
    assert out["built"] <= 1 and not out.get("closed_gap")


def test_corridor_fills_a_long_gap(case, tmp_path):
    """corridor_gap: the Structor pipeline on the gap's density corridor (from the map and the model only) builds the 8
    missing residues from anchor to anchor, spliced and refined in one edit; a complete chain has no corridor."""
    from celeris import modelstretch as ms
    eng, h = _engine(case, tmp_path)
    ca0 = _ca(eng)
    h("delete_residues", residues=list(range(4, 12)))
    G = ms.gap_ends(eng, 3)
    part = dict(residue=G["a"], b=G["b"], m=G["m"], chain=G["chain"], types=case["seq"][4:12])
    mask, why = mg._corridor_mask(eng, part, mg.BUILT_ZONE_A)
    assert mask is not None and mask.sum() > 0, why
    n0 = eng.edit_count()
    j = SimpleNamespace(data_path=str(tmp_path))
    out = mg.corridor_gap(None, j, eng, part)
    assert out["ok"] and out["how"] == "corridor" and out["measure"]["closed"], out
    assert eng.nres == 16 and np.linalg.norm(_ca(eng)[4:12] - ca0[4:12], axis=1).max() < 1.0
    mg._one_undo(j, eng, n0, "corridor")
    assert eng.edit_count() == n0 + 1


def test_a_failed_refinement_leaves_nothing_open(case, tmp_path, monkeypatch):
    """A refinement that fails at Accept takes the step's splice back: nothing open, nothing kept, a next step runs."""
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=list(range(12, 16)))
    n0, nres = eng.edit_count(), eng.nres
    real = eng.accept

    def broken(**kwargs):
        eng.live.finish()
        eng.live = None
        raise ValueError("the refinement failed: test")
    monkeypatch.setattr(eng, "accept", broken)
    with pytest.raises(ValueError, match="refinement failed"):
        h("grow_step", residue=11, sequence=case["seq"], step=2)
    assert eng.build_open is None and eng.live is None and eng.pending is None
    assert eng.nres == nres and eng.edit_count() == n0
    monkeypatch.setattr(eng, "accept", real)
    assert h("grow_step", residue=11, sequence=case["seq"], step=2)["built"] == 2


def test_a_refused_step_is_never_kept(case, tmp_path):
    """A step whose refined backbone falls under the floor is taken back before anything is kept: no history entry, no
    Redo, no saved state."""
    import os
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=list(range(12, 16)))
    n0, nres = eng.edit_count(), eng.nres
    out = h("grow_step", residue=11, sequence=case["seq"], step=2, floor=99.0)
    assert out["built"] == 0 and "refined backbone" in out["stopped"] or "the map at the new backbone" in out["stopped"], out
    assert eng.nres == nres and eng.edit_count() == n0 and not eng.future


def test_compare_keeps_structors_gap_when_fill_gap_refuses(case, tmp_path, monkeypatch):
    """Build missing parts with compare: Fill gap refusing the gap keeps Structor's result (built again after the
    trial's undo), not nothing."""
    from celeris import modelstretch as ms
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=[5, 6, 7, 8])

    def refuse(*a, **k):
        raise ValueError("Fill gap refuses (test)")
    monkeypatch.setattr(ms, "fill_gap", refuse)
    out = h("build_missing", sequence=case["seq"], which="A:gap:6-9", compare=True)
    d = out["done"][0]
    assert d["how"] == "structor" and d["built"] == 4 and eng.nres == 16, d


def test_gap_numbers_insertion_codes_and_used_numbers(case, tmp_path):
    """A gap whose end has an insertion code, or whose numbers are used by another residue of the chain, is listed
    with numbering False and its reason, and Build missing parts refuses it."""
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=[5, 6, 7, 8])
    rs = np.asarray(eng.model.resseq).astype(object)
    a4 = np.asarray(eng.T.atom_res) == 4
    rs[a4] = "5A"
    eng.model.resseq = rs
    p = next(x for x in h("missing_parts", sequence=case["seq"])["parts"] if x["kind"] == "gap")
    assert p["numbering"] is False and "insertion code" in p["numbering_note"], p
    out = h("build_missing", sequence=case["seq"], which=p["key"], compare=False)
    assert out["done"][0]["built"] == 0 and "insertion code" in out["done"][0]["stopped"] and eng.nres == 12
    rs[a4] = "5"
    rs[np.asarray(eng.T.atom_res) == 11] = "7"                    # (the chain's last residue numbered inside the gap)
    eng.model.resseq = rs
    p = next(x for x in h("missing_parts", sequence=case["seq"])["parts"] if x["kind"] == "gap")
    assert p["numbering"] is False and "used already" in p["numbering_note"], p


def test_parked_conformers_are_off_limits(case, tmp_path):
    """Atoms of another alternate conformer kept aside (written back on save) count as model: a candidate on them is
    not built and a new residue may not clash with them."""
    eng, h = _engine(case, tmp_path)
    ca0 = _ca(eng)
    h("delete_residues", residues=list(range(12, 16)))
    from celeris import modelval as mv
    m = case["m"]
    from dataclasses import replace
    num = np.asarray(m.resseq).astype(str).astype(int)
    rows = np.flatnonzero(num == 14)                             # (residue 14's atoms as a conformer B of residue 12,
    k12 = eng._res_key(11)                                       # kept aside: it sits where residue 14 goes)
    P = mv.subset(m, rows)
    P = replace(P, chain=np.full(len(rows), k12[0]), resseq=np.full(len(rows), k12[1]), resname=np.full(len(rows), k12[2]),
                altloc=np.full(len(rows), "B"))
    fr = {n: eng.x[i].copy() for n, i in eng.T.res_atoms[11].items() if n in ("N", "CA", "C", "CB")}
    eng.parked = dict(model=P, frames={k12: fr})
    assert len(mg._parked_xyz(eng)) == len(rows)
    out = h("grow_step", residue=11, sequence=case["seq"], step=4)
    assert out["built"] <= 2, out                                # (residue 14's place is taken by the other conformer)
    got = _ca(eng)[12:]
    assert not len(got) or np.linalg.norm(got - ca0[14], axis=1).min() > 1.0


def test_failed_tile_runs_again(case, tmp_path):
    """A tile whose detector pass fails is not marked done: the next run does it."""
    from celeris import structor as so
    from celeris import structor_nets as sn
    W = so.load_weights(case["w"], "cpu", log=SILENT)
    vv, sp = sn.prepare(np.pad(case["v"], 20), (APIX,) * 3, "cpu")
    st = W.settings
    T = sn.Tiles(vv, W.detector, st["thr"], "cpu", st["halo"])
    real = T.model.features
    calls = {"n": 0}

    def flaky(x):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("out of memory (test)")
        return real(x)
    T.model.features = flaky
    with pytest.raises(RuntimeError):
        T.run()
    T.model.features = real
    T.run()
    a = sn.dense(vv, W.detector, st["thr"], "cpu", st["halo"])
    c = T.peaks()
    for k in a:
        assert np.array_equal(a[k], c[k]), k


def test_stale_end_from_another_tab_is_refused(case, tmp_path):
    """The page's next step names its end (key) and the model it saw (model_edits): a model changed meanwhile, or an
    end that is now another residue, is refused; a side already linked is refused."""
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=list(range(12, 16)))
    out = h("grow_step", residue=11, sequence=case["seq"], step=2)
    assert out["end_key"] == "A:14" and out["model_edits"] == eng.edit_count()
    h("delete_residues", residues=[0])                           # (another tab: every index after it moves)
    with pytest.raises(ValueError, match="model changed"):
        h("grow_step", residue=out["end"], side=out["side"], key=out["end_key"], model_edits=out["model_edits"],
          sequence=case["seq"])
    with pytest.raises(ValueError, match="linked already"):
        h("grow_step", residue=5, side=1, sequence=case["seq"])


def test_a_walk_that_stops_hands_a_long_gap_to_the_corridor(case, tmp_path, monkeypatch):
    """A Build here step that stops at a gap of more than CLOSE_LEFT residues (a sequence given) runs Structor on the
    gap's corridor: the 8 residues built from anchor to anchor in the step's one edit, the gap closed."""
    eng, h = _engine(case, tmp_path)
    ca0 = _ca(eng)
    h("delete_residues", residues=list(range(4, 12)))
    monkeypatch.setattr(mg, "_grow_step", lambda prj, j, e, r, *a: dict(built=0, residues=[], end=r, side=1,
                                                                        stopped="no unbuilt fragment continues the chain"))
    n0 = eng.edit_count()
    out = h("grow_step", residue=3, sequence=case["seq"])
    assert out["corridor"]["ok"] and out["built"] == 8 and out["joined"], out.get("corridor")
    assert eng.nres == 16 and np.linalg.norm(_ca(eng)[4:12] - ca0[4:12], axis=1).max() < 1.0
    assert eng.edit_count() == n0 + 1
    out = h("grow_step", residue=3, sequence=case["seq"][:6] + "G" + case["seq"][6:])   # (a complete chain: nothing)
    assert out["built"] == 0 and eng.nres == 16


def test_build_here_at_a_long_gap_runs_the_corridor_first(case, tmp_path):
    """Build here from an end facing an 8-residue gap of its chain (a sequence given; CORRIDOR_FIRST lowered for the
    16-residue helix): Structor on the corridor closes it in one step and one edit; without a sequence the walk runs as
    before."""
    import pytest as _pt
    mp = _pt.MonkeyPatch()
    mp.setattr(mg, "CORRIDOR_FIRST", 6)
    eng, h = _engine(case, tmp_path)
    ca0 = _ca(eng)
    h("delete_residues", residues=list(range(4, 12)))
    n0 = eng.edit_count()
    out = h("grow_step", residue=3, sequence=case["seq"])
    assert out["built"] == 8 and out["joined"] and out["corridor"]["how"] == "corridor", out.get("corridor")
    assert eng.edit_count() == n0 + 1 and eng.nres == 16
    assert np.linalg.norm(_ca(eng)[4:12] - ca0[4:12], axis=1).max() < 1.0
    eng2, h2 = _engine(case, tmp_path / "b")
    h2("delete_residues", residues=list(range(4, 12)))
    out = h2("grow_step", residue=3, types="ala", step=3)
    assert "corridor" not in out and out["built"] == 3
    mp.undo()
