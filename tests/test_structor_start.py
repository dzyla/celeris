# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor on top of a start model (celeris/structor_start.py) on the CPU: the 45-residue test fragment's synthetic map,
the detector's candidates given (the fragment's C-alphas, N, C and types; the tests' linker joins them in order), a
partial start model: the map traced as without it, the start residues kept and the traced ones taken only where it has
none, in the sequence's register, a misfit loop of the start model dropped and taken from the trace, a start residue
off the trace replaced where the map favours the traced one, a gap the trace leaves closed by Build missing parts, the
start residues held in the refinement; the job with a start input / start_file; without a start model the result is the one before the
start model existed (fingerprints from the baseline implementation).

    CELERIS_DEVICE=cpu pytest -q tests/test_structor_start.py
"""
import hashlib
import json
import os

import numpy as np
import pytest
import torch

from celeris import modelval as mv
from celeris import structor as so
from celeris import structor_start as ss
from celeris import structor_trace as tr

from test_modelrefine import APIX, RES, SILENT, synth
from test_structor import _residues, _seq, _truth, candidates_of, tiny_weights

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    m = _truth()
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = np.asarray(m.xyz, np.float64) - o                  # Structor's frame: voxel 0 at 0 A
    rs = np.char.strip(np.asarray(y.resseq).astype(str)).astype(int)
    y.resseq = (rs - rs.min() + 1).astype(str)                 # chain A, numbered 1-45 as the sequence
    y.chain = np.full(len(y), "A")
    w = tiny_weights(tmp_path_factory.mktemp("w") / "w.pt")
    return dict(m=m, v=v, o=o, y=y, seq=_seq(m), w=w, c=candidates_of(y))


def _nums(m):
    return np.char.strip(np.asarray(m.resseq).astype(str)).astype(int)


def _res(m, lo, hi):
    n = _nums(m)
    return mv.subset(m, np.flatnonzero((n >= lo) & (n <= hi)))


def _ca(m):
    nm = np.char.strip(np.asarray(m.name).astype(str))
    k = np.flatnonzero(nm == "CA")
    return {(str(m.chain[i]), int(str(m.resseq[i]).strip())): np.asarray(m.xyz[i], float) for i in k}


def _start(case, model, trim=ss.TRIM):
    kept, info = ss.trim(model, case["v"], APIX, trim, log=SILENT)
    return ss.Start(kept, {"P": case["seq"]}, {"P": 1}, info=info, log=SILENT,
                    trimmed=mv.subset(model, ~ss.start_mask(model, kept)))


def _build(case, start, **kw):
    a = dict(weights=case["w"], dev="cpu", candidates=case["c"], refine=False, log=SILENT, start=start)
    a.update(kw)
    return so.build(case["v"], APIX, RES, {"P": case["seq"]}, **a)


def test_start_kept_missing_built_misfit_rebuilt(case, tmp_path):
    """Start = residues 1-30 with 12-16 moved 6 A out of their density: 12-16 are trimmed; of the traced residues
    12-16 and 31-45 are taken, in the sequence's register, into the start's chain A; the kept start residues are where
    they were."""
    y = case["y"]
    st0 = _res(y, 1, 30)
    bad = np.isin(_nums(st0), np.arange(12, 17))
    st0.xyz = np.asarray(st0.xyz).copy()
    st0.xyz[bad] += np.array([6.0, 0.0, 0.0])
    S = _start(case, st0)
    assert S.info["trimmed"] == 5 and S.info["kept"] == 25, S.info
    assert sorted(int(k.split(":")[1]) for k in S.info["dropped"]) == list(range(12, 17))
    r = _build(case, S, workdir=str(tmp_path / "fill"))
    st = r["stats"]
    si = st["start"]
    assert si["traced"] == 45 and si["taken"] == 20 and si["into_start_chains"] == 20, si
    assert si["held"] == 25 and si["zone"] == 0 and si["reach"] == 0 and si["swapped"] == 0, si
    assert si["runs"] == 1 and si["runs_matched"] == 1
    b = r["built"]
    truth = _ca(y)
    got = _ca(b)
    assert set(got) == {("A", k) for k in range(1, 46)}, sorted(got)
    names = {(str(b.chain[i]), int(str(b.resseq[i]).strip())): str(b.resname[i]) for i in range(len(b))}
    inv = {x: k for k, x in tr.THREE.items()}
    assert "".join(inv[names[("A", k)]] for k in range(1, 46)) == case["seq"]         # register right
    d = np.array([np.linalg.norm(got[("A", k)] - truth[("A", k)]) for k in range(1, 46)])
    assert d.max() < 1.0, np.round(d, 2)                                              # the misfit loop rebuilt
    kept = ss.start_mask(b, S.model)
    nm = np.char.strip(np.asarray(b.name).astype(str))
    side = ~np.isin(nm, ["N", "C", "O"])                     # (junction peptides set again: N / C / O may move)
    ref = {(str(c), str(n).strip(), str(a).strip()): x for c, n, a, x in zip(S.model.chain, S.model.resseq, S.model.name,
                                                                           np.asarray(S.model.xyz))}
    moved = [np.linalg.norm(np.asarray(b.xyz[i]) - ref[(str(b.chain[i]), str(b.resseq[i]).strip(), nm[i])])
             for i in np.flatnonzero(kept & side)]
    assert max(moved) < 1e-3                                  # (the editor engine keeps float32)
    rows = {(x["chain"], x["number"]): x["named_by"] for x in r["rows"]}
    assert rows[("A", 5)] == "start model" and rows[("A", 14)] == "sequence" and rows[("A", 40)] == "sequence"
    assert st["residues"] == 45 and st["residues_placed"] == 45 and st["chains"] == 1


def test_short_gap_filled_by_build_missing(case, tmp_path):
    """Start = residues 1-37 and 40-45, the detector finding nothing at 38-39: the trace leaves the gap, and Build
    missing parts closes it between the anchors."""
    y = case["y"]
    n = _nums(y)
    st0 = mv.subset(y, np.flatnonzero((n <= 37) | (n >= 40)))
    S = _start(case, st0)
    assert S.info["kept"] == 43
    c = candidates_of(mv.subset(y, np.flatnonzero(~np.isin(n, [38, 39]))))
    r = _build(case, S, candidates=c, workdir=str(tmp_path / "fill"))
    si = r["stats"]["start"]
    assert si["fill"]["parts"] == 1 and si["fill"]["built"] == 2 and si["fill"]["left"] == 0, si["fill"]
    got, truth = _ca(r["built"]), _ca(y)
    assert set(got) == {("A", k) for k in range(1, 46)}
    assert max(np.linalg.norm(got[("A", k)] - truth[("A", k)]) for k in (38, 39)) < 1.0
    assert sum(1 for x in r["rows"] if x["named_by"] == "filled") == 2


def test_parts_to_build_and_close_gaps(case):
    """parts_to_build: the gap 38-39 (anchors in reach, density between them) is to be built; with 40-45 moved 30 A
    away its anchors are out of reach. close_gaps closes the first through the density, without the editor, the new
    C-alphas within 1 A of the truth, residues of the sequence's types truncated at CB."""
    from dataclasses import replace
    y = case["y"]
    n = _nums(y)
    m = mv.subset(y, np.flatnonzero((n <= 37) | (n >= 40)))
    z = ss._zmap(case["v"])
    parts = ss.parts_to_build(m, z, APIX, {"A": (case["seq"], 0)})
    assert [(p["kind"], p["m"], p["why"]) for p in parts] == [("gap", 2, None)], parts
    out, done = ss.close_gaps(m, z, APIX, parts)
    assert done == {"A:gap:38-39": 2}
    got, truth = _ca(out), _ca(y)
    assert set(got) == {("A", k) for k in range(1, 46)}
    assert max(np.linalg.norm(got[("A", k)] - truth[("A", k)]) for k in (38, 39)) < 1.0
    names = {int(str(r).strip()): str(x) for r, x in zip(out.resseq, out.resname)}
    inv = {x: k for k, x in tr.THREE.items()}
    assert "".join(inv[names[k]] for k in (38, 39)) == case["seq"][37:39]
    far = np.asarray(m.xyz, np.float64).copy()
    far[_nums(m) >= 40] += np.array([30.0, 0.0, 0.0])
    p2 = ss.parts_to_build(replace(m, xyz=far), z, APIX, {"A": (case["seq"], 0)})
    assert [p["why"] for p in p2 if p["kind"] == "gap"] == ["the anchors are further apart than the gap's residues reach"]


def test_finish_options(case):
    """With a start model the second refinement holds the start residues at HOLD_SECOND x the hold, and both use
    FINISH_REFINE (Refine model in map's defaults); plain mode passes neither (structor.build)."""
    S = _start(case, case["y"])
    o = ss.finish_options(S, case["v"], APIX, 1.0)
    assert o["refine_kw"] == ss.FINISH_REFINE
    assert (o["extra2"] is None) == (ss.HOLD_SECOND == 0)


def test_start_residues_off_the_trace_replaced(case, tmp_path):
    """Start = every residue, 20-22 moved 4 A, trimming off: the traced 20-22 read the map better and replace them
    (SWAP); the other start residues stay."""
    y = case["y"]
    st0 = mv.subset(y, np.arange(len(y)))
    st0.xyz = np.asarray(st0.xyz).copy()
    st0.xyz[np.isin(_nums(st0), [20, 21, 22])] += np.array([0.0, 4.0, 0.0])
    S = _start(case, st0, trim=0.0)
    assert S.info["kept"] == 45
    r = _build(case, S, workdir=str(tmp_path / "fill"))
    si = r["stats"]["start"]
    assert si["swapped"] == 3 and si["taken"] == 3 and si["held"] == 42, si
    got, truth = _ca(r["built"]), _ca(y)
    assert set(got) == set(truth) and max(np.linalg.norm(got[k] - truth[k]) for k in truth) < 1.0
    assert sum(1 for x in r["rows"] if x["named_by"] == "start model") == 42


def test_trimmed_residues_put_back_where_the_trace_has_none(case, tmp_path):
    """Start = every residue trimmed hard (1.0 x the median drops about half), the detector finding nothing at 20-30: the
    trimmed residues there are put back as start residues, the others are taken from the trace; nothing is missing."""
    y = case["y"]
    n = _nums(y)
    S = _start(case, y, trim=1.0)
    gone = {int(k.split(":")[1]) for k in S.info["dropped"]}
    hole = gone & set(range(20, 31))
    assert hole and gone - hole, sorted(gone)
    c = candidates_of(mv.subset(y, np.flatnonzero(~((n >= 20) & (n <= 30)))))
    r = _build(case, S, candidates=c, fill=False)
    si = r["stats"]["start"]
    assert si["restored"] >= len(hole), si
    got, truth = _ca(r["built"]), _ca(y)
    assert set(got) == set(truth) and max(np.linalg.norm(got[k] - truth[k]) for k in truth) < 1.0
    named = {x["number"]: x["named_by"] for x in r["rows"]}
    assert all(named[k] == "start model" for k in hole)


def test_whole_start_adds_nothing_and_is_held(case, tmp_path):
    """A start model with every residue: nothing is traced, nothing filled; refined with the start residues held (the
    reference restraints counted in the refinement), it stays within 0.5 A."""
    S = _start(case, case["y"])
    assert S.info["kept"] == 45 and not S.info["trimmed"]
    r = _build(case, S, refine=True, iters=3, side_chains=False, workdir=str(tmp_path / "fill"))
    assert r["stats"]["start"]["taken"] == 0 and r["stats"]["start"]["held"] == 45 and r["stats"]["residues"] == 45
    assert r["refine_stages"]["refine1"].get("extra_restraints", 0) > 100
    got, truth = _ca(r["refined"]), _ca(case["y"])
    assert max(np.linalg.norm(got[k] - truth[k]) for k in truth) < 0.5


def test_numbering_offset_carried_on(case, tmp_path):
    """A start chain numbered 100 on from the sequence's 1 (B 101-125): the new residues continue its numbering."""
    from dataclasses import replace
    st0 = _res(case["y"], 1, 25)
    st0 = replace(st0, chain=np.full(len(st0), "B"), resseq=np.array([str(int(x) + 100) for x in st0.resseq]))
    S = _start(case, st0)
    assert S.chains["B"]["offset"] == 100
    r = _build(case, S, workdir=str(tmp_path / "fill"))
    got = _ca(r["built"])
    assert set(got) == {("B", k) for k in range(101, 146)}


def test_hold_terms_pairs():
    m = _truth()
    f = ss.hold_terms(m, 2.0)
    from celeris import restraints as rs
    T = rs.build(m)
    ex = f(T, T.x0, torch.device("cpu"))
    assert len(ex) == 6 and len(ex[0]) > 100 and float(ex[4][0]) == 2.0
    assert ss.hold_terms(m, 0.0) is None


# ------------------------------------------------------------------------------------------------- homomers, residue ids, swaps
def _shifted(m, chain, d):
    from dataclasses import replace
    return replace(mv.subset(m, np.arange(len(m))), chain=np.full(len(m), chain),
                   xyz=np.asarray(m.xyz, np.float64) + np.asarray(d, np.float64))


def _rows(m, entity="P"):
    R = ss.residue_table(m)
    return [dict(chain=str(c), number=n, entity=entity, residue=str(x), named_by="sequence", detector_score=None,
                 type_probability=None) for c, n, x in zip(R["chain"], R["num"], R["name"])]


def test_homomer_runs_go_to_the_nearest_copy(case, monkeypatch):
    """Two copies (A, B 40 A apart) both missing 15-18; two traced runs of 15-18 that repeat no start residue, the
    first beside B, the second beside A, each within reach of both copies (REACH_A raised): each goes to its own copy,
    none is dropped."""
    from celeris.modelzone import cat_models
    y = case["y"]
    n = _nums(y)
    gap = np.isin(n, [15, 16, 17, 18])
    a, b = mv.subset(y, np.flatnonzero(~gap)), _shifted(mv.subset(y, np.flatnonzero(~gap)), "B", (40.0, 0, 0))
    monkeypatch.setattr(ss, "REACH_A", 40.0)
    S = ss.Start(cat_models([a, b]), {"P": case["seq"]}, {"P": 2}, log=SILENT)
    assert set(S.chains) == {"A", "B"}
    run = mv.subset(y, np.flatnonzero(gap))
    new = cat_models([_shifted(run, "X", (40.0, 0, 0)), _shifted(run, "Y", (0, 0, 0))])
    m, rows, info = S.combine(new, _rows(new))
    assert info["taken"] == 8 and info["held"] == 0 and info["new_chains"] == 0, info
    got, truth = _ca(m), _ca(y)
    for k in range(15, 19):
        assert np.linalg.norm(got[("A", k)] - truth[("A", k)]) < 1e-6
        assert np.linalg.norm(got[("B", k)] - truth[("A", k)] - np.array([40.0, 0, 0])) < 1e-6


def test_residue_ids_kept_apart_and_renumbered_in_full():
    """residue_table: A:12 then A1:2 are two residues (no joined key); a chain renumbered by the sequence keeps every
    digit of its new numbers (1-9 -> 12-16, 25-28, not cut to one character)."""
    from dataclasses import replace
    m = _truth()
    y = mv.subset(m, np.arange(len(m)))
    rs = np.char.strip(np.asarray(y.resseq).astype(str)).astype(int)
    y = replace(y, resseq=(rs - rs.min() + 1).astype(str), chain=np.full(len(y), "A"))
    two = mv.subset(y, np.flatnonzero(np.isin(_nums(y), [12, 13])))
    two = replace(two, chain=np.where(_nums(two) == 13, "A1", "A"),
                  resseq=np.where(_nums(two) == 13, "2", "12").astype(str))
    R = ss.residue_table(two)
    assert len(R["aa"]) == 2 and list(R["chain"]) == ["A", "A1"] and R["rid"] == ["12", "2"]
    seq = _seq(m)
    pick = mv.subset(y, np.flatnonzero(np.isin(_nums(y), list(range(12, 17)) + list(range(25, 29)))))
    old = _nums(pick)
    order = {v: k + 1 for k, v in enumerate(sorted(set(old.tolist())))}
    pick = replace(pick, resseq=np.array([str(order[v]) for v in old]))           # numbered 1-9 (one character)
    S = ss.Start(pick, {"P": seq}, {"P": 1}, log=SILENT)
    assert S.renumbered == ["A"], (S.renumbered, S.chains)
    assert sorted(set(_nums(S.model).tolist())) == list(range(12, 17)) + list(range(25, 29))


def test_swap_kept_when_the_replacement_is_out_of_reach(case):
    """Start = every residue, 21 moved 4 A off and its neighbours 20 / 22 moved 2.9 A (still agreeing with the trace):
    the traced 21 reads the map better but lies out of reach of the start's 20 / 22, so the start's 21 stays (it must not be dropped
    with nothing taking its place)."""
    y = case["y"]
    st0 = mv.subset(y, np.arange(len(y)))
    X = np.asarray(st0.xyz, np.float64).copy()
    n = _nums(st0)
    ca = _ca(y)
    X[n == 21] += np.array([0.0, 4.0, 0.0])
    for k in (20, 22):
        u = ca[("A", k)] - ca[("A", 21)]
        X[n == k] += 2.9 * u / np.linalg.norm(u)
    st0.xyz = X
    S = _start(case, st0, trim=0.0)
    m, rows, info = S.combine(y, _rows(y), vol=case["v"], apix=APIX)
    have = {int(x) for x in S.R["num"]} | {int(str(x).strip()) for x in m.resseq}
    assert have == set(range(1, 46)), sorted(set(range(1, 46)) - have)
    assert info["swapped"] == 0 and 21 in {int(x) for x in S.R["num"]}, info


def test_restore_keeps_trimmed_chain_ids_and_insertion_codes(case):
    """A start chain trimmed away whole (L, 3 residues: under PIECE_MIN) keeps its name: a separate traced chain named
    L is renamed and L's residues are put back; residues 10A (kept) and 10B (trimmed) are two residues, 10B put back."""
    from dataclasses import replace
    from celeris.modelzone import cat_models
    y = case["y"]
    n = _nums(y)
    small = mv.subset(y, np.flatnonzero(np.isin(n, [1, 2, 3])))
    small = replace(small, chain=np.full(len(small), "L"))
    big = mv.subset(y, np.flatnonzero(n >= 10))
    m0 = cat_models([small, big])
    S = _start(case, m0)
    assert "L" not in set(S.R["chain"].tolist())
    far = _shifted(mv.subset(y, np.flatnonzero(np.isin(n, [5, 6, 7]))), "L", (80.0, 0, 0))
    far = replace(far, resseq=np.array([str(int(x) - 4) for x in far.resseq]))          # L 1-3, far away
    m, rows, info = S.combine(far, _rows(far, entity=""))
    assert "L" not in set(np.asarray(m.chain).astype(str).tolist()) and info["restored"] == 3, info
    assert {int(x) for x, c in zip(S.R["num"], S.R["chain"]) if c == "L"} == {1, 2, 3}
    # insertion codes: 10A kept, 10B trimmed -> put back
    ab = mv.subset(y, np.flatnonzero(np.isin(n, [10, 11])))
    ab = replace(ab, chain=np.full(len(ab), "Q"), resseq=np.where(_nums(ab) == 10, "10A", "10B").astype(str))
    nb = _nums(mv.subset(y, np.flatnonzero(np.isin(n, [10, 11])))) == 11
    S2 = ss.Start(mv.subset(ab, np.flatnonzero(~nb)), {}, {}, log=SILENT, trimmed=mv.subset(ab, np.flatnonzero(nb)))
    _, _, i2 = S2.combine(None, [])
    assert i2["restored"] == 1 and S2.R["rid"] == ["10A", "10B"], (i2, S2.R["rid"])


def test_hold_keys_tell_a_water_from_a_carbonyl():
    """A water O numbered as a protein residue (same chain and number) does not become the carbonyl O's reference."""
    from dataclasses import replace
    from celeris import restraints as rs
    from celeris.modelzone import cat_models
    m = _truth()
    T = rs.build(m)
    base = ss.hold_terms(m, 1.0)(T, T.x0, torch.device("cpu"))
    k = int(np.flatnonzero(np.char.strip(np.asarray(m.name).astype(str)) == "O")[3])
    w = mv.subset(m, np.array([k]))
    w = replace(w, resname=np.array(["HOH"]), het=np.array([True]), element=np.array(["O"]),
                xyz=np.asarray(w.xyz, np.float64) + 50.0)
    got = ss.hold_terms(cat_models([m, w]), 1.0)(T, T.x0, torch.device("cpu"))
    assert len(got[0]) == len(base[0]) and torch.equal(got[2], base[2])
    keys = ss.atom_keys(cat_models([m, w]))
    assert keys[k] != keys[-1] and len(set(keys)) == len(keys)


def test_start_hand_fit_and_loading():
    """start_hand: a start job's hand only where it was placed in this map (map, map_path, class), none elsewhere and
    for a file; read_fit high in the map's density, ~0 off it; prepare keeps occupancies of atoms without an altloc;
    gzipped model names; a start without protein refused (_start_protein)."""
    from dataclasses import replace
    src = dict(map=ss.map_key(1, "", 0), mirrored=True, flipped=None)
    assert ss.start_hand(src, ss.map_key("1", "", "0")) == "mirrored"
    assert ss.start_hand(dict(src, mirrored=False), ss.map_key(1, "", 0)) == "as given"
    assert ss.start_hand(src, ss.map_key(2, "", 0)) is None and ss.start_hand(src, ss.map_key(1, "", 2)) is None
    assert ss.start_hand(dict(src, map=None), ss.map_key(1, "", 0)) is None
    m = _truth()
    v, o = synth(m)
    y = replace(mv.subset(m, np.arange(len(m))), xyz=np.asarray(m.xyz, np.float64) - o)
    assert ss.read_fit(y, v, APIX) > ss.FIT_MIN_Z
    assert ss.read_fit(replace(y, xyz=np.asarray(y.xyz) + 200.0), v, APIX) < ss.FIT_MIN_Z
    from celeris.modelzone import cat_models       # one chain fitted, two equal copies off the map: the fitted one counts
    three = cat_models([replace(y, chain=np.full(len(y), "A")), _shifted(y, "B", (200.0, 0, 0)), _shifted(y, "C", (0, 200.0, 0))])
    assert ss.read_fit(three, v, APIX) < ss.FIT_MIN_Z
    assert ss.read_fit(three, v, APIX, chains=True) == pytest.approx(ss.read_fit(y, v, APIX))
    occ = np.ones(len(y))
    alt = np.full(len(y), "", dtype="U1")
    n = _nums(y)
    occ[n == n.max()] = 0.5
    alt[n == n.min()] = "A"
    occ[n == n.min()] = 0.6
    p = ss.prepare(replace(y, occ=occ, altloc=alt))
    assert np.all(p.occ[_nums(p) == n.max()] == 0.5) and np.all(p.occ[_nums(p) == n.min()] == 1.0)
    assert all(ss.is_model_file(f"x{e}") for e in (".mmcif.gz", ".ent.gz", ".cif.gz", ".pdb.gz"))
    assert ss.protein_residues(y) == 45
    assert ss.protein_residues(replace(y, resname=np.full(len(y), "A"))) == 0


def test_job_refuses_a_start_off_the_map_or_in_the_other_hand(session, tmp_path):
    """A start file shifted out of the map's density, or the setting hand mirrored for a start placed in the map as
    given: the job fails before building (the start model reads no density); a start file without protein is refused
    when the job is made."""
    from dataclasses import replace
    from celeris import jobs
    p, j = session["p"], session["j"]
    part = mv.read_model(session["part"])
    off = str(tmp_path / "off.cif")
    mv.write_cif(off, replace(part, xyz=np.asarray(part.xyz, np.float64) + 300.0))
    sett = dict(weights=session["w"], iters=3, side_chains=False, q_scores=False, validate=False)
    from celeris.scheduler import run_job
    for extra in (dict(start_file=off), dict(start_file=session["part"], hand="mirrored")):
        job = jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(sett, **extra))
        with pytest.raises(ValueError, match="does not sit in this map's density"):
            run_job(p, job.id, log=SILENT)
        assert p.job(job.id).status == "failed", extra
    rna = str(tmp_path / "rna.cif")
    mv.write_cif(rna, replace(part, resname=np.full(len(part), "A")))
    with pytest.raises(ValueError, match="no protein"):
        jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(sett, start_file=rna))


# ------------------------------------------------------------------------------------------------- gap closing and swaps
def _anchor(ca, name, chain, num):
    """A residue of N, CA, C, O (and CB unless GLY) with its C-alpha at ca and the other atoms on its -z side."""
    from celeris import modelbuild as mb
    ca = np.asarray(ca, np.float64)
    off = {"N": (-1.0, 0, -1.0), "CA": (0, 0, 0), "C": (1.0, 0, -1.0), "O": (1.0, 0, -2.2), "CB": (0, 1.0, -1.0)}
    names = ["N", "CA", "C", "O"] + ([] if name == "GLY" else ["CB"])
    return mb._make(names, [x[0] for x in names], [ca + np.asarray(off[k]) for k in names], name, chain, num, 20.0)


def _two_gaps(peak=5.0, anchors=5.0):
    """Two chains, each a gap of one residue between two anchors 6 A apart, crossed: A's ring of places for the missing
    C-alpha and B's meet at S, the one density peak between them (z map, 1 A voxels)."""
    from scipy.ndimage import gaussian_filter
    from celeris.modelzone import cat_models
    o = np.array([12.0, 12.0, 12.0])
    S = o + (3.0, 0.0, 2.0)
    # With alanine at this bend the gap CB sat 2.15 A from the preceding carbonyl O.
    res = [_anchor(o + (0, 0, 0), "GLY", "A", 1), _anchor(o + (6, 0, 0), "GLY", "A", 3),
           _anchor(o + (3, -3, 0), "GLY", "B", 1), _anchor(o + (3, 3, 0), "GLY", "B", 3)]
    m = cat_models(res)
    z = np.zeros((28, 28, 28), np.float32)
    for x, w in [(S, peak)] + [(p, anchors) for p in np.asarray(m.xyz)]:
        i = np.round(np.asarray(x)).astype(int)
        z[i[2], i[1], i[0]] += w
    z = gaussian_filter(z, 0.8)
    z *= max(peak, anchors) / max(float(z.max()), 1e-9) if max(peak, anchors) > 0 else 0.0
    return m, z, S


def test_close_gaps_two_copies_never_share_density_and_flat_corridors_stay_open():
    """Two copies' gaps whose places for the missing residue meet at one density peak: the first closed takes it, the
    second does not put a C-alpha on the first's atoms (before: both at the same coordinates). Anchors reading no
    density (a flat map): no gap is to be built and none is closed (before: a path through the zero map)."""
    m, z, S = _two_gaps()
    seqs = {"A": ("GGG", 0), "B": ("GGG", 0)}
    parts = ss.parts_to_build(m, z, 1.0, seqs)
    assert [(p["key"], p["why"]) for p in parts] == [("A:gap:2-2", None), ("B:gap:2-2", None)], parts
    out, done = ss.close_gaps(m, z, 1.0, parts)
    assert "A:gap:2-2" in done
    nm = np.char.strip(np.asarray(out.name).astype(str))
    rs = np.char.strip(np.asarray(out.resseq).astype(str))
    ch = np.asarray(out.chain).astype(str)
    a2 = np.asarray(out.xyz)[(ch == "A") & (rs == "2")]
    assert np.linalg.norm(np.asarray(out.xyz)[(ch == "A") & (rs == "2") & (nm == "CA")][0] - S) < 1.5
    b2 = (ch == "B") & (rs == "2") & (nm == "CA")
    if b2.any():                                                # (B closed elsewhere: outside A's new atoms' zone)
        from celeris import modelgrow as mg
        assert np.linalg.norm(a2 - np.asarray(out.xyz)[b2][0], axis=1).min() > mg.BUILT_ZONE_A
    flat = np.zeros_like(z)
    p0 = ss.parts_to_build(m, flat, 1.0, seqs)
    assert [p["why"] for p in p0] == ["an anchor reads no density"] * 2, p0
    _, d0 = ss.close_gaps(m, flat, 1.0, [dict(p, why=None) for p in p0])
    assert d0 == {}


def test_close_gaps_rebuilds_a_missing_anchor_oxygen():
    """An anchor without its carbonyl O: the gap is closed and the anchor gets its O (before: the gap was skipped)."""
    from celeris.modelzone import cat_models
    m, z, S = _two_gaps()
    ch = np.asarray(m.chain).astype(str)
    nm = np.char.strip(np.asarray(m.name).astype(str))
    rs = np.char.strip(np.asarray(m.resseq).astype(str))
    a = mv.subset(m, np.flatnonzero((ch == "A") & ~((rs == "1") & (nm == "O"))))
    parts = ss.parts_to_build(a, z, 1.0, {"A": ("GGG", 0)})
    out, done = ss.close_gaps(a, z, 1.0, parts)
    assert done == {"A:gap:2-2": 1}
    R = ss.residue_table(out)
    assert R["rid"] == ["1", "2", "3"] and np.isfinite(R["O"]).all()
    o1 = np.char.strip(np.asarray(out.name).astype(str))[R["starts"][0]:R["ends"][0]].tolist()
    assert o1.count("O") == 1
    del cat_models


def test_long_gaps_are_not_searched_and_points_come_in_bounded_passes(monkeypatch):
    """A gap longer than PATH_MAX is refused before any density search (before: the search box of a 120-residue gap
    spans the map: several full-box arrays); _Free.points gives the same voxels in passes of any size."""
    from dataclasses import replace
    m, z, S = _two_gaps()
    a = mv.subset(m, np.flatnonzero(np.asarray(m.chain).astype(str) == "A"))
    a = replace(a, resseq=np.where(np.char.strip(np.asarray(a.resseq).astype(str)) == "3", "122", "1").astype(str))
    calls = []
    real = ss._Free.points
    monkeypatch.setattr(ss._Free, "points", lambda self, *x, **k: calls.append(x) or real(self, *x, **k))
    parts = ss.parts_to_build(a, z, 1.0, {"A": ("G" * 122, 0)})
    assert [p["why"] for p in parts] == [f"longer than {ss.PATH_MAX} residues: not built on a start model"], parts
    assert calls == []
    monkeypatch.undo()
    free = ss._Free(m, z, 1.0)
    ref = free.points(S, 9.0, 0.1)
    monkeypatch.setattr(ss, "POINTS_CHUNK", 37)
    got = free.points(S, 9.0, 0.1)
    assert len(ref) and np.array_equal(ref, got)
    e = (np.asarray(m.xyz[1]), np.asarray(m.xyz[6]), 8.6)
    monkeypatch.setattr(ss, "POINTS_CHUNK", 1 << 20)
    full = free.points(0.5 * (np.asarray(e[0]) + e[1]), 4.3, 0.1, ellipse=e)
    monkeypatch.setattr(ss, "POINTS_CHUNK", 11)
    assert np.array_equal(full, free.points(0.5 * (np.asarray(e[0]) + e[1]), 4.3, 0.1, ellipse=e))


def test_swap_not_lost_to_a_water_of_the_same_number(case):
    """Start = every residue, 21 moved 4 A off its density (the traced 21 replaces it), and a water HOH A:21 far away:
    the replacement survives combine and merge (before: merge dropped it as a clash with the water, a hole at 21)."""
    from dataclasses import replace
    from celeris.modelzone import cat_models
    y = case["y"]
    st0 = mv.subset(y, np.arange(len(y)))
    X = np.asarray(st0.xyz, np.float64).copy()
    X[_nums(st0) == 21] += np.array([0.0, 4.0, 0.0])
    st0.xyz = X
    w = mv.subset(y, np.array([0]))
    w = replace(w, resname=np.array(["HOH"]), het=np.array([True]), element=np.array(["O"]), name=np.array(["O"]),
                resseq=np.array(["21"]), xyz=np.asarray(w.xyz, np.float64) + np.array([0.0, 0.0, 15.0]))
    S = _start(case, cat_models([st0, w]), trim=0.0)
    m, rows, info = S.combine(y, _rows(y), vol=case["v"], apix=APIX)
    assert info["swapped"] == 1, info
    merged, _ = ss.merge(S.model, m)
    R = ss.residue_table(merged)
    prot = {int(n) for n, a in zip(R["num"], R["aa"]) if a}
    assert prot == set(range(1, 46)), sorted(set(range(1, 46)) - prot)
    assert sum(1 for x in R["name"] if x == "HOH") == 1
    k = [i for i, a in enumerate(R["aa"]) if a and R["num"][i] == 21][0]
    assert np.linalg.norm(R["CA"][k] - _ca(y)[("A", 21)]) < 1e-6


def test_renumbered_chain_trimmed_residues_put_back():
    """A kept residue 10A makes the chain renumbered by the sequence; residues 20-22 moved off their density are
    trimmed and nothing replaces them: they are put back under their place in the sequence (before: lost)."""
    from dataclasses import replace
    m = _truth()
    v, o = synth(m)
    y = replace(mv.subset(m, np.arange(len(m))), xyz=np.asarray(m.xyz, np.float64) - o, chain=np.full(len(m), "A"))
    rs = np.char.strip(np.asarray(y.resseq).astype(str)).astype(int)
    rs = rs - rs.min() + 1
    X = np.asarray(y.xyz, np.float64).copy()
    X[np.isin(rs, [20, 21, 22])] += np.array([7.0, 0.0, 0.0])
    y = replace(y, xyz=X, resseq=np.where(rs == 10, "10A", rs.astype(str)).astype(str))
    kept, info = ss.trim(y, v, APIX, ss.TRIM, log=SILENT)
    gone = sorted({int(k.split(":")[1]) for k in info["dropped"] if k.split(":")[1] != "None"})
    assert {20, 21, 22} <= set(gone), info
    S = ss.Start(kept, {"P": _seq(m)}, {"P": 1}, info=info, log=SILENT, trimmed=mv.subset(y, ~ss.start_mask(y, kept)))
    assert S.renumbered == ["A"], S.renumbered
    _, _, i2 = S.combine(None, [])
    assert i2["restored"] == len(gone), (i2, gone)
    assert sorted(int(x) for x in S.R["num"]) == list(range(1, 46))
    assert {S.R["num"][r] - 1 for r in S.chains["A"]["pos"]} == set(S.chains["A"]["pos"].values())


def test_chains_in_density_leave_out_a_copy_off_the_map(case):
    """A 45-residue chain in the map and a 30-residue copy outside the box: the whole model's median reads well above
    FIT_MIN_Z (the old whole-model check passed it), the copy reads ~0 and is left out whatever start_trim."""
    from celeris.modelzone import cat_models
    y = case["y"]
    far = _shifted(_res(y, 1, 30), "B", (300.0, 0, 0))
    both = cat_models([y, far])
    assert ss.read_fit(both, case["v"], APIX) > ss.FIT_MIN_Z
    lines = []
    kept, off = ss.chains_in_density(both, case["v"], APIX, log=lines.append)
    assert set(off) == {"B"} and off["B"] < ss.FIT_MIN_Z and set(np.asarray(kept.chain).astype(str)) == {"A"}
    assert len(kept) == len(y) and any("start chain B" in x and "left out" in x for x in lines)
    same, none = ss.chains_in_density(y, case["v"], APIX)
    assert none == {} and same is y


def test_gzipped_model_refused_past_its_inflated_cap(session, tmp_path, monkeypatch):
    """A gzipped model is inflated in passes and refused past MODEL_GZ_MAX (before: inflated whole in memory, the
    upload limit counting compressed bytes): read_model (the job) refuses it; the submission's line scan stops at the
    first protein C-alpha, and refuses a file without one past the cap."""
    import gzip
    from dataclasses import replace
    from celeris import jobs
    p, j = session["p"], session["j"]
    raw = open(session["part"], "rb").read()
    gz = str(tmp_path / "part.cif.gz")
    with gzip.open(gz, "wb") as f:
        f.write(raw)
    rna = str(tmp_path / "rna.cif")
    mv.write_cif(rna, replace(mv.read_model(session["part"]), resname=np.full(len(mv.read_model(session["part"])), "A")))
    rgz = str(tmp_path / "rna.cif.gz")
    with gzip.open(rgz, "wb") as f:
        f.write(open(rna, "rb").read())
    assert len(mv.read_model(gz)) == len(mv.read_model(session["part"]))
    monkeypatch.setattr(mv, "MODEL_GZ_MAX", len(raw) // 2)
    with pytest.raises(ValueError, match="inflates to more than"):
        mv.read_model(gz)
    assert ss.has_protein(gz)
    with pytest.raises(ValueError, match="more than"):
        jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(weights=session["w"], start_file=rgz))


def test_start_file_leaving_the_project_follows_the_lane(tmp_path, monkeypatch):
    """On a cluster node: start_file ../models/a.cif is taken from the dashboard's project folder through the lane's
    pairs, so a models folder mapped elsewhere is found (before: read beside the node's project folder)."""
    import json
    from types import SimpleNamespace
    from celeris import lanepaths
    from celeris.project import Project
    node_prj = tmp_path / "node" / "prj"
    other = tmp_path / "elsewhere" / "models"
    node_prj.mkdir(parents=True)
    other.mkdir(parents=True)
    m = _truth()
    mv.write_cif(str(other / "a.cif"), m)
    monkeypatch.setenv(lanepaths.ENV, json.dumps([["/dash/prj", str(node_prj)], ["/dash/models", str(other)]]))
    prj = SimpleNamespace(root=str(node_prj))
    prj.abs = lambda r: Project.abs(prj, r)
    src = ss.source(prj, "../models/a.cif")
    assert os.path.samefile(src["path"], other / "a.cif") and src["job"] is None


def test_job_leaves_out_a_start_chain_off_the_map(session, tmp_path):
    """start_file = the part in the map plus two copies far outside it, start_trim 0: the job runs (the whole model's
    median backbone reads ~0), the copies are left out (the run's summary and warnings say so), nothing of them put
    back."""
    from celeris import jobs
    from celeris.modelzone import cat_models
    p, j = session["p"], session["j"]
    part = mv.read_model(session["part"])
    two = str(tmp_path / "two.cif")
    mv.write_cif(two, cat_models([part, _shifted(part, "B", (300.0, 0, 0)), _shifted(part, "C", (0, 300.0, 0))]))
    nj = _run(p, jobs.new_job(p, "Structor", {"map": j.params["map"]},
                              dict(weights=session["w"], iters=3, side_chains=False, q_scores=False, validate=False,
                                   start_file=two, start_trim=0.0)))
    S = p.summary_of(nj)
    assert set(S["start"]["chains_off_map"]) == {"B", "C"} and S["start"]["residues_kept"] == 30, S["start"]
    assert any("left out" in w for w in S.get("warnings") or []), S.get("warnings")


def test_job_keeps_a_start_file_inside_its_own_data_folder(session):
    """The start file stored in the job's data/NNN/structor_fill/ (the folder name the editor engine also
    uses): the job removes only its own working folder, the start file and its folder stay."""
    import shutil
    from celeris import jobs
    p, j = session["p"], session["j"]
    sett = dict(weights=session["w"], iters=3, side_chains=False, q_scores=False, validate=False, start_fill=False)
    job = jobs.new_job(p, "Structor", {"map": j.params["map"]}, sett)
    d = os.path.join(job.data_path, "structor_fill")
    os.makedirs(d, exist_ok=True)
    mine = os.path.join(d, "start.cif")
    shutil.copy(session["part"], mine)
    p.set_params(job, start_file=mine)
    nj = _run(p, p.job(job.id))
    assert os.path.isfile(mine) and p.summary_of(nj)["start"]["residues_kept"] == 30
    assert [f for f in os.listdir(nj.data_path) if f.startswith("structor_fill")] == ["structor_fill"]


# ------------------------------------------------------------------------------------------------- edge cases
def test_swap_not_lost_to_an_incomplete_hetatm_gly_of_the_same_number(case):
    """As the water case, the A:21 residue far away an incomplete HETATM GLY (CA and O only): it is no polymer residue
    (residue kind = amino acid with N, CA, C and no HETATM record), so the replacement survives merge (before: the
    GLY's name made it a clash)."""
    from dataclasses import replace
    from celeris.modelzone import cat_models
    y = case["y"]
    st0 = mv.subset(y, np.arange(len(y)))
    X = np.asarray(st0.xyz, np.float64).copy()
    X[_nums(st0) == 21] += np.array([0.0, 4.0, 0.0])
    st0.xyz = X
    nm = np.char.strip(np.asarray(y.name).astype(str))
    g = mv.subset(y, np.flatnonzero((_nums(y) == 1) & np.isin(nm, ["CA", "O"])))
    g = replace(g, resname=np.full(len(g), "GLY"), het=np.ones(len(g), bool), resseq=np.full(len(g), "21"),
                xyz=np.asarray(g.xyz, np.float64) + np.array([0.0, 0.0, 15.0]))
    S = _start(case, cat_models([st0, g]), trim=0.0)
    assert [k for k in ss.residue_table(S.model)["key"] if k[1] == "21"] == [("A", "21", True), ("A", "21", False)]
    m, rows, info = S.combine(y, _rows(y), vol=case["v"], apix=APIX)
    assert info["swapped"] == 1, info
    merged, _ = ss.merge(S.model, m)
    R = ss.residue_table(merged)
    assert {int(n) for n, p in zip(R["num"], R["polymer"]) if p} == set(range(1, 46))
    k = [i for i, p in enumerate(R["polymer"]) if p and R["num"][i] == 21][0]
    assert np.linalg.norm(R["CA"][k] - _ca(y)[("A", 21)]) < 1e-6 and sum(1 for p in R["polymer"] if not p) == 1


@pytest.mark.parametrize("with_full", [True, False])
def test_renumbered_repeat_chain_trimmed_residue_put_back(with_full):
    """Nine alanines numbered 1, 2A, 3-9 (renumbered by the sequence AAAAAAAAA), residue 5 trimmed, nothing traced: 5 is
    put back between 4 and 6 by the start model's own order (before: the kept residues' alignment shifted the register
    in the repeat and 5 was lost)."""
    from dataclasses import replace
    m = _truth()
    y = mv.subset(m, np.arange(len(m)))
    rs = np.char.strip(np.asarray(y.resseq).astype(str)).astype(int)
    rs = rs - rs.min() + 1
    y = mv.subset(replace(y, chain=np.full(len(y), "A"), resname=np.full(len(y), "ALA")), np.flatnonzero(rs <= 9))
    rs = rs[rs <= 9]
    y = replace(y, resseq=np.where(rs == 2, "2A", rs.astype(str)).astype(str))
    five = rs == 5
    S = ss.Start(mv.subset(y, np.flatnonzero(~five)), {"P": "A" * 9}, {"P": 1}, log=SILENT,
                 trimmed=mv.subset(y, np.flatnonzero(five)), **(dict(full=y) if with_full else {}))
    assert S.renumbered == ["A"], S.renumbered
    _, _, info = S.combine(None, [])
    assert info["restored"] == 1, info
    assert sorted(int(x) for x in S.R["num"]) == list(range(1, 10))
    ca5 = np.asarray(y.xyz)[five & (np.char.strip(np.asarray(y.name).astype(str)) == "CA")][0]
    k = list(S.R["num"]).index(5)
    assert np.linalg.norm(S.R["CA"][k] - ca5) < 1e-9
    assert {S.R["num"][r] - 1 for r in S.chains["A"]["pos"]} == set(S.chains["A"]["pos"].values())


def test_chains_in_density_scores_ca_only_chains_and_keeps_waters_of_the_name(case):
    """A C-alpha-only copy outside the box is scored by its C-alphas and left out (before: kept unscored); of a complete
    copy B off the map only the protein goes - a water named B in the map's density stays, one off the map goes
    (before: every atom named B went)."""
    from dataclasses import replace
    from celeris.modelzone import cat_models
    y = case["y"]
    nm = np.char.strip(np.asarray(y.name).astype(str))
    ca_only = _shifted(mv.subset(y, np.flatnonzero((nm == "CA") & (_nums(y) <= 30))), "B", (300.0, 0, 0))
    kept, off = ss.chains_in_density(cat_models([y, ca_only]), case["v"], APIX)
    assert set(off) == {"B"} and set(np.asarray(kept.chain).astype(str)) == {"A"} and len(kept) == len(y)
    k = int(np.flatnonzero(nm == "CA")[10])
    w_in = replace(mv.subset(y, np.array([k])), chain=np.array(["B"]), resname=np.array(["HOH"]), het=np.array([True]),
                   name=np.array(["O"]), element=np.array(["O"]), resseq=np.array(["101"]))
    w_off = replace(w_in, xyz=np.asarray(w_in.xyz) + 300.0, resseq=np.array(["102"]))
    far = _shifted(_res(y, 1, 30), "B", (300.0, 0, 0))
    kept, off = ss.chains_in_density(cat_models([y, far, w_in, w_off]), case["v"], APIX)
    assert set(off) == {"B"}
    R = ss.residue_table(kept)
    assert [(c, n) for c, n, x in zip(R["chain"], R["rid"], R["name"]) if c == "B"] == [("B", "101")]


def test_close_gaps_add_rebuilt_and_moved_atoms_to_the_tree(monkeypatch):
    """Every atom close_gaps places goes into the zone later gaps keep out of: the new residues, the anchors' moved C /
    O / N and the rebuilt O (before: only the new residues; a later C-alpha landed 2.15 A from a rebuilt O); the rebuilt
    O takes its anchor's occupancy (before: 1)."""
    m, z, S = _two_gaps()
    ch = np.asarray(m.chain).astype(str)
    nm = np.char.strip(np.asarray(m.name).astype(str))
    rs = np.char.strip(np.asarray(m.resseq).astype(str))
    a = mv.subset(m, np.flatnonzero((ch == "A") & ~((rs == "1") & (nm == "O"))))
    occ = np.asarray(a.occ, np.float64).copy()
    occ[np.char.strip(np.asarray(a.resseq).astype(str)) == "1"] = 0.5
    a.occ = occ
    added = []
    real = ss._Free.add
    monkeypatch.setattr(ss._Free, "add", lambda self, X, *r, **k: added.append(np.asarray(X).reshape(-1, 3))
                        or real(self, X, *r, **k))
    out, done = ss.close_gaps(a, z, 1.0, ss.parts_to_build(a, z, 1.0, {"A": ("GGG", 0)}))
    assert done == {"A:gap:2-2": 1}
    R = ss.residue_table(out)
    o1 = np.asarray(out.xyz)[R["starts"][0]:R["ends"][0]][np.char.strip(np.asarray(out.name).astype(str))[
        R["starts"][0]:R["ends"][0]] == "O"]
    assert len(o1) == 1
    pts = np.concatenate(added)
    assert np.linalg.norm(pts - o1[0], axis=1).min() < 1e-9
    for nme, r in (("C", 0), ("N", 2)):
        x = np.asarray(out.xyz)[R["starts"][r]:R["ends"][r]][np.char.strip(np.asarray(out.name).astype(str))[
            R["starts"][r]:R["ends"][r]] == nme][0]
        assert np.linalg.norm(pts - x, axis=1).min() < 1e-9, nme
    occ1 = np.asarray(out.occ)[R["starts"][0]:R["ends"][0]]
    assert np.all(occ1 == 0.5), occ1


def test_submission_scans_the_start_file_without_parsing_it(session, tmp_path, monkeypatch):
    """Job submission checks a start file by a line scan for a protein C-alpha (has_protein: PDB, mmCIF, gzipped),
    never by parsing it in the dashboard's process (before: read_model at submission); the job reads it whole."""
    import gzip
    from dataclasses import replace
    from celeris import jobs
    p, j = session["p"], session["j"]
    part = mv.read_model(session["part"])
    pdb = str(tmp_path / "part.pdb")
    mv.write_pdb(pdb, part)
    gz = str(tmp_path / "part.cif.gz")
    with gzip.open(gz, "wb") as f:
        f.write(open(session["part"], "rb").read())
    rna = str(tmp_path / "rna.cif")
    mv.write_cif(rna, replace(part, resname=np.full(len(part), "A")))
    assert ss.has_protein(session["part"]) and ss.has_protein(pdb) and ss.has_protein(gz) and not ss.has_protein(rna)

    def no_read(*a, **k):
        raise AssertionError("the model was parsed at submission")
    monkeypatch.setattr(mv, "read_model", no_read)
    job = jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(weights=session["w"], start_file=session["part"]))
    assert job.params["start_file"] == session["part"]
    with pytest.raises(ValueError, match="no protein"):
        jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(weights=session["w"], start_file=rna))


def test_lane_paths_normalised_points_capped_and_plain_entity_names(tmp_path, monkeypatch):
    """./../models/a.cif follows the lane as ../models/a.cif does; _Free.points returns at most POINTS_MAX voxels (the
    first ones); the gzip cap of entity_names does not apply to a plain mmCIF file."""
    import json
    from types import SimpleNamespace
    from celeris import lanepaths
    from celeris.project import Project
    node_prj, other = tmp_path / "node" / "prj", tmp_path / "elsewhere" / "models"
    node_prj.mkdir(parents=True)
    other.mkdir(parents=True)
    m = _truth()
    mv.write_cif(str(other / "a.cif"), m, names={str(m.chain[0]): "fragment"})
    monkeypatch.setenv(lanepaths.ENV, json.dumps([["/dash/prj", str(node_prj)], ["/dash/models", str(other)]]))
    prj = SimpleNamespace(root=str(node_prj))
    prj.abs = lambda r: Project.abs(prj, r)
    assert os.path.samefile(ss.source(prj, "./../models/a.cif")["path"], other / "a.cif")
    assert os.path.samefile(Project.abs(prj, "./../models/a.cif"), other / "a.cif")
    monkeypatch.delenv(lanepaths.ENV)
    g, z, S = _two_gaps()
    free = ss._Free(g, z, 1.0)
    ref = free.points(S, 9.0, 0.1)
    monkeypatch.setattr(ss, "POINTS_MAX", 5)
    monkeypatch.setattr(ss, "POINTS_CHUNK", 7)
    assert len(ref) > 5 and np.array_equal(free.points(S, 9.0, 0.1), ref[:5])
    e0 = mv.entity_names(str(other / "a.cif"))
    assert e0
    monkeypatch.setattr(mv, "MODEL_GZ_MAX", 100)
    assert mv.entity_names(str(other / "a.cif")) == e0


# ------------------------------------------------------------------------------------------------- with symmetry
def test_start_model_with_a_stated_symmetry(case, tmp_path, monkeypatch):
    """A stated point group and a start model combine: the symmetry acts on the trace's copies (trace_map gets it with
    or without a start model), the start model is combined with that trace as always. On this one-subunit map C2 is
    refused by its gate (no mates), the trace is the junction test's, and the start build is the one without symmetry."""
    S0 = _start(case, _res(case["y"], 1, 30))
    r0 = _build(case, S0, workdir=str(tmp_path / "f0"))
    got = {}
    real = so.trace_map
    monkeypatch.setattr(so, "trace_map", lambda *a, **k: got.update(k) or real(*a, **k))
    sym = dict(group="C2", source="setting", note="", copies={"P": 2}, mirrored=False)
    S1 = _start(case, _res(case["y"], 1, 30))
    r1 = _build(case, S1, workdir=str(tmp_path / "f1"), symmetry=sym)
    assert got["symmetry"]["group"] == "C2" and got["symmetry"]["res_a"] == RES
    sy = r1["stats"]["symmetry"]
    assert sy["group"] == "C2" and not sy["used"], sy
    assert r1["stats"]["start"]["residues_kept"] == r0["stats"]["start"]["residues_kept"] == 30
    assert np.array_equal(np.asarray(r1["built"].xyz), np.asarray(r0["built"].xyz))
    assert [x["chain"] for x in r1["rows"]] == [x["chain"] for x in r0["rows"]]


def test_job_start_model_with_symmetry_setting(session):
    """The job: start_file and symmetry C2 together run; the summary holds both (the group refused on this map, with
    its warning) and the start model's residues."""
    from celeris import jobs
    p, j = session["p"], session["j"]
    nj = _run(p, jobs.new_job(p, "Structor", {"map": j.params["map"]},
                              dict(weights=session["w"], iters=3, side_chains=False, q_scores=False, validate=False,
                                   start_file=session["part"], symmetry="C2")))
    S = p.summary_of(nj)
    assert S["symmetry"]["group"] == "C2" and S["start"]["residues_kept"] == 30, (S["symmetry"], S["start"])
    assert any(w.startswith("symmetry C2 not used") for w in S["warnings"]) and S["residues_built"] == 45


# ------------------------------------------------------------------------------------------------- plain mode
# Fingerprints of structor.build on this case without the start-model code: without a start model
# the trace, the built model (to 1e-4 A), the rows and the stats are the same, the refined model to 1e-2 A (the last
# digits of a CPU refinement depend on the CPU). dev="cpu" holds for the refinements and side chains too: they ran on
# the GPU whenever one was visible (sum of squares off by -61.6 and -90.6 in two GPU runs, +13.2 on every CPU run).
# sums, sq: since both Leu have CD1 / CD2 under the PDB's names (the frozen ideal templates; 0.2 - 0.7 A from the true
# atoms, 2.2 - 2.9 A before).
PLAIN = dict(trace="a89ca687c088b2f3", built="a8bbed2b209f4785", rows="a7e7e248c28b2d58", n=347,
             stats={"candidates": 47, "candidates_used": 47, "chains": 1, "copies_found": {"P": 1}, "fragments": 2,
                    "fragments_kept": 1, "fragments_pruned": 1, "mask": None, "mpnn_weight": 0.0, "residues": 45,
                    "residues_guessed": 0, "residues_placed": 45, "residues_pruned": 2, "residues_regrouped": 0},
             sums=[11238.082, 11241.431, 11238.662], sq=1150869.3)   # (restraint sigmas = the measured spread)


def _h(m, dec):
    x = np.round(np.asarray(m.xyz, np.float64), dec) + 0.0
    k = "|".join(map(str, np.asarray(m.chain).astype(str))) + "#" + "|".join(np.asarray(m.resseq).astype(str)) + "#" + \
        "|".join(np.asarray(m.resname).astype(str)) + "#" + "|".join(np.asarray(m.name).astype(str))
    return hashlib.sha1(x.tobytes() + k.encode()).hexdigest()[:16]


def test_submission_bounds_inflation_before_assembling_a_line(tmp_path, monkeypatch):
    import gzip
    import io

    path = tmp_path / "long.pdb.gz"
    with gzip.open(path, "wb") as f:
        f.write(b"REMARK " + b"x" * 65536)
    monkeypatch.setattr(mv, "MODEL_GZ_MAX", 1024)
    inflated = []

    class MeasuredGzip(gzip.GzipFile):
        def read(self, size=-1):
            data = super().read(size)
            inflated.append(self.tell())
            return data

        def read1(self, size=-1):
            data = super().read1(size)
            inflated.append(self.tell())
            return data

    def measured_open(path, mode, **kwargs):
        stream = MeasuredGzip(path, "rb")
        return stream if mode == "rb" else io.TextIOWrapper(stream, **kwargs)

    monkeypatch.setattr(gzip, "open", measured_open)
    with pytest.raises(ValueError, match="more than"):
        ss.has_protein(str(path))
    assert max(inflated) == 1025


@pytest.mark.parametrize("first_number, y, first_position", [(1, 30, 1), (10, 0, 10), (101, 30, 10)])
def test_start_repeat_prefers_numbering_then_trace(first_number, y, first_position):
    from celeris.modelzone import cat_models

    seq = "ACDEFGHIKACDE"
    names = ["ALA", "CYS", "ASP", "GLU"]
    head = cat_models([_anchor((4 * i, 0, 0), name, "X", i + 1) for i, name in enumerate(names)])
    tail = cat_models([_anchor((4 * i, 30, 0), name, "Y", i + 10) for i, name in enumerate(names)])
    start = cat_models([_anchor((4 * i, y, 0), name, "A", i + first_number)
                        for i, name in enumerate(names)])
    traced = cat_models([head, tail])
    S = ss.Start(start, {"P": seq})
    S.combine(traced, _rows(traced))
    assert S.chains["A"]["pos"] == {i: first_position - 1 + i for i in range(4)}
    assert S.chains["A"]["offset"] == first_number - first_position


def test_free_cysteine_does_not_occupy_a_polymer_position(case):
    from dataclasses import replace
    from celeris.modelzone import cat_models

    y = replace(case["y"], resname=np.where(_nums(case["y"]) == 2, "CYS", case["y"].resname))
    case = dict(case, y=y, c=candidates_of(y), seq=case["seq"][:1] + "C" + case["seq"][2:])
    cys = _shifted(_res(y, 2, 2), "A", (0, 0, 30))
    cys = replace(cys, het=np.ones(len(cys), bool))
    m = cat_models([_res(y, 1, 1), cys, _res(y, 3, 45)])
    start = _start(case, m, trim=0)
    r = _build(dict(case, v=None), start, fill=False)
    R = ss.residue_table(r["built"])
    assert {key[2] for key in R["key"] if key[:2] == ("A", "2")} == {False, True}
    assert r["stats"]["residues_placed"] == r["stats"]["residues"] == 45
    assert r["stats"]["start"]["residues_kept"] == 44
    assert [row["named_by"] for row in r["rows"] if row["number"] == 2] == ["sequence"]


@pytest.mark.parametrize("clashing_atom", ["gap oxygen", "anchor oxygen"])
def test_close_gaps_rejects_heavy_atom_clashes(clashing_atom):
    from celeris import modelbuild as mb
    from celeris.modelzone import cat_models

    m, z, peak = _two_gaps()
    m = mv.subset(m, m.chain == "A")
    z[:] = 0
    for pt in [peak, *m.xyz]:
        z[tuple(np.round(pt).astype(int)[::-1])] = 5
    seqs = {"A": ("GGG", 0)}
    out, done = ss.close_gaps(m, z, 1.0, ss.parts_to_build(m, z, 1.0, seqs))
    assert done == {"A:gap:2-2": 1}
    np.testing.assert_array_equal(_ca(out)[("A", 2)], peak)
    R = ss.residue_table(m)
    bb, (_, anchor_o, _) = ss._gap_backbone(R["CA"], R["C"][0], R["N"][1], peak[None])
    atom = bb[0][3] if clashing_atom == "gap oxygen" else anchor_o
    ray = atom - peak
    ligand_xyz = peak + ray * (max(2.9, np.linalg.norm(ray) + 0.45) / np.linalg.norm(ray))
    assert np.linalg.norm(ligand_xyz - atom) < 1.0
    ligand = mb._make(["C1"], ["C"], ligand_xyz[None], "LIG", "L", 1, 20.0, het=True)
    m = cat_models([m, ligand])
    parts = ss.parts_to_build(m, z, 1.0, seqs)
    assert parts[0]["why"] is None
    out, done = ss.close_gaps(m, z, 1.0, parts)
    assert done == {}
    np.testing.assert_array_equal(out.xyz, m.xyz)


def test_renumbering_preserves_written_bond_endpoints(tmp_path):
    from celeris import modelbuild as mb
    from celeris.modelzone import cat_models

    m = cat_models([_anchor((0, 0, 0), "ALA", "A", 1),
                    _anchor((4, 0, 0), "CYS", "A", "2A"),
                    mb._make(["SG"], ["S"], [[4, 3, 0]], "CYS", "A", "2A", 20.0),
                    _anchor((8, 0, 0), "CYS", "A", 3),
                    mb._make(["SG"], ["S"], [[6, 3, 0]], "CYS", "A", 3, 20.0),
                    mb._make(["C1"], ["C"], [[4, 5, 0]], "LIG", "A", "2A", 20.0, het=True)])
    m.links = [["A:2A:SG", "A:2A:C1", "covale", 2.0]]
    m.ss = [("A:2A", "A:3")]
    S = ss.Start(m, {"P": "ACC"})
    out, _ = ss.merge(S.model, None)
    assert out.links == [["A:2:SG", "A:2A:C1", "covale", 2.0]]
    path = str(tmp_path / "renumbered.cif")
    mv.write_cif(path, out)
    saved = mv.read_model(path)
    assert saved.links == [["A:2:SG", "A:2A:C1", "covale", None]]
    assert saved.ss == [("A:2", "A:3")]


def test_start_gap_fill_respects_mask(case):
    y = case["y"]
    n = _nums(y)
    keep = ~np.isin(n, [38, 39])
    anchors = mv.subset(y, keep)
    gap_ca = np.array([_ca(y)[("A", k)] for k in (38, 39)])
    mask = np.ones_like(case["v"])
    zyx = np.ogrid[tuple(slice(s) for s in mask.shape)]
    for pt in gap_ca:
        mask[sum((ix * APIX - p) ** 2 for ix, p in zip(zyx, pt[::-1])) <= 4 ** 2] = 0
    region = so.Region(mask, APIX, margin_a=0)
    assert not region.inside(gap_ca).any()
    r = _build(case, _start(case, anchors, trim=0), candidates=candidates_of(anchors), region=region)
    assert r["stats"]["start"]["fill"]["built"] == 0
    assert not any(row["named_by"] == "filled" for row in r["rows"])


def test_submission_reads_atom_site_columns_in_any_order(tmp_path):
    path = tmp_path / "reordered.cif"
    path.write_text("""data_start
loop_ _atom_site.id _atom_site.group_PDB
_atom_site.label_atom_id _atom_site.label_comp_id
_atom_site.Cartn_x _atom_site.Cartn_y _atom_site.Cartn_z
1 HETATM CA CYS 0 0 0  2 ATOM
'CA' 'ALA' 1 2 3
""")
    assert mv.read_model(str(path)).name.tolist() == ["CA", "CA"]
    assert ss.has_protein(str(path))


@pytest.mark.parametrize("distance", [3.8, 4.2, 30.0])
def test_merge_removes_oxt_only_for_a_peptide(distance):
    from celeris import modelbuild as mb
    from celeris.modelzone import cat_models

    a = cat_models([_anchor((0, 0, 0), "ALA", "A", 1),
                    mb._make(["OXT"], ["O"], [[0, 0, 1]], "ALA", "A", 1, 20.0)])
    b = _anchor((distance, 0, 0), "ALA", "A", 2)
    m, info = ss.merge(a, b)
    assert bool(info["junctions"]) == (distance == 4.2)
    assert bool(np.any(m.name == "OXT")) == (distance == 30.0)


def test_sequence_free_guess_count_describes_merged_rows(case):
    r = so.build(case["v"], APIX, RES, weights=case["w"], dev="cpu", candidates=case["c"],
                 refine=False, start=ss.Start(case["y"]), log=SILENT)
    assert {row["named_by"] for row in r["rows"]} == {"start model"}
    assert r["stats"]["residues_guessed"] == 0


def test_plain_mode_unchanged(tmp_path):
    m = _truth()
    v, o = synth(m, dev=torch.device("cpu"))     # the map on the CPU: made on a GPU when one is visible, its atomic adds
    #                                              differ in the last bits run to run and the refined model with them
    #                                              (A6000: sums 1.3 A, sum of squares 51 apart); the build itself runs on dev
    w = tiny_weights(tmp_path / "w.pt")
    r = so.build(v, APIX, RES, {"P": _seq(m)}, weights=w, dev="cpu", candidates=candidates_of(m, shift=o), iters=3,
                 side_chains=True, log=SILENT)
    st = {k: x for k, x in r["stats"].items() if k != "seconds"}
    assert "start" not in st
    # (counts of the unplaced composition rule, added after the baseline: build keeps every piece by default)
    assert (st.pop("residues_beyond_composition"), st.pop("composition_residues")) == (0, None)
    assert st == PLAIN["stats"]
    assert _h(r["trace"], 4) == PLAIN["trace"] and _h(r["built"], 4) == PLAIN["built"]
    assert hashlib.sha1(json.dumps(r["rows"], sort_keys=True).encode()).hexdigest()[:16] == PLAIN["rows"]
    X = np.asarray(r["refined"].xyz, np.float64)
    assert len(X) == PLAIN["n"]
    # other CPUs: the refinement differs in the last bits and the refined model moves as a whole by thousandths of an
    # angstrom, so its centre and RMS radius are bounded (0.02 A each), not the sums by 0.05 sqrt(n) of independent
    # shifts. Centre from this baseline: a cluster node 0.0015 / 0.0003 / 0.0009 A (sums 0.52 / 0.09 / 0.31 A),
    # a GitHub Linux runner 0.0041 / 0.0013 / 0.0023 A (sums 1.43 / 0.43 / 0.80 A over 347 atoms, past
    # 0.05 sqrt(n) = 0.93). On one CPU the result is the same at 1, 4 and 16 threads and run to run; the exact check is
    # the comparison in this process below
    n_ = len(X)
    assert np.allclose(X.sum(0) / n_, np.asarray(PLAIN["sums"]) / n_, atol=0.02)
    assert abs(np.sqrt((X ** 2).sum() / n_) - np.sqrt(PLAIN["sq"] / n_)) < 0.02
    # Coordinate sums survive an exchange of CD1 and CD2. Check both refined Leu by name.
    ca, keys, atoms = _residues(r["refined"])
    leu = [key for i, key in zip(ca, keys) if r["refined"].resname[i] == "LEU"]
    assert len(leu) == 2
    for key in leu:
        cg, cb, cd1, cd2 = (atoms[key][a] for a in ("CG", "CB", "CD1", "CD2"))
        assert np.dot(cb - cg, np.cross(cd1 - cg, cd2 - cg)) < -1.5, key
    # the start model's settings without a start model: the same coordinates to the last bit (in this process; across
    # CPUs the refinement differs in the last digits, hence the tolerance above - on one CPU the baseline implementation
    # without the start model and this code gave bit-identical trace, built and refined models, records/benchmarks/structor-start.md)
    r2 = so.build(v, APIX, RES, {"P": _seq(m)}, weights=w, dev="cpu", candidates=candidates_of(m, shift=o), iters=3,
                  side_chains=True, log=SILENT, start=None, fill=False, hold=7.0, workdir=str(tmp_path / "unused"))
    for k in ("trace", "built", "refined"):
        a, b = r[k], r2[k]
        assert np.array_equal(np.asarray(a.xyz, np.float64), np.asarray(b.xyz, np.float64)), k
        assert all(np.array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f)))
                   for f in ("chain", "resseq", "resname", "name", "b", "occ")), k
    assert r2["rows"] == r["rows"] and not os.path.exists(tmp_path / "unused")


# ------------------------------------------------------------------------------------------------- the job
@pytest.fixture(scope="module")
def session(tmp_path_factory, case):
    """A project of the fragment's map (Exemplar's start: its map job and its edit job holding the whole fragment),
    the sample holding its sequence, the detector's pass replaced by the fragment's candidates."""
    from celeris import exemplar
    from celeris import sample as sm
    from celeris import structor_nets as sn
    from celeris.maputil import write_mrc
    from celeris.project import Project
    d = tmp_path_factory.mktemp("structor_start")
    write_mrc(str(d / "map.mrc"), case["v"], APIX)
    y = case["y"]
    mv.write_cif(str(d / "frag.cif"), y)
    part = _res(y, 1, 30)
    mv.write_cif(str(d / "part.cif"), part)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        s = exemplar.start(str(d / "map.mrc"), str(d / "frag.cif"), resolution=RES, place="none", log=SILENT)
    finally:
        os.chdir(cwd)
    p = Project(s["root"])
    smp = sm.read(p)
    smp["components"] = [dict(name="frag", sequence=case["seq"], chains="A", copies=1, kind="protein")]
    sm.save(p, smp)
    mp = pytest.MonkeyPatch()
    mp.setattr(sn, "candidates", lambda *a, **k: candidates_of(y))
    mp.setenv("CELERIS_STRUCTOR_WEIGHTS", case["w"])
    yield dict(p=p, j=p.job(s["jobs"]["edit"]), part=str(d / "part.cif"), w=case["w"])
    mp.undo()


def _run(p, job):
    from celeris.scheduler import run_job
    run_job(p, job.id, log=SILENT)
    nj = p.job(job.id)
    assert nj.status == "finished", nj.status
    return nj


def test_job_start_file_and_start_input(session):
    from celeris import jobs
    p, j = session["p"], session["j"]
    sett = dict(weights=session["w"], iters=3, side_chains=False, q_scores=False, validate=False,
                start_file=session["part"])
    nj = _run(p, jobs.new_job(p, "Structor", {"map": j.params["map"]}, sett))
    S = p.summary_of(nj)
    assert S["start"]["residues_kept"] == 30 and S["residues_built"] == 45 and S["sequence_coverage"] == 1.0, S["start"]
    assert S["hand"] == "as given" and S["stages"]["start"] == "structor_start.cif"
    assert nj.find("structor_start.cif") and "from the start model" in jobs.registry()["Structor"].key(S)
    assert not [f for f in os.listdir(nj.data_path) if f.startswith("structor_fill")], os.listdir(nj.data_path)
    # a job holding a model (Exemplar's edit job: the whole fragment) as the start input: nothing left to build
    nk = _run(p, jobs.new_job(p, "Structor", {"map": j.params["map"], "start": j.id},
                              dict(weights=session["w"], iters=3, side_chains=False, q_scores=False, validate=False)))
    S = p.summary_of(nk)
    assert S["start"]["residues_kept"] == 45 and S["start"]["taken"] == 0 and S["residues_built"] == 45
    assert p.job(nk.id).params["start"] == j.id
    # refused: both; nucleic with a start model; a file that is not a model
    with pytest.raises(ValueError, match="not both"):
        jobs.new_job(p, "Structor", {"map": j.params["map"], "start": j.id}, dict(start_file=session["part"]))
    with pytest.raises(ValueError, match="nucleic"):
        jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(start_file=session["part"], nucleic=True))
    with pytest.raises(ValueError, match="start_file"):
        jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(start_file="x.mrc"))
    # plain mode: no start in the summary, no start stage
    nf = _run(p, jobs.new_job(p, "Structor", {"map": j.params["map"]},
                              dict(weights=session["w"], iters=3, side_chains=False, q_scores=False, validate=False)))
    S = p.summary_of(nf)
    assert "start" not in S and "start" not in S["stages"] and not nf.find("structor_start.cif")


# ------------------------------------------------------------------------------------------------- trimmed residues and gaps
def test_trimmed_end_residue_put_back_next_to_its_traced_neighbour(case):
    """Trimmed A1 and A2, the trace rebuilding A2 only: A1 (bonded to the traced A2, its atoms within the zone of A2's)
    is put back; a traced A2 lying where A1 was keeps A1 out."""
    from dataclasses import replace
    y = case["y"]
    kept, trimmed = _res(y, 3, 45), _res(y, 1, 2)
    S = ss.Start(kept, {"P": case["seq"]}, {"P": 1}, info={}, log=SILENT, trimmed=trimmed)
    assert S._restore(_res(y, 2, 2)) == 1
    assert 1 in {int(x) for x in S.R["num"]}
    a2 = _res(y, 2, 2)
    on_a1 = replace(a2, xyz=np.asarray(a2.xyz, np.float64) + (_ca(y)[("A", 1)] - _ca(y)[("A", 2)]))
    S2 = ss.Start(kept, {"P": case["seq"]}, {"P": 1}, info={}, log=SILENT, trimmed=trimmed)
    assert S2._restore(on_a1) == 0


def test_trimmed_residue_with_a_side_chain_on_its_bonded_neighbour_is_not_put_back(case):
    """A1 bonded to the traced A2 (peptide distance) but A2's C-beta placed 1.5 A from A1's: only the peptide
    junction's pairs are exempt, so the clash keeps A1 out."""
    from dataclasses import replace
    y = case["y"]
    kept, trimmed = _res(y, 3, 45), _res(y, 1, 2)
    a1, a2 = _res(y, 1, 1), _res(y, 2, 2)
    n1 = np.char.strip(np.asarray(a1.name).astype(str))
    n2 = np.char.strip(np.asarray(a2.name).astype(str))
    if "CB" not in n1 or "CB" not in n2:
        pytest.skip("residues 1 and 2 need a C-beta")
    X2 = np.asarray(a2.xyz, np.float64).copy()
    cb1 = np.asarray(a1.xyz, np.float64)[n1 == "CB"][0]
    X2[n2 == "CB"] = cb1 + np.array([1.5, 0.0, 0.0])
    S = ss.Start(kept, {"P": case["seq"]}, {"P": 1}, info={}, log=SILENT, trimmed=trimmed)
    assert S._restore(replace(a2, xyz=X2)) == 0


def test_junction_pairs():
    """Pairs at most 3 bonds apart through the peptide bond, proline's CD (bonded to its N) included."""
    assert ss._junction_pair("C", "N") and ss._junction_pair("O", "N") and ss._junction_pair("CA", "N")
    assert ss._junction_pair("N", "N") and ss._junction_pair("CB", "N") and ss._junction_pair("C", "CB")
    assert ss._junction_pair("C", "CD", "PRO") and ss._junction_pair("O", "CD", "PRO") and ss._junction_pair("C", "CG", "PRO")
    assert not ss._junction_pair("C", "CD", "LYS") and not ss._junction_pair("CA", "CG", "PRO")
    assert ss._junction_pair("O", "C") and ss._junction_pair("N", "CA") and not ss._junction_pair("N", "C")
    assert not ss._junction_pair("CB", "CB") and not ss._junction_pair("CG", "N") and not ss._junction_pair("O", "CG", "PRO")


def test_native_junction_before_a_proline_is_restored():
    """tests/data/frag_protein.pdb: Lys 87 trimmed, Pro 88 traced - 87's C is 2.52 A from Pro 88's CD (two bonds
    through its N), a native junction: put back. Also Val 101 before Pro 102, and junctions whose backbone O(i) - C(i + 1)
    lies within the zone (64-65, 76-77)."""
    m = mv.read_model(os.path.join(os.path.dirname(__file__), "data", "frag_protein.pdb"))
    nm = np.char.strip(np.asarray(m.name).astype(str))
    m = mv.subset(m, np.flatnonzero(~np.char.startswith(nm, "H")))
    rs = np.char.strip(np.asarray(m.resseq).astype(str)).astype(int)
    nums = sorted(set(rs.tolist()))
    ren = {u: i + 1 for i, u in enumerate(nums)}
    m.resseq = np.asarray([str(ren[int(x)]) for x in rs])
    m.chain = np.full(len(m), "A")
    n = np.asarray([ren[int(x)] for x in rs])
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    one = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
           "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
           "TYR": "Y", "VAL": "V"}
    seq = "".join(one.get(rn[np.flatnonzero(n == k)[0]], "X") for k in range(1, len(nums) + 1))
    for lys, pro in ((87, 88), (101, 102), (64, 65), (76, 77)):   # (64-65, 76-77: backbone O - C 2.63 / 2.71 A)
        i, j = ren[lys], ren[pro]
        S = ss.Start(mv.subset(m, np.flatnonzero((n != i) & (n != j))), {"P": seq}, {"P": 1}, info={}, log=SILENT,
                     trimmed=mv.subset(m, np.flatnonzero(n == i)))
        assert S._restore(mv.subset(m, np.flatnonzero(n == j))) == 1, (lys, pro)


def test_trimmed_residue_next_in_number_but_not_bonded_obeys_the_clash_rule(case):
    """A traced A2 moved so its C-alpha is beyond peptide distance of A1's (> 4.5 A) while its N overlaps A1's C: no
    bond, so A1 is not put back."""
    from dataclasses import replace
    from celeris import structor_trace as tr
    y = case["y"]
    kept, trimmed = _res(y, 3, 45), _res(y, 1, 2)
    a1, a2 = _res(y, 1, 1), _res(y, 2, 2)
    c1, c2 = _ca(y)[("A", 1)], _ca(y)[("A", 2)]
    u = (c2 - c1) / np.linalg.norm(c2 - c1)
    far = replace(a2, xyz=np.asarray(a2.xyz, np.float64) + u * (tr.LINK_MAX + 0.3 - np.linalg.norm(c2 - c1)))
    X1, X2 = np.asarray(a1.xyz, np.float64), np.asarray(far.xyz, np.float64)
    n1 = np.char.strip(np.asarray(a1.name).astype(str))
    ca2 = X2[np.char.strip(np.asarray(far.name).astype(str)) == "CA"][0]
    S = ss.Start(kept, {"P": case["seq"]}, {"P": 1}, info={}, log=SILENT, trimmed=trimmed)
    assert np.linalg.norm(ca2 - c1) > tr.LINK_MAX
    assert np.linalg.norm(X1[:, None] - X2[None], axis=2).min() <= S.zone                     # overlap
    assert np.linalg.norm(X1[~np.isin(n1, ["C", "O", "OXT"])] - ca2, axis=1).min() > S.zone   # C-alpha clear
    assert S._restore(far) == 0


def test_close_gaps_leaves_a_gap_of_an_unknown_residue_open():
    """A one-residue gap whose sequence letter is X (no amino acid): left open, not an error."""
    m, z, S = _two_gaps()
    ch = np.asarray(m.chain).astype(str)
    a = mv.subset(m, np.flatnonzero(ch == "A"))
    parts = ss.parts_to_build(a, z, 1.0, {"A": ("GXG", 0)})
    assert [p["key"] for p in parts if p["why"] is None] == ["A:gap:2-2"], parts
    out, done = ss.close_gaps(a, z, 1.0, parts)
    assert done == {} and len(out) == len(a)


def test_no_swap_keeps_every_start_residue(case):
    """Start = every residue, 21 moved 4 A off its density: with swap off (start_trim 0) the start's 21 stays and
    nothing is replaced; with swap on the traced 21 replaces it."""
    y = case["y"]
    st0 = mv.subset(y, np.arange(len(y)))
    X = np.asarray(st0.xyz, np.float64).copy()
    X[_nums(st0) == 21] += np.array([0.0, 4.0, 0.0])
    st0.xyz = X
    kept, info = ss.trim(st0, case["v"], APIX, 0.0, log=SILENT)
    for swap, want in ((False, 0), (True, 1)):
        S = ss.Start(kept, {"P": case["seq"]}, {"P": 1}, info=info, log=SILENT, swap=swap)
        m, rows, cinfo = S.combine(y, _rows(y), vol=case["v"], apix=APIX)
        assert cinfo["swapped"] == want, (swap, cinfo)
        a21 = [k for k in range(len(S.R["aa"])) if S.R["num"][k] == 21]
        assert bool(a21) == (not swap)
        if a21:
            assert np.linalg.norm(S.R["CA"][a21[0]] - _ca(st0)[("A", 21)]) < 1e-6
