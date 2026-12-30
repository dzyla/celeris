# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Edit tab's live refinement and editing tools (modelzone.Live, modeltools.py) on a small real fragment in its synthetic
map, on the CPU: a live refinement keeps running, follows a pull, settles, accept / reject / undo / redo restore coordinates
exactly; the list of problems marks problems new / fixed near an edit; pepflip, rotamers, backrub and rigid body move the
model back toward the truth.

    CELERIS_DEVICE=cpu pytest -q tests/test_modeltools.py
"""
import json
import math
import time

import numpy as np
import pytest
import torch

from celeris import modeltools as mt
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


def engine(case):
    m, v, o = case
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def res_of(eng, name_num):
    k = np.asarray(eng.T.res_name).astype(str)
    keys = [f"{c}:{n}" for c, n in zip(np.asarray(eng.model.chain).astype(str)[eng.res_start], np.asarray(eng.model.resseq)[eng.res_start])]
    return keys.index(name_num), k


# (the timeout is a hang guard: it returns once settled; GitHub's 4-core runners took longer than 180 s)
def settle(eng, timeout=900.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        f = eng.live_frame(0)
        if f["phase"] == "settled" and f.get("numbers") is not None:
            return f
        assert f["phase"] != "failed", f.get("error")
        time.sleep(0.02)
    raise AssertionError(f"not settled in {timeout} s: {f}")


def test_live_runs_follows_a_pull_settles_and_undo_is_exact(case):
    eng = engine(case)
    truth = eng.x.copy()
    r = eng.nres // 2
    z = eng.select([r], None, 10.0)
    g = np.random.default_rng(2)
    eng.x[z["moving"]] += g.normal(scale=0.4, size=(len(z["moving"]), 3))
    start = eng.x.copy()
    out = eng.live_start([r], None, 10.0)
    assert out["live"] and len(out["atoms"]) == out["moving_atoms"]
    with pytest.raises(ValueError):                         # one at a time; no proposals while it runs
        eng.refine([r], None, 10.0)
    f = settle(eng)
    assert f["rounds"] > 3 and np.array_equal(eng.x, start)    # running: nothing applied until accepted
    n = f["numbers"]
    assert n["after"]["q"] > n["before"]["q"]
    # a pull: the atom follows the pointer while the rest keeps refining, then the zone settles back once released
    ca = int(eng.T.res_atoms[r]["CA"])
    k = int(np.flatnonzero(eng.live.s.moving == ca)[0])
    p0 = eng.live.xyz[k].copy()
    eng.live.grab(ca)
    tgt = (p0 + np.array([2.0, 0.0, 0.0]) - eng.origin) / eng.apix
    # (pulled until it follows, at most 10 s: the refinement runs on its own thread, and a machine busy with other
    # tests made fewer rounds in a fixed 0.6 s - 0.24 A once)
    end = time.monotonic() + 10.0
    while True:
        f = eng.live_frame(0, 0, tgt)
        time.sleep(0.01)
        pulled = float(np.linalg.norm(eng.live.xyz[k] - p0))
        if pulled > 0.4 or time.monotonic() > end:
            break
    assert f["pulling"] and pulled > 0.4, pulled
    eng.live.release()
    settle(eng)
    back = float(np.linalg.norm(eng.live.xyz[k] - p0))
    assert back < 0.5 * pulled, (pulled, back)
    acc = eng.accept()
    assert acc["run"]["rounds"] > 0 and acc["after"]["q"] > acc["before"]["q"]
    fixed = np.setdiff1d(np.arange(eng.T.n), out["atoms"])
    assert np.array_equal(eng.x[fixed], start[fixed])
    d0 = np.sqrt(((start[z["moving"]] - truth[z["moving"]]) ** 2).sum(1).mean())
    d1 = np.sqrt(((eng.x[z["moving"]] - truth[z["moving"]]) ** 2).sum(1).mean())
    assert d1 < 0.6 * d0, (d0, d1)
    after = eng.x.copy()
    eng.undo()
    assert np.array_equal(eng.x, start)                      # exactly the coordinates before it
    eng.redo()
    assert np.array_equal(eng.x, after)
    assert eng.live is None and eng.where()["live"] is False


def test_live_reject_and_regularize(case):
    eng = engine(case)
    r = eng.nres // 3
    start = eng.x.copy()
    eng.live_start([r], None, 8.0, weight=0.0)               # regularize: geometry only
    settle(eng)
    out = eng.reject()
    assert np.array_equal(eng.x, start) and eng.live is None
    assert np.allclose(np.asarray(out["xyz"]).reshape(-1, 3), np.round((start[out["atoms"]] - eng.origin) / eng.apix, 3))
    # a chain zone: every residue of the chain moves
    z = mz._zone_of(eng, dict(scope="chain", residues=[r]))
    assert set(z["residues"].tolist()) == set(mt.chain_residues(eng, r).tolist())


def test_problems_new_and_fixed_near_an_edit(case):
    eng = engine(case)
    chk = mt.Checks(eng)
    base = chk.table()
    assert base["counts"]["new"] == 0 and base["counts"]["fixed"] == 0
    r = eng.nres // 2
    a = eng.T.res_atoms
    # a peptide flipped by hand: its residues get problems that were not there (new); flipped back, they are gone
    z, xs, _note = mt.pepflip_start(eng, r)
    moved = np.flatnonzero(np.any(xs != eng.x, axis=1))
    assert set(moved.tolist()) == {a[r]["C"], a[r]["O"], a[r + 1]["N"]}
    x0 = eng.x.copy()
    eng.x = xs
    up = chk.update(moved)
    assert r in up["residues"] and len(up["residues"]) < eng.nres
    assert up["counts"]["new"] >= 1, up
    eng.x = x0
    up = chk.update(moved)
    assert up["counts"]["new"] == 0 and up["counts"]["open"] == base["counts"]["open"]
    t = chk.table()
    assert {i["status"] for e in t["items"] for i in e["items"]} <= {"open"}


def _o_error(eng, truth, r):
    o = eng.T.res_atoms[r]["O"]
    return float(np.linalg.norm(eng.x[o] - truth[o]))


def test_pepflip_fixes_a_flipped_peptide(case):
    """Three peptides flipped one at a time (O 3.4 - 3.5 A off) come back: each within 1 A, on average within 0.5 A
    (per site 0.27 - 0.66 A with the validation-grid Rama energy, 0.26 - 0.68 A with the old smoothed one: one site
    alone was a coin toss between them)."""
    errs = []
    for k in (-1, 0, 1):
        eng = engine(case)
        truth = eng.x.copy()
        r = eng.nres // 2 + k
        _z, xs, _ = mt.pepflip_start(eng, r)                    # the wrong state, as accepted coordinates
        eng.x = xs
        assert _o_error(eng, truth, r) > 2.0
        out = eng.live_start(z=_z, x_start=mt.pepflip_start(eng, r)[1], what="pepflip")
        assert out["xyz"] != eng._vox(eng.x[out["atoms"]])        # the page sees the flipped start at once
        settle(eng)
        eng.accept()
        errs.append(_o_error(eng, truth, r))
    assert max(errs) < 1.0 and np.mean(errs) < 0.5, errs


def _chi1_turned(eng, r, deg):
    T, x = eng.T, eng.x.copy()
    a = T.res_atoms[r]
    side = [i for k, i in a.items() if k not in ("N", "CA", "C", "O", "CB")]
    x[side] = mt._rot(x[side], x[a["CA"]], x[a["CB"]] - x[a["CA"]], math.radians(deg))
    return x, side


def test_rotamer_autofit_and_cycling(case):
    eng = engine(case)
    truth = eng.x.copy()
    names = np.asarray(eng.T.res_name).astype(str)
    r = int([i for i in range(2, eng.nres - 2) if names[i] in ("PHE", "TYR", "LEU", "MET")][0])
    x, side = _chi1_turned(eng, r, 120.0)
    eng.x = x
    d0 = np.sqrt(((eng.x[side] - truth[side]) ** 2).sum(1).mean())
    o = mt.rotamer_options(eng, r)
    assert len(o["options"]) >= 3 and o["options"][0]["score"] >= o["options"][-1]["score"]
    assert o["options"][0]["score"] > o["current"]["score"]
    z, xs, note = mt.rotamer_start(eng, r, "best")
    assert set(z["residues"].tolist()) == {r} and note["rotamer"] == o["options"][0]["index"]
    eng.live_start(z=z, x_start=xs, what="rotamer")
    settle(eng)
    eng.accept()
    d1 = np.sqrt(((eng.x[side] - truth[side]) ** 2).sum(1).mean())
    assert d1 < 0.5 and d1 < 0.3 * d0, (d0, d1)
    # cycling: every option gives a start with only this side chain moved
    for k in (1, 2):
        _z, xs, _n = mt.rotamer_start(eng, r, o["options"][k]["index"])
        moved = np.flatnonzero(np.any(xs != eng.x, axis=1))
        assert set(moved.tolist()) <= set(side)


def test_backrub_and_rigid_body(case):
    eng = engine(case)
    truth = eng.x.copy()
    r = eng.nres // 2
    z, xs, note = mt.backrub_start(eng, r)
    assert abs(note["backrub_deg"]) <= 30 and set(z["residues"].tolist()) == {r - 1, r, r + 1}
    assert np.isfinite(xs).all()
    assert abs(note["backrub_deg"]) <= 10                    # the deposited conformation is (near) the best in its own map
    # rigid body: a stretch moved 1.2 A and turned 8 degrees comes back
    rr = list(range(r - 3, r + 4))
    z = eng.zone_of(rr)
    mvg = z["moving"]
    c = eng.x[mvg].mean(0)
    x = eng.x.copy()
    x[mvg] = mt._rot(x[mvg], c, np.array([0.3, 1.0, 0.2]), math.radians(8.0)) + np.array([1.2, 0.0, 0.0])
    eng.x = x
    d0 = np.sqrt(((x[mvg] - truth[mvg]) ** 2).sum(1).mean())
    out = mt.rigid_fit(eng, z)
    assert out["rigid"]["shift_a"] > 0.5
    eng.accept()
    d1 = np.sqrt(((eng.x[mvg] - truth[mvg]) ** 2).sum(1).mean())
    assert d1 < 0.4 * d0, (d0, d1)


def test_worker_ops(case):
    """The page's requests (modelzone._handle) for the live refinement, the tools and the list of problems."""
    eng = engine(case)
    r = eng.nres // 2

    def h(op, **q):
        return mz._handle(None, None, eng, op, q)
    t = h("problems")
    assert "items" in t and "counts" in t and set(t["kinds"]) >= {"rama", "rotamer", "clash", "q"}
    out = h("live_start", scope="sphere", residues=[r], diameter_a=8.0)
    assert out["live"]
    with pytest.raises(ValueError):
        h("pepflip", residue=r)                              # one at a time
    ca = int(eng.T.res_atoms[r]["CA"])
    f = h("live_grab", atom=ca, strength=1.0)
    assert "ver" in f
    f = h("live_frame", since=0, target=((eng.x[ca] + [1.0, 0, 0] - eng.origin) / eng.apix).tolist())
    assert len(f["xyz"]) == 3 * out["moving_atoms"]
    h("live_release")
    h("live_weight", weight=5.0)
    settle(eng)
    rj = h("reject")
    assert rj["live"] is False
    names = np.asarray(eng.T.res_name).astype(str)
    o = h("rotamers", residue=int([i for i in range(eng.nres) if names[i] in ("LEU", "PHE", "TYR")][0]))
    assert o["options"]
    p = h("rigid", scope="residues", residues=[r - 1, r, r + 1])
    assert p["rigid"]["rotation_deg"] >= 0 and eng.pending is not None
    h("reject")
    out = h("live_start", scope="chain", residues=[r], regularize=True)
    assert out["what"] == "regularize" and set(out["residues"]) == set(mt.chain_residues(eng, r).tolist())
    h("reject")


def test_rotamer_list_of_a_residue_that_cannot_turn(case, monkeypatch):
    """op rotamers on a residue whose side chain cannot be turned answers an empty list and why (modeltools.no_rotamers,
    the one rule _side uses too), not an error: Exemplar's Residue panel asks for the residue it showed, and a Modify to
    SEP just before the answer gave the page an HTTP 400 (test_model_page). The reasons: no chi angles (Gly / Ala / Pro,
    a modified residue, a ligand), no library entry, a truncated side chain (a Lys of a deposited model). Choosing one
    (op rotamer) is refused, and options made before the residue changed are dropped (they built the old side chain)."""
    from celeris import restraints as rs
    eng = engine(case)

    def h(op, **q):
        return mz._handle(None, None, eng, op, q)
    names = np.asarray(eng.T.res_name).astype(str)
    k = int([i for i in range(eng.nres) if names[i] in ("GLY", "ALA", "PRO")][0])
    none = h("rotamers", residue=k)
    assert none == {"residue": k, "name": names[k], "options": [], "current": None,
                    "note": f"{names[k]}: no rotamers to choose (standard amino acids with chi angles, not Pro)"}, none
    with pytest.raises(ValueError, match="no rotamers to choose"):
        h("rotamer", residue=k, index=0)
    r = int([i for i in range(2, eng.nres - 2) if names[i] in ("LEU", "PHE", "TYR", "MET", "LYS")][0])
    lib = rs.library()
    gone = dict(lib, rotamers={a: b for a, b in lib["rotamers"].items() if a != names[r]})
    monkeypatch.setattr(rs, "library", lambda: gone)
    assert h("rotamers", residue=r)["note"] == f"{names[r]}: no rotamer library entry"
    monkeypatch.undo()
    # options made, then the side chain truncated (as a mutation would change it): the list is empty with the note, and
    # op rotamer index 0 no longer builds the options made before (eng._rotamers dropped)
    assert h("rotamers", residue=r)["options"] and eng._rotamers[0] == r
    side = [a for a in eng.T.res_atoms[r] if a not in ("N", "CA", "C", "O", "CB")]
    need = 3 + len(side)
    full = dict(eng.T.res_atoms[r])
    eng.T.res_atoms[r] = {a: i for a, i in full.items() if a != side[-1]}
    try:
        out = h("rotamers", residue=r)
        assert out["options"] == [] and out["note"] == f"{names[r]}: side chain incomplete ({need - 1} of {need} atoms); rebuild it first", out
        assert eng._rotamers is None
        with pytest.raises(ValueError, match="side chain incomplete"):
            h("rotamer", residue=r, index=0)
    finally:
        eng.T.res_atoms[r] = full


def test_tools_inside_a_running_refinement(case):
    """A rotamer applied inside a running zone refinement (modelzone._inside_live): the refinement goes on from the new side
    chain, one Accept keeps both as one edit (its label names the tool), one undo takes both back; a tool outside the zone
    is refused as such (the page then keeps the refinement and starts the tool on its own)."""
    eng = engine(case)
    truth = eng.x.copy()
    names = np.asarray(eng.T.res_name).astype(str)
    r = int([i for i in range(2, eng.nres - 2) if names[i] in ("PHE", "TYR", "LEU", "MET")][0])
    x, side = _chi1_turned(eng, r, 120.0)
    eng.x = x
    d0 = np.sqrt(((x[side] - truth[side]) ** 2).sum(1).mean())
    eng.live_start([r], None, 10.0)
    out = mz._handle(None, None, eng, "rotamer", {"residue": r, "index": "best", "inside": True})
    assert out["inside"] and out["moved"] > 0
    settle(eng)
    eng.accept()
    assert len(eng.history) == 1 and "rotamer" in eng.history[-1]["what"]
    d1 = np.sqrt(((eng.x[side] - truth[side]) ** 2).sum(1).mean())
    assert d1 < 0.5 and d1 < 0.3 * d0, (d0, d1)
    eng.undo()
    assert np.array_equal(eng.x, x)
    # outside: a small zone at one end, a rotamer at the other
    far = int([i for i in range(eng.nres - 1, 2, -1) if names[i] in ("PHE", "TYR", "LEU", "MET", "LYS", "ARG", "GLN", "GLU") and abs(i - 1) > 6][0])
    eng.live_start([1], None, 4.0)
    with pytest.raises(ValueError, match="outside the running zone"):
        mz._handle(None, None, eng, "rotamer", {"residue": far, "index": "best", "inside": True})
    eng.reject()


def test_hand_torsion_and_move(case):
    """Edit Chi Angles / Rotate-Translate Zone: a chi turned 120 deg set back by hand to its true value is exact; a
    stretch shifted 1.5 A comes back by the opposite drag; both are proposals that Undo takes back."""
    eng = engine(case)
    truth = eng.x.copy()
    names = np.asarray(eng.T.res_name).astype(str)
    r = int([i for i in range(2, eng.nres - 2) if names[i] in ("PHE", "TYR", "LEU", "MET", "LYS")][0])
    tt = mz._handle(None, None, eng, "torsions", {"residue": r})["torsions"]
    assert tt[0]["name"] == "chi1" and all("_mv" not in t for t in tt)
    true_chi1 = tt[0]["value"]
    x, side = _chi1_turned(eng, r, 120.0)
    eng.x = x
    now = mz._handle(None, None, eng, "torsions", {"residue": r})["torsions"][0]["value"]
    assert abs(((now - true_chi1 + 180) % 360) - 180) > 100
    out = mz._handle(None, None, eng, "torsion_set", {"residue": r, "name": "chi1", "angle": true_chi1, "numbers": False})
    assert out["torsion"]["name"] == "chi1"
    out = mz._handle(None, None, eng, "torsion_set", {"residue": r, "name": "chi1", "angle": true_chi1})   # replaces it
    assert "q" in out["after"]
    eng.accept()
    assert np.abs(eng.x[side] - truth[side]).max() < 0.01                      # (the value is given to 0.1 deg)
    a = eng.T.res_atoms[r]
    assert np.abs(eng.x[[a["N"], a["CA"], a["CB"]]] - truth[[a["N"], a["CA"], a["CB"]]]).max() < 1e-9
    mz._handle(None, None, eng, "torsion_set", {"residue": r, "name": "chi1", "angle": true_chi1 + 30})
    with pytest.raises(ValueError):                     # a failed replacement keeps the open hand proposal
        mz._handle(None, None, eng, "torsion_set", {"residue": r, "name": "chi9", "angle": 0})
    assert eng.pending is not None and eng.pending.get("hand")
    eng.reject()
    # move: the stretch shifted by hand, then dragged back
    rr = list(range(r + 1, min(eng.nres - 1, r + 5)))
    z = eng.zone_of(rr)
    mvg = z["moving"]
    eng.x = eng.x.copy()
    eng.x[mvg] += np.array([1.5, 0.0, 0.0])
    p0 = eng.x[mvg[0]].copy()
    vox = lambda p: ((p - eng.origin) / eng.apix).tolist()                        # noqa: E731
    out = mz._handle(None, None, eng, "move_zone", {"scope": "residues", "residues": rr, "from": vox(p0),
                                                   "to": vox(p0 - np.array([1.5, 0.0, 0.0])), "mode": "shift"})
    assert abs(out["rigid"]["shift_a"] - 1.5) < 1e-6
    eng.accept()
    assert np.abs(eng.x[mvg] - truth[mvg]).max() < 1e-6
    # turn: 30 deg about the zone's centre and back
    c = eng.x[mvg].mean(0)
    u = eng.x[mvg[0]] - c
    w = mt._rot(u[None], np.zeros(3), np.array([0.0, 0.0, 1.0]), math.radians(30.0))[0]
    out = mz._handle(None, None, eng, "move_zone", {"scope": "residues", "residues": rr, "from": vox(c + u), "to": vox(c + w),
                                                   "mode": "turn"})
    assert abs(out["rigid"]["rotation_deg"] - 30.0) < 0.5
    eng.reject()
    assert np.abs(eng.x[mvg] - truth[mvg]).max() < 1e-6
    eng.undo()
    assert np.abs(eng.x[mvg] - truth[mvg]).max() > 1.0


def test_split_residue_into_a_and_b(case, tmp_path):
    """Split A / B (ops alt_split / alt_swap, plan 3.3): a side chain split 0.6 / 0.4 is written with both conformers;
    swapping edits B (chi1 turned by hand), swapping back restores A exactly with B kept moved; the saved state reopens
    with both; undo takes every step back to one conformer."""
    from types import SimpleNamespace
    eng = engine(case)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    names = np.asarray(eng.T.res_name).astype(str)
    r = int([i for i in range(2, eng.nres - 2) if names[i] in ("LEU", "PHE", "MET", "LYS")][0])
    w0 = eng.written_model()
    n0, side = len(w0), eng._alt_atoms(r)
    xa = eng.x[side].copy()
    out = mz._handle(None, j, eng, "alt_split", {"residue": r, "occupancy": 0.4})
    assert [(x["label"], x["occupancy"]) for x in out["alternates"]] == [("A", 0.6), ("B", 0.4)]
    w1 = eng.written_model()
    alt = np.char.strip(np.asarray(w1.altloc).astype(str))
    assert len(w1) == n0 + len(side) and (alt == "A").sum() == len(side) and (alt == "B").sum() == len(side)
    assert np.allclose(np.asarray(w1.occ)[alt == "B"], 0.4) and np.allclose(np.asarray(w1.occ)[alt == "A"], 0.6)
    with pytest.raises(ValueError):
        eng.alt_split(r)
    mz._handle(None, j, eng, "alt_swap", {"residue": r})
    assert eng.alternates(r)[0]["label"] == "B" and np.abs(eng.x[side] - xa).max() < 1e-6
    chi1 = mt.torsions(eng, r)["torsions"][0]["value"]
    mt.set_torsion(eng, r, "chi1", chi1 + 120.0)
    eng.accept()
    xb = eng.x[side].copy()
    mz._handle(None, j, eng, "alt_swap", {"residue": r})
    assert eng.alternates(r)[0]["label"] == "A" and np.abs(eng.x[side] - xa).max() < 1e-6
    g = eng.alt_ghost(r)
    gx = np.asarray(g["xyz"]).reshape(-1, 3) * eng.apix + eng.origin
    assert g["labels"] == ["B"] * len(side) and np.abs(np.sort(gx, 0) - np.sort(xb, 0)).max() < 0.01
    w2 = eng.written_model()
    st = eng.state()
    eng2 = engine(case)
    eng2.edit_path = str(tmp_path)
    eng2.restore(json.loads(json.dumps(st)))
    w3 = eng2.written_model()
    assert len(w3) == len(w2) and np.abs(np.asarray(w3.xyz) - np.asarray(w2.xyz)).max() < 1e-4
    assert (np.char.strip(np.asarray(w3.altloc).astype(str)) == np.char.strip(np.asarray(w2.altloc).astype(str))).all()
    for _ in range(4):
        eng.undo()
    w4 = eng.written_model()
    assert len(w4) == n0 and np.abs(np.asarray(w4.xyz) - np.asarray(w0.xyz)).max() < 1e-6
    assert not np.char.strip(np.asarray(w4.altloc).astype(str)).any()


def test_split_residue_guards(case, tmp_path):
    """After a split: the page's trace is the edited atoms only (indices = the engine's); rebuilding the split residue as
    itself is refused until Merge; a renumbered chain takes B along (Undo too); a version saved before the split and
    restored drops B, and undoing the restore brings it back; Merge leaves one conformer with the whole occupancy."""
    from types import SimpleNamespace
    eng = engine(case)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    names = np.asarray(eng.T.res_name).astype(str)
    r = int([i for i in range(2, eng.nres - 2) if names[i] in ("LEU", "PHE", "MET", "LYS")][0])
    side = eng._alt_atoms(r)
    v0 = mz.save_version(eng, "before split", quiet_stats=True)
    mz._handle(None, j, eng, "alt_split", {"residue": r})
    t = eng.trace()
    assert t["n_atoms"] == eng.T.n
    assert len(eng.written_model()) == eng.T.n + len(side)
    with pytest.raises(ValueError, match="Merge"):                       # rebuilt as itself (Fill): A's atoms would stay
        mz._handle(None, j, eng, "mutate", {"residue": r, "to": str(names[r])})
    ch, num = eng._res_key(r)[:2]
    mz._handle(None, j, eng, "relabel", {"chains": [ch], "offset": 100})           # renumbered: B follows, one edit
    w = eng.written_model()
    bnum = set(np.char.strip(np.asarray(w.resseq).astype(str))[np.asarray(w.altloc).astype(str) == "B"].tolist())
    assert bnum == {str(int(num) + 100)} and len(w) == eng.T.n + len(side)
    eng.undo()
    w = eng.written_model()
    assert set(np.char.strip(np.asarray(w.resseq).astype(str))[np.asarray(w.altloc).astype(str) == "B"].tolist()) == {num}
    mz.restore_version(eng, v0["id"])
    w = eng.written_model()
    assert len(w) == eng.T.n and not np.char.strip(np.asarray(w.altloc).astype(str)).any()
    eng.undo()
    assert len(eng.written_model()) == eng.T.n + len(side)
    out = mz._handle(None, j, eng, "alt_merge", {"residue": r})
    w = eng.written_model()
    assert len(out["alternates"]) == 1 and len(w) == eng.T.n and np.allclose(np.asarray(w.occ)[side], 1.0)
    mz._handle(None, j, eng, "mutate", {"residue": r, "to": "ALA"})          # (one conformer again: allowed)
    eng.reject()


def test_bond_between_two_atoms(case, tmp_path):
    """Bond (ops link_add / link_remove, Model.links): two atoms of different residues 2.5-4 A apart get a bond in the
    topology (so no contact term between them), written as an mmCIF _struct_conn row and a PDB LINK record and read back
    from the mmCIF; the saved state reopens with it; Undo takes it out."""
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    from celeris import modelval as mv
    eng = engine(case)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    x, res = eng.x, eng.T.atom_res
    el = np.asarray(eng.model.element).astype(str)
    pairs = sorted((float(np.linalg.norm(x[i] - x[k])), i, k) for i, k in cKDTree(x).query_pairs(4.0)
                   if res[i] != res[k] and abs(int(res[i]) - int(res[k])) > 2 and el[i] in ("N", "O") and el[k] == "C")
    d, a, b = next(p for p in pairs if p[0] > 2.8)
    out = mz._handle(None, j, eng, "link_add", {"a": int(a), "b": int(b)})
    assert out["links"][0]["kind"] == "covale" and abs(out["links"][0]["target"] - 1.47) < 0.1
    assert (min(a, b), max(a, b)) in set(map(tuple, np.sort(np.asarray(eng.T.bonds), 1).tolist()))
    w = eng.written_model()
    cif, pdb = str(tmp_path / "m.cif"), str(tmp_path / "m.pdb")
    mv.write_cif(cif, w)
    mv.write_pdb(pdb, w)
    assert "celeris_link1 covale" in open(cif, encoding="utf-8").read()
    ln = next(q for q in open(pdb, encoding="utf-8").read().splitlines() if q.startswith("LINK "))
    assert len(ln) == 78 and ln[12:16].strip() == str(w.name[a]).strip() and ln[42:46].strip() == str(w.name[b]).strip()
    assert ln[59:65] == "  1555" and ln[66:72] == "  1555" and abs(float(ln[73:78]) - d) < 0.01, repr(ln)
    back = mv.read_model(cif)
    assert back.links and back.links[0][:3] == w.links[0][:3] and back.links[0][3] is None   # (covalent: the radii's sum)
    ch, num = mv.link_key(w, a).split(":")[:2]
    mz._handle(None, j, eng, "relabel", {"chains": [ch], "offset": 50})                # renumbered: the bond follows
    assert len(eng.links_now()) == 1 and all(x is not None for x in eng.links_now()[0]["atoms"])
    assert eng.links_now()[0]["a"].split(":")[1] == str(int(num) + 50) or eng.links_now()[0]["b"].split(":")[1] == str(int(num) + 50)
    eng.undo()
    assert len(eng.links_now()) == 1 and all(x is not None for x in eng.links_now()[0]["atoms"])
    v = mz.save_version(eng, "with a bond", quiet_stats=True)
    eng.undo()                                                                         # (the bond out)
    mz.restore_version(eng, v["id"])
    assert len(eng.links_now()) == 1
    eng.undo()
    eng.redo()
    st = eng.state()
    eng2 = engine(case)
    eng2.edit_path = str(tmp_path)
    eng2.restore(json.loads(json.dumps(st)))
    assert len(eng2.links_now()) == 1 and eng2.T.n == eng.T.n
    eng.undo()
    assert not eng.links_now() and (min(a, b), max(a, b)) not in set(map(tuple, np.sort(np.asarray(eng.T.bonds), 1).tolist()))
    with pytest.raises(ValueError, match="bonded already"):
        bb = np.asarray(eng.T.bonds)[0]
        eng.link_add(int(bb[0]), int(bb[1]))


def test_rotamer_ranking_follows_the_resolution(monkeypatch):
    """The editor's rotamer ranking: by density (map value - overlaps + ln frequency) at 3 A or finer, by the
    refinement's energy at coarser maps (modeltools.ROTAMER_RANK auto; the measurement is at the constant)."""
    from types import SimpleNamespace
    assert mt.ROTAMER_RANK == "auto"
    assert mt.rotamer_rank(SimpleNamespace(res=1.9)) == "density" and mt.rotamer_rank(SimpleNamespace(res=3.0)) == "density"
    assert mt.rotamer_rank(SimpleNamespace(res=3.3)) == "energy" and mt.rotamer_rank(SimpleNamespace(res=0.0)) == "energy"
    monkeypatch.setattr(mt, "ROTAMER_RANK", "energy")
    assert mt.rotamer_rank(SimpleNamespace(res=1.9)) == "energy"
    monkeypatch.setattr(mt, "ROTAMER_RANK", "density")
    calls = []
    from celeris import modelrefine as mr
    monkeypatch.setattr(mr, "score_rotamer_candidates", lambda *a, **k: calls.append(1))
    eng = SimpleNamespace(res=3.3)
    assert mt.rotamer_rank(eng) == "density" and not calls
