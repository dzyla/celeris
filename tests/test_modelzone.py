# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Editing a refined model (modelzone.py: the Refine model page's Refine zone, Tug, Anneal) on a small real fragment in its
synthetic map, on the CPU: the zone is what it should be, the fixed shell and pinned atoms never move, the edge stays
chemical, accept / reject / undo / redo / the saved state round-trip, and Save makes a RefineModel job of the edits.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelzone.py
"""
import json
import os
import time

import numpy as np
import pytest
import torch

from celeris import jobs
from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth, _map_job

torch.set_num_threads(2)

LIVE_WAIT_S = 600.0             # a live refinement's rounds waited for this long at most (20 - 50 rounds/s on 2 threads
                                # unloaded; a loaded or slow runner far fewer): the deadline only ends a hung run


def _wait_live(lv, done, what: str, timeout: float = LIVE_WAIT_S) -> dict:
    """The live refinement's frame once done(frame) holds. Fails, saying what was waited for, when its thread failed
    or the deadline passed - never goes on as if it had happened (a test that did read a zone that was never pulled)."""
    t0 = time.monotonic()
    while True:
        f = lv.frame(-1)
        if f.get("error"):
            pytest.fail(f"the live refinement failed while waiting for {what}: {f['error']}")
        if done(f):
            return f
        if time.monotonic() - t0 > timeout:
            pytest.fail(f"{what}: not reached in {timeout:.0f} s (rounds {f['rounds']}, phase {f['phase']})")
        time.sleep(0.02)


def _rounds(lv, n: int) -> dict:
    """Until the live refinement has published n rounds (counted from its start)."""
    return _wait_live(lv, lambda f: f["rounds"] >= n, f"{n} live rounds")


def _pulled_rounds(lv, n: int) -> dict:
    """Call right after lv.grab: until n rounds ran with the pull. Rounds count from the start, and the thread starts
    with the Live: a test thread slow to grab (a loaded machine) found its rounds already published without the pull,
    released at once and read a zone that was never pulled. The round in flight at the grab may also be without it."""
    r0 = lv.frame(-1)["rounds"]
    return _wait_live(lv, lambda f: f["rounds"] >= r0 + 1 + n, f"{n} live rounds with the pull")


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


def engine(case):
    m, v, o = case
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def test_trace_marks_truncated_side_chains(case):
    """A residue cut at CB has no missing atoms by count (truncation is a modelling choice) but its trace row says
    truncated, which the editor's Build list counts as an incomplete side chain."""
    from celeris import modelgeom as mg
    m, v, o = case
    rr = mg.residues(m)
    names = rr["name"].astype(str)
    before = engine(case).trace()["residues"]["truncated"]
    k = next(i for i, n in enumerate(names) if n in ("TRP", "TYR", "PHE", "LYS", "ARG", "LEU") and not before[i])
    keep = np.ones(len(m.xyz), bool)
    nm = m.name.astype(str)
    keep[rr["start"][k]:rr["end"][k]] = np.isin(nm[rr["start"][k]:rr["end"][k]], ("N", "CA", "C", "O", "CB"))
    eng = mz.ZoneEngine(mv.subset(m, keep), v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    t = eng.trace()["residues"]
    assert t["truncated"][k] == 1 and t["missing"][k] == 0
    assert sum(t["truncated"]) == sum(before) + 1


def test_zone_selection(case):
    """Moving = every residue with an atom within diameter / 2 of the centre (and the chosen one); the shell = residues within
    SHELL_A of a moving atom; L = both; the sub-energy keeps every restraint touching a moving atom."""
    from scipy.spatial import cKDTree
    eng = engine(case)
    T, x = eng.T, eng.x
    r = len(T.res_name) // 2
    for d in (6.0, 10.0):
        z = eng.select([r], None, d)
        c = x[T.atom_res == r].mean(0)
        near = set(np.unique(T.atom_res[np.linalg.norm(x - c, axis=1) <= d / 2]).tolist()) | {r}
        assert set(z["residues"].tolist()) == near
        assert np.array_equal(z["moving"], np.flatnonzero(np.isin(T.atom_res, z["residues"])))
        dist = cKDTree(x[z["moving"]]).query(x)[0]
        shell = set(np.unique(T.atom_res[dist <= mz.SHELL_A]).tolist()) - near
        assert set(z["shell"].tolist()) == shell
        assert set(z["L"].tolist()) >= set(z["moving"].tolist())
    z = eng.select([r], None, 10.0)
    s = eng.sub(z)
    mv_ = set(z["moving"].tolist())
    # every bond of the whole model with a moving atom is in the zone's energy (as global atom pairs)
    gb = {tuple(sorted(b)) for b in T.bonds.tolist() if b[0] in mv_ or b[1] in mv_}
    sb = {tuple(sorted((int(s.L[a]), int(s.L[b])))) for a, b in s.T.bonds.tolist()}
    assert gb <= sb
    assert len(s.boundary_bonds) >= 1                    # a residue in the middle of a chain: bonds across the edge


def test_refine_moves_only_the_zone_and_keeps_the_edge(case):
    eng = engine(case)
    truth = eng.x.copy()
    T = eng.T
    r = len(T.res_name) // 2
    z = eng.select([r], None, 10.0)
    g = np.random.default_rng(1)
    eng.x[z["moving"]] += g.normal(scale=0.4, size=(len(z["moving"]), 3))
    start = eng.x.copy()
    out = eng.refine([r], None, 10.0, rotamers=True)
    fixed = np.setdiff1d(np.arange(T.n), out["atoms"])
    assert eng.x is not None and np.array_equal(eng.x, start)        # a proposal: nothing applied yet
    eng.accept()
    assert np.array_equal(eng.x[fixed], start[fixed])                 # the shell and the rest never move
    d0 = np.sqrt(((start[out["atoms"]] - truth[out["atoms"]]) ** 2).sum(1).mean())
    d1 = np.sqrt(((eng.x[out["atoms"]] - truth[out["atoms"]]) ** 2).sum(1).mean())
    assert d1 < 0.6 * d0, (d0, d1)
    a = out["after"]
    assert a["edge_bond_max_z"] < 4 and a["bond_rmsd"] < 0.03 and a["clashes"] <= out["before"]["clashes"]
    assert a["q"] > out["before"]["q"]


def test_accept_reject_undo_redo_and_state(case, tmp_path):
    eng = engine(case)
    x0 = eng.x.copy()
    r = len(eng.T.res_name) // 2
    eng.x[eng.select([r], None, 8.0)["moving"]] += 0.3
    x1 = eng.x.copy()
    eng.refine([r], None, 8.0)
    out = eng.reject()
    assert np.array_equal(eng.x, x1) and not eng.history and out["pending"] is False
    eng.refine([r], None, 8.0)
    eng.accept()
    x2 = eng.x.copy()
    assert not np.array_equal(x2, x1) and len(eng.history) == 1
    u = eng.undo()
    assert np.array_equal(eng.x, x1) and u["redo"] == 1
    eng.redo()
    assert np.array_equal(eng.x, x2)
    with pytest.raises(ValueError):
        eng.redo()
    # the state on disk brings the same coordinates back on a fresh engine of the same model
    st = json.loads(json.dumps(eng.state()))
    e2 = engine(case)
    e2.x = x1.copy()
    e2.restore(st)
    assert np.allclose(e2.x, x2) and len(e2.history) == 1
    e2.undo()
    assert np.allclose(e2.x, x1)
    assert not np.array_equal(x0, x1)


def test_pins_and_tug(case):
    eng = engine(case)
    T = eng.T
    r = len(T.res_name) // 2
    ca = int(T.res_atoms[r]["CA"])
    pin = int(T.res_atoms[r + 2]["CA"])                 # a neighbour in the zone, pinned
    eng.pins.add(pin)
    z = eng.select([r], None, 10.0)
    assert pin not in set(z["moving"].tolist()) and pin in set(z["L"].tolist())
    t = eng.tug_start(ca, 10.0)
    assert ca in t["atoms"] and pin not in t["atoms"]
    tgt = (eng.x[ca] + np.array([1.5, 0, 0]) - eng.origin) / eng.apix
    for _ in range(15):
        st = eng.tug_step(tgt)
    k = t["atoms"].index(ca)
    moved = np.asarray(st["xyz"]).reshape(-1, 3)[k] * eng.apix + eng.origin
    assert np.linalg.norm(moved - eng.x[ca]) > 0.5                   # the spring pulled it
    out = eng.tug_end(settle=False)
    assert out["tug"]["steps"] == 15 and pin not in out["atoms"]
    eng.accept()
    assert np.array_equal(eng.x[pin], T.x0[pin])


def test_anneal_proposal(case):
    eng = engine(case)
    r = len(eng.T.res_name) // 2
    out = eng.anneal([r], None, 8.0, steps=60, temperature=3.0)
    assert out["anneal"]["steps"] == 60 and out["anneal"]["kept"] and eng.pending is not None
    assert out["after"]["edge_bond_max_z"] < 4


def test_save_as_new_refinemodel_job(case, tmp_path):
    """Save: a queued RefineModel job (settings edits = the written model, model input = the job edited) that writes the
    edited model as its own, scores it and compares it with the edited job's model; the edited job's files never change."""
    from celeris.project import Project
    m, v, o = case
    p = Project(str(tmp_path / "prj"))
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), y)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    j = p.job(j.id)
    before = open(j.find("fitted.cif"), encoding="utf-8").read()
    from celeris import modelzone_api as mza
    assert mza.edit_status(p, j.id) == dict(edits=0, redo=0, running=False)     # no state.json yet: nothing kept
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    r = len(eng.T.res_name) // 2
    eng.x[eng.select([r], None, 8.0)["moving"]] += 0.3       # an edit to save: moved, refined, accepted
    eng.refine([r], None, 8.0)
    eng.accept()
    mz.save_state(j, eng)
    assert os.path.exists(os.path.join(mz.edit_dir(j), "state.json"))
    # the page's first look (Numbers card): the kept edits from state.json, no worker started for it
    assert mza.edit_status(p, j.id) == dict(edits=1, redo=0, running=False)
    again = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)      # a new worker goes on from the saved edits
    assert len(again.history) == 1 and np.allclose(again.x, eng.x)
    nj = mz.save_as_job(p, j, eng, "edited")
    assert nj.status == "queued" and nj.params["model_job"] == j.id and nj.params["edits"]
    s = jobs.registry()["RefineModel"].run(p, p.job(nj.id), log=SILENT)
    nj = p.job(nj.id)
    out = mv.read_model(nj.find("fitted.cif"))
    assert np.allclose(np.asarray(out.xyz, float), eng.x, atol=2e-3)
    assert s["edited_from"] == j.name and s["edits"] == 1 and s["atoms_moved"] > 0
    assert nj.find("report.json") and nj.find("compare_input.json") and nj.find("edited_input.cif")
    assert open(j.find("fitted.cif"), encoding="utf-8").read() == before                # the edited job's files are its own
    with pytest.raises(ValueError):
        mz.save_as_job(p, j, mz.open_engine(p, nj, device=torch.device("cpu"), log=SILENT), "none")   # nothing to save


def test_zone_rotamer_search_uses_the_zone_weight(case, monkeypatch):
    """The zone's rotamer searches score with the weight the zone is refined with (the page's slider), not the job's;
    weight 0 (regularize) searches no rotamers."""
    eng = engine(case)
    seen = []
    real = mz.mr.rotamer_search

    def spy(E, x, level, **kw):
        seen.append(kw.get("w_map"))
        return real(E, x, level, **kw)
    monkeypatch.setattr(mz.mr, "rotamer_search", spy)
    r = len(eng.T.res_name) // 2
    eng.refine([r], None, 8.0, weight=3.0, rotamers=True, iters=10)
    assert seen and all(w == 3.0 for w in seen)
    eng.reject()
    seen.clear()
    eng.refine([r], None, 8.0, weight=0.0, rotamers=True, iters=10)
    assert seen == []


def test_engine_on_a_box_that_is_not_a_cube(case):
    """A map that is not a cube (the same density padded on two axes, one origin): the zone refines, its CC, B and the
    whole-model CC are those of the cubic map."""
    from celeris import modelbuild, modelstats
    m, v, o = case
    n = v.shape[0]
    w = np.zeros((n + 6, n, n + 12), np.float32)
    w[:n, :n, :n] = v
    a = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    b = mz.ZoneEngine(m, w, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    r = len(a.T.res_name) // 2
    pa = a.refine([r], None, 8.0, adp=True, iters=15)
    pb = b.refine([r], None, 8.0, adp=True, iters=15)
    assert np.allclose(a.pending["after"], b.pending["after"], atol=1e-4)
    assert np.allclose(a.pending["b_after"], b.pending["b_after"], atol=1e-3)
    def flat(d, k=""):
        if isinstance(d, dict):
            return {kk: vv for key, val in d.items() for kk, vv in flat(val, f"{k}.{key}").items()}
        if isinstance(d, (list, tuple)):
            return {kk: vv for i, val in enumerate(d) for kk, vv in flat(val, f"{k}.{i}").items()}
        return {k: d}
    fa, fb = flat(pa["after"]), flat(pb["after"])
    assert fa.keys() == fb.keys()
    for k in fa:
        if isinstance(fa[k], float):
            assert fa[k] == pytest.approx(fb[k], abs=2e-3), k
        else:
            assert fa[k] == fb[k], k
    assert modelstats.ModelCC(a).cc() == pytest.approx(modelstats.ModelCC(b).cc(), abs=1e-5)
    pk_a, h_a = modelbuild.map_peaks(a, 2.0)
    pk_b, h_b = modelbuild.map_peaks(b, 2.0)
    assert len(pk_a) == len(pk_b) and np.allclose(pk_a, pk_b)
    from celeris import modeltools as mt
    ca, cb = mt.Checks(a), mt.Checks(b)
    assert json.dumps(ca.table(), sort_keys=True, default=str) == json.dumps(cb.table(), sort_keys=True, default=str)


def test_folded_edits_still_count_after_undo(case, tmp_path, monkeypatch):
    """More edits than MAX_HISTORY: the oldest are folded into the base model and cannot be undone. With every
    undoable edit undone the model still differs from the job's: the edit count (edit_status, a reopened worker) says
    so and Save saves it (a count of 0 would make Save refuse and the Exemplar export use the job's own report)."""
    from celeris.project import Project
    from celeris import modelzone_api as mza
    monkeypatch.setattr(mz, "MAX_HISTORY", 2)
    m, v, o = case
    p = Project(str(tmp_path / "prj"))
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), y)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    j = p.job(j.id)
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    n = len(eng.T.res_name)
    for r in (n // 4, n // 2, 3 * n // 4):
        eng.x[eng.select([r], None, 6.0)["moving"]] += 0.3
        eng.refine([r], None, 6.0)
        eng.accept()
    assert len(eng.history) == 2 and eng.edit_count() == 3
    eng.undo()
    eng.undo()
    assert not eng.history and eng.edit_count() == 1
    assert not np.allclose(eng.x, np.asarray(eng.job_model().xyz, float))     # (the folded edit is still in)
    mz.save_state(j, eng)
    assert mza.edit_status(p, j.id)["edits"] == 1
    again = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    assert again.edit_count() == 1 and np.allclose(again.x, np.asarray(eng.base_model.xyz, float))
    nj = mz.save_as_job(p, j, eng, "folded")                          # (refused before: "no accepted edits")
    assert nj.params["edits"]


def test_interrupted_fold_reopens_the_committed_atoms(case, tmp_path, monkeypatch):
    from types import SimpleNamespace

    m, v, o = case
    m = mv.subset(m, np.arange(3))
    m.name = np.array(["CA", "CB", "CD"])
    case = m, v, o
    j = SimpleNamespace(data_path=str(tmp_path))
    eng = engine(case)
    eng.edit_path = mz.edit_dir(j)
    monkeypatch.setattr(mz, "MAX_HISTORY", 1)
    moved = mv.subset(m, [0])
    moved.xyz += 0.1
    eng.apply_build(0, 1, moved, "move CA", accept=True)
    empty = mv.subset(m, np.array([], dtype=int))
    eng.apply_build(0, 1, empty, "delete CA", accept=True)
    mz.save_state(j, eng)
    state = tmp_path / "model_edit" / "state.json"
    committed = json.loads(state.read_text())
    assert committed["base"] and committed["history"]
    eng.apply_build(0, 1, empty, "delete CB", accept=True)
    replace = mz.pathmap.replace

    def interrupt(src, dst):
        if os.fspath(dst) == str(state):
            raise OSError("interrupted before committing history")
        return replace(src, dst)

    monkeypatch.setattr(mz.pathmap, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        mz.save_state(j, eng)
    reopened = engine(case)
    reopened.edit_path = mz.edit_dir(j)
    reopened.restore(json.loads(state.read_text()))
    assert reopened.model.name.tolist() == ["CB", "CD"]


def test_concurrent_saves_get_distinct_model_inputs(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from test_modelrefine import _refined_job

    p, j, _ = _refined_job(tmp_path, 0.4)
    j = p.job(j.id)
    editors = [mz.open_engine(p, j, device="cpu", log=SILENT) for _ in range(2)]
    for i, eng in enumerate(editors):
        moved = mv.subset(eng.edited_model(), [0])
        moved.xyz += i + 1
        eng.apply_build(0, 1, moved, "move first atom", accept=True)
    write_cif = mv.write_cif
    barrier = Barrier(2)

    def overlap(path, *args, **kwargs):
        barrier.wait(timeout=10)
        return write_cif(path, *args, **kwargs)

    monkeypatch.setattr(mv, "write_cif", overlap)
    with ThreadPoolExecutor(2) as pool:
        saved = list(pool.map(lambda eng: mz.save_as_job(p, j, eng), editors))
    paths = [p.abs(nj.params["edits"]) for nj in saved]
    assert len(set(paths)) == 2
    for path, eng in zip(paths, editors):
        np.testing.assert_allclose(mv.read_model(path).xyz, eng.x, atol=2e-3)


def test_reopen_repairs_model_files_after_interrupted_autosave(tmp_path, monkeypatch):
    from celeris import modelmarkers
    from test_modelrefine import _refined_job

    p, j, _ = _refined_job(tmp_path, 0.4)
    eng = mz.open_engine(p, j, device="cpu", log=SILENT)
    mz._handle(p, j, eng, "relabel", {"residues": [0], "occ": 0.5})
    # Interrupt publication after the accepted state is committed, with both old model files still on disk.
    with monkeypatch.context() as patch:
        def interrupted(*args, **kwargs):
            raise OSError("interrupted before writing the model")

        patch.setattr(mv, "write_cif", interrupted)
        patch.setattr(mv, "write_pdb", interrupted)
        out = mz._handle(p, j, eng, "relabel", {"residues": [0], "occ": 0.25})
    assert not modelmarkers._source(p, p.job(j.id))[3]
    reopened = mz.open_engine(p, j, device="cpu", log=SILENT)
    current, pdb = [os.path.join(mz.edit_dir(j), name) for name in ("current.cif", "current.pdb")]
    assert reopened.occ[0] == pytest.approx(0.25)
    assert mv.read_model(current).occ[0] == pytest.approx(0.25)
    assert mv.read_model(pdb).occ[0] == pytest.approx(0.25)
    assert modelmarkers._source(p, p.job(j.id))[0] == current
    assert not out.get("autosaved")


def test_edited_model_download_requires_the_committed_revision(tmp_path):
    from fastapi import HTTPException
    from celeris.webapp_jobs import EditedModelResponse

    folder = tmp_path / "model_edit"
    with mz.edit_snapshot(str(folder)):
        cif, pdb = [folder / f"current.{kind}" for kind in ("cif", "pdb")]
        cif.write_bytes(b"new cif")
        pdb.write_bytes(b"old pdb")
        (folder / "state.json").write_text(json.dumps({"files_revision": "new"}))
        stamp = folder / "current_revision.json"
        stamp.write_text(json.dumps({"revision": "old", "files": ["cif", "pdb"]}))

    def refused(path, revision):
        with pytest.raises(HTTPException) as err:
            EditedModelResponse(str(path), revision=revision)._open_fd()
        assert err.value.status_code == 409

    refused(cif, "old")
    refused(pdb, "")
    stamp.write_text(json.dumps({"revision": "new", "files": ["cif"]}))
    refused(pdb, "new")
    fd = EditedModelResponse(str(cif), revision="new")._open_fd()
    with os.fdopen(fd, "rb") as f:
        assert f.read() == b"new cif"


def test_a_new_editing_process_starts_from_the_kept_numbers(case, tmp_path):
    """What makes the editor open fast (modeltools.now_store / now_cached, modelzone._topology_cached,
    ModelCC.cc_groups): the edited model's problems list and model map, kept by one process, are taken up by the next
    for the same coordinates and equal a whole pass; another model is measured again; the restraints read back from
    the file cache equal a fresh build; every residue's CC in one pass equals one call per residue."""
    import time as _t
    from celeris import modelstats as ms
    from celeris import modeltools as mt
    from celeris import restraints as rs
    m, v, o = case

    def edited(path):
        eng = engine(case)
        eng.edit_path = str(path)
        eng.x = eng.x.copy()
        eng.x[: len(eng.x) // 3] += 0.15               # an edit of a third of the atoms (not the job's model)
        return eng

    eng = edited(tmp_path)
    assert len(eng.changed_atoms())
    ms.ensure(eng)
    assert eng.checks.fresh and eng.cc.fresh
    f = tmp_path / mt.NOW_FILE
    for _ in range(100):                               # (written on a thread)
        if f.exists():
            break
        _t.sleep(0.05)
    eng2 = edited(tmp_path)
    ms.ensure(eng2)
    assert not eng2.checks.fresh and not eng2.cc.fresh
    assert eng2.checks.now == eng.checks.now and eng2.checks.qnow == eng.checks.qnow and eng2.checks.mnow == eng.checks.mnow
    assert torch.equal(eng2.cc.MM, eng.cc.MM) and torch.equal(eng2.cc.C, eng.cc.C)
    eng3 = edited(tmp_path)
    eng3.x[0] += 0.5                                   # another model: measured again, not taken
    ms.ensure(eng3)
    assert eng3.checks.fresh and eng3.cc.fresh
    assert not mt.now_store(eng3, fresh=True)          # (kept already by ensure: a worker that ends does not redo it)
    # every residue's CC at once = one call per residue
    T = eng.T
    got = eng.cc.cc_groups(eng.x, T.atom_res, eng.nres)
    ref = [eng.cc.cc_near(eng.x[T.atom_res == r]) for r in range(eng.nres)]
    assert all((r is None and not np.isfinite(g)) or abs(r - g) < 1e-6 for r, g in zip(ref, got))
    # the restraints read back from the file cache
    p = str(tmp_path / "m.pdb")
    mv.write_pdb(p, m)
    cache = str(tmp_path / "topology.pkl")
    T1 = mz._topology_cached(p, cache, SILENT)
    T2 = mz._topology_cached(p, cache, SILENT)
    T0 = rs.build(mv.read_model(p), log=SILENT)
    for k in ("bonds", "angles", "tors", "atom_res", "x0"):
        assert np.array_equal(np.asarray(getattr(T2, k)), np.asarray(getattr(T0, k))), k
    assert T1 is not T2


def test_live_frame_f32_and_round_energy(case):
    """A live refinement's frame as float32 base64 (fmt "f32", the page's poll) holds the list frame's coordinates; a
    round's energy (L-BFGS's own last evaluation, modelzone._evaluated) is the energy at the published coordinates."""
    import base64
    eng = engine(case)
    r = len(eng.T.res_name) // 2
    eng.live_start([r], None, 10.0)
    lv = eng.live
    _rounds(lv, 5)
    with lv.cv:                                       # (re-entrant: the thread waits while the frames are read)
        a = lv.frame(0)
        b = lv.frame(0, 0, "f32")
        xm, e = lv.xyz.copy(), lv.energy
    xb = np.frombuffer(base64.b64decode(b["xyz_f32"]), "<f4")
    assert "xyz" not in b and len(xb) == len(a["xyz"])
    assert np.allclose(xb, np.asarray(a["xyz"]), atol=2e-3)
    eng.live_reject()
    s = lv.s
    x = torch.as_tensor(eng.x[s.L], dtype=torch.float32)
    x[torch.as_tensor(s.mov_l)] = torch.as_tensor(xm, dtype=torch.float32)
    assert e == pytest.approx(eng.energy(s, x, lv.weight), rel=1e-4, abs=1e-2)


def test_live_shell_follows_a_far_move(case):
    """A zone's fixed shell is chosen where the moving atoms were; moved further than the shell's reach (a tool's start
    or a long pull), Live chooses it again around where they are (Live._reshell), so an atom that was outside the zone
    and is now in contact is in its energy."""
    eng = engine(case)
    T, x = eng.T, eng.x
    r = len(T.res_name) // 2
    z = eng.zone_of([r])
    mov = z["moving"]
    out = np.setdiff1d(np.arange(T.n), z["L"])
    d = np.linalg.norm(x[out][:, None] - x[mov][None], axis=2)
    k, m = np.unravel_index(np.argmin(d), d.shape)
    j = int(out[k])
    u = x[j] - x[mov[m]]
    xs = x.copy()
    xs[mov] += u * (1 - 2.0 / np.linalg.norm(u))                 # the residue moved: its nearest atom 2 A from atom j
    s0 = eng.sub(z)
    assert 2.0 < mz.touch_a(eng.T, s0.E.contact_cutoff - s0.E.contact_skin)     # (j touches the moved residue)
    eng.live_start(z=z, x_start=xs)
    lv = eng.live
    _rounds(lv, 3)
    assert j in set(lv.s.L.tolist())                              # in the zone's energy now (shell or its contacts)
    assert np.array_equal(lv.s.moving, mov)                       # the same moving atoms
    assert int(T.atom_res[j]) in set(np.asarray(lv.z["shell"]).tolist())
    eng.live_reject()
    assert np.array_equal(eng.x, x)


def _waters(case, tmp_path):
    """The fragment and two waters beyond it, 8 A apart (more than SHELL_A): water 1's zone does not hold water 2."""
    m, v, o = case
    hi, mid = m.xyz.max(0), m.xyz.mean(0)
    p1 = np.array([hi[0] + 12.0, mid[1], mid[2]])
    p2 = p1 + [8.0, 0.0, 0.0]
    lines = [f"HETATM{9001 + i:5d}  O   HOH W{1 + i:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00 20.00           O"
             for i, p in enumerate((p1, p2))]
    f = tmp_path / "waters.pdb"
    f.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    mm = mz.cat_models([m, mv.read_model(str(f))])
    eng = mz.ZoneEngine(mm, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    w1, w2 = len(mm) - 2, len(mm) - 1
    return eng, w1, w2


def _covered(rec, eng):
    """Every published step: no heavy atom outside the zone (L) within the contact reach of a moving atom, riding H's
    bonds on both sides included (an H of the zone could touch an H outside it)."""
    R, mg = mz.touch_radii(eng.T)                                 # (per pair, the whole topology's radii)
    for L, moving, xm, contact in rec:
        out = np.setdiff1d(np.arange(eng.T.n), L)
        if len(out):
            d = np.linalg.norm(eng.x[out][:, None] - xm[None], axis=2)
            reach = R[out][:, None] + R[moving][None] - mg
            assert (d > reach).all(), (d.min(), reach.min())


def _recording(monkeypatch):
    rec = []
    pub = mz.Live._publish

    def publish(self, v, e=None, dt=0.0):
        s = self.s
        rec.append((s.L.copy(), s.moving.copy(), mz._np(v.detach()).astype(np.float64).copy(),
                    s.E.contact_cutoff - s.E.contact_skin))
        return pub(self, v, e, dt)
    monkeypatch.setattr(mz.Live, "_publish", publish)
    return rec


@pytest.mark.parametrize("flex", [False, True])
def test_a_step_far_is_published_on_a_shell_that_covers_it(case, tmp_path, monkeypatch, flex):
    """A pull that moves a water 6 A in one step toward another 8 A away: the step's coordinates are published (and
    can be accepted) only on a shell that holds the other water (Live._reshell after the step; FlexFit's coarse
    stages too). Without the check after the step the first frame sat 2.2 A from the water outside the zone."""
    from celeris import modelflex as mf
    eng, w1, w2 = _waters(case, tmp_path)
    rec = _recording(monkeypatch)
    z = eng.zone_of([int(eng.T.atom_res[w1])])
    assert w2 not in set(z["L"].tolist())
    tgt = (eng.x[w2] - [2.0, 0.0, 0.0] - eng.origin) / eng.apix
    if flex:
        eng.live = mf.FlexFit(eng, z, 0.0, rigid=False, stages=(6.0,))
    else:
        eng.live_start(z=z, weight=0.0)
    lv = eng.live
    lv.grab(w1, tgt)
    r0 = lv.frame(-1)["rounds"]
    _wait_live(lv, lambda f: f["rounds"] >= r0 + 7 and np.linalg.norm(lv.current()[0] - eng.x[w1]) >= 4.0,
               "6 rounds with the pull and the water moved 4 A")
    assert np.linalg.norm(lv.current()[0] - eng.x[w1]) > 4.0
    lv.release()
    out = eng.live_accept()
    assert w2 in set(lv.s.L.tolist())
    _covered(rec, eng)
    assert out is not None


def test_widened_shell_keeps_flexfit_restraints(case):
    """FlexFit's elastic network (E.ref, w_ref) and its helix / strand H-bonds (the last E.extra rows) go to the widened
    zone's energy (modelzone.carry_terms), the same atoms and targets."""
    from celeris import modelflex as mf
    eng = engine(case)
    r = len(eng.T.res_name) // 2
    z = eng.select([r], None, 10.0)
    lv = mf.FlexFit(eng, z, eng.weight, rigid=False, stages=(6.0,))
    _rounds(lv, 2)
    xm = lv.finish()
    s0 = lv.s
    E0 = s0.E
    assert E0.ref is not None and len(E0.ref[0])

    def glob(s, rows):
        return sorted(zip(s.L[mz._np(rows[0])].tolist(), s.L[mz._np(rows[1])].tolist(), np.round(mz._np(rows[2]), 4).tolist()))
    ref0, w0, n = glob(s0, E0.ref), E0.w_ref, lv.n_own_extra
    own0 = glob(s0, tuple(t[-n:] for t in E0.extra)) if n else []
    out = np.setdiff1d(np.arange(eng.T.n), s0.L)
    d = np.linalg.norm(eng.x[out][:, None] - xm[None], axis=2)
    k, m = np.unravel_index(np.argmin(d), d.shape)
    u = eng.x[out[k]] - xm[m]
    far = torch.as_tensor(xm + u * (1 - 2.0 / np.linalg.norm(u)), dtype=torch.float32)
    assert lv._reshell(far)
    s1 = lv.s
    assert len(s1.L) > len(s0.L) and np.array_equal(s1.moving, s0.moving)
    E1 = s1.E
    assert E1.live_contacts and E1.w_ref == w0
    assert glob(s1, E1.ref) == ref0
    if n:
        assert glob(s1, tuple(t[-n:] for t in E1.extra)) == own0


def _alanines(case):
    """Two alanines of the fragment, apart (each its own chain), methyl groups facing: CB - CB 7.05 A, more than SHELL_A,
    the heavy atoms of the one outside the other's zone - but their methyl H touch after a move of ~3.5 A."""
    from dataclasses import replace
    m, v, o = case
    rn, ch = m.resname.astype(str), m.chain.astype(str)
    key = np.char.add(ch, m.resseq.astype(str))
    first = key[np.flatnonzero(rn == "ALA")[0]]
    a = mv.subset(m, key == first)
    nm = a.name.astype(str)
    x = np.asarray(a.xyz, np.float64)
    ca, cb = x[nm == "CA"][0], x[nm == "CB"][0]
    u = (cb - ca) / np.linalg.norm(cb - ca)
    w = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    w /= np.linalg.norm(w)
    P = cb + u * 7.05 / 2
    R = 2 * np.outer(w, w) - np.eye(3)                             # 180 deg about w (keeps the hand)
    b = replace(a, xyz=(x - P) @ R.T + P, chain=np.full(len(a), "Y", dtype=a.chain.dtype))
    a = replace(a, chain=np.full(len(a), "X", dtype=a.chain.dtype))
    mm = mz.cat_models([a, b])
    eng = mz.ZoneEngine(mm, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    ra = int(eng.T.atom_res[0])
    rb = int(eng.T.atom_res[-1])
    return eng, ra, rb, u


@pytest.mark.parametrize("flex", [False, True])
@pytest.mark.parametrize("how", ["start", "pull"])
def test_shell_reach_counts_riding_hydrogens(case, monkeypatch, flex, how):
    """The shell is chosen around heavy atoms, but riding H stick out: an atom outside the zone counts as touching
    within the longest contact + an H's bond on each side (touch_a, Live._touching). Two alanines 7.05 A apart (CB - CB), one started 3.4 A toward the other or pulled there: every
    published step and the accepted edit have the other alanine in the zone (it was not, before: zone contacts 0,
    whole-model contacts 98 - 294)."""
    from celeris import modelflex as mf
    eng, ra, rb, u = _alanines(case)
    rec = _recording(monkeypatch)
    z = eng.zone_of([ra])
    b_atoms = set(np.flatnonzero(eng.T.atom_res == rb).tolist())
    assert not b_atoms & set(z["L"].tolist())
    xs = None
    if how == "start":
        xs = eng.x.copy()
        xs[z["moving"]] += 3.4 * u
    if flex:
        eng.live = mf.FlexFit(eng, z, 0.0, rigid=False, stages=(6.0,), x_start=xs)
    else:
        eng.live_start(z=z, weight=0.0, x_start=xs)
    lv = eng.live
    cb = int(np.flatnonzero((eng.T.atom_res == ra) & (eng.T.names.astype(str) == "CB"))[0])
    if how == "pull":
        lv.grab(cb, (eng.x[cb] + 3.6 * u - eng.origin) / eng.apix)
        _pulled_rounds(lv, 4)
    else:
        _rounds(lv, 4)
    lv.release()
    eng.live_accept()
    assert b_atoms <= set(lv.s.L.tolist())                        # the accepted zone holds the other alanine
    _covered(rec, eng)


def test_a_larger_atom_outside_counts_with_its_own_radius(case, tmp_path, monkeypatch):
    """The reach of an atom outside the zone is its own contact radius (touch_radii: the whole topology's), not the
    zone's largest: a water pulled to 3.3 A of an iodide 8 A away (no riding H; the water-only zone's contact reach
    3.2 A, the pair's 3.4 A) - the iodide joins the zone before the step is published and at Accept (Live and
    FlexFit)."""
    from celeris import modelflex as mf
    m, v, o = case
    mid = m.xyz.mean(0)
    lines = [f"HETATM 9001  O   HOH W   1    {mid[0]:8.3f}{mid[1]:8.3f}{mid[2]:8.3f}  1.00 20.00           O",
             f"HETATM 9002  I   IOD W   2    {mid[0] + 8:8.3f}{mid[1]:8.3f}{mid[2]:8.3f}  1.00 20.00           I"]
    f = tmp_path / "wi.pdb"
    f.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    for flex in (False, True):
        eng = mz.ZoneEngine(mv.read_model(str(f)), v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
        assert eng.T.n == 2 and str(eng.T.el[1]).upper() == "I"
        rec = _recording(monkeypatch)
        z = eng.zone_of([int(eng.T.atom_res[0])])
        assert 1 not in set(z["L"].tolist())
        if flex:
            eng.live = mf.FlexFit(eng, z, 0.0, rigid=False, stages=(6.0,))
        else:
            eng.live_start(z=z, weight=0.0)
        lv = eng.live
        lv.grab(0, (eng.x[1] - [3.3, 0.0, 0.0] - eng.origin) / eng.apix, strength=10.0)   # (past the water's tether)
        _pulled_rounds(lv, 4)
        lv.release()
        eng.live_accept()
        assert 1 in set(lv.s.L.tolist())
        _covered(rec, eng)
        monkeypatch.undo()


def test_a_moving_atoms_riding_h_is_always_in_its_zone(case):
    """A zone chosen where a residue was moved far from its neighbours (a tool's start; 20 A here) still holds the
    atoms its riding H are built from (the previous residue's C for the amide H: ZoneEngine.zone_of), so every H of a
    moving atom is in the zone's energy."""
    eng = engine(case)
    T = eng.T
    r = len(T.res_name) // 2
    x = eng.x.copy()
    at = np.flatnonzero(T.atom_res == r)
    x[at] += [20.0, 0.0, 0.0]
    z = eng.zone_of([r], x)
    need = mz._riding_refs(T, z["moving"])
    assert len(need) and set(need.tolist()) <= set(z["L"].tolist())
    assert int(T.atom_res[need].min()) < r                        # (a reference in the previous residue)
    s = eng.sub(z)
    hp = np.asarray(T.h_parent, np.int64)
    want = int(np.isin(hp, z["moving"]).sum())
    have = int(np.isin(np.asarray(s.L)[np.asarray(s.T.h_parent, np.int64)], z["moving"]).sum())
    assert have == want


def test_eval_script_measures_each_arm(case):
    """scripts/modelzone_eval.py site_numbers: Q and the CC near a site are measured at the coordinates given (it set
    the engine's coordinates to them first, so every arm read the kept numbers of the first call: the deposited model
    scored the same Q as the moved one)."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import modelzone_eval as mze
    m, v, o = case
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    r = len(eng.T.res_name) // 2
    z = eng.select([r], None, 8.0)
    reg = z["moving"]
    truth = eng.x.copy()
    moved = truth.copy()
    moved[reg] += np.random.default_rng(0).normal(size=(len(reg), 3)) * 0.8
    a = mze.site_numbers(eng, moved, truth, reg, r, z)
    b = mze.site_numbers(eng, truth, truth, reg, r, z)
    assert a["rmsd"] > 1.0 and b["rmsd"] == 0.0
    assert b["q"] > a["q"] + 0.1 and b["cc"] > a["cc"] + 0.05


def test_live_numbers_of_a_residue_the_model_no_longer_has(case, tmp_path):
    """The page's live-numbers read ("stats" / "numbers") can name a residue one step behind a deletion: it is left out
    and the answer is the model's numbers, not a refusal ("choose a residue or an atom")."""
    from types import SimpleNamespace
    eng = engine(case)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    for op in ("stats", "numbers"):
        out = mz._handle(None, j, eng, op, dict(residues=[eng.nres + 3], diameter_a=10, wait=False))
        assert "stats" in out or "numbers" in out
    out = mz._handle(None, j, eng, "stats", dict(residues=[0, eng.nres], diameter_a=10, wait=False))
    assert "stats" in out
