# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Growth and history regressions on a synthetic helix."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import modelgrow as mg, modelzone as mz

from test_modelgrow import _ca, _engine, case  # noqa: F401


def test_missing_parts_rejects_one_residue_alignment(case, tmp_path, monkeypatch):
    from celeris import superpose as sp
    observed, target = "DRVHCCDYEQPL", "LRTLQDWPQRGRYNHWSWRVSISG"
    eng, _ = _engine(case, tmp_path)
    monkeypatch.setattr(mg, "_chain_seq", lambda e, ch: (list(range(len(observed))), observed))
    assert len(sp.pair_residues(observed, target)) == 1
    assert mg.missing_parts(eng, target, chain="A")["chains"] == []


def test_gap_fallback_stays_on_requested_side(case, tmp_path, monkeypatch):
    from celeris import modelstretch as ms
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=[1, 2])
    monkeypatch.setattr(mg, "scan", lambda *a, **k: dict(
        pos=np.empty((0, 3)), match=[], candidates=0, dropped_built=0, unbuilt=0, frags=[], seconds=0, tiles_run=0))
    monkeypatch.setattr(ms, "fill_gap", lambda *a, **k: dict(remaining=0, closed=True))
    out = h("grow_step", residue=0, side=-1, sequence=case["seq"])
    assert out["built"] == 0 and "closed_gap" not in out


def test_build_missing_trials_are_isolated(case, tmp_path, monkeypatch):
    from celeris import modelstretch as ms
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=[5, 6, 7, 8])
    path = tmp_path / "model_edit" / "state.json"
    original = path.read_bytes()
    before = eng.x.copy()
    n0 = eng.edit_count()

    def interrupted(*a, **k):
        assert path.read_bytes() == original
        assert np.array_equal(eng.x, before)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ms, "fill_gap", interrupted)
        with pytest.raises(KeyboardInterrupt):
            h("build_missing", sequence=case["seq"], which="A:gap:6-9")
    with monkeypatch.context() as patch:
        def refuse(*a, **k):
            raise ValueError("choose another gap")
        patch.setattr(ms, "fill_gap", refuse)
        out = h("build_missing", sequence=case["seq"], which="A:gap:6-9")
    assert out["done"][0]["built"] == 4 and eng.edit_count() == n0 + 1
    h("undo")
    assert np.array_equal(eng.x, before)


def test_rejected_refined_growth_keeps_redo_and_fold_boundary(case, tmp_path, monkeypatch):
    from celeris import modelstretch as ms
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=list(range(12, 16)))
    h("delete_residues", residues=[0])
    h("undo")
    monkeypatch.setattr(mz, "MAX_HISTORY", 1)
    monkeypatch.setattr(ms, "backbone_z", lambda *a: -10.0)
    before = eng.state()
    out = h("grow_step", residue=11, sequence=case["seq"], step=1, floor=-5)
    assert out["built"] == 0 and "refined backbone" in out["stopped"]
    assert eng.state()["history"] == before["history"]
    assert eng.state()["future"] == before["future"]
    assert eng.base_model is None and eng.nres == 12
    h("redo")
    assert eng.nres == 11


def test_growth_refuses_revision_after_undo_and_another_edit(case, tmp_path, monkeypatch):
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=list(range(12, 16)))
    n0 = eng.edit_count()
    old_revision = eng.where().get("model_revision", "old revision")
    identity = "A:12:" + str(eng.T.res_name[11])
    h("undo")
    h("delete_residues", residues=list(range(12, 16)))
    assert eng.edit_count() == n0
    monkeypatch.setattr(mg, "grow_step", lambda *a, **k: dict(built=0))
    with pytest.raises(ValueError, match="model changed"):
        h("grow_step", residue=11, residue_key=identity, model_revision=old_revision)
    revision = eng.where()["model_revision"]
    with pytest.raises(ValueError, match="model changed"):
        h("grow_step", residue=11, residue_key=identity + "X", model_revision=revision)
    assert h("grow_step", residue=11, residue_key=identity, model_revision=revision)["built"] == 0


@pytest.mark.parametrize("bad", [
    dict(side=2), dict(side=1.5), dict(floor="nan"), dict(point=[0, float("inf"), 0]),
    dict(point=[0, 0], vox=False), dict(radius=-1), dict(zone=-1), dict(step=-1), dict(limit=-1),
])
def test_grow_input_is_validated_before_work(case, tmp_path, monkeypatch, bad):
    eng, h = _engine(case, tmp_path)
    monkeypatch.setattr(mg, "grow_step", lambda *a, **k: dict(built=0))
    with pytest.raises(ValueError):
        h("grow_step", **dict({"residue": 0}, **bad))
    assert eng.edit_count() == 0


@pytest.mark.parametrize("missing", ["CA", "N", "C"])
def test_build_missing_skips_incomplete_gap_anchor(case, tmp_path, missing):
    from celeris import modelval as mv
    model = case["m"]
    keep = ~((model.resseq.astype(str) == "5") & (model.name == missing))
    eng, h = _engine(case, tmp_path, mv.subset(model, keep))
    h("delete_residues", residues=[5, 6, 7, 8, 14, 15])
    out = h("build_missing", sequence=case["seq"], compare=False)
    first, second = out["done"][:2]
    assert first["part"]["key"] == "A:gap:6-9" and first["built"] == 0 and "backbone" in first["stopped"]
    assert second["part"]["key"] == "A:c_end" and second["built"] == 2


def test_continuation_tries_other_fragment_after_anchor_branch(case, tmp_path):
    eng, _ = _engine(case, tmp_path)
    r = eng.nres - 1
    anchor = _ca(eng)[r]
    direction = (anchor - _ca(eng)[r - 1])
    direction /= np.linalg.norm(direction)
    pos = np.array([anchor, anchor + 3.8 * direction, anchor + 4 * direction])
    scan = dict(pos=pos, match=[r, -1, -1], frags=[[0, 1], [2]], keep=[1, 1, 1], unbuilt=2)
    assert mg.continuation(eng, scan, r, 1, skip=[1])["nodes"] == [2]


def test_continue_with_a_linked_neighbour_missing_ca(case, tmp_path):
    from celeris import modelval as mv

    model = case["m"]
    nums = model.resseq.astype(int)
    keep = (nums <= 8) & ~((nums == 7) & (model.name == "CA"))
    _, h = _engine(case, tmp_path, mv.subset(model, keep))
    out = h("grow_step", residue=7, side=1, step=1, types="ala")
    assert out["built"] == 1 and out["end_key"] == "A:9"


def test_continue_keeps_the_previous_chains_coordinates(case, tmp_path):
    from dataclasses import replace
    from celeris import modelval as mv

    model = case["m"]
    nums = model.resseq.astype(int)
    other = mv.subset(model, nums == 16)
    other = replace(other, resseq=np.full(len(other), "100"), xyz=other.xyz + [0.4, 0.3, 0.0])
    end = mv.subset(model, nums == 8)
    end = replace(end, chain=np.full(len(end), "B"), resseq=np.full(len(end), "1"))
    eng, h = _engine(case, tmp_path, mz.cat_models([other, end]))
    before = eng.x[:len(other)].copy()
    out = h("grow_step", residue=1, side=1, step=1, types="ala", floor=0.5)
    assert out["built"] == 1 and out["end_key"] == "B:2"
    np.testing.assert_array_equal(eng.x[:len(other)], before)


@pytest.mark.parametrize("occupied, built", [("010", 0), ("010A", 1)])
def test_continue_compares_padded_numbers_with_insertion_codes(case, tmp_path, occupied, built):
    from dataclasses import replace
    from celeris import modelval as mv

    model = case["m"]
    nums = model.resseq.astype(int)
    model = replace(model, resseq=np.where(nums == 16, occupied, model.resseq))
    cif = str(tmp_path / "padded.cif")
    mv.write_cif(cif, mv.subset(model, (nums <= 9) | (nums == 16)))
    eng, h = _engine(case, tmp_path, mv.read_cif(cif))
    out = h("grow_step", residue=8, side=1, step=1, types="ala")
    assert out["built"] == built, out.get("stopped")
    pdb = tmp_path / "grown.pdb"
    mv.write_pdb(str(pdb), eng.written_model())
    tens = {line[22:27] for line in pdb.read_text().splitlines() if line.startswith("ATOM") and line[22:26] == "  10"}
    assert tens == ({"  10A", "  10 "} if built else {"  10 "})


def test_build_missing_deadline_returns_saved_parts_and_trace(case, tmp_path, monkeypatch):
    import json

    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=[5, 6, 7, 8, 14, 15])
    now = [0.0]
    monkeypatch.setattr(mg, "time", SimpleNamespace(monotonic=lambda: now[0], perf_counter=mg.time.perf_counter))
    build_part = mg.build_part

    def slow_part(*args, **kwargs):
        result = build_part(*args, **kwargs)
        now[0] += 2.0
        return result

    monkeypatch.setattr(mg, "build_part", slow_part)
    out = h("build_missing", sequence=case["seq"], compare=False, _build_deadline=1.0)
    assert [(d["part"]["key"], d["built"]) for d in out["done"]] == [("A:gap:6-9", 4)]
    assert [p["key"] for p in out["left"]] == ["A:c_end"]
    assert out["timed_out"] and out["trace"] == eng.trace() and out["edits"] == 2
    reopened, _ = _engine(case, tmp_path)
    reopened.restore(json.loads((tmp_path / "model_edit" / "state.json").read_text()))
    assert reopened.nres == eng.nres == 14 and reopened.edit_count() == 2


def test_grow_restores_terminal_oxygen_pin_on_undo_and_replay(case, tmp_path):
    from dataclasses import replace
    from celeris import modelval as mv
    model = case["m"]
    prefix = mv.subset(model, np.isin(model.resseq.astype(str), list(map(str, range(1, 13)))))
    oxygen = mv.subset(prefix, (prefix.resseq.astype(str) == "12") & (prefix.name == "O"))
    oxygen = replace(oxygen, name=np.array(["OXT"]), xyz=oxygen.xyz + [0, 0, 1])
    model = mz.cat_models([prefix, oxygen])
    eng, h = _engine(case, tmp_path, model)
    ox = eng.T.res_atoms[11]["OXT"]
    ca = eng.T.res_atoms[11]["CA"]
    eng.pins.add(ox)
    assert h("grow_step", residue=11, sequence=case["seq"], step=1)["built"] == 1
    assert "OXT" not in eng.T.res_atoms[11]
    reopened, _ = _engine(case, tmp_path, model)
    reopened.restore(eng.state())
    for editor in (eng, reopened):
        editor.pins.add(ca)
        editor.undo()
        assert editor.pins == {ca, ox}
        editor.redo()
        assert editor.pins == {ca}


def test_borrowed_gpu_weights_leave_before_slot_release(case, tmp_path, monkeypatch):
    from celeris import gpulock, structor as so
    eng, _ = _engine(case, tmp_path)
    eng._grow_source = None
    detector, builder = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    moved = []
    for name, net in (("detector", detector), ("builder", builder)):
        monkeypatch.setattr(net, "to", lambda dev, name=name: moved.append((name, str(dev))))
    weights = SimpleNamespace(detector=detector, stage2=builder, settings={"builder": "linker", "det_cut": 1})
    key, _ = mg._map_key(eng)
    eng._grow_det = dict(key=key, W=weights, sp=np.ones(3), cands={"ca": np.empty((0, 3))}, tiles=None)
    monkeypatch.setattr(so, "_LOADED", {("some weights", 0, "cuda:0"): weights})
    monkeypatch.setattr(mg, "_device", lambda e: ("cuda:0", 123))

    def release(hold):
        assert hold == 123
        assert set(moved) == {("detector", "cpu"), ("builder", "cpu")}
        assert not so._LOADED
    monkeypatch.setattr(gpulock, "release_process_holds", release)
    mg.scan(eng, [0, 0, 0])


@pytest.mark.parametrize("stage", ["candidate", "moved", "left_backbone", "right_backbone"])
def test_corridor_keeps_built_density_off_limits(case, tmp_path, monkeypatch, stage):
    from dataclasses import replace
    from celeris import modelbuild as mb, modelval as mv, structor as so
    model = case["m"]
    number = "12" if stage == "right_backbone" else "5"
    residue = mv.subset(model, model.resseq.astype(str) == number)
    ca = residue.xyz[residue.name == "CA"][0]
    collision = ca if stage in ("candidate", "moved") else ca + np.array([0, 0, 4.0])
    water = mb._make(["O"], ["O"], collision[None], "HOH", "W", 1, 20.0)
    eng, h = _engine(case, tmp_path, mz.cat_models([model, water]))
    h("delete_residues", residues=list(range(4, 12)))
    part = dict(residue=3, b=4, m=8, chain="A", types=case["seq"][4:12])
    other = mv.subset(model, model.resseq.astype(str) == ("5" if number == "12" else "12"))
    o = eng.origin
    mask = np.zeros(case["v"].shape, np.float32)
    voxel = np.rint((collision - o)[::-1] / eng.apix).astype(int)
    mask[tuple(voxel + [0, 0, 2])] = 1
    monkeypatch.setattr(mg, "_corridor_mask", lambda *a: (mask, None))
    eng._grow_source["candidates"] = {"ca": np.array([collision - o, other.xyz[other.name == "CA"][0] - o])}
    if stage.endswith("backbone"):
        xyz = residue.xyz.copy()
        xyz[residue.name == "N"] = collision
        residue = replace(residue, xyz=xyz)
    residues = [other, residue] if number == "12" else [residue, other]
    built = mz.cat_models(residues)
    rows = [dict(chain="A", number=1), dict(chain="A", number=8)]
    for row in rows:
        row["named_by"] = "sequence"
    built = replace(built, xyz=built.xyz - o,
                    resseq=np.where(built.resseq.astype(str) == "5", "1", "8"))

    def builder(*a, candidates, region, **k):
        if stage == "candidate":
            assert region.inside([collision - o])[0]
            assert not np.any(np.linalg.norm(candidates["ca"] - (collision - o), axis=1) < 0.01)
        return dict(built=built, rows=rows)

    monkeypatch.setattr(so, "build", builder)
    out = mg.corridor_gap(None, SimpleNamespace(data_path=str(tmp_path)), eng, part, partial=True)
    assert out["built"] == 1 and out["left"] == (1 if number == "12" else 0)


def test_gap_edit_leaves_the_chain_before_in_file_order_unmoved(case, tmp_path, monkeypatch):
    """Chain B (the helix's residues 1-3, renamed) before chain A (4-16) in file order, a gap after A's first residue:
    the corridor's splice refines A's residues only (before: B's last residue, the one before the left anchor, moved
    with them)."""
    from dataclasses import replace
    from celeris import modelstretch as ms, modelval as mv
    model = case["m"]
    nums = model.resseq.astype(int)
    b = mv.subset(model, nums <= 3)
    b = replace(b, chain=np.full(len(b), "B"), resseq=(b.resseq.astype(int) + 97).astype(str))
    eng, h = _engine(case, tmp_path, mz.cat_models([b, mv.subset(model, nums >= 4)]))
    nb = len(b)
    before = eng.x[:nb].copy()
    h("delete_residues", residues=list(range(4, 12)))             # A 5-12
    G = ms.gap_ends(eng, 3, +1)
    assert G["chain"] == "A" and G["a"] == 3 and G["m"] == 8, G
    part = dict(residue=G["a"], b=G["b"], m=G["m"], chain=G["chain"], types=case["seq"][4:12])
    seen, real = [], mg._apply_refine

    def spy(prj, j, eng_, d, moving, what, check=None):
        seen.append(sorted(int(x) for x in moving))
        return real(prj, j, eng_, d, moving, what, check=check)
    monkeypatch.setattr(mg, "_apply_refine", spy)
    out = mg.corridor_gap(None, SimpleNamespace(data_path=str(tmp_path)), eng, part)
    assert out["ok"], out
    assert seen and all(2 not in s for s in seen) and 13 in seen[0], seen
    np.testing.assert_array_equal(eng.x[:nb], before)


def test_corridor_too_large_is_refused(case, tmp_path, monkeypatch):
    """A corridor whose box holds more than CORRIDOR_MAX_VOXELS voxels is not searched; under the cap the ellipsoid's
    box gives the corridor of the whole-path box."""
    from celeris import modelstretch as ms
    eng, h = _engine(case, tmp_path)
    h("delete_residues", residues=list(range(4, 12)))
    G = ms.gap_ends(eng, 3)
    part = dict(residue=G["a"], b=G["b"], m=G["m"], chain=G["chain"], types=case["seq"][4:12])
    mask, why = mg._corridor_mask(eng, part, mg.BUILT_ZONE_A)
    assert mask is not None and mask.sum() > 0, why
    monkeypatch.setattr(mg, "CORRIDOR_MAX_VOXELS", 10)
    mask, why = mg._corridor_mask(eng, part, mg.BUILT_ZONE_A)
    assert mask is None and "too large" in why
