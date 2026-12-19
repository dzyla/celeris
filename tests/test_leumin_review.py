# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Leu / Val methyl names after the ideal templates were frozen (review checks, CPU, no external files): a partly
built Leu keeps its surviving methyl on its own site (pins, distances, Structor holds, NCS), and every reported rotamer
number - ModelValidate, RefineModel's input report, the editor's Checks, report comparisons - uses one definition."""
import json

import numpy as np
import pytest
import torch

from celeris import modelgeom as mg, modelmorph, modelncs, modelrefine as mr, modeltools
from celeris import modelval as mv, modelzone as mz, restraints as rs, structor_start
from test_modelbuild import engine
from test_modelncs_strict import copy
from test_modelrefine import APIX, RES, SILENT, frag, synth

CPU = torch.device("cpu")


def _legacy():
    m = frag("protein")
    pair = np.flatnonzero((m.resseq == "81") & np.isin(m.name, ["CD1", "CD2"]))
    assert list(m.name[pair]) == ["CD1", "CD2"]
    m.name[pair] = m.name[pair[::-1]]
    return m


def _atom(m, chain, num, name):
    return np.flatnonzero((m.chain == chain) & (m.resseq == num) & (m.name == name)).item()


@pytest.fixture(scope="module")
def rebuilt():
    # A legacy pair of NCS copies. One has lost CD2, retaining a well located CD1.
    m = _legacy()
    full = mz.cat_models([m, copy(m, "C", (40, 0, 0))])
    start = mv.subset(full, np.arange(len(full)) != _atom(full, "B", "81", "CD2"))
    eng = engine((start, *synth(full)))
    p = _atom(start, "B", "81", "CD1")
    eng.pins.add(p)
    eng.restr.add(eng, p, _atom(start, "B", "94", "CG"))
    d = mz._side_chain_build(None, eng, dict(scope="all"))
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    # Check both directions of the actual splice history, including pin indices.
    names, x, pins = eng.model.name.copy(), eng.x.copy(), eng.pins.copy()
    eng.undo()
    np.testing.assert_array_equal(eng.model.name, start.name)
    np.testing.assert_allclose(eng.x, start.xyz, atol=1e-5)
    assert eng.pins == {p}
    eng.redo()
    np.testing.assert_array_equal(eng.model.name, names)
    np.testing.assert_array_equal(eng.x, x)
    assert eng.pins == pins
    return start, eng


def test_surviving_pinned_methyl_stays_on_the_near_site(rebuilt):
    start, eng = rebuilt
    old = start.xyz[_atom(start, "B", "81", "CD1")]
    pin, = eng.pins
    assert np.linalg.norm(eng.x[pin] - old) < 1.0


def test_manual_distance_keeps_its_physical_endpoint(rebuilt):
    _, eng = rebuilt
    u, = eng.restr.table(eng)["user"]
    assert abs(u["d"] - u["d0"]) < 1.0, u


def test_structor_second_hold_after_partial_completion(rebuilt):
    start, eng = rebuilt
    hold = structor_start.hold_terms(start, structor_start.HOLD_SECOND)
    i, j, d, *_ = hold(eng.T, eng.T.x0, CPU)
    error = np.abs(np.linalg.norm(eng.x[i] - eng.x[j], axis=1) - d.numpy())
    assert error.max() < 1.0


def test_ncs_after_partial_completion(rebuilt):
    _, eng = rebuilt
    src = _atom(eng.model, "B", "81", "CA")
    x, _, _ = modelncs.propagate(eng, [eng.T.atom_res[src]])
    pair = [_atom(eng.model, "C", "81", a) for a in ("CD1", "CD2")]
    assert np.linalg.norm(x[pair] - eng.x[pair], axis=1).max() < 1.0


@pytest.fixture(scope="module")
def score_only():
    m = _legacy()
    m = mv.subset(m, m.resseq == "81")
    vol, origin = synth(m)
    eng = engine((m, vol, origin))
    rep = mv.report(vol, m, APIX, origin, res_a=RES, all_atom=False, log=SILENT)
    return eng, mv._jsonable(dict(summary=rep["summary"], residues=rep["residues"]))


def test_unchanged_input_report_agrees_with_its_own_count(score_only, tmp_path):
    eng, rep = score_only
    g = rs.validate(rs.Tensors(eng.T, CPU), torch.from_numpy(eng.T.x0))
    mr.write_input_report(None, {}, None, rep, g, g, lambda f: str(tmp_path / f), same=rep, log=SILENT)
    payload = json.loads((tmp_path / "report_input.json").read_text())
    s = payload["summary"]
    assert s["rotamer_outliers_pct"] == 100 * s["rotamer_outliers"] / s["rotamer_residues"]


def test_editor_checks_agree_with_validation_on_open(score_only):
    eng, rep = score_only
    assert modeltools.Checks(eng).summary()["rotamer_outliers"] == rep["summary"]["rotamer_outliers"]


def test_methyl_swap_leaves_q_cc_and_modelmorph_self_reference_unchanged(score_only):
    eng, rep = score_only
    m = eng.job_model()
    m.name[-2:] = m.name[-2:][::-1]
    other = mv.report(eng.vol, m, eng.apix, eng.origin, res_a=eng.res, all_atom=False, log=SILENT)
    c = mv.compare_reports(rep, other)
    assert c["residues"]["dq"] == c["residues"]["dcc"] == [0.0]
    terms, _ = modelmorph.restraint_terms(eng.T, eng.T.x0, CPU, reference=1)
    i, j, d, *_ = terms
    np.testing.assert_allclose(np.linalg.norm(eng.x[i] - eng.x[j], axis=1), d.numpy(), atol=1e-6)


def test_major_altloc_and_riding_h_do_not_change_the_validation_endpoint():
    m = _legacy()
    m = mv.subset(m, m.resseq == "81")
    other = mv.subset(m, [6, 7])
    other.name[:] = other.name[::-1]
    other.altloc[:] = "A"
    other.occ[:] = .4
    m.altloc[6:] = "B"
    m.occ[6:] = .6
    h = mv.subset(m, [6, 7])
    h.element = np.array(["H", "D"])
    h.name = np.array(["HD21", "DD11"])
    h.xyz += (0., 0., 1.)
    both = mz.cat_models([m, other, h])
    names, xyz = both.name.copy(), both.xyz.copy()
    t = rs.build(mv.one_conformer(both))
    assert t.n == 8 and t.n_h == 13
    for a in ("CD1", "CD2"):
        assert (t.h_parent == t.res_atoms[0][a]).sum() == 3
    tt = rs.Tensors(t, CPU)
    before = rs.ride(tt, torch.from_numpy(t.x0))
    score = mg.side_chains(both)
    np.testing.assert_array_equal(both.name, names)
    np.testing.assert_array_equal(both.xyz, xyz)
    torch.testing.assert_close(before, rs.ride(tt, torch.from_numpy(t.x0)))
    assert score["rotamer"][0] == pytest.approx(.02487959, abs=1e-6)


def test_report_comparison_does_not_credit_a_change_of_scoring_rule(score_only):
    eng, rep = score_only
    # Replay main's literal chi endpoint on the exact same coordinates.
    tt = rs.Tensors(eng.T, CPU)
    raw = rs.rotamer_values(tt, torch.from_numpy(eng.T.x0))["LEU"][1].item()
    old = dict(rep, summary=dict(rep["summary"], rotamer_outliers=int(raw < rs.ROT_OUTLIER),
                                 rotamer_outliers_pct=float(raw < rs.ROT_OUTLIER) * 100),
               residues=dict(rep["residues"], rotamer=[round(raw, 4)]))
    old["summary"].pop("rotamer_definition", None)
    result = mv.compare_reports(old, rep)
    row = next(r for r in result["summary"] if r["key"] == "rotamer_outliers_pct")
    assert row["a"] == row["b"] or not row["dir"] or row.get("note"), row


def test_ideal_energy_with_legacy_refinemodel_sigmas(tmp_path, monkeypatch):
    from celeris import modelbuild as mb
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(mb, "_DISK", None)
    mb._ideal.cache_clear()
    try:
        with rs.using_sigma_scale(rs.LEGACY_SIGMA_SCALE):
            d = mb.ideal("LEU")
            names = [a for a in d if not a.startswith("_")]
            m = mb._make(names, [d["_elements"][a] for a in names], [d[a] for a in names], "LEU", "B", 1, 30)
            t = rs.build(m)
            e = mr.Energy(t, CPU)
            x = torch.from_numpy(t.x0)
            e.refresh(x)
            assert d["_energy"] == pytest.approx(float(e.geom(x)), abs=1e-4)
    finally:
        mb._ideal.cache_clear()
