# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Numerical and data-integrity regressions from the model-refinement audit."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.signal import resample

from celeris import modelgeom as mg, modelrefine as mr, modelval as mv, modelzone as mz, restraints as rs
from test_modelrefine import frag, synth, SILENT, APIX, RES

CPU = torch.device("cpu")


def protein():
    m = frag("protein")
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


def test_rama_classifier_agrees_for_every_class_and_cell():
    ph, ps = np.meshgrid(np.arange(-179, 180, 2), np.arange(-179, 180, 2), indexing="ij")
    for cls in mg.RAMA_CLASSES:
        g = rs.grids()[f"rama_{cls}"][2]
        expected = np.where(g >= rs.RAMA_FAVOURED, 2, np.where(g >= rs.RAMA_ALLOWED[cls], 1, 0))
        actual = mg.rama_lookup(np.full(g.size, cls), ph.ravel(), ps.ravel()).reshape(g.shape)
        assert np.array_equal(actual, expected), cls
    assert mg.rama_class(np.array(["GLY", "ILE", "VAL", "HYP", "PRO", "ALA"]),
                         np.array(["ALA", "ALA", "PRO", "ALA", "ALA", "PRO"]),
                         np.array([180, 180, 180, 0, 180, 180])).tolist() == ["gly", "ileval", "prepro", "cispro", "transpro", "prepro"]
    m = protein()
    t = rs.build(m)
    g = mg.geometry(m)
    rv, thr = rs.rama_values(rs.Tensors(t, CPU), torch.as_tensor(t.x0))
    expected = np.where(rv.numpy() >= rs.RAMA_FAVOURED, 2, np.where(rv.numpy() >= thr.numpy(), 1, 0))
    assert np.array_equal(g["rama"][t.rama_res], expected)


def test_extra_atom_keeps_attachment_without_overwriting_library():
    m = protein()
    original = rs.build(m)
    kw = {n: np.concatenate([getattr(m, n), getattr(m, n)[-1:].copy()]) for n in mv.atom_fields(m)}
    kw["xyz"][-1] += [1.4, 0, 0]
    kw["name"] = np.concatenate([m.name, ["XX"]])
    kw["element"] = np.concatenate([m.element, ["C"]])
    t = rs.build(mv.Model(**kw))
    assert (t.bonds == len(m)).any(1).sum() >= 1
    targets = {tuple(b): v for b, v in zip(t.bonds, t.bond_v)}
    for b, v in zip(original.bonds, original.bond_v):
        assert np.array_equal(targets[tuple(b)], v)


@pytest.mark.parametrize("shape,out", [((17, 18, 19), (28, 27, 30)), ((18, 17, 20), (11, 12, 13)), ((16, 16, 16), (32, 32, 32))])
def test_fft_resize_matches_independent_axis_resampling(shape, out):
    rng = np.random.default_rng(12)
    v = rng.normal(size=shape).astype(np.float32)
    expected = v
    for dim, size in enumerate(out):
        expected = resample(expected, size, axis=dim)
    actual = mr.fourier_resize(torch.tensor(v), out).numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)


def test_occupancy_weights_data_force_and_subtopology():
    m = protein()
    m.occ[::2] = 0
    t = rs.build(m)
    energy = mr.Energy(t, CPU)
    x = torch.tensor(t.x0, requires_grad=True)
    (energy.zs * x[:, 0]).sum().backward()
    assert torch.equal(x.grad[::2], torch.zeros_like(x.grad[::2]))
    assert bool((x.grad[1::2, 0] > 0).all())
    v, o = synth(m)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10, device=CPU, log=SILENT)
    s = eng.sub(eng.select([20], None, 10))
    np.testing.assert_allclose(s.E.zs.numpy(), energy.zs.numpy()[s.L])


def test_contact_energy_is_independent_of_stale_trial_list():
    t = rs.build(protein())
    e = mr.Energy(t, CPU)
    x = torch.tensor(t.x0)
    e.refresh(x)
    i, j = np.unravel_index(np.argmax(np.linalg.norm(t.x0[:, None] - t.x0[None], axis=2)), (t.n, t.n))
    y = x.clone()
    y[j] = y[i] + torch.tensor([0.5, 0, 0])
    trial = float(e.terms(y)["nonbonded"])
    e.refresh(y)
    assert float(e.terms(y)["nonbonded"]) == pytest.approx(trial, rel=1e-6)


def test_optimizer_respects_budget_and_records_final_energy():
    class Rosenbrock:
        dev, zs = CPU, None
        def geom(self, x):
            return ((1 - x[:, 0]) ** 2 + 100 * (x[:, 1] - x[:, 0] ** 2) ** 2).sum()
    e = Rosenbrock()
    y = mr.lbfgs(e, [[-1.2, 1., 0.]], None, 0., 1)
    assert e.last_optimization["iterations"] == 1
    assert e.last_optimization["energy"] == pytest.approx(float(e.geom(y)))
    assert float(e.geom(y)) < 24.2


def test_adp_edges_follow_links_and_ignore_file_neighbors():
    t = SimpleNamespace(atom_res=np.array([0, 0, 1, 1, 2, 2, 3]), bonds=np.array([[0, 1], [1, 2], [2, 3], [4, 5]]))
    assert mr.adp_edges(t, CPU).tolist() == [[0, 1]]  # residues 1/2 and 2/3 have no covalent link
    permutation = np.array([2, 3, 0, 1])
    t.atom_res = permutation[t.atom_res]
    assert mr.adp_edges(t, CPU).tolist() == [[2, 3]]


def test_alternate_conformers_round_trip_and_require_explicit_refinement_selection(tmp_path):
    m = protein()
    kw = {n: np.concatenate([getattr(m, n), getattr(m, n)[-1:].copy()]) for n in mv.atom_fields(m)}
    kw["altloc"] = np.concatenate([np.full(len(m) - 1, ""), ["A", "B"]])
    kw["occ"][-2:] = [0.4, 0.6]
    kw["xyz"][-1] += [0.5, 0, 0]
    both = mv.Model(**kw)
    for ext, writer in (("pdb", mv.write_pdb), ("cif", mv.write_cif)):
        path = tmp_path / f"alternate.{ext}"
        writer(path, both)
        got = mv.read_model(str(path))
        assert len(got) == len(both)
        assert got.altloc.tolist() == both.altloc.tolist()
        np.testing.assert_allclose(got.occ, both.occ)
        with pytest.raises(ValueError, match="multiple positions for"):
            rs.build(got)
        selected = mv.select_conformer(got, "B")
        assert len(selected) == len(m)
        assert rs.build(selected).n == len(m)
    mz.save_model(str(tmp_path / "alternate.npz"), both)
    assert np.array_equal(mz.load_model(str(tmp_path / "alternate.npz")).altloc, both.altloc)


def test_rotamer_incumbent_and_identical_proposal_have_identical_energy():
    from celeris import modeltools as mt
    m = protein()
    v, o = synth(m)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10, device=CPU, log=SILENT)
    r = eng.T.res_name.index("LEU")
    _, _, _, idx = mt._side(eng, r)
    x = torch.tensor(eng.x, dtype=torch.float32)
    proposals = x[idx[3:]][None].repeat(2, 1, 1)
    es, _ = mr.score_rotamer_candidates(mr.Energy(eng.T, CPU), x, eng.level, idx[3:], proposals, eng.weight)
    assert es[0] == pytest.approx(es[1], abs=1e-6)


def test_legacy_atom_array_growth_keeps_blank_conformer_metadata_compatible():
    m = protein()
    old_n = len(m)
    for n in mv.atom_fields(m):          # (the model-level ss / links are not per atom)
        if n != "altloc":
            setattr(m, n, np.concatenate([getattr(m, n), getattr(m, n)]))
    assert len(mv.subset(m, np.arange(len(m)))) == old_n * 2
    assert len(m.altloc) == len(m)
