# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Numerical and data-integrity regressions from the model-refinement audit."""
import math
import re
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


def test_rama_outlier_cutoffs_are_molprobitys():
    """Allowed down to 0.05 % (general), 0.2 % (cis-Pro) and 0.1 % (Ile / Val, Gly, pre-Pro, trans-Pro), the cut-offs of
    MolProbity's ramalyze: a residue between 0.1 and 0.2 % of the four latter classes is allowed, not an outlier."""
    assert rs.RAMA_ALLOWED == dict(general=0.0005, cispro=0.002, ileval=0.001, gly=0.001, prepro=0.001, transpro=0.001)
    ax = np.arange(-179, 180, 2)
    for cls in ("ileval", "gly", "prepro", "transpro"):
        g = rs.grids()[f"rama_{cls}"][2]
        i, j = np.argwhere((g > 0.0012) & (g < 0.0018))[0]
        assert mg.rama_lookup(np.array([cls]), ax[[i]].astype(float), ax[[j]].astype(float)).tolist() == [1], cls
    g = rs.grids()["rama_cispro"][2]
    i, j = np.argwhere((g > 0.0012) & (g < 0.0018))[0]
    assert mg.rama_lookup(np.array(["cispro"]), ax[[i]].astype(float), ax[[j]].astype(float)).tolist() == [0]


def test_the_percentile_grids_hold_the_top8000_tables_values():
    """A stored percentile is the Top8000 table's to 3e-4 of its value (16-bit log steps), so a residue near a contour
    falls on MolProbity's side of it. With 8-bit steps (6.6 % each) the six residues below read 1.3 - 2.5 % off and on
    the other side: phenix.ramalyze 1.21.2 calls 1IGT D:135 Gly and D:451 Arg outliers and 6CVM D:198 / D:280, 6NB6
    C:36 and 7K00 D:183 allowed (20,103 residues of ten entries: 5 labels differed, none now). The expected values
    are an independent reading of the tables' .data files (float64, multilinear on cell centres, as cctbx)."""
    cells = (("rama_general", (-179.0, -179.0), 0.005560270487425575), ("rama_general", (43.0, 73.0), 0.0015184069160985986),
             ("rama_gly", (51.0, -177.0), 0.0005403597251884826), ("rama_cispro", (-93.0, -139.0), 0.0013683634373289546),
             ("rota_val", (44.5,), 0.002230607267193396), ("rota_leu", (182.5, 292.5), 0.007407537741492769),
             ("rota_arg", (155.0, 75.0, 85.0, 115.0), 0.003569473338443009))
    for key, at, value in cells:
        lo, hi, g = rs.grids()[key]
        got = float(rs._interp_periodic(torch.as_tensor(g), lo, hi, torch.tensor([at], dtype=torch.float32))[0])
        assert got == pytest.approx(value, rel=3e-4), key
    points = (("gly", -178.50, -95.69, 0.000994444158539828, 0), ("general", 72.54, 117.10, 0.0004912084051169938, 0),
              ("general", -128.21, 51.18, 0.019989912531472562, 1), ("general", -155.27, -165.39, 0.01997247765012396, 1),
              ("general", 52.45, -132.25, 0.01982751434338791, 1), ("general", -66.60, -61.45, 0.019721896991350157, 1),
              ("cispro", -78.01, -148.83, 0.0053338806787082745, 1), ("transpro", -65.0, 145.0, 0.8440871556868181, 2))
    for cls, phi, psi, value, label in points:
        a = (np.array([cls]), np.array([phi]), np.array([psi]))
        assert mg.rama_values(*a)[0] == pytest.approx(value, rel=1e-3), (cls, phi, psi)
        assert mg.rama_lookup(*a).tolist() == [label], (cls, phi, psi)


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


def test_waters_and_ions_stay_with_their_domain_after_the_morph():
    """The whole model 4.1 A off its density, morph on: the morph moves waters and ions with their domain, and the later
    minimisations keep them there - they were tethered to their input places for the whole refinement and pulled back
    to where the domain had been (waters median 2.7 A from their place, the Mn ions 1.0 A)."""
    rs.set_ccd_lookup(lambda n: None)
    try:
        m = frag("atp_site")
        rn = m.resname.astype(str)
        v, o = synth(m, pad=20.0)
        start = mv.subset(m, np.arange(len(m)))
        start.xyz = m.xyz + np.array([3.0, -2.0, 2.0])
        r = mr.refine_model(start, v, APIX, RES, o, log=SILENT, iters=20, trial_iters=10, weight_grid=(10.0, 30.0),
                            rotamers=False, adp=False, morph="on")
    finally:
        rs.set_ccd_lookup(None)
    out = r["model"]
    d = {k: float(np.median(np.linalg.norm(out.xyz[rn == k] - m.xyz[rn == k], axis=1))) for k in ("ATP", "MN", "HOH")}
    assert d["ATP"] < 0.6 and d["MN"] < 0.6 and d["HOH"] < 0.8, d


def test_a_stage_that_moves_the_waters_relaxes_them_untethered(monkeypatch):
    """A morph that puts the whole model back on its density (4.1 A) and mends its joins with its own minimisation,
    as morphfit's join and shift-field cycles do: the waters' and ions' tether to their input places was still on
    there and pulled them back before the refinement tethered them where they were left."""
    from celeris import morphfit
    shift = np.array([3.0, -2.0, 2.0])

    def morph(energy, x, *a, T=None, log=None, **k):
        y = x - torch.as_tensor(shift, dtype=x.dtype, device=x.device)
        return mr.lbfgs(energy, y, None, 0.0, 30), dict(ran=True, resolution_a=RES)
    monkeypatch.setattr(morphfit, "morph_model", morph)
    rs.set_ccd_lookup(lambda n: None)
    try:
        m = frag("atp_site")
        rn = m.resname.astype(str)
        v, o = synth(m, pad=20.0)
        start = mv.subset(m, np.arange(len(m)))
        start.xyz = m.xyz + shift
        r = mr.refine_model(start, v, APIX, RES, o, log=SILENT, iters=10, trial_iters=10, weight_grid=(10.0, 30.0),
                            rotamers=False, adp=False, morph="on")
    finally:
        rs.set_ccd_lookup(None)
    out = r["model"]
    d = {k: float(np.median(np.linalg.norm(out.xyz[rn == k] - m.xyz[rn == k], axis=1))) for k in ("MN", "HOH")}
    assert d["MN"] < 1.0 and d["HOH"] < 1.0, d


def test_retether_only_after_a_stage_that_moved_the_solvent():
    """A stage that ran but accepted no move (the prior's rigid stage with no body kept) returns the coordinates it was
    given: the tether stays at the input places - it was set to wherever the geometry relaxation had left them."""
    T = SimpleNamespace(tether=np.array([1, 3]))
    saved = torch.zeros(2, 3)
    x0 = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    e = SimpleNamespace(x_tether=None)
    mr._retether(e, T, x0, x0.clone(), saved, True)
    assert e.x_tether is saved
    moved = x0.clone()
    moved[3] += 2.0
    mr._retether(e, T, x0, moved, saved, True)
    assert torch.equal(e.x_tether, moved[[1, 3]])
    mr._retether(e, T, x0, moved, saved, False)
    assert e.x_tether is saved


def test_fitmodel_morph_moves_the_waters_untethered(monkeypatch):
    """FitModel morph (the morph alone, its own energy): a morph that puts the model back on its density and relaxes it
    inside ran with the waters' tether to their input places on (waters median 2.1 A off after it)."""
    from celeris import morphfit
    from celeris.modelfit import FitModelSettings, morph_into_map
    shift = np.array([3.0, -2.0, 2.0])

    def morph(energy, x, *a, T=None, log=None, **k):
        y = x - torch.as_tensor(shift, dtype=x.dtype, device=x.device)
        return mr.lbfgs(energy, y, None, 0.0, 30), dict(ran=True, resolution_a=RES)
    monkeypatch.setattr(morphfit, "morph_model", morph)
    rs.set_ccd_lookup(lambda n: None)
    try:
        m = frag("atp_site")
        v, o = synth(m, pad=20.0)
        start = mv.subset(m, np.arange(len(m)))
        start.xyz = m.xyz + shift
        out, _s, _w = morph_into_map(start, v, APIX, o, RES, FitModelSettings(morph="morph", morph_resolution_a=8.0),
                                     log=SILENT)
    finally:
        rs.set_ccd_lookup(None)
    key = lambda q, i: (str(q.chain[i]), str(q.resseq[i]).strip(), str(q.name[i]).strip())   # noqa: E731
    truth = {key(m, i): m.xyz[i] for i in range(len(m))}
    w = [i for i in range(len(out)) if str(out.resname[i]) == "HOH" and key(out, i) in truth]
    d = np.median([np.linalg.norm(out.xyz[i] - truth[key(out, i)]) for i in w])
    assert w and d < 1.0, d


def test_rotamer_search_also_runs_at_the_second_blur_level(monkeypatch):
    """The rotamer search runs at the blur level ROT_EARLY_LEVEL (the second of three) as well as at the last one; None
    leaves the early search out; the job's rama_weight reaches the energy."""
    m = protein()
    v, o = synth(m)
    seen = []
    real = mr.rotamer_search

    def spy(energy, x, level, *a, **k):
        seen.append(round(level.res, 3))
        return real(energy, x, level, *a, **k)
    monkeypatch.setattr(mr, "rotamer_search", spy)
    kw = dict(log=SILENT, iters=10, trial_iters=5, weight_grid=(10.0,), adp=False, rotamers=True, flips=False)
    r = mr.refine_model(m, v, APIX, RES, o, weights=dict(rama=8.0), **kw)
    assert seen[:1] == [round(1.4 * RES, 3)] and seen[-1] == round(RES, 3) and "rotamers_early" in r["history"][1], seen
    seen.clear()
    monkeypatch.setattr(mr, "ROT_EARLY_LEVEL", None)
    mr.refine_model(m, v, APIX, RES, o, **kw)
    assert round(1.4 * RES, 3) not in seen, seen
    assert mr.RefineModelSettings().rama_weight == 4.0 and mr.RefineModelSettings().target_angles_deg == 0.7


def test_a_negative_ramachandran_weight_is_refused_at_make():
    """rama_weight below 0 would reward Ramachandran outliers: refused when the job is made; 0 (no term) passes that check."""
    import pytest
    with pytest.raises(ValueError, match="rama_weight"):
        mr.refine_model_job(None, None, mr.RefineModelSettings(model="m.pdb", rama_weight=-1.0))
    with pytest.raises(ValueError, match="rama_weight"):
        mr.refine_model_job(None, None, mr.RefineModelSettings(model="m.pdb", rama_weight=float("nan")))
    with pytest.raises(Exception) as e:                       # (past the check: fails later, on the missing project)
        mr.refine_model_job(None, None, mr.RefineModelSettings(model="m.pdb", rama_weight=0.0))
    assert "rama_weight" not in str(e.value)


def test_rama_weight_help_states_no_evidence():
    """rama_weight's help (its field comment: API docstrings, MCP) states no benchmark numbers or record files; they are
    in a code comment and the wiki (CLAUDE.md "Runtime text")."""
    import re
    from celeris import jobspec
    h = jobspec._read_own_help(mr.RefineModelSettings)
    assert "Ramachandran" in h["rama_weight"] and not re.search(r"\d+ of \d+|Rama-Z|\.md\b", h["rama_weight"])
    assert h["adp"].startswith("B factors after the")                 # (the comment above rama_weight is no one's help)
    assert "Rama-Z" not in h["restraint_sigma_scale"]


def test_a_refinement_can_run_with_the_gpus_sums_in_a_fixed_order(monkeypatch):
    """A GPU adds the gradient of x[index] in an order that differs between processes: two runs of one refinement
    part at the first L-BFGS, and a weight trial at the angle limit chose 20 in one run and 28 in the next. With
    CELERIS_REPEATABLE=1 refine_model holds torch's order-fixed kernels for its whole run (gpu.repeatable) and puts
    the setting back; without it nothing changes."""
    import torch
    from celeris import gpu
    from celeris import modelrefine as mr
    before = torch.are_deterministic_algorithms_enabled()
    monkeypatch.delenv("CELERIS_REPEATABLE", raising=False)
    with gpu.repeatable():
        assert torch.are_deterministic_algorithms_enabled() == before
    monkeypatch.setenv("CELERIS_REPEATABLE", "1")
    with gpu.repeatable():
        assert torch.are_deterministic_algorithms_enabled()
        with gpu.repeatable():                              # (a refinement inside another: the outer one's setting stays)
            pass
        assert torch.are_deterministic_algorithms_enabled()
    assert torch.are_deterministic_algorithms_enabled() == before
    seen = []

    @mr._repeatable
    def inside(a, b=2):
        """doc"""
        seen.append(torch.are_deterministic_algorithms_enabled())
        return a + b
    assert inside(1) == 3 and seen == [True] and inside.__doc__ == "doc"
    assert getattr(mr.refine_model, "__wrapped__", None) is not None       # (the whole refinement, its B fit too)
    assert torch.are_deterministic_algorithms_enabled() == before


def _grid_case(seed=0, noise=0.6):
    m = protein()
    T = rs.build(m)
    E = mr.Energy(T, CPU)
    g = torch.Generator().manual_seed(seed)
    return T, E.tt, torch.as_tensor(T.x0) + noise * torch.randn(T.x0.shape, generator=g)


def test_the_rotamer_outlier_term_is_the_top8000_grid_lookup_of_every_type_at_once():
    import math
    from scipy.ndimage import gaussian_filter
    T, t, x = _grid_case()
    g, ref = rs.grids(), []
    for name, (atoms, *_r) in t.chi.items():
        lo, hi, G = g["rota_" + g["rota_map"][name]]
        L = gaussian_filter(np.minimum(np.log(np.clip(G, 1e-6, 1)), math.log(mr.ROT_GRID_FLAT)), mr.ROT_GRID_SIGMA, mode="wrap")
        tab = torch.as_tensor((math.log(mr.ROT_GRID_FLAT) - L).clip(min=0).astype(np.float32))
        R, nc = atoms.shape[:2]
        chi = rs.dihedral(mr.take(x, atoms.reshape(-1, 4))).reshape(R, nc) * 180 / math.pi
        ref.append(rs._interp_periodic(tab, lo, hi, chi[:, :tab.ndim]))
    ref = torch.cat(ref)
    got = mr.rotamer_grid_energy(t, x, per=True)
    assert len(got) == t.rot_n == len(ref)
    assert torch.allclose(got, ref, atol=1e-4)
    assert float(got.sum()) == pytest.approx(float(mr.rotamer_grid_energy(t, x)), rel=1e-5)


def test_the_rotamer_outlier_term_leaves_favoured_side_chains_and_pulls_outliers_back():
    T, t, x = _grid_case(seed=1)
    pct = torch.cat([v for _, v in rs.rotamer_values(t, x).values()])
    e = mr.rotamer_grid_energy(t, x, per=True)
    # the term's residues and rotamer_values' are the same rows when every type has a grid (no type here lacks one)
    assert len(pct) == len(e)
    assert float(e[pct > 0.1].abs().max()) < 1e-3
    out = pct < rs.ROT_OUTLIER
    assert out.sum() >= 2 and float(e[out].min()) > 0.3
    y = x.clone().requires_grad_(True)
    opt = torch.optim.SGD([y], lr=0.01)
    for _ in range(200):
        opt.zero_grad()
        mr.rotamer_grid_energy(t, y).backward()
        opt.step()
    after = torch.cat([v for _, v in rs.rotamer_values(t, y.detach()).values()])
    assert int((after < rs.ROT_OUTLIER).sum()) < int(out.sum())


def test_the_rotamer_outlier_weight_is_off_by_default_reaches_the_energy_and_stays_out_of_the_weight_trials(monkeypatch):
    """RefineModel rotamer_outlier_weight: 0 by default (WEIGHTS too), refused below 0, and given to refine_model it is
    the energy's rotamer_grid weight - except inside the weight trials (_pick_weight), which refine without it."""
    assert mr.RefineModelSettings().rotamer_outlier_weight == 0.0 and mr.WEIGHTS["rotamer_grid"] == 0.0
    with pytest.raises(ValueError, match="rotamer_outlier_weight"):
        mr.refine_model_job(None, None, mr.RefineModelSettings(model="m.pdb", rotamer_outlier_weight=-1.0))
    in_trials, outside = [], []
    real_lbfgs, real_pick = mr.lbfgs, mr._pick_weight
    state = dict(trial=False)

    def pick(*a, **k):
        state["trial"] = True
        try:
            return real_pick(*a, **k)
        finally:
            state["trial"] = False

    def lb(energy, *a, **k):
        (in_trials if state["trial"] else outside).append(energy.w.get("rotamer_grid"))
        return real_lbfgs(energy, *a, **k)
    monkeypatch.setattr(mr, "_pick_weight", pick)
    monkeypatch.setattr(mr, "lbfgs", lb)
    m = protein()
    v, o = synth(m, dev=CPU)
    mr.refine_model(m, v, APIX, RES, o, rotamers=False, adp=False, iters=2, trial_iters=2, weight_grid=(3.0, 10.0),
                    weights=dict(rotamer_grid=5.0), log=SILENT, device=CPU)
    assert in_trials and set(in_trials) == {0.0}
    assert outside and set(outside) == {5.0}


def test_a_failed_lbfgs_step_is_named_and_out_of_memory_is_raised(monkeypatch):
    """A step that raises is retried with smaller steps and then ends at the checkpoint, with the error in the stop reason
    and the call counted as stalled (refine_model warns); a GPU running out of memory is raised, not retried as a
    numerical failure that leaves the level at its start."""
    target = torch.zeros(20, 3)

    class Quad:
        dev = CPU
        zs = None

        def geom(self, x):
            return 1e3 * ((x - target) ** 2).sum()

    msg = {"text": "an index out of range"}

    def failing(self, closure):
        raise RuntimeError(msg["text"])

    E, x0 = Quad(), torch.ones(20, 3)
    good = mr.lbfgs(E, x0, None, 0.0, 50)
    assert not mr.stalled(E.last_optimization) and float(good.abs().max()) < 0.01
    monkeypatch.setattr(torch.optim.LBFGS, "step", failing)
    x = mr.lbfgs(E, x0, None, 0.0, 50, log=SILENT)
    assert torch.equal(x, x0)
    stop = E.last_optimization["stop"]
    assert "an index out of range" in stop and stop.endswith("restored checkpoint") and mr.stalled(E.last_optimization)
    msg["text"] = "CUDA out of memory. Tried to allocate 2.00 GiB"
    with pytest.raises(RuntimeError, match="out of memory"):
        mr.lbfgs(E, x0, None, 0.0, 50, log=SILENT)


def _fake_trials(monkeypatch, angle, free=None, bond=None, rama_fav=None):
    """_pick_weight on trials whose numbers are functions of the weight: lbfgs returns the weight as coordinates; the
    map fit rises with the weight; free: a free map's fit as a function of the weight; bond / rama_fav: rms bonds and
    Ramachandran favoured % as functions of the weight (else 0.002 and 98)."""
    monkeypatch.setattr(mr, "lbfgs", lambda energy, x, level, w, iters, **k: torch.full((4, 3), float(w), dtype=torch.float64))
    def geometry(tt, y):
        w = float(y[0, 0])
        return dict(bond_rmsd=0.002 if bond is None else bond(w), angle_rmsd=angle(w),
                    rama_favoured_pct=98.0 if rama_fav is None else rama_fav(w), rama_outliers_pct=0.0,
                    rotamer_outliers_pct=0.5, contact_score_riding=0.0)
    monkeypatch.setattr(mr, "validate_fast", geometry)
    monkeypatch.setattr(mr, "map_objective", lambda level, zs, y: torch.tensor(4 * float(y[0, 0])))
    energy = SimpleNamespace(tt=None, zs=torch.ones(4, dtype=torch.float64), last_optimization={}, w={})
    level = SimpleNamespace() if free is None else SimpleNamespace(free=SimpleNamespace(rho=lambda y: torch.full((4,), free(float(y[0, 0])))))
    targets = dict(bond=0.01, angle=0.7, rama_loss=1.0)
    return lambda grid, window=None: mr._pick_weight(energy, torch.zeros(4, 3), level, grid, targets, 25, None, None, window=window)[0], energy


def test_the_weight_moves_continuously_with_the_trials_numbers(monkeypatch):
    """A tiny change of the trials' geometry moves the chosen weight by a tiny amount. The trial at 28 has rms angles
    on the 0.7 deg limit (as 3J5P's did): 1e-6 deg either side of it chose 20 or 28; now a trial keeping its limit by
    less than WEIGHT_BAND counts in part and the weight moves between 20 and 28 in proportion."""
    grid, band = (10.0, 14.0, 20.0, 28.0, 40.0), mr.WEIGHT_BAND
    for eps in (0.0, 1e-6, -1e-6, 1e-3, -1e-3):
        pick, energy = _fake_trials(monkeypatch, lambda w: 0.55 + 0.15 * (w / 28) ** 2 + eps)
        w = pick(grid)
        assert w == pytest.approx(20 * 1.4 ** min(1.0, max(0.0, -eps / 0.7 / band)), rel=1e-6), eps
        if eps == 0.0:
            w0 = w
        assert abs(w - w0) <= 50 * abs(eps) * w0 + 1e-12                    # Lipschitz in the trials' numbers
        y, cw, cg, _o = energy.weight_checkpoint                           # the fallback: the largest trial within the limits,
        assert cw == 20.0 and float(y[0, 0]) == 20.0                         # its own weight and geometry with its coordinates
        assert cg["angle_rmsd"] == pytest.approx(0.55 + 0.15 * (20 / 28) ** 2 + eps)
    for shift in (-0.035, 0.035):                                          # outside the band: the best trial, as before
        pick, energy = _fake_trials(monkeypatch, lambda w: 0.55 + 0.15 * (w / 28) ** 2 + shift)
        assert pick(grid) == pytest.approx(20.0 if shift > 0 else 28.0)
        assert float(energy.weight_checkpoint[0][0, 0]) == (20.0 if shift > 0 else 28.0)
    monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", False)                  # the best trial itself: a whole grid step
    assert [_fake_trials(monkeypatch, lambda w: 0.55 + 0.15 * (w / 28) ** 2 + e)[0](grid) for e in (-1e-6, 1e-6)] == [28.0, 20.0]


def test_the_weight_when_every_trial_or_none_keeps_the_limits_and_with_a_free_map(monkeypatch):
    """Every trial within the limits: the largest weight; none but the smallest: the smallest; a free map: its best fit
    among the trials within the limits, as the best-trial rule - never above that rule's choice (a trial out of the
    limits with a better free fit, or a parabola vertex past the best trial, does not raise it); a non-finite number in
    one trial puts only that trial out."""
    grid = (3.0, 10.0, 20.0, 30.0, 45.0, 60.0)
    assert _fake_trials(monkeypatch, lambda w: 0.5)[0](grid) == pytest.approx(60.0)
    assert _fake_trials(monkeypatch, lambda w: 0.6 if w < 4 else 0.9)[0](grid) == pytest.approx(3.0)
    peak = _fake_trials(monkeypatch, lambda w: 0.5, free=lambda w: -(math.log(w) - math.log(25.0)) ** 2)[0](grid)
    assert peak == pytest.approx(30.0)                                   # the best free fit among the trials (30), not 25.x
    out60 = _fake_trials(monkeypatch, lambda w: 0.5 if w < 50 else 0.9, free=lambda w: 1.0 if w == 60 else -w)[0](grid)
    assert out60 == pytest.approx(3.0)                                  # 60 fits the free map best but is out of the limits
    rng = np.random.default_rng(1)
    for _ in range(300):                                                 # any free fits: never above the best trial's
        fr, ang = rng.normal(0, 1, len(grid)), rng.uniform(0.6, 0.72, len(grid))
        args = dict(angle=lambda w, a=dict(zip(grid, ang)): a[w], free=lambda w, f=dict(zip(grid, fr)): float(f[w]))
        new = _fake_trials(monkeypatch, **args)[0](grid)
        monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", False)
        old = _fake_trials(monkeypatch, **args)[0](grid)
        monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", True)
        assert new <= old * (1 + 1e-9)

    u, rng = np.log(grid), np.random.default_rng(0)
    for _ in range(200):                                                  # any margins: a tiny change, a tiny move
        m = rng.normal(0, 0.03, len(u))
        d = rng.normal(0, 1e-7, len(u))
        assert abs(mr._soft_largest(u, m + d) - mr._soft_largest(u, m)) <= np.ptp(u) * np.abs(d).max() / mr.WEIGHT_BAND + 1e-12
        far = np.where((m > -mr.WEIGHT_BAND) & (m <= 0), 0.05, m)          # no margin in the band: the largest trial within
        assert mr._soft_largest(u, far) == pytest.approx(u[np.flatnonzero(far <= 0).max()] if (far <= 0).any() else u[0])
        counts = np.where(rng.random(len(u)) < 0.3, 0.003, -0.5)            # a count over its limit: that trial is out
        ok = (far <= 0) & (counts <= 0)
        assert mr._soft_largest(u, far, counts) == pytest.approx(u[np.flatnonzero(ok).max()] if ok.any() else u[0])
    # a count just over its limit at 10 and 20 (8S4U: Ramachandran favoured 1.003 % below the smallest weight's): out
    rama = lambda w: 0.5                                                   # (the rms limits are kept everywhere)
    pick, _e = _fake_trials(monkeypatch, rama)
    monkeypatch.setattr(mr, "validate_fast", lambda tt, y: dict(bond_rmsd=0.002, angle_rmsd=0.5, rama_outliers_pct=0.0, rotamer_outliers_pct=0.5,
                        contact_score_riding=0.0, rama_favoured_pct=98.0 if float(y[0, 0]) < 4 else 96.997))
    assert pick(grid) == pytest.approx(3.0)


def _old_rule(monkeypatch, grid, **trial_fns):
    """The best-trial rule (WEIGHT_CONTINUOUS off) on the same trials."""
    monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", False)
    try:
        return _fake_trials(monkeypatch, **trial_fns)[0](grid)
    finally:
        monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", True)


def test_later_levels_are_continuous_in_the_last_levels_weight(monkeypatch):
    """A later level's trials are 0.5 x the last weight (the best-trial rule's lowest trial, the limits' reference) and
    the points of a fixed ladder above it (_near_grid), so its weight is continuous in the last level's: on a grid that
    moves with it (last x NEAR), the largest trial within the limits is a sawtooth (3J5P: 20 or 24.5 at the last level
    as the level before took 20 or 17.5). Exercised: the top taper (every trial within the limits), the floor (none
    above 0.5 x within them), the rms limit relative to the lowest trial, and a count step."""
    for q in (10.0, 20.0, 40.0):                                                   # on the ladder: NEAR's trials, to 1 %
        g, win = mr._near_grid(q)
        assert np.allclose(g, [q * f for f in mr.NEAR], rtol=0.011) and win == (0.5 * q, 2 * q) and g[0] == 0.5 * q
    last = np.exp(np.linspace(np.log(12.0), np.log(45.0), 1500))
    def sweep(**fns):
        pick, _e = _fake_trials(monkeypatch, **fns)
        return np.array([pick(*mr._near_grid(float(q))) for q in last])
    top = sweep(angle=lambda w: 0.5)                                               # top taper: rises smoothly with last
    assert np.abs(np.diff(np.log(top))).max() < 5 * np.diff(np.log(last)).max()
    assert ((top >= 2 * last * (1 - 1e-9)) & (top < 2 * last * mr.LADDER_STEP)).all()
    on_ladder = lambda w: abs(math.log(w / mr.LADDER_BASE) / math.log(mr.LADDER_STEP) % 1.0 - 0.5) > 0.5 - 1e-9
    floor = sweep(angle=lambda w: 0.9 if on_ladder(w) else 0.5)                    # nothing above 0.5 x within the limits
    assert np.allclose(floor, 0.5 * last)
    rel = sweep(angle=lambda w: 0.62 + 0.004 * w)                                  # limit 1.05 x the lowest trial's angle
    assert np.abs(np.diff(np.log(rel))).max() < 10 * np.diff(np.log(last)).max()  # (best-trial sawtooth: 0.36)
    for q, w in zip(last, rel):
        lim = max(0.7, 1.05 * (0.62 + 0.004 * 0.5 * q))
        assert 0.62 + 0.004 * w <= lim + 1e-9 or w == pytest.approx(0.5 * q)
    # a count limit (Ramachandran favoured 98.0 up to 14.08, 96.5 above; rms limits kept): relative to the trial at
    # 0.5 x (as the best-trial rule); never above that rule on the same trials, past the ladder point 28.28 too
    fav = dict(angle=lambda w: 0.5, rama_fav=lambda w: 98.0 if w <= 14.08 else 96.5)
    pick_c, _e = _fake_trials(monkeypatch, **fav)
    for q in np.linspace(12.0, 40.0, 300):
        g, win = mr._near_grid(float(q))
        w = pick_c(g, win)
        assert w <= max(0.5 * q, 14.08) * (1 + 1e-9) if 0.5 * q <= 14.08 else w <= mr.LADDER_STEP * 2 * q, q
        assert w <= _old_rule(monkeypatch, g, **fav) * (1 + 1e-9)
    monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", False)
    pick, _e = _fake_trials(monkeypatch, lambda w: 0.55 + 0.15 * (w / 26) ** 2)
    old = np.array([pick(*mr._near_grid(float(q))) for q in np.linspace(12.0, 30.0, 400)])
    assert np.abs(np.diff(np.log(old))).max() > 0.3                                # the sawtooth: a whole NEAR step


def test_never_above_the_old_rule_on_the_same_trials_with_a_window(monkeypatch):
    """With a window (later levels) and with or without a free map, the weight is never above the best-trial rule's
    choice on the same trials (never looser than that rule)."""
    rng = np.random.default_rng(5)
    for _ in range(150):
        q = float(np.exp(rng.uniform(np.log(6), np.log(80))))
        g, win = mr._near_grid(q)
        ang = {w: a for w, a in zip(g, np.sort(rng.uniform(0.55, 0.75, len(g))) + rng.normal(0, 0.004, len(g)))}
        fav = {w: float(rng.choice([98.0, 97.5, 96.9])) for w in g}
        fr = {w: float(rng.normal()) for w in g} if rng.random() < 0.5 else None
        fns = dict(angle=lambda w, a=ang: a[w], rama_fav=lambda w, f=fav: f[w], free=(lambda w, f=fr: f[w]) if fr else None)
        new = _fake_trials(monkeypatch, **fns)[0](g, win)
        assert new <= _old_rule(monkeypatch, g, **fns) * (1 + 1e-9)
        assert new >= 0.5 * q * (1 - 1e-9)


def test_a_non_finite_neighbour_all_non_finite_and_the_switch_off(monkeypatch):
    """A non-finite trial next to the chosen weight is not the fallback (whose geometry sets the check); every trial
    non-finite still sets this level's fallback (no stale one from the level before); WEIGHT_CONTINUOUS off is the
    best-trial rule exactly (non-finite numbers scored as 0, the grid's own values returned, no extra trace keys); a
    weight on a trial is that trial's weight itself."""
    grid = (3.0, 10.0, 20.0, 30.0, 45.0, 60.0)
    nan = float("nan")
    pick, energy = _fake_trials(monkeypatch, lambda w: 0.5 if w <= 20 else 0.9, bond=lambda w: nan if w == 10 else 0.002)
    assert pick(grid) == 20.0                                                      # exactly, not 19.999999999999996
    assert all(math.isfinite(v) for v in energy.weight_checkpoint[2].values())
    assert energy.weight_checkpoint[1] == 20.0
    pick, energy = _fake_trials(monkeypatch, lambda w: 0.5, bond=lambda w: nan if w == 3 else 0.002)
    assert pick(grid) == 60.0 and math.isfinite(energy.weight_checkpoint[2]["bond_rmsd"])   # a non-finite lowest trial: out
    pick, energy = _fake_trials(monkeypatch, lambda w: 0.5, rama_fav=lambda w: nan if w == 3 else 98.0)
    assert pick(grid) == 60.0 and energy.weight_checkpoint[1] == 60.0
    for flag in (True, False):                                                     # every trial non-finite
        monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", flag)
        pick, energy = _fake_trials(monkeypatch, lambda w: math.inf)
        energy.weight_checkpoint = ("stale",)
        pick(grid)
        assert energy.weight_checkpoint[0] != "stale" and float(energy.weight_checkpoint[0][0, 0]) in grid
        pick, energy = _fake_trials(monkeypatch, lambda w: 0.5)                    # one trial
        energy.weight_checkpoint = ("stale",)
        assert pick((20.0,)) == 20.0 and energy.weight_checkpoint[1] == 20.0
    monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", False)                            # best-trial rule: NaN scored as 0
    pick, energy = _fake_trials(monkeypatch, lambda w: 0.5, bond=lambda w: nan if w == 60 else 0.002)
    assert pick(grid) == 60.0
    pick, energy = _fake_trials(monkeypatch, lambda w: 0.5)
    w = pick((3, 10, 20))
    assert w == 20 and type(w) is int
    tr = mr._pick_weight(energy, torch.zeros(4, 3), SimpleNamespace(), (3, 10, 20), dict(bond=0.01, angle=0.7, rama_loss=1.0), 25, None, None)[1]
    assert set(tr[0]) == {"w", "map", "bond", "angle", "rama_fav", "rama_out", "rot_out", "clash", "violation"}


def test_a_non_finite_trial_is_out_alone(monkeypatch):
    """A NaN in one trial's numbers (bonds at 60 only) puts that trial out of the limits; the others keep theirs (the
    running maximum of the shares made the whole set fall to the smallest weight, and the reported limit was NaN)."""
    grid = (3.0, 10.0, 20.0, 30.0, 45.0, 60.0)
    pick, energy = _fake_trials(monkeypatch, lambda w: 0.5, bond=lambda w: float("nan") if w == 60 else 0.002)
    assert pick(grid) == pytest.approx(45.0)
    assert math.isfinite(energy.weight_choice["limits"])
    rama = lambda w: float("nan") if w == 60 else 98.0                     # a NaN count: out too
    assert _fake_trials(monkeypatch, lambda w: 0.5, rama_fav=rama)[0](grid) == pytest.approx(45.0)


def test_the_old_rule_keeps_its_log_and_summary_format(monkeypatch):
    """WEIGHT_CONTINUOUS off: the level's weight is logged and summarised as before (the float itself, not rounded)."""
    monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", False)
    lines = []
    m = protein()
    v, o = synth(m, dev=CPU)
    r = mr.refine_model(m, v, APIX, RES, o, rotamers=False, adp=False, iters=2, trial_iters=2, weight_grid=(3.0, 10.0),
                        log=lines.append, device=CPU)
    picked = [ln for ln in lines if ": weight " in ln and "[refine] level" in ln]
    assert picked and all(re.search(r": weight \d+\.\d+ \(", ln) for ln in picked), picked
    assert r["summary"]["map_weight"] == r["history"][-1]["weight"]     # the last level's weight itself
    assert type(r["summary"]["map_weight"]) is type(r["history"][-1]["weight"])


def _passes_own_check(g, t=dict(bond=0.01, angle=0.7)):
    """refine_model's geometry check after a level, with its reference = g, applied to g itself."""
    lim = (max(t["bond"], g["bond_rmsd"] * 1.1), max(t["angle"], g["angle_rmsd"] * 1.05))
    return (g["bond_rmsd"] <= lim[0] and g["angle_rmsd"] <= lim[1] and g["rama_outliers_pct"] <= g["rama_outliers_pct"] + 0.2
            and g["rotamer_outliers_pct"] <= g["rotamer_outliers_pct"] + 1.0 and g["contact_score_riding"] <= g["contact_score_riding"] + 2.0)


def test_the_check_after_the_level_takes_its_limits_from_the_fallback_trial(monkeypatch):
    """The geometry check after the level's refinement takes its limits from the fallback trial's own geometry (the trial
    whose coordinates a back-off falls to), as the best-trial rule from its chosen trial's: never a trial out of the
    limits, no jump when another trial crosses a limit, and the fallback always passes its own check. A grid with a
    weight <= 0 takes the best-trial rule; a last weight <= 0 or one whose half underflows gives the old grid."""
    grid = (3.0, 10.0, 20.0, 30.0)
    def setgeo(tab):
        monkeypatch.setattr(mr, "validate_fast", lambda tt, y, t=tab: dict(t[float(y[0, 0])]))
    def trial(angle=0.5, rot=2.0, con=4.0, out=0.0):
        return dict(bond_rmsd=0.002, angle_rmsd=angle, rama_favoured_pct=98.0, rama_outliers_pct=out, rotamer_outliers_pct=rot, contact_score_riding=con)
    pick, energy = _fake_trials(monkeypatch, lambda w: 0.5)
    refs = []
    for eps in (-1e-6, 1e-6):                                                      # a trial crossing its rms limit
        setgeo({3.0: trial(), 10.0: trial(), 20.0: trial(), 30.0: trial(angle=0.7 + eps, rot=0.5, con=0.0)})
        pick(grid)
        y, cw, cg, _o = energy.weight_checkpoint
        assert cg == trial() if cw != 30.0 else cg == trial(angle=0.7 + eps, rot=0.5, con=0.0)
        assert _passes_own_check(cg)
        refs.append(cw)
    setgeo({3.0: trial(), 10.0: trial(out=1.0), 20.0: trial(out=1.0), 30.0: trial(angle=0.695, out=0.0)})
    w = pick(grid)                                                                 # feasibility not monotone in the weight
    assert energy.weight_checkpoint[1] == 3.0 and energy.weight_checkpoint[2]["rama_outliers_pct"] == 0.0
    assert w <= _old_rule(monkeypatch, grid, angle=lambda w: 0.695 if w == 30.0 else 0.5) * (1 + 1e-9)
    rng = np.random.default_rng(9)
    for _ in range(150):                                                           # random later-level sets
        q = float(np.exp(rng.uniform(np.log(6), np.log(60))))
        g, win = mr._near_grid(q)
        tab = {x: dict(bond_rmsd=float(rng.uniform(0.002, 0.012)), angle_rmsd=float(rng.uniform(0.55, 0.75)), rama_favoured_pct=float(rng.choice([98.0, 97.0])),
                       rama_outliers_pct=float(rng.choice([0.0, 0.1, 0.5])), rotamer_outliers_pct=float(rng.choice([0.5, 1.0, 2.0])),
                       contact_score_riding=float(rng.choice([0.0, 1.0, 3.0]))) for x in g}
        setgeo(tab)
        energy = SimpleNamespace(tt=None, zs=torch.ones(4, dtype=torch.float64), last_optimization={}, w={})
        w, _tr = mr._pick_weight(energy, torch.zeros(4, 3), SimpleNamespace(), g, dict(bond=0.01, angle=0.7, rama_loss=1.0), 25, None, None, window=win)
        y, cw, cg, _o = energy.weight_checkpoint
        assert cg == tab[cw] and float(y[0, 0]) == cw and cw <= w * (1 + 1e-9) and _passes_own_check(cg)
    for flag in (True, False):                                                     # weights <= 0: best-trial rule
        monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", flag)
        pick, energy = _fake_trials(monkeypatch, lambda w: 0.5)
        assert pick(tuple(0.0 * f for f in mr.NEAR)) == 0.0
    monkeypatch.setattr(mr, "WEIGHT_CONTINUOUS", True)
    for q in (0.0, -5.0, 5e-324):
        assert mr._near_grid(q) == (tuple(q * f for f in mr.NEAR), None)


def _flat_centre(T, row):
    """T's start with the parent of tertiary-centre H row `row` moved to the point of its three neighbours' plane where
    the unit vectors to them sum to 0 (Weiszfeld's iteration for the Fermat point): the flat C-alpha a morph left on one
    benchmark entry, whose H direction the sum alone no longer defines."""
    c, a1, a2, a3 = T.riding["tetra"][row, :4].astype(int)
    x = T.x0.astype(np.float64).copy()
    P = x[[a1, a2, a3]]
    p = P.mean(0)
    for _ in range(2000):
        w = 1 / np.linalg.norm(P - p, axis=1)
        p = (P * w[:, None]).sum(0) / w.sum()
    x[c] = p
    return torch.as_tensor(x, dtype=torch.float32)


def test_a_flat_tertiary_centre_no_longer_freezes_the_minimisation(monkeypatch):
    """A tertiary centre flat with its neighbours spread evenly (u1 + u2 + u3 = 0) leaves its riding H's direction
    undefined: H swung by up to 180 deg for a move of 1e-5 A, its contacts gave gradients of 1e6 - 1e7, and L-BFGS ended
    every round without moving an atom (9VNA from its AlphaFold start: every minimisation of the job, free FSC 0.584
    against 0.716). With the H's contacts faded there (restraints.ride_weights) each such start relaxes; RIDE_FADE 0 (the
    old energy) reproduces the freeze on this fragment."""
    T = rs.build(protein(), log=SILENT)
    rows = (10, 11, 36, 47)                         # the rows whose flat start froze the old energy here
    for f, frozen in ((0.0, True), (rs.RIDE_FADE, False)):
        monkeypatch.setattr(rs, "RIDE_FADE", f)
        for k in rows:
            x0 = _flat_centre(T, k)
            E = mr.Energy(T, CPU)
            e0 = float(E.geom(x0))
            y = mr.lbfgs(E, x0, None, 0.0, 25)
            shift = float((y - x0).norm(dim=1).max())
            if frozen:                              # (frozen: no atom moved at all, not merely a short descent)
                assert shift < 1e-3, (k, shift)
            else:
                assert shift > 0.1 and E.last_optimization["energy"] < 0.5 * e0, (k, shift)


def test_a_normal_geometry_has_no_ride_weights_and_refines_bit_for_bit_as_before(monkeypatch):
    """Where every ridden H's placing vector is at least RIDE_FADE long (every centre of a normal geometry) there is no
    weight and a minimisation is the old one bit for bit; at a flat centre its H's weight is ~0, smooth in the atoms, and
    the energy and gradient are finite."""
    T = rs.build(protein(), log=SILENT)
    x0 = torch.as_tensor(T.x0)
    E = mr.Energy(T, CPU)
    assert rs.ride_weights(E.tt, x0) is None
    ys = []
    for f in (0.0, rs.RIDE_FADE):
        monkeypatch.setattr(rs, "RIDE_FADE", f)
        ys.append(mr.lbfgs(mr.Energy(T, CPU), x0, None, 0.0, 50))
    assert torch.equal(ys[0].view(torch.int32), ys[1].view(torch.int32))      # bits: -0.0 and 0.0 differ too
    k = 11
    xf = _flat_centre(T, k).requires_grad_(True)
    w = rs.ride_weights(E.tt, xf)
    h = int(T.riding["tetra"][k, -1])
    wd = w.detach()
    assert float(wd[h]) < 1e-6 and float(wd[np.arange(len(wd)) != h].min()) == 1.0
    e = E.geom(xf)
    g, = torch.autograd.grad(e, xf)
    assert math.isfinite(float(e)) and bool(torch.isfinite(g).all())


def test_the_gradient_stays_bounded_through_a_flat_centre_from_either_side(monkeypatch):
    """The centre of tertiary H rows moved along its neighbours' plane normal through the Fermat point (|u1 + u2 + u3| from
    0.1 to 0, exactly the flat point included, both sides; float32): every gradient is finite and below 1e5 (measured
    <= 2.9e4 on this fragment), where the unweighted contacts gave 1.7e6 - 1.5e7 at the point. The weight depends on
    the length of the sum alone, so it is the same in any order of the neighbours (up to rounding)."""
    T = rs.build(protein(), log=SILENT)
    hs = (-0.05, -0.02, -0.01, -3e-3, -1e-3, -1e-4, 0.0, 1e-4, 1e-3, 3e-3, 0.01, 0.02, 0.05)
    for k in (0, 10, 11, 47):
        xf = _flat_centre(T, k)
        c, a1, a2, a3 = (int(i) for i in T.riding["tetra"][k, :4])
        n = torch.linalg.cross(xf[a2] - xf[a1], xf[a3] - xf[a1])
        n = n / n.norm()
        for f in (0.0, rs.RIDE_FADE):
            monkeypatch.setattr(rs, "RIDE_FADE", f)
            E = mr.Energy(T, CPU)
            gmax = []
            for h in hs:
                x = xf.clone()
                x[c] += h * n
                x.requires_grad_(True)
                g, = torch.autograd.grad(E.geom(x), x)
                assert bool(torch.isfinite(g).all()), (k, f, h)
                gmax.append(float(g.abs().max()))
            if f == 0.0:
                assert gmax[hs.index(0.0)] > 1e6, (k, gmax)        # the failure this guards against
            else:
                assert max(gmax) < 1e5, (k, gmax)
    tt = mr.Energy(T, CPU).tt
    xf = _flat_centre(T, 11)
    w0 = rs.ride_weights(tt, xf)
    a = tt.riding["tetra"][0].clone()
    tt.riding["tetra"][0][:, 1:4] = a[:, [3, 1, 2]]
    try:
        w1 = rs.ride_weights(tt, xf)           # (the same up to the sum's rounding: the flat H's weight ~1e-12 both ways)
        assert torch.allclose(w1, w0, rtol=0, atol=1e-6) and float(w1.min()) < 1e-6
    finally:
        tt.riding["tetra"][0][:] = a
