# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""refine_model's newer pieces on the protein test fragment with a synthetic map (CPU): the conformation-dependent
backbone targets (orientation, cis / non-standard residues left out, held for an L-BFGS call), the peptide-flip search
at its defaults, the version gate of the RefineModel job and of saved presets, the CPU-thread guard, and MapSelf (off by
default) cancelling the map target's pull along bonds.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelrefine_terms.py
"""
import math
import threading

import numpy as np
import pytest
import torch

from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import restraints as rs

from test_modelrefine import APIX, RES, frag, synth

DEV = torch.device("cpu")


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    T = rs.build(m)
    return m, v, o, T


def _mapped_rms(tt, x, table=None):
    rows = tt.cdl["ang"][:, 2]
    if table is not None:
        tt.cdl["table"] = table
        tt.cdl["bins"] = None
    rs.cdl_update(tt, x)
    u, w = x[tt.ang[rows, 0]] - x[tt.ang[rows, 1]], x[tt.ang[rows, 2]] - x[tt.ang[rows, 1]]
    a = torch.rad2deg(torch.atan2(torch.linalg.cross(u, w, dim=1).norm(dim=1), (u * w).sum(1)))
    return float(((a - tt.ang_v[rows]) ** 2).mean().sqrt())


def test_cdl_orientation_and_values(case):
    """The deposited fragment's mapped backbone angles read closer to the CDL than to geostd, and closer to the table as
    built than with phi and psi swapped (the [phi][psi] indexing); a helical NonPGIV residue gets the table's value."""
    m, v, o, T = case
    x = torch.as_tensor(T.x0, dtype=torch.float32)
    tt = rs.Tensors(T, DEV)
    assert rs.cdl_setup(tt, T)
    rows = tt.cdl["ang"][:, 2]
    u, w = x[tt.ang[rows, 0]] - x[tt.ang[rows, 1]], x[tt.ang[rows, 2]] - x[tt.ang[rows, 1]]
    a = torch.rad2deg(torch.atan2(torch.linalg.cross(u, w, dim=1).norm(dim=1), (u * w).sum(1)))
    geostd = float(((a - tt.ang_v[rows]) ** 2).mean().sqrt())
    table = tt.cdl["table"].clone()
    built = _mapped_rms(tt, x)
    swapped = _mapped_rms(tt, x, table.transpose(1, 2).contiguous())
    assert built < 0.8 * geostd and built < swapped, (geostd, built, swapped)
    # one residue's N-CA-C target is the table's at its own bin
    tt.cdl["table"], tt.cdl["bins"] = table, None
    rs.cdl_update(tt, x)
    C = tt.cdl
    j, k, row = (int(q) for q in C["ang"][(C["ang"][:, 1] == rs.CDL_TERMS.index("NAC"))][0])
    ph = float(rs.dihedral(x[tt.phi[j]][None])[0]) * 180 / math.pi
    ps = float(rs.dihedral(x[tt.psi[j]][None])[0]) * 180 / math.pi
    want = table[int(C["cls"][j]), (round(ph / 10) + 18) % 36, (round(ps / 10) + 18) % 36, k, 0]
    assert abs(float(tt.ang_v[row]) - float(want)) < 1e-4


def test_cdl_leaves_cis_and_nonstandard_residues_alone(case):
    """cis-Pro's C-N-CA keeps the PCIS link's 127 deg (cctbx skips windows with a cis peptide); a residue renamed to a
    modified one (MSE) keeps the library's targets too."""
    m, v, o, T0 = case
    ch, rq, nm = m.chain.astype(str), m.resseq.astype(str).astype(int), m.name.astype(str)
    c87 = np.flatnonzero((ch == "B") & (rq == 87) & (nm == "C"))[0]
    n88 = np.flatnonzero((ch == "B") & (rq == 88) & (nm == "N"))[0]
    ca88 = np.flatnonzero((ch == "B") & (rq == 88) & (nm == "CA"))[0]
    down = np.flatnonzero((ch == "B") & (rq >= 88))
    y = mv.subset(m, np.arange(len(m)))
    x = y.xyz.astype(float).copy()
    o_, u = x[n88], (x[n88] - x[c87]) / np.linalg.norm(x[n88] - x[c87])
    w_ = x[down] - o_
    x[down] = o_ + (-w_ + 2 * u * (w_ @ u)[:, None])           # the peptide B87-B88 turned cis
    y.xyz = x
    T = rs.build(y)
    assert int(np.asarray(T.omega_cis).sum()) == 1
    tt = rs.Tensors(T, DEV)
    key = (min(c87, ca88), n88, max(c87, ca88))
    row = next(i for i, (a, b, c) in enumerate(np.asarray(T.angles)) if (min(a, c), b, max(a, c)) == key)
    before = float(tt.ang_v[row])
    rs.cdl_setup(tt, T)
    rs.cdl_update(tt, torch.as_tensor(T.x0, dtype=torch.float32))
    assert abs(float(tt.ang_v[row]) - before) < 1e-6 and abs(before - 127.0) < 1.0
    # a modified residue: no CDL rows
    r = int(T0.rama_res[len(T0.rama_res) // 2])
    z = mv.subset(m, np.arange(len(m)))
    names = z.resname.astype(object).copy()
    names[np.asarray(T0.atom_res[:T0.n]) == r] = "MSE"
    z.resname = names
    T2 = rs.build(z)
    tt2 = rs.Tensors(T2, DEV)
    rs.cdl_setup(tt2, T2)
    assert r in set(np.asarray(T2.rama_res).tolist()) and str(T2.res_name[r]) == "MSE"
    j = int(np.flatnonzero(np.asarray(T2.rama_res) == r)[0])
    assert not (tt2.cdl["ang"][:, 0] == j).any() and (tt2.cdl["ang"][:, 0] == j - 1).any()


def test_cdl_targets_held_within_one_lbfgs_call(case, monkeypatch):
    """The CDL bins are set once per L-BFGS call: inside it the targets do not move, so the best-energy checkpoint
    compares one function's values."""
    m, v, o, T = case
    E = mr.Energy(T, DEV)
    x = torch.as_tensor(T.x0, dtype=torch.float32)
    rs.cdl_setup(E.tt, T)
    lv = mr.MapLevel(v, APIX, o, RES, x, DEV)
    calls = []
    orig = rs.cdl_update

    def spy(tt, y):
        calls.append(1)
        return orig(tt, y)
    monkeypatch.setattr(rs, "cdl_update", spy)
    mr.lbfgs(E, x + 0.3 * torch.randn_like(x), lv, 10.0, 75)
    assert len(calls) == 1


# the map weight of the flip tests: 10 with restraint sigmas 1.5 x the measured spread, 22.5 = 10 x 1.5^2 with sigmas =
# the spread (the geometry energy is 1.5^2 times larger at the same deviations; the weight trials pick higher weights)
W_FLIP = 22.5


def test_a_turned_peptide_is_turned_back_at_the_defaults(case):
    m, v, o, T = case
    E = mr.Energy(T, DEV)
    x = torch.as_tensor(T.x0, dtype=torch.float32)
    lv = mr.MapLevel(v, APIX, o, RES, x, DEV)
    om = np.asarray(T.omega)
    restored, tried = 0, 0
    for k in range(2, len(om) - 2, 9):
        ca_i, c_i, n_j, ca_j = (int(q) for q in om[k])
        ri, rj = int(T.atom_res[c_i]), int(T.atom_res[n_j])
        if str(T.res_name[rj]) == "PRO":
            continue
        o_i = T.res_atoms[ri]["O"]
        y = x.clone()
        u = torch.nn.functional.normalize(y[ca_j] - y[ca_i], dim=0)
        idx = torch.as_tensor([c_i, o_i, n_j])
        y[idx] = mr._rot(y[idx], y[ca_i], u, torch.full((3,), math.pi))
        y = mr.lbfgs(E, y, None, 0.0, 50)                        # settled with its peptide the wrong way round
        out, st = mr.peptide_flips(E, y, lv, W_FLIP)            # default selection, margin and density gain
        tried += 1
        d = float((out[o_i] - x[o_i]).norm())
        restored += d < 1.0
    assert tried >= 3 and restored >= tried - 1, (restored, tried)
    _o2, st2 = mr.peptide_flips(E, x, lv, W_FLIP)                # the true model: nothing to flip
    assert st2["flipped"] == 0


def test_flip_candidates_include_a_chain_start_and_never_precede_a_proline(case):
    m, v, o, T = case
    E = mr.Energy(T, DEV)
    x = torch.as_tensor(T.x0, dtype=torch.float32)
    lv = mr.MapLevel(v, APIX, o, RES, x, DEV)
    _out, st = mr.peptide_flips(E, x, lv, 10.0, select="all", relax_iters=1)
    om = np.asarray(T.omega)
    pre_pro = sum(str(T.res_name[int(T.atom_res[q[2]])]) == "PRO" for q in om)
    assert st["candidates"] == len(om) - pre_pro - int(np.asarray(T.omega_cis).sum())
    assert st["candidates"] > len(T.psi) - pre_pro                # more than the residues with phi and psi


def test_refine_model_defaults_unchanged_for_other_callers_and_the_job_gate():
    """refine_model's own defaults are the version-3 behaviour (FitModel, StatePathway, the editor choose explicitly);
    RefineModel version-3 jobs migrate to it, version 4 gets the new defaults."""
    assert (mr.CDL, mr.FLIPS, mr.B_MAX, mr.FINAL_BLUR) == (False, False, 300.0, None)
    s = mr.RefineModelSettings()
    assert (s.cdl, s.peptide_flips, s.b_max, s.final_blur) == (True, True, 999.0, 0.15)
    old = mr.RefineModelSettings.migrate({"map_weight": 10.0}, 3)
    assert old["cdl"] is False and old["peptide_flips"] is False and old["b_max"] == 300.0 and old["final_blur"] == 0.225


def test_presets_saved_before_get_todays_defaults():
    from celeris import jobpresets as jp
    out = jp.check(dict(type="RefineModel", name="x", values={"map_weight": 12.0}, version=3))
    assert "cdl" not in out.get("values", {}) and "peptide_flips" not in out.get("values", {}), out
    assert out["values"].get("map_weight") == 12.0


def test_cpu_thread_guard_restores_across_overlapping_blocks():
    n0 = torch.get_num_threads()
    a, b = mr._cpu_threads(1), mr._cpu_threads(1)
    a.__enter__()
    b.__enter__()
    a.__exit__(None, None, None)                 # the first out first: the other still holds the limit
    assert torch.get_num_threads() == min(1, n0)
    b.__exit__(None, None, None)
    assert torch.get_num_threads() == n0
    errs = []

    def work():
        try:
            for _ in range(20):
                with mr._cpu_threads(1):
                    pass
        except Exception as e:                   # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and torch.get_num_threads() == n0


def _bond_force(level, E, x, T):
    y = x.clone().requires_grad_(True)
    mr.map_objective(level, E.zs, y).backward()
    b = torch.as_tensor(T.bonds)
    u = torch.nn.functional.normalize(x[b[:, 0]] - x[b[:, 1]], dim=1)
    f = ((y.grad[b[:, 0]] - y.grad[b[:, 1]]) * u).sum(1) / 2
    return float(f.mean()), float(y.grad.norm(dim=1).mean())


def test_self_term_cancels_the_pull_along_bonds(case):
    """MapSelf (off by default, kept measured): it removes the plain target's pull along the true model's bonds, its
    small-set form agrees with the whole-model energy, and a model without pairs gives no self term (no singular solve)."""
    m, v, o, T = case
    E = mr.Energy(T, DEV)
    x = torch.as_tensor(T.x0, dtype=torch.float32)
    lv = mr.MapLevel(v, APIX, o, RES, x, DEV)
    plain, g0 = _bond_force(lv, E, x, T)
    assert plain < -0.2 * g0
    lv.self_term = mr.MapSelf(lv, x, E.zs, T.atom_res[:T.n])
    corrected, g1 = _bond_force(lv, E, x, T)
    assert abs(corrected) < 0.25 * abs(plain) and g1 < g0
    mv_, rest = np.arange(0, 12), np.arange(12, T.n)
    c = lv.self_term.c
    full = lv.self_term.energy(x)
    y = x.clone()
    y[mv_] += 0.3
    lv.self_term.ensure(y)
    d_full = float(lv.self_term.energy(y) - full)
    part = lambda q: lv.self_term.at(q[mv_], E.zs[mv_], c[mv_], q[rest], E.zs[rest], c[rest])   # noqa: E731
    assert math.isclose(float(part(y) - part(x)), d_full, rel_tol=2e-3, abs_tol=1e-3)
    one = mr.MapSelf(lv, x[:1] + 0.0, E.zs[:1], T.atom_res[:1])
    assert torch.isfinite(one.a).all() and float(one.energy(x[:1])) == 0.0


def test_b_bound_counts_residues_by_their_mean_b():
    """Residues whose mean B reaches B_NEAR x the bound are counted (the job's `b_bound` and its > 5 % warning)."""
    from types import SimpleNamespace
    T = SimpleNamespace(atom_res=np.array([0, 0, 1, 1, 2, 2, 3, 99]), n=7)    # the last atom is past T.n (riding H)
    B = np.array([950, 990, 100, 120, 999, 960, 40, 1e9])
    got = mr.b_bound(T, B, 999.0, log=lambda *_: None)
    assert got["residues_near_bound"] == 2 and got["share_near_bound"] == 0.5 and got["residues_above_300"] == 2
    assert mr.b_bound(SimpleNamespace(atom_res=np.array([], int), n=0), np.array([]), 999.0)["residues_near_bound"] == 0
