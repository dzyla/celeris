# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The batched forms of RefineModel's energy terms give the loops' values and gradients (restraints.Tensors's flat plane
and rotamer tables, modelrefine.plane_energy / rotamer_energy / the Ramachandran lookup), neighbour lists equal an
all-pairs search, and a level cut for one side chain samples the same density inside its box."""
import math
import os

import numpy as np
import pytest
import torch

from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import restraints as rs

DATA = os.path.join(os.path.dirname(__file__), "data")
CPU = torch.device("cpu")


def _model():
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    T = rs.build(m)
    g = np.random.default_rng(0)
    x = torch.as_tensor(T.x0 + g.normal(scale=0.25, size=T.x0.shape).astype(np.float32))
    return T, rs.Tensors(T, CPU), x


def test_planes_one_batch_equal_eigvalsh_per_size():
    T, t, x = _model()
    xd = x.double().requires_grad_(True)
    ref = 0
    for k, (g, s) in t.planes.items():
        p = xd[g]
        c = p - p.mean(1, keepdim=True)
        ref = ref + (torch.linalg.eigvalsh(c.transpose(1, 2) @ c)[:, 0] / s.double() ** 2).sum()
    ref.backward()
    xf = x.clone().requires_grad_(True)
    got = mr.plane_energy(t, xf)
    got.backward()
    assert len(t.plane_idx) == sum(len(v) for v in T.planes.values())
    assert float(got) == pytest.approx(float(ref), rel=1e-4)
    assert torch.allclose(xf.grad.double(), xd.grad, rtol=1e-3, atol=1e-4 * float(xd.grad.abs().max()))


def test_rotamer_mixture_one_batch_equals_loop_per_type():
    T, t, x = _model()
    xa = x.clone().requires_grad_(True)
    ref = xa.new_zeros(())
    for k, (atoms, mu, kappa, logf, per, _res) in t.chi.items():
        chi = rs.dihedral(xa[atoms])
        lp = (kappa[None] / per[None] ** 2 * (torch.cos(per[None] * (chi[:, None] - mu[None])) - 1)).sum(-1) + logf[None]
        lp = torch.cat([lp, xa.new_full((len(lp), 1), -9.0)], 1)
        ref = ref - torch.logsumexp(lp, 1).sum()
    ref.backward()
    xb = x.clone().requires_grad_(True)
    got = mr.rotamer_energy(t, xb)
    got.backward()
    assert t.rot_n == sum(len(v[0]) for v in T.chi.values())
    assert abs(float(got) - float(ref)) <= 1e-4 * abs(float(ref))
    assert torch.allclose(xb.grad, xa.grad, atol=1e-3)


def test_rama_term_indexed_by_class_equals_gathered_surfaces():
    T, t, x = _model()
    E = mr.Energy(T, CPU)
    ph, ps = rs.dihedral(x[t.phi]), rs.dihedral(x[t.psi])
    g = torch.stack([(ph / math.pi + 1) * 90 - 0.5, (ps / math.pi + 1) * 90 - 0.5], 1)
    g0 = g.floor()
    f = g - g0
    i0 = g0.long() % 180
    i1 = (i0 + 1) % 180
    R = t.rama_e[t.rama_cls]                      # the old (residues, 180, 180) gather
    s = torch.arange(len(g))
    ref = (R[s, i0[:, 0], i0[:, 1]] * (1 - f[:, 0]) * (1 - f[:, 1]) + R[s, i1[:, 0], i0[:, 1]] * f[:, 0] * (1 - f[:, 1])
           + R[s, i0[:, 0], i1[:, 1]] * (1 - f[:, 0]) * f[:, 1] + R[s, i1[:, 0], i1[:, 1]] * f[:, 0] * f[:, 1]).sum()
    assert float(E.terms(x)["rama"]) == float(ref * E.w["rama"])


def test_neighbours_equal_all_pairs():
    T, t, x = _model()
    xh = rs.ride(t, x).double()
    n = len(xh)
    d = torch.cdist(xh, xh, compute_mode="donot_use_mm_for_euclid_dist")
    a, b = torch.nonzero((d < 3.5) & torch.triu(torch.ones(n, n, dtype=torch.bool), 1), as_tuple=True)
    key = a * n + b
    pos = torch.searchsorted(t.excl, key).clamp_max(len(t.excl) - 1)
    want = torch.stack([a, b], 1)[t.excl[pos] != key]
    assert torch.equal(rs.neighbours(t, xh, 3.5), want)


def test_level_cut_samples_the_level():
    from celeris.modelfit import lowpass
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    n, apix = 64, 1.0
    o = m.xyz.mean(0) - n // 2 * apix
    v = lowpass(mv.model_map(m, n, apix, o), apix, 3.0).cpu().numpy()
    x = torch.as_tensor(m.xyz, dtype=torch.float32)
    L = mr.MapLevel(v, apix, o, 3.0, x, CPU)
    pts = x[:40]
    lo, hi = pts.min(0).values.numpy() - 4, pts.max(0).values.numpy() + 4
    cut = L.local(lo, hi, CPU)
    assert cut.V.numel() < L.V.numel()
    assert torch.allclose(cut.rho(pts), L.rho(pts), atol=1e-5)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("side", [-1, 1])
def test_level_cut_outside_the_level(axis, side):
    """A box wholly outside the level (side-chain candidates of atoms moved past the level's padding) is cut to the
    level's edge slab, not to an empty box (grid_sampler refused one with a zero dimension), and samples as the whole
    level does there: its border value."""
    from celeris.modelfit import lowpass
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    n, apix = 64, 1.0
    o = m.xyz.mean(0) - n // 2 * apix
    v = lowpass(mv.model_map(m, n, apix, o), apix, 3.0).cpu().numpy()
    x = torch.as_tensor(m.xyz, dtype=torch.float32)
    L = mr.MapLevel(v, apix, o, 3.0, x, CPU)
    ext = (L.size - 1) * L.ap
    pts = x[:10] - x[:10].mean(0) + L.o + ext / 2
    pts[:, axis] = L.o[axis] + (-30.0 if side < 0 else float(ext[axis]) + 30.0)
    lo, hi = pts.min(0).values.numpy() - 4, pts.max(0).values.numpy() + 4
    cut = L.local(lo, hi, CPU)
    assert min(cut.V.shape[2:]) >= 2
    assert torch.allclose(cut.rho(pts), L.rho(pts), atol=1e-5)


def test_lbfgs_contact_check_per_round_keeps_the_energy():
    """lbfgs checks the contact list once per round: the result's energy is the exact one (list checked at the end),
    no omitted pair inside the repulsion."""
    T, t, x = _model()
    E = mr.Energy(T, CPU)
    y = mr.lbfgs(E, x, None, 0.0, 60)
    assert E.check_contacts is True                # restored after the run
    e_run = E.last_optimization["energy"]
    E2 = mr.Energy(T, CPU)
    assert float(E2.geom(y)) == pytest.approx(e_run, rel=1e-5)
    xh = rs.ride(E2.tt, y)
    p = rs.neighbours(E2.tt, xh, 4.5)
    ov = rs.pair_r0(E2.tt, p) - mr.NB_MARGIN - (xh[p[:, 0]] - xh[p[:, 1]]).norm(dim=1)
    listed = set(map(tuple, E.pairs.tolist()))
    assert all(tuple(q) in listed for q in p[ov > 0].tolist())


def _flags(mod, names, on):
    for k in names:
        setattr(mod, k, on)


def test_cpu_trilinear_sampler_equals_grid_sample():
    """MapLevel.rho's CPU sampler (_Trilinear) gives grid_sample's values and gradients (border padding, align_corners),
    inside the level and past its edges."""
    from celeris.modelfit import lowpass
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    n, apix = 48, 1.1
    o = m.xyz.mean(0) - n // 2 * apix
    v = lowpass(mv.model_map(m, n, apix, o), apix, 3.0).cpu().numpy()
    x = torch.as_tensor(m.xyz, dtype=torch.float32)
    L = mr.MapLevel(v, apix, o, 3.0, x, CPU)
    g = np.random.default_rng(1)
    ext = ((L.size - 1) * L.ap).numpy()
    pts = torch.as_tensor(L.o.numpy() + g.uniform(-0.2, 1.2, size=(500, 3)) * ext, dtype=torch.float32)
    out = []
    for on in (True, False):
        mr.TRILINEAR_CPU = on
        try:
            p = pts.clone().requires_grad_(True)
            r = L.rho(p)
            (r * torch.linspace(0.5, 1.5, len(r))).sum().backward()
            out.append((r.detach(), p.grad))
        finally:
            mr.TRILINEAR_CPU = True
    assert torch.allclose(out[0][0], out[1][0], atol=1e-5)
    assert torch.allclose(out[0][1], out[1][1], atol=1e-4 * float(out[1][1].abs().max()))


def _level_rho(L, pts, on):
    mr.TRILINEAR_CPU = on
    try:
        p = pts.clone().requires_grad_(True)
        r = L.rho(p)
        r.sum().backward()
        return r.detach(), p.grad
    finally:
        mr.TRILINEAR_CPU = True


def test_cpu_trilinear_sampler_one_voxel_axis():
    """A map with a one-voxel axis (a slab, e.g. cropped at the map's edge): grid_sample's values, finite; the gradient
    is zero along that axis and, in the plane, the interpolant's own (finite differences). grid_sample's gradient there
    is not a reference: its normalisation divides by size - 1 = 0 (zero in-plane gradient, NaN along the axis)."""
    g = np.random.default_rng(4)
    v = g.normal(size=(1, 7, 11)).astype(np.float32)
    x = torch.as_tensor([[2.0, 1.5, 0.0], [1.0, 2.2, 0.3], [4.9, 0.1, -0.2]], dtype=torch.float32)
    L = mr.MapLevel(v, 0.5, np.zeros(3), 0.0, x, CPU, pad_a=0.0)
    assert L.V.shape[2] == 1
    pts = torch.as_tensor([[2.0, 1.5, 0.0], [1.0, 2.2, 0.3], [3.3, 0.7, -1.0], [9.0, 9.0, 9.0]], dtype=torch.float32)
    r1, g1 = _level_rho(L, pts, True)
    r0, _g0 = _level_rho(L, pts, False)
    assert torch.isfinite(r1).all() and torch.isfinite(g1).all()
    assert torch.allclose(r1, r0, atol=1e-5)
    assert float(g1[:, 2].abs().max()) == 0.0
    q = torch.as_tensor([[2.1, 1.3, 0.0], [1.35, 2.15, 0.2]], dtype=torch.float32)   # (inside voxel cells: linear there)
    _r, gq = _level_rho(L, q, True)
    h = 0.01
    for k in (0, 1):
        dq = torch.zeros_like(q)
        dq[:, k] = h
        fd = (L.rho(q + dq) - L.rho(q - dq)) / (2 * h)
        assert torch.allclose(gq[:, k], fd, rtol=1e-3, atol=1e-3), (k, gq[:, k], fd)


def test_cpu_trilinear_sampler_non_finite_points():
    """A line search's non-finite trial point: a border value and no gradient (as grid_sample), never an index error -
    the minimisers then see a non-finite energy or coordinates and go back to their checkpoint."""
    g = np.random.default_rng(5)
    v = g.normal(size=(5, 7, 11)).astype(np.float32)
    x = torch.as_tensor([[2.0, 1.5, 1.0], [3.0, 2.0, 1.5], [1.0, 0.5, 0.5]], dtype=torch.float32)
    L = mr.MapLevel(v, 0.5, np.zeros(3), 0.0, x, CPU, pad_a=10.0)
    nan, inf = float("nan"), float("inf")
    pts = torch.as_tensor([[nan, 1.0, 1.0], [1.0, inf, 1.0], [-inf, 0.5, 0.5], [2.0, 1.5, 1.0]], dtype=torch.float32)
    r1, g1 = _level_rho(L, pts, True)
    r0, _g0 = _level_rho(L, pts, False)
    assert torch.isfinite(r1).all() and torch.isfinite(g1).all()
    assert torch.allclose(r1, r0, atol=1e-5)
    assert float(g1[:3].abs().max()) == 0.0
    T, t, xx = _model()
    y = rs.ride(t, xx)
    y[0, 0] = nan
    with pytest.raises(ValueError):                 # (the contact searches refuse them: a ValueError the minimisers catch)
        rs.contact_pairs(t, y, 4.0)
    with pytest.raises(ValueError):
        rs.pairs_of(t, y, 4.0, torch.as_tensor([0, 1]))


def test_cpu_energy_fast_paths_keep_energy_and_gradient(monkeypatch):
    """On the CPU: contact pairs by a k-d tree, only the touching pairs through autograd, rows by index_select
    (restraints.take), 3-vector sums / norms / cross products by components (VEC3_CPU): the same energy and gradient as
    the plain forms (the size thresholds set to 0: this fragment is under them)."""
    monkeypatch.setattr(rs, "VEC3_MIN", 0)
    monkeypatch.setattr(rs, "TAKE_MIN", 0)
    T, t, x = _model()
    got = []
    for on in (True, False):
        _flags(rs, ("KDTREE_CPU", "TAKE_CPU", "VEC3_CPU"), on)
        _flags(mr, ("NB_ACTIVE_CPU",), on)
        try:
            E = mr.Energy(T, CPU)
            xa = x.clone().requires_grad_(True)
            e = E.geom(xa)
            e.backward()
            got.append((float(e), xa.grad.clone(), len(E.pairs)))
        finally:
            _flags(rs, ("KDTREE_CPU", "TAKE_CPU", "VEC3_CPU"), True)
            _flags(mr, ("NB_ACTIVE_CPU",), True)
    assert got[0][2] == got[1][2]
    assert got[0][0] == pytest.approx(got[1][0], rel=1e-6)
    assert torch.allclose(got[0][1], got[1][1], atol=1e-5 * float(got[1][1].abs().max()))


@pytest.mark.parametrize("tight", [False, True])
def test_contact_list_updated_for_the_moved_atoms_holds_every_touching_pair(tight, monkeypatch):
    """ensure_contacts on the CPU brings only the moved atoms' pairs up to date (Energy._update): after any moves, the
    list (also the tight one: each pair within its contact distance + the skin) holds every pair inside its contact
    distance, each once, and the energy equals a list made from scratch."""
    T, t, x = _model()
    E = mr.Energy(T, CPU)
    E.live_contacts, E.tight_contacts = True, tight
    E.refresh(x)
    calls = {"update": 0}
    up = E._update

    def counted(*a):
        calls["update"] += 1
        return up(*a)
    monkeypatch.setattr(E, "_update", counted)
    g = np.random.default_rng(2)
    y = x.clone()
    for _step in range(12):
        k = torch.as_tensor(g.choice(len(y), 4, replace=False))
        y[k] += torch.as_tensor(g.normal(scale=0.6, size=(4, 3)), dtype=torch.float32)
        e = float(E.geom(y))                       # (terms() checks the list: check_contacts)
        xh = rs.ride(E.tt, y)
        p = rs.neighbours(E.tt, xh, E.contact_cutoff)
        _r0, r0m = E._r0(p)
        inside = p[(xh[p[:, 0]] - xh[p[:, 1]]).norm(dim=1) < r0m]
        listed = set(map(tuple, E.pairs.tolist()))
        assert all(tuple(q) in listed for q in inside.tolist())
        assert len(listed) == len(E.pairs)
        F = mr.Energy(T, CPU)
        assert e == pytest.approx(float(F.geom(y)), rel=1e-5, abs=1e-3)
    assert calls["update"] > 0


def test_contact_list_rebuilt_whole_outside_a_live_refinement(monkeypatch):
    """Only a live refinement's energy (live_contacts: modelzone.Live / FlexFit) updates its list for the moved atoms;
    every other Energy (RefineModel's lbfgs, morphfit.pull, modelmorph's rigid pieces) rebuilds it whole, as before."""
    T, t, x = _model()
    E = mr.Energy(T, CPU)
    assert not E.live_contacts and not E.tight_contacts
    E.refresh(x)
    monkeypatch.setattr(E, "_update", lambda *a: pytest.fail("a partial update outside a live refinement"))
    y = x.clone()
    y[:3] += 0.8
    E.geom(y)
    assert torch.equal(E.contact_xh, rs.ride(E.tt, y))         # (rebuilt whole: every reference is the present place)


def test_take_equals_indexing(monkeypatch):
    monkeypatch.setattr(rs, "TAKE_MIN", 0)
    T, t, x = _model()
    a = x.clone().requires_grad_(True)
    b = x.clone().requires_grad_(True)
    ya, yb = rs.take(a, t.tor), b[t.tor]
    assert torch.equal(ya, yb)
    w = torch.randn_like(ya)
    (ya * w).sum().backward()
    (yb * w).sum().backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-5)


def test_vec3_components_equal_torch_ops(monkeypatch):
    """dot3 / norm3 / cross3 / unit3 by components (VEC3_CPU, from VEC3_MIN vectors) equal torch's ops, values and
    gradients; under VEC3_MIN they are torch's ops."""
    g = torch.Generator().manual_seed(3)
    a0, b0 = torch.randn(5000, 3, generator=g), torch.randn(5000, 3, generator=g)
    out = []
    for on in (True, False):
        monkeypatch.setattr(rs, "VEC3_CPU", on)
        a, b = a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        y = rs.dot3(a, b).sum() + rs.norm3(a).sum() + (rs.cross3(a, b) * b0).sum() + (rs.unit3(b) * a0).sum()
        y.backward()
        out.append((float(y), a.grad, b.grad))
    assert out[0][0] == pytest.approx(out[1][0], rel=1e-5)
    assert torch.allclose(out[0][1], out[1][1], atol=1e-4) and torch.allclose(out[0][2], out[1][2], atol=1e-4)
    monkeypatch.setattr(rs, "VEC3_CPU", True)
    assert rs._comp(a0) and not rs._comp(a0[:100])
