# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Many zones scored at once (zonebatch.py) give what each zone gives alone: the batched L-BFGS follows
torch.optim.LBFGS, a zone's restraints are modelzone.Sub's, the union's energies and relaxed poses are
score_rotamer_candidates', and the rotamer search and the peptide flips decide as they do one zone at a time."""
import os

import numpy as np
import pytest
import torch

from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import restraints as rs
from celeris import zonebatch as zb

DATA = os.path.join(os.path.dirname(__file__), "data")
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def case():
    from scipy.spatial import cKDTree
    from celeris.modelfit import lowpass
    torch.set_num_threads(2)
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    n, apix = 64, 1.0
    o = m.xyz.mean(0) - n // 2 * apix
    v = lowpass(mv.model_map(m, n, apix, o), apix, 3.0).cpu().numpy()
    T = rs.build(m)
    E = mr.Energy(T, CPU)
    g = np.random.default_rng(0)
    x = torch.as_tensor(T.x0 + g.normal(scale=0.15, size=T.x0.shape).astype(np.float32))
    L = mr.MapLevel(v, apix, o, 3.0, x, CPU)
    xn = x.numpy()
    jobs = []
    for I, cand, s_all, gain, is_out in mr._rotamer_scan(E, x, L):
        for row in range(len(I)):
            pick = s_all[row].topk(min(2, s_all.shape[1])).indices
            jobs.append((I[row, 3:].numpy(), torch.cat([x[I[row, 3:]][None], cand[row, pick]], 0)))
    return dict(T=T, E=E, x=x, L=L, xn=xn, tree=(cKDTree(xn), xn), jobs=jobs, v=v, apix=apix, o=o)


def test_lbfgs_many_follows_torch_lbfgs():
    """Every row its own torch.optim.LBFGS step: the same evaluation points (to float rounding), so the same number
    of evaluations and the same end."""
    torch.manual_seed(0)
    S, n = 24, 21
    A = torch.randn(S, n, n)
    A = A @ A.transpose(1, 2) / n + 0.5 * torch.eye(n)
    b = torch.randn(S, n)

    def f(X):
        return 0.5 * torch.einsum("si,sij,sj->s", X, A, X) - (b * X).sum(1) + 0.05 * (X ** 4).sum(1)
    x0 = torch.randn(S, n)
    for max_iter in (8, 30):
        ref, evals = [], 0
        for k in range(S):
            v = x0[k].clone().requires_grad_(True)
            opt = torch.optim.LBFGS([v], max_iter=max_iter, history_size=8, line_search_fn="strong_wolfe")

            def closure():
                nonlocal evals
                evals += 1
                opt.zero_grad()
                e = f(torch.cat([x0[:k], v[None], x0[k + 1:]]))[k]
                e.backward()
                return e
            opt.step(closure)
            ref.append(v.detach().clone())
        count = [0]

        def ev(X):
            count[0] += 1
            Xl = X.clone().requires_grad_(True)
            with torch.enable_grad():
                e = f(Xl)
                e.sum().backward()
            return e.detach(), Xl.grad
        got, val = zb.lbfgs_many(x0, ev, max_iter)
        assert torch.allclose(got, torch.stack(ref), atol=5e-3)      # (float32 rounding grows along the path)
        assert torch.allclose(val.float(), f(got), atol=1e-3)
        assert count[0] * S >= evals and count[0] <= max_iter * 5 // 4 + 1      # one evaluation serves every row


def test_lbfgs_many_rows_that_stop_at_once_or_never_descend():
    """A row at its minimum makes no step; a non-finite value is never taken for a lower one."""
    x0 = torch.tensor([[0.0, 0.0], [1.0, -2.0], [3.0, 1.0]])

    for nan_gradient in (False, True):
        def ev(X):
            f, g = (X ** 2).sum(1), 2 * X
            f[2] = float("nan")
            if nan_gradient:
                g[2] = float("nan")
            return f, g
        got, val = zb.lbfgs_many(x0, ev, 8)
        assert torch.equal(got[0], x0[0]) and float(got[1].abs().max()) < 1e-4
        assert not np.isfinite(float(val[2]))


def test_zone_holds_the_rows_of_the_editor_zone(case):
    from celeris.modelzone import Sub
    T, E = case["T"], case["E"]
    zi = zb.ZoneIndex(T)
    N = T.n + T.n_h
    for side, cand in case["jobs"][::3]:
        Lz = zb.zone_atoms(T, zi, case["tree"][0], case["xn"], side, cand.numpy())
        z = zb.zone(T, zi, Lz, side)
        S = Sub(T, Lz, side, CPU, (T.excl // N, T.excl % N), float(E.z.mean())).T
        for k in ("bonds", "bond_v", "angles", "ang_v", "tors", "tor_v", "chir", "chir_v", "chir_abs", "phi", "psi",
                  "omega", "cbeta", "tether", "h_parent", "radius", "polar_h", "acceptor"):
            assert np.array_equal(np.asarray(getattr(z, k)), np.asarray(getattr(S, k))), k
        assert set(z.planes) == set(S.planes) and all(np.array_equal(z.planes[k], S.planes[k]) for k in S.planes)
        assert set(z.chi) == set(S.chi) and all(np.array_equal(z.chi[k][1], S.chi[k][1]) for k in S.chi)
        assert z.n_h == S.n_h and len(z.dyn) and len(z.dyn) < z.n_h
    assert (zi.scratch == -1).all()                         # (left clean for the next zone)


def test_map_of_many_boxes_is_each_cut(case):
    L, x = case["L"], case["x"]
    g = torch.Generator().manual_seed(1)
    cuts, pts = [], []
    for k in range(4):
        p = x[40 * k:40 * k + 12] + torch.randn(12, 3, generator=g) * (0.5 if k < 3 else 8.0)   # (the last: points outside its box)
        lo, hi = p[:6].min(0).values.numpy() - 2, p[:6].max(0).values.numpy() + 2
        cuts.append(L.local(lo, hi, CPU))
        pts.append(p)
    buf = torch.cat([c.V.reshape(-1) for c in cuts])
    off = np.concatenate([[0], np.cumsum([c.V.numel() for c in cuts])])
    P = torch.cat(pts).requires_grad_(True)
    got = zb._TrilinearMany.apply(P, buf, torch.cat([c.o[None].expand(12, 3) for c in cuts]), cuts[0].ap,
                                  torch.cat([c.size[None].expand(12, 3) for c in cuts]), torch.as_tensor(np.repeat(off[:-1], 12)))
    got.sum().backward()
    for k, c in enumerate(cuts):
        q = pts[k].clone().requires_grad_(True)
        ref = c.rho(q)
        ref.sum().backward()
        assert torch.allclose(got[12 * k:12 * k + 12], ref, atol=1e-6)
        assert torch.allclose(P.grad[12 * k:12 * k + 12], q.grad, atol=1e-6)


def test_union_energy_is_each_zone_alone(case):
    """Unrelaxed candidates: the differences between a zone's candidates (the energies less the zone's constant) and
    their density are those of the zone scored alone."""
    E, x, L, jobs = case["E"], case["x"], case["L"], case["jobs"]
    ref = [mr.score_rotamer_candidates(E, x, L, s, c, 20.0, 0, case["tree"], data=True) for s, c in jobs]
    got = zb.score_many(E, x, L, jobs, 20.0, 0, case["tree"])
    for (e0, q0, d0), (e1, q1, d1) in zip(ref, got):
        assert np.allclose(e0 - e0[0], e1 - e1[0], atol=3e-6 * float(np.abs(e0).max()) + 1e-3)
        assert torch.equal(q0, q1) and np.allclose(d0, d1, atol=1e-5)


def test_relaxed_candidates_are_each_zone_alone(case):
    """Relaxed: the same L-BFGS path per candidate to float rounding (the one-zone energies carry the zone's constant
    in float32, ~1e4: their eighth iteration differs by ~1e-3 A)."""
    E, x, L, jobs = case["E"], case["x"], case["L"], case["jobs"]
    ref = [mr.score_rotamer_candidates(E, x, L, s, c, 20.0, 8, case["tree"], data=True) for s, c in jobs]
    got = zb.score_many(E, x, L, jobs, 20.0, 8, case["tree"])
    for (e0, q0, d0), (e1, q1, d1) in zip(ref, got):
        assert float((q0 - q1).abs().max()) < 0.1
        assert np.allclose(e0 - e0[0], e1 - e1[0], atol=1.0) and np.allclose(d0, d1, atol=0.05)
        assert np.argmin(e0) == np.argmin(e1) or abs(float(np.sort(e0 - e0[0])[0] - np.sort(e0 - e0[0])[1])) < 1.0


def _moved(T, a, b):
    return set(np.unique(T.atom_res[((a - b).norm(dim=1) > 1e-4).numpy()]).tolist())


def test_rotamer_search_decides_as_one_zone_at_a_time(case, monkeypatch):
    E, x, L, T = case["E"], case["x"], case["L"], case["T"]
    out = {}
    for flag in (False, True):
        monkeypatch.setattr(mr, "ZONE_BATCH", flag)
        out[flag] = mr.rotamer_search(E, x, L, w_map=20.0, margin=0.05, top_k=2, relax_iters=8)
    (y0, s0), (y1, s1) = out[False], out[True]
    assert s0 == s1 and s0["moved"] > 0
    assert _moved(T, y0, x) == _moved(T, y1, x)
    assert float((y0 - y1).norm(dim=1).max()) < 0.1


def test_peptide_flips_decide_as_one_zone_at_a_time(case, monkeypatch):
    """A model with peptides turned: both paths turn the same ones back (neighbouring peptides share a residue, so the
    second is scored again from what the first left)."""
    E, L, T = case["E"], case["L"], case["T"]
    x = torch.as_tensor(T.x0).clone()
    om = np.asarray(T.omega).reshape(-1, 4)
    turned = 0
    for ca_i, c_i, n_j, ca_j in om[2:14:3]:
        ri = int(T.atom_res[c_i])
        o_i = T.res_atoms[ri].get("O")
        if o_i is None or T.res_name[int(T.atom_res[n_j])] == "PRO":
            continue
        sel = torch.as_tensor([int(c_i), int(o_i), int(n_j)])
        u = torch.nn.functional.normalize(x[ca_j] - x[ca_i], dim=0)
        x[sel] = mr._rot(x[sel], x[ca_i], u, torch.full((3,), np.pi))
        turned += 1
    assert turned >= 3
    out = {}
    for flag in (False, True):
        monkeypatch.setattr(mr, "ZONE_BATCH", flag)
        out[flag] = mr.peptide_flips(E, x, L, 20.0, select="all")
    (y0, s0), (y1, s1) = out[False], out[True]
    assert s0["flipped"] >= 2 and s0 == s1
    assert float((y0 - y1).norm(dim=1).max()) < 0.1


def test_a_move_reaching_a_later_zone_has_it_scored_again(case, monkeypatch):
    """Jobs are decided in order against the model as the earlier ones left it: after an accepted move, the later jobs
    whose zone it enters are scored again (their candidates made again from the coordinates), the others are not."""
    E, x, L, T = case["E"], case["x"], case["L"], case["T"]
    X = x.clone()
    jobs = case["jobs"]
    c = np.stack([case["xn"][s].mean(0) for s, _ in jobs])
    d = np.sqrt(((c[0] - c) ** 2).sum(1))
    near, far = int(np.argsort(d)[1]), int(np.argmax(d))
    assert d[near] < 7.0 < d[far] - 12.0
    order = [0, far, near]
    made, scored = [], []

    def job(k):
        def make(Xn):
            made.append(k)
            return jobs[k][0], torch.cat([Xn[torch.as_tensor(jobs[k][0])][None], jobs[k][1][1:]])
        return make
    many = mr._Many(E, L, 20.0, 0)
    real = many._score

    def score(Xn, js, tree, data):
        scored.append(len(js))
        return real(Xn, js, tree, data)
    monkeypatch.setattr(many, "_score", score)
    took = []

    def decide(k, es, qs, dens):
        took.append(k)
        return qs[1] if k == 0 else None                    # (the first job moves, whatever its energy)
    assert many.run(X, [job(k) for k in order], decide) == 1
    assert took == [0, 1, 2] and scored == [3, 1] and made == [0, far, near, near]
    assert not torch.equal(X, x)


def test_many_cuts_of_a_level_are_its_cuts(case):
    L, x = case["L"], case["x"]
    lo = np.stack([x[k:k + 8].min(0).values.numpy() - 4 for k in (0, 50, 200)] + [L.lo_a - 40.0])    # (the last: outside the level)
    hi = np.stack([x[k:k + 8].max(0).values.numpy() + 4 for k in (0, 50, 200)] + [L.lo_a - 30.0])
    buf, offs, o, size = L.local_many(lo, hi)
    for j in range(len(lo)):
        c = L.local(lo[j], hi[j], CPU)
        assert torch.equal(buf[offs[j]:offs[j + 1]], c.V.reshape(-1))
        assert torch.equal(o[j], c.o) and torch.equal(size[j], c.size)


def test_zones_read_their_cut_of_the_level_as_the_whole_level(case, monkeypatch):
    """A level on a GPU is read through one cut per zone (MapLevel.local_many); the same path on the CPU gives the
    whole level's energies and relaxed poses."""
    E, x, L, jobs = case["E"], case["x"], case["L"], case["jobs"]
    for iters, tol_e, tol_x, tol_d in ((0, 2e-3, 0.0, 1e-5), (8, 1.0, 0.1, 0.05)):      # (relaxed: float rounding grows along the path -
        monkeypatch.setattr(zb, "CUT_ON_CPU", False)                 # the map's gradient jumps at voxel faces -, and the eighth
                                                                     # iteration is not a minimum)
        ref = zb.score_many(E, x, L, jobs, 20.0, iters, case["tree"])
        monkeypatch.setattr(zb, "CUT_ON_CPU", True)
        got = zb.score_many(E, x, L, jobs, 20.0, iters, case["tree"])
        for (e0, q0, d0), (e1, q1, d1) in zip(ref, got):
            assert np.allclose(e0, e1, atol=tol_e) and float((q0 - q1).abs().max()) <= tol_x and np.allclose(d0, d1, atol=tol_d)


def test_a_model_without_backbone_torsions_is_searched(monkeypatch):
    """One residue alone has no phi / psi rows (an empty table): the index of rows by atom is made of it all the same,
    and the search decides as one zone at a time. The editor's Continue refines such a piece."""
    from celeris.modelfit import lowpass
    m0 = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    long = [r for r in np.unique(m0.resseq) if (m0.resseq == r).sum() >= 8]
    m = mv.subset(m0, np.nonzero(m0.resseq == long[0])[0])
    n, apix = 32, 1.0
    o = m.xyz.mean(0) - n // 2 * apix
    v = lowpass(mv.model_map(m, n, apix, o), apix, 3.0).cpu().numpy()
    T = rs.build(m)
    assert len(T.phi) == 0
    zb.ZoneIndex(T)                                     # (failed: cannot reshape array of size 0)
    E = mr.Energy(T, CPU)
    x = torch.as_tensor(T.x0)
    L = mr.MapLevel(v, apix, o, 3.0, x, CPU)
    out = []
    for on in (True, False):
        monkeypatch.setattr(mr, "ZONE_BATCH", on)
        y, st = mr.rotamer_search(E, x, L, w_map=20.0, top_k=2, rebuild=True)
        out.append((y.numpy(), st["moved"]))
    assert out[0][1] == out[1][1]
    assert np.abs(out[0][0] - out[1][0]).max() < 0.1
