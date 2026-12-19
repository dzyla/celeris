# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""refine_particles' EXPERIMENTAL local-grid and soft-insertion options: (1) pose_fine subdivides the local grid inside the same bounds, pose_window widens it at the same spacing;
(2) soft_mass 1 with every hypothesis kept gives the same E-step (noise spectrum, contrast scales) as marginalize over
the whole grid, and nearly the same map; (3) the soft back-projection is the weighted insertion of the kept support,
the shifts of one rotation summed into one image; (4) soft_final leaves the hard iterations as they were and adds
soft ones at the end, whose support the final reconstruction inserts. CPU, ~1 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_soft_insert.py
"""
import pytest
import torch

from celeris import abinitio as ab
from celeris.engine import TWO_PI, ctf_2d, freqs
from test_noise_start import B, BOX_A, QUIET, _Loaded, _simulate

N = 120


def _data(seed=9):
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=seed)
    t0 = 1.1 * (torch.rand(N, 2, generator=torch.Generator().manual_seed(2)) - 0.5) * 3.0
    return _Loaded(x, ctf_p, optics), A, v, t0


def _grids(**kw):
    clf, A, v, t0 = _data()
    got = []
    old = ab.TRACE
    ab.TRACE = lambda ev, d: got.append(d["grid"]) if ev == "local" and d.get("grid") is not None else None
    try:
        ab.refine_particles(clf, torch.arange(N), A.clone(), t0, [v], n_iter=1, res_start=12.0, step_start=3.0,
                            step_min=1.5, rescue_frac=0.0, subpixel=False, **kw, **QUIET)
    finally:
        ab.TRACE = old
    return got[0]


def test_fine_grid_keeps_the_bounds_and_window_widens_them():
    g1, g2, gw = _grids(), _grids(pose_fine=2), _grids(pose_window=2.0)
    ext = lambda g: (float(g["Cg"].abs().max()) * g["step"] / g["fine"], float(g["sg"].abs().max()))
    assert g1["ll"].shape[1:] == (27, 9) and g2["ll"].shape[1:] == (125, 25) and gw["ll"].shape[1:] == (125, 25)
    e1, e2, ew = ext(g1), ext(g2), ext(gw)
    assert abs(e1[0] - e2[0]) < 1e-6 and abs(e1[1] - e2[1]) < 1e-5            # same bounds, half the spacing
    assert abs(ew[0] - 2 * e1[0]) < 1e-6 and abs(ew[1] - 2 * e1[1]) < 1e-5    # twice the bounds, same spacing
    sp = lambda g: float(torch.unique(g["sg"][:, 0]).diff().min())
    assert abs(sp(g2) - sp(g1) / 2) < 1e-5 and abs(sp(gw) - sp(g1)) < 1e-5


def _run(monkeypatch, n_iter=1, **kw):
    clf, A, v, t0 = _data()
    inserted = []
    ins = ab.Volume.insert

    def rec(self, x_, w_, A_, kmax, ops=None, **kw):
        inserted.append((x_.detach().clone(), w_.detach().clone(), A_.detach().clone()))
        return ins(self, x_, w_, A_, kmax, ops, **kw)

    monkeypatch.setattr(ab.Volume, "insert", rec)
    try:
        maps, *_ = ab.refine_particles(clf, torch.arange(N), A.clone(), t0, [v], n_iter=n_iter, res_start=12.0,
                                       step_start=3.0, step_min=1.5, rescue_frac=0.0, subpixel=False, **kw, **QUIET)
    finally:
        monkeypatch.undo()
    r = ab.refine_particles
    return clf, maps, inserted, r.last_sigma2.clone(), r.last_scale.clone(), r.last_soft, r.last_history


def test_soft_all_points_is_marginalisation_over_the_grid(monkeypatch):
    _, m_s, _, s2_s, sc_s, sup, hist = _run(monkeypatch, soft_mass=1.0, soft_max=243, particle_scale=True)
    _, m_m, _, s2_m, sc_m, _, _ = _run(monkeypatch, marginalize=243, particle_scale=True)
    assert sup is not None and sup["j"].shape == (N, 243)
    assert hist[-1]["soft"]["kept_mass"][0] > 0.999
    g = s2_s > 0
    assert torch.allclose(s2_s[g], s2_m[g], rtol=2e-4), float(((s2_s - s2_m).abs() / s2_m.abs().clamp_min(1e-12))[g].max())
    assert torch.allclose(sc_s, sc_m, rtol=2e-4, atol=1e-6)
    # marginalize leaves out points under 1e-3; the map differs by that mass only
    a, b = m_s.flatten().double(), m_m.flatten().double()
    cc = float((a - a.mean()) @ (b - b.mean()) / ((a - a.mean()).norm() * (b - b.mean()).norm()))
    assert cc > 0.999, cc


def test_soft_backprojection_is_the_weighted_support(monkeypatch):
    clf, _, inserted, _, scale, sup, hist = _run(monkeypatch, soft_mass=0.99, soft_max=64, particle_scale=True)
    assert hist[-1]["soft"]["points"][1] > 1
    fy, fx = freqs(B, "cpu")
    ph = TWO_PI / BOX_A
    X = clf._fetch(torch.arange(N), "cpu", B)
    C = ctf_2d(clf.ctf_p, clf.optics, fy, fx, BOX_A)
    Sh = len(sup["sg"])
    rows = [(x_[r], w_[r], A_[r]) for x_, w_, A_ in inserted for r in range(len(A_))]
    # every (particle, rotation) with weight is one row; the rows' weights add to each particle's kept weight (1)
    want = {(p, int(j) // Sh) for p in range(N) for j, w in zip(sup["j"][p], sup["w"][p]) if w > 0}
    assert len(rows) == len(want), (len(rows), len(want))
    tot = torch.zeros(N)
    for x_r, w_r, A_r in rows:
        hit = None
        for p, jr in want:
            if (sup["Rc"][jr] @ sup["A0"][p] - A_r).abs().max() < 1e-5:
                ks = [k for k in range(sup["j"].shape[1]) if int(sup["j"][p, k]) // Sh == jr and sup["w"][p, k] > 0]
                g = torch.zeros(Sh)
                for k in ks:
                    g[int(sup["j"][p, k]) % Sh] += sup["w"][p, k]
                tk = sup["t0"][p][None] + sup["sg"]                                         # (Sh, 2)
                e = (g[:, None, None] * torch.exp(1j * ph * (fx[None, None, :] * tk[:, 0, None, None]
                                                            + fy[None, :, None] * tk[:, 1, None, None]))).sum(0)
                if torch.allclose(x_r, X[p] * C[p] * e * scale[p], atol=1e-5 * float(x_r.abs().max()) + 1e-7):
                    hit = (p, float(g.sum()))
                    assert torch.allclose(w_r, C[p] ** 2 * float(g.sum()) * scale[p] ** 2, rtol=1e-4, atol=1e-8)
                    break
        assert hit is not None
        tot[hit[0]] += hit[1]
    assert torch.allclose(tot, torch.ones(N), atol=1e-4)


def test_soft_final_adds_soft_iterations_after_the_hard_ones(monkeypatch):
    _, m_h, ins_h, _, _, sup_h, hist_h = _run(monkeypatch, n_iter=2)
    assert sup_h is None and ab.refine_particles.last_soft_final is None
    clf, m_s, ins_s, _, _, sup, hist = _run(monkeypatch, n_iter=2, soft_final=1)
    info = ab.refine_particles.last_soft_final
    assert info is not None and info["after_iteration"] == 2 and info["iterations"] == 1
    assert info["mass"] == ab.SOFT_FINAL_MASS
    # the hard iterations as without soft_final, then one soft E-step at the last step
    assert len(hist_h) == 2 and len(hist) == 3
    for a, b in zip(hist_h, hist[:2]):
        assert "soft" not in b and "soft_final" not in b
        assert (a["change_deg"], a["shift_change_a"], a["step"]) == (b["change_deg"], b["shift_change_a"], b["step"])
    assert hist[2]["soft_final"] and hist[2]["soft"]["points"][1] > 1 and hist[2]["step"] == info["step_deg"]
    # the last back-projection inserted the soft support: one row per (particle, rotation) with weight
    Sh = len(sup["sg"])
    rows = sum(len({int(j) // Sh for j, w in zip(sup["j"][p], sup["w"][p]) if w > 0}) for p in range(N))
    assert rows > N
    n_h, n_s = (sum(len(A_) for _, _, A_ in ins) for ins in (ins_h, ins_s))
    assert n_h == 2 * N and n_s == 2 * N + rows, (n_h, n_s, rows)    # back-projections at it 1, 2 (+ 3: soft)
    assert not torch.allclose(m_h, m_s)


def test_soft_final_from_the_last_hard_pass(monkeypatch):
    """SOFT_FROM_LAST: the last hard pass (the second at the finest step) keeps the soft support, the last
    reconstruction is made from it and no soft iteration follows; the map is the soft iteration's to within the
    poses' last move."""
    monkeypatch.setattr(ab, "SOFT_FROM_LAST", False)
    _, m_o, ins_o, _, _, sup_o, hist_o = _run(monkeypatch, n_iter=4, soft_final=1)
    info_o = ab.refine_particles.last_soft_final
    monkeypatch.setattr(ab, "SOFT_FROM_LAST", True)
    _, m_n, ins_n, _, _, sup_n, hist_n = _run(monkeypatch, n_iter=4, soft_final=1)
    info_n = ab.refine_particles.last_soft_final
    assert "from_last_pass" not in info_o and len(hist_o) == 5 and hist_o[4]["soft_final"]
    assert info_n["from_last_pass"] and info_n["after_iteration"] == 3 and info_n["iterations"] == 1
    assert len(hist_n) == 4 and hist_n[3]["soft_final"] and "soft" in hist_n[3]
    assert info_n["step_deg"] == info_o["step_deg"] == hist_n[3]["step"] == hist_n[2]["step"]
    # the hard passes before it as without the option
    for a, b in zip(hist_o[:3], hist_n[:3]):
        assert (a["change_deg"], a["shift_change_a"], a["step"]) == (b["change_deg"], b["shift_change_a"], b["step"])
    # one back-projection less (the hard one before the soft iteration), the soft one from the last pass's support
    Sh = len(sup_n["sg"])
    rows = sum(len({int(j) // Sh for j, w in zip(sup_n["j"][p], sup_n["w"][p]) if w > 0}) for p in range(N))
    n_o, n_n = (sum(len(A_) for _, _, A_ in ins) for ins in (ins_o, ins_n))
    assert n_n == 3 * N + rows and n_o > n_n
    a, b = m_o.flatten().double(), m_n.flatten().double()
    cc = float((a - a.mean()) @ (b - b.mean()) / ((a - a.mean()).norm() * (b - b.mean()).norm()))
    assert cc > 0.995, cc


def test_soft_final_after_convergence_replaces_marginalisation():
    clf, A, v, t0 = _data()
    logs = []
    ab.refine_particles(clf, torch.arange(N), A.clone(), t0, [v], n_iter=8, res_start=12.0, step_start=3.0,
                        step_min=1.5, rescue_frac=0.0, subpixel=False, marginalize=4, soft_final=1, log=logs.append)
    info, hist = ab.refine_particles.last_soft_final, ab.refine_particles.last_history
    k = info["after_iteration"]
    assert any("poses converged" in l for l in logs) and k < 8 and info["iterations"] == 1
    assert len(hist) == k + 1 and info["step_deg"] == 1.5
    assert all("marginalization" in h and "soft" not in h for h in hist[:k])
    assert "soft" in hist[k] and "marginalization" not in hist[k] and hist[k]["step"] == 1.5
    assert ab.refine_particles.last_support is None and ab.refine_particles.last_soft is not None


def test_soft_support_is_stable_under_large_common_score_offsets():
    logits = torch.tensor([[0.0, -1.0, -2.0, -3.0], [3.0, 2.0, 1.0, 0.0]])
    for mass, cap in ((0.9, 4), (1.0, 4), (0.99, 2)):
        def select(x):
            return ab._soft_pose_support(x, x.softmax(1), mass, cap)
        base = select(logits)
        shifted = select(logits + 1e6)
        for a, b in zip(base, shifted):
            assert torch.equal(a, b)
        j, w, kept, mask = base
        assert torch.allclose(w.sum(1), torch.ones(2))
        assert torch.equal(w > 0, mask)
        raw = logits.softmax(1).gather(1, j)
        assert torch.allclose((raw * mask).sum(1), kept)
        if cap == 4:
            assert (kept >= mass - 1e-7).all()
            last = raw.gather(1, (mask.sum(1) - 1)[:, None])[:, 0]
            assert (kept - last < mass).all()


@pytest.mark.parametrize("kernel_failure", [False, True])
def test_gpu_soft_refinement_matches_projection_path(monkeypatch, kernel_failure):
    """Exercise both new kernels in a full E-step and final reconstruction, against the stored-projection path."""
    from celeris import gpu, splat
    dev = gpu.default()
    if not gpu.is_gpu(dev) or torch.device(dev).type != "cuda" or not splat.enabled(torch.zeros(1, device=dev), score=True):
        pytest.skip("requires fused GPU scoring")
    clf, A, v, t0 = _data()
    clf.dev, clf.devs = dev, [dev]
    clf.X = clf.X.to(dev)
    calls = []
    original = ab.Volume.soft_moments

    def moments(self, *args):
        calls.append(True)
        if kernel_failure:
            raise RuntimeError("injected moments compilation failure")
        return original(self, *args)

    monkeypatch.setattr(ab.Volume, "soft_moments", moments)
    monkeypatch.setattr(splat, "_STATE", dict(splat._STATE))

    def run(fused):
        monkeypatch.setenv("CELERIS_SPLAT_SCORE", "1" if fused else "0")
        monkeypatch.setenv("CELERIS_SPLAT_SCATTER", "1" if fused else "0")
        out = ab.refine_particles(clf, torch.arange(N), A.clone(), t0, [v.clone()], n_iter=1, res_start=12.0,
                                  step_start=3.0, step_min=1.5, rescue_frac=0, subpixel=True, soft_mass=1.0,
                                  particle_scale=True, batch=40, **QUIET)
        return out[0].clone(), ab.refine_particles.last_sigma2.clone(), ab.refine_particles.last_scale.clone()
    plain = run(False)
    fused = run(True)
    assert calls and splat._STATE["ok"] == (not kernel_failure), splat._STATE
    if kernel_failure:
        assert len(calls) == 1  # subsequent batches use the fallback without attempting the broken kernel again
    for a, b in zip(plain, fused):
        assert (a - b).abs().max() / a.abs().max() < 2e-4


def test_insertion_choice_sets_the_detailed_values_unless_one_was_changed():
    """Refine3D `insertion`: one form choice over soft_final / marginalize / soft_mass; a detailed value changed from its
    default wins; an unknown choice is refused at make."""
    from celeris import jobs
    S = jobs.Refine3DSettings
    assert jobs.insertion_value(S(), "soft_final") == 1 and jobs.insertion_value(S(), "marginalize") == 0   # "final" default
    assert jobs.insertion_value(S(insertion="best"), "soft_final") == 0
    assert jobs.insertion_value(S(insertion="final"), "soft_final") == 1
    assert jobs.insertion_value(S(insertion="final", soft_final=2), "soft_final") == 2
    assert jobs.insertion_value(S(insertion="top4"), "marginalize") == 4
    assert jobs.insertion_value(S(insertion="every"), "soft_mass") == 0.99
    assert jobs.insertion_value(S(insertion="every"), "soft_final") == 0
    import pytest
    with pytest.raises(ValueError, match="insertion"):
        jobs.check_refine3d(S(insertion="soft"))
    from celeris.subtract import LocalRefineSettings as L                   # LocalRefine: the same choice
    assert jobs.insertion_value(L(), "soft_final") == 0
    assert jobs.insertion_value(L(insertion="final"), "soft_final") == 1
    assert jobs.insertion_value(L(insertion="top4"), "marginalize") == 4
    assert jobs.insertion_value(L(insertion="final", marginalize=2), "marginalize") == 2
