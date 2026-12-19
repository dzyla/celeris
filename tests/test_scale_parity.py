# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""refine_particles: one scoring model for every route, and pose marginalisation's support kept where it was scored.

particle_scale: the local search scores a_i cross - a_i^2 power / 2 with a fixed a_i per particle; the global search,
its current-pose score, the rescue's search and polishing and the helical scorers must use the same a_i, or their
'better than the current pose' decisions compare two different models. Checked here: (1) a particle's local-search
log-likelihood at its best pose equals score_poses' and global_search's current-pose score of that pose with the scales
(and not without them); (2) every global / rescue scorer call of refine_particles receives the fixed scales of its rows
(None without particle_scale).

marginalize: (3) the support refine_particles keeps (last_support) is the scored one - its shifts are the grid shifts
the hypotheses were scored at, not moved with the best pose's sub-pixel step (CELERIS_MARG_LEGACY=1 shows the old
overshoot); (4) the back-projection is exactly the weighted insertion of that support: every inserted image is
x ctf exp(i ph f.t_k) w_k a at rotation A_k. CPU, ~1-2 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_scale_parity.py
"""
import torch

from celeris import abinitio as ab
from celeris.engine import TWO_PI, ctf_2d, freqs
from test_noise_start import B, BOX_A, QUIET, _Loaded, _simulate

N = 160


def _scaled(n=N, seed=3):
    """Particles with contrast a_i in 0.4 - 2.2 (signal only), the true poses and map."""
    x, ctf_p, optics, A, v, s = _simulate(n=n, signal=1.0, noise=0.8, seed=seed)
    a = 0.4 + 1.8 * torch.rand(n, generator=torch.Generator().manual_seed(seed + 1))
    x = x + (a[:, None, None] - 1) * s
    return _Loaded(x, ctf_p, optics), A, v, a


def _with_trace(fn):
    events = []
    old = ab.TRACE
    ab.TRACE = lambda ev, d: events.append((ev, d)) or fn(ev, d)
    return events, old


def test_local_score_equals_score_poses_and_global_current_pose():
    clf, A, v, _ = _scaled()
    half = torch.arange(N) % 2
    cur = {}
    checked = []

    def on(ev, d):
        if ev == "iteration":
            cur.update(d)
            return
        if ev != "local" or cur.get("scales") is None or cur["it"] < 1:
            return
        lo, hi = d["lo"], d["hi"]
        sc = cur["scales"][lo:hi]
        assert float((sc - 1).abs().max()) > 0.2          # fitted scales, not unit
        res_a = BOX_A / (cur["k_al"] + 1e-4)              # the local search's band: 1 <= k <= k_al
        idx = torch.arange(lo, hi)
        At, tg = d["A"].cpu(), d["t_grid"].cpu()
        refs = cur["refs"][0]
        s2 = cur["sigma2"]
        ll_sp, _ = ab.score_poses(clf, idx, At[:, None], tg, refs, cur["half"][lo:hi], res_a, sigma2=s2, box=cur["b"],
                                  particle_scales=sc)
        _, _, ll_cur = ab.global_search(clf, idx, At, tg, refs, cur["half"][lo:hi], res_a, 60.0, s2, box=cur["b"],
                                        particle_scales=sc, log=lambda *a: None)
        ll_unit, _ = ab.score_poses(clf, idx, At[:, None], tg, refs, cur["half"][lo:hi], res_a, sigma2=s2, box=cur["b"])
        ll = d["ll"].cpu()
        tol = 1e-4 * float(ll.abs().max()) + 1e-3
        assert torch.allclose(ll_sp[:, 0], ll, atol=tol), float((ll_sp[:, 0] - ll).abs().max())
        assert torch.allclose(ll_cur, ll, atol=tol), float((ll_cur - ll).abs().max())
        assert float((ll_unit[:, 0] - ll).abs().max()) > 100 * tol          # unit scale is another model
        checked.append(hi - lo)

    events, old = _with_trace(on)
    try:
        ab.refine_particles(clf, torch.arange(N), A.clone(), torch.zeros(N, 2), [v], n_iter=2, half=half, res_start=15.0,
                            step_start=3.0, step_min=1.5, rescue_frac=0.0, particle_scale=True, **QUIET)
    finally:
        ab.TRACE = old
    assert sum(checked) == N


def _record_scorers(monkeypatch):
    calls = []
    gs, sp = ab.global_search_multi, ab.score_poses_multi

    def g(clf, idx, *a, particle_scales=None, **kw):
        calls.append(("global", torch.as_tensor(idx).clone(), None if particle_scales is None else particle_scales.clone()))
        return gs(clf, idx, *a, particle_scales=particle_scales, **kw)

    def s(clf, idx, *a, particle_scales=None, **kw):
        calls.append(("score", torch.as_tensor(idx).clone(), None if particle_scales is None else particle_scales.clone()))
        return sp(clf, idx, *a, particle_scales=particle_scales, **kw)
    monkeypatch.setattr(ab, "global_search_multi", g)
    monkeypatch.setattr(ab, "score_poses_multi", s)
    return calls


def test_every_global_and_rescue_scorer_gets_the_scales(monkeypatch):
    clf, A, v, _ = _scaled(n=120, seed=5)
    n = 120
    for topk in (1, 3):                    # the rescue's two paths (single best / top-k hypotheses polished)
        for on in (True, False):
            calls = _record_scorers(monkeypatch)
            scales = {}
            events, old = _with_trace(lambda ev, d: scales.update({d["it"]: d["scales"]}) if ev == "iteration" else None)
            try:
                ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=3, res_start=15.0,
                                    step_start=3.0, step_min=1.5, global_at=(3,), global_res=30.0, rescue_frac=0.25,
                                    rescue_at=(3,), rescue_res=30.0, rescue_shift=6.0, rescue_topk=topk,
                                    particle_scale=on, **QUIET)
            finally:
                ab.TRACE = old
                monkeypatch.undo()
            kinds = {c[0] for c in calls}
            assert kinds == {"global", "score"}, kinds              # global search, rescue search and polish ran
            for kind, idx, sc in calls:
                if not on:                                          # unit scale: none, or ones
                    assert sc is None or bool((sc == 1).all())
                    continue
                assert sc is not None, kind
                assert torch.equal(sc.cpu(), scales[2][idx].cpu()), kind     # (iteration 3 = it 2)
            if on:
                assert float((scales[2] - 1).abs().max()) > 0.2


def _support_run(monkeypatch, legacy: bool):
    if legacy:
        monkeypatch.setenv("CELERIS_MARG_LEGACY", "1")
    else:
        monkeypatch.delenv("CELERIS_MARG_LEGACY", raising=False)
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=9)
    clf = _Loaded(x, ctf_p, optics)
    # off the true poses by a fraction of a grid step: the sub-pixel step is non-zero for most particles
    t0 = 1.1 * (torch.rand(N, 2, generator=torch.Generator().manual_seed(2)) - 0.5) * 3.0
    last = {}
    inserted = []
    ins = ab.Volume.insert

    def rec(self, x_, w_, A_, kmax, ops=None, **kw):
        inserted.append((x_.detach().clone(), w_.detach().clone(), A_.detach().clone()))
        return ins(self, x_, w_, A_, kmax, ops, **kw)

    def on(ev, d):
        if ev == "local":
            last[d["lo"]] = d
            inserted.clear()                  # what follows the last E-step is the final back-projection
    monkeypatch.setattr(ab.Volume, "insert", rec)
    events, old = _with_trace(on)
    try:
        ab.refine_particles(clf, torch.arange(N), A.clone(), t0, [v], n_iter=2, res_start=12.0, step_start=3.0,
                            step_min=1.5, rescue_frac=0.0, marginalize=4, subpixel=True, **QUIET)
    finally:
        ab.TRACE = old
        monkeypatch.undo()
    return clf, last, list(inserted), ab.refine_particles.last_support, ab.refine_particles.last_scale


def test_support_is_kept_where_it_was_scored(monkeypatch):
    for legacy in (False, True):
        _, last, _, sup, _ = _support_run(monkeypatch, legacy)
        tk = torch.cat([last[k]["support"]["t"].cpu() for k in sorted(last)])      # scored shifts (n, K, 2)
        Ak = torch.cat([last[k]["support"]["A"].cpu() for k in sorted(last)])
        wk = torch.cat([last[k]["support"]["w"].cpu() for k in sorted(last)])
        moved = torch.cat([(last[k]["t"] - last[k]["t_grid"]).norm(dim=-1).cpu() for k in sorted(last)])
        assert float((moved > 1e-3).float().mean()) > 0.3            # the sub-pixel step moved most best poses
        assert torch.allclose(sup["A"], Ak, atol=1e-5)
        assert torch.allclose(sup["w"], wk, atol=1e-6)
        assert torch.allclose(sup["w"].sum(1), torch.ones(N), atol=1e-5)
        assert bool(((sup["mass"] > 0) & (sup["mass"] <= 1 + 1e-5)).all())
        err = (sup["t"] - tk).norm(dim=-1).max(1).values
        if legacy:      # the legacy bookkeeping: every support point moved by the best pose's sub-pixel step
            assert torch.allclose(err, moved, atol=1e-4)
        else:
            assert float(err.max()) < 1e-4, float(err.max())


def test_backprojection_is_the_weighted_support(monkeypatch):
    clf, last, inserted, sup, scale = _support_run(monkeypatch, legacy=False)
    fy, fx = freqs(B, "cpu")
    ph = TWO_PI / BOX_A
    X = clf._fetch(torch.arange(N), "cpu", B)
    C = ctf_2d(clf.ctf_p, clf.optics, fy, fx, BOX_A)
    rows_A = torch.cat([r[2] for r in inserted])
    rows_x = torch.cat([r[0] for r in inserted])
    rows_w = torch.cat([r[1] for r in inserted])
    want = int((sup["w"] > 1e-3).sum())
    assert len(rows_A) == want, (len(rows_A), want)
    flatA = sup["A"].reshape(-1, 3, 3)
    hit = 0
    for r in range(len(rows_A)):
        cand = torch.nonzero((flatA - rows_A[r]).abs().amax((1, 2)) < 1e-5).squeeze(1)
        ok = False
        for c in cand.tolist():
            j, k = divmod(c, sup["A"].shape[1])
            w = float(sup["w"][j, k]) * float(scale[j])
            t = sup["t"][j, k]
            e = X[j] * C[j] * torch.exp(1j * ph * (fx[None, :] * t[0] + fy[:, None] * t[1])) * w
            if torch.allclose(rows_x[r], e, atol=1e-5 * float(e.abs().max()) + 1e-7) and \
                    torch.allclose(rows_w[r], C[j] ** 2 * w * float(scale[j]), rtol=1e-4, atol=1e-8):
                ok = True
                break
        hit += ok
    assert hit == len(rows_A), (hit, len(rows_A))
