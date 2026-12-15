# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""fastsearch.beam_search (Refine3D global_method "beam"): on images made from the reference at known poses, the
beam search (screen at a coarse band, the best candidates refined coarse to fine) returns the exhaustive search's best
pose, and both find the true one. Runs on the CPU (the levels' torch scoring path) in a few seconds."""
from types import SimpleNamespace

import torch

from celeris import abinitio as ab, fastsearch as fs
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs


def _blobs(b, g):
    z, y, x = torch.meshgrid(*(torch.arange(b, dtype=torch.float32) - b // 2,) * 3, indexing="ij")
    vol = torch.zeros(b, b, b)
    for _ in range(9):                       # an asymmetric cluster of Gaussian blobs (no self-similar views)
        c = (torch.rand(3, generator=g) - 0.5) * b * 0.45
        s = 1.2 + 1.5 * float(torch.rand(1, generator=g))
        vol += float(0.5 + torch.rand(1, generator=g)) * torch.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * s * s))
    return vol


def _case(n=24, b=24, apix=4.0, noise=0.02, seed=5):
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(seed)
    vol = _blobs(b, g)
    refs = []
    for _ in range(2):
        v = ab.Volume(b, dev)
        v.set_real(vol)
        refs.append(v.projection_layout())
    ang = torch.rand(n, 3, generator=g) * torch.tensor([360., 180., 360.])
    A_true = ab.euler_to_matrix(*ang.T)
    box_a = b * apix
    ctf = torch.zeros(n, 6)
    ctf[:, 0] = torch.linspace(10000., 20000., n)
    ctf[:, 1] = ctf[:, 0] + 300
    ctf[:, 5] = 1.
    optics = Optics(300., 2.7, .1)
    fy, fx = freqs(b, dev)
    keep = torch.ones(b, b // 2 + 1, dtype=torch.bool)
    P = refs[0].project(A_true, keep).reshape(n, b, b // 2 + 1)
    c = ctf_2d(ctf, optics, fy, fx, box_a)
    x = c * P + noise * float(P.abs().mean()) * torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, generator=g)
    clf = SimpleNamespace(dev=dev, devs=[dev], bmax=b, box_a=box_a, ctf_p=ctf, optics=optics,
                          _fetch_align=lambda idx, d, box: x[idx].to(d))
    return clf, refs, A_true, torch.arange(n) % 2


def _angle(Aa, Ab):
    c = ((Aa.transpose(1, 2) @ Ab).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def test_beam_search_returns_the_exhaustive_argmax():
    clf, refs, A_true, half = _case()
    n = len(A_true)
    idx = torch.arange(n)
    A0 = torch.eye(3).expand(n, 3, 3).clone()                     # the start pose carries nothing (identity)
    t0 = torch.zeros(n, 2)
    common = dict(clf=clf, idx=idx, A=A0, t=t0, refs=refs, half=half, res_a=10.0, step_deg=10.0, log=lambda *a: None)
    Ae, lle, _, te = fs.beam_search(**common, exhaustive=True)
    opts = fs.BeamOptions(screen_res_a=20.0, level_res_a=(14.0,), keep=(8, 4), polish_keep=(4, 2, 1),
                          final_step_deg=1.5)
    Ab, llb, _, tb = fs.beam_search(**common, opts=opts)
    d_ex = _angle(Ae, A_true)
    assert float(d_ex.max()) < 4.0, d_ex                         # the exhaustive search finds the true poses
    d = _angle(Ab, Ae)
    assert float(d.max()) < 2.0, d                               # the beam search returns the same pose
    assert float((llb - lle).abs().max()) < 0.05 * float(lle.abs().max()) + 1e-3
    assert float((tb - te).norm(dim=1).max()) < 1.0              # and the same shift (A)


def test_low_band_weight_changes_the_objective_not_the_answer_here():
    """The deciding objective with the band coarser than 10 A weighted 0.25 (BeamOptions.low_weight): on clean
    synthetic images the same true poses; the returned scores are that objective's (lower than the likelihood's)."""
    clf, refs, A_true, half = _case(n=12, seed=7)
    n = len(A_true)
    common = dict(clf=clf, idx=torch.arange(n), A=torch.eye(3).expand(n, 3, 3).clone(), t=torch.zeros(n, 2), refs=refs,
                  half=half, res_a=8.0, step_deg=10.0, log=lambda *a: None)
    base = dict(screen_res_a=20.0, level_res_a=(12.0,), keep=(8, 4), polish_keep=(4, 2, 1), final_step_deg=1.5)
    A1, ll1, _, _ = fs.beam_search(**common, opts=fs.BeamOptions(**base))
    A2, ll2, _, _ = fs.beam_search(**common, opts=fs.BeamOptions(**base, low_weight=0.25))
    assert float(_angle(A1, A_true).max()) < 4.0
    assert float(_angle(A2, A_true).max()) < 4.0
    assert bool((ll2 < ll1).all())


def test_current_pose_is_not_a_candidate_by_default():
    """keep_current off (default): a start pose that is the true pose gives the same answer as a start that carries
    nothing - the candidates come from the whole grid only."""
    clf, refs, A_true, half = _case(n=10, seed=9)
    n = len(A_true)
    opts = fs.BeamOptions(screen_res_a=20.0, level_res_a=(14.0,), keep=(8, 4), polish_keep=(4, 2, 1),
                          final_step_deg=1.5)
    kw = dict(clf=clf, idx=torch.arange(n), t=torch.zeros(n, 2), refs=refs, half=half, res_a=10.0, step_deg=10.0,
              log=lambda *a: None, opts=opts)
    Aa, lla, _, _ = fs.beam_search(A=A_true.clone(), **kw)
    Ab, llb, _, _ = fs.beam_search(A=torch.eye(3).expand(n, 3, 3).clone(), **kw)
    assert torch.allclose(Aa, Ab, atol=1e-5)
    assert torch.allclose(lla, llb, rtol=1e-5, atol=1e-4)


def test_smaller_neighbourhoods_and_fewer_survivors_find_the_same_poses():
    """BeamOptions level_children (7 / 15 poses per survivor instead of 27) and topk_factor: cheaper levels return the
    default search's best pose on this easy case, and the neighbourhoods are what they say."""
    R7, R15, R27 = fs._neighbours(2.0, 7), fs._neighbours(2.0, 15), fs._neighbours(2.0, 27)
    assert R7.shape == (7, 3, 3) and R15.shape == (15, 3, 3) and R27.shape == (27, 3, 3)
    eye = torch.eye(3)
    assert torch.allclose(R7[0], eye, atol=1e-6) and torch.allclose(R15[0], eye, atol=1e-6)
    ang7 = _angle(R7[1:], eye.expand(6, 3, 3))
    assert torch.allclose(ang7, torch.full((6,), 2.0), atol=1e-3)            # the six neighbours along the axes
    for R in (R7, R15):                                                     # every pose is one of the 27
        d = torch.stack([_angle(R, R27[j].expand(len(R), 3, 3)) for j in range(27)], 1).min(1).values
        assert float(d.max()) < 0.05
    clf, refs, A_true, half = _case()
    n = len(A_true)
    common = dict(clf=clf, idx=torch.arange(n), A=torch.eye(3).expand(n, 3, 3).clone(), t=torch.zeros(n, 2), refs=refs,
                  half=half, res_a=10.0, step_deg=10.0, log=lambda *a: None)
    base = dict(screen_res_a=20.0, level_res_a=(14.0,), keep=(16, 8), final_step_deg=1.5)
    A0, ll0, _, _ = fs.beam_search(**common, opts=fs.BeamOptions(**base))
    for o in (dict(level_children=(27, 15)), dict(level_children=(27, 7)), dict(children=15)):
        A1, ll1, _, _ = fs.beam_search(**common, opts=fs.BeamOptions(**base, **o))
        assert float((_angle(A1, A0) < 3.0).float().mean()) >= 0.9
        assert float(_angle(A1, A_true).median()) < 2.5
    # topk: fewer survivors carried between the levels still return topk distinct poses, the best one the same
    Ak, llk, _, tk = fs.beam_search(**common, opts=fs.BeamOptions(**base), topk=3, top_min_deg=8.0)
    Af, llf, _, tf = fs.beam_search(**common, opts=fs.BeamOptions(**base, topk_factor=1.0), topk=3, top_min_deg=8.0)
    assert Af.shape == (n, 3, 3, 3) and bool((llf[:, :-1] >= llf[:, 1:]).all())
    assert float((_angle(Af[:, 0], Ak[:, 0]) < 3.0).float().mean()) >= 0.9


def _score_rows_elementwise(vol, A, keep, rows, q, c2, ex, ey):
    """The levels' torch scoring as it was before the GEMM form: the whole (R, J, F) product per shift."""
    R, J = A.shape[:2]
    P = vol.project(A.reshape(-1, 3, 3), keep).reshape(R, J, -1)
    qq, cc = q[rows], c2[rows]
    pw = ((P.real ** 2 + P.imag ** 2) * cc[:, None]).sum(-1)
    z = P * qq[:, None]
    out = []
    for ay in (-1, 0, 1):
        ey_ = ey if ay == 1 else (ey.conj() if ay == -1 else torch.ones_like(ey))
        for ax in (-1, 0, 1):
            ex_ = ex if ax == 1 else (ex.conj() if ax == -1 else torch.ones_like(ex))
            out.append((z * (ey_ * ex_)).real.sum(-1))
    return torch.stack(out, -1), pw


def test_score_rows_blocks_give_the_unblocked_reduction():
    """fastsearch._score_rows without the fused kernel (ROCm by default, the CPU): its projections made and reduced in
    blocks of rows within a byte budget give the cross terms and powers of one block (to float32 summation order), and
    those of the old elementwise product per shift to float32 rounding."""
    clf, refs, _, _ = _case(n=4, b=24)
    g = torch.Generator().manual_seed(3)
    vol, b = refs[0], 24
    fy, fx = freqs(b, torch.device("cpu"))
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    keep, flat = fs._band_keep(vol, kr, 9.0)
    F = len(flat)
    R, J = 7, 27
    ang = torch.rand(R * J, 3, generator=g) * torch.tensor([360., 180., 360.])
    A = ab.euler_to_matrix(*ang.T).reshape(R, J, 3, 3)
    q = torch.randn(R + 3, F, dtype=torch.complex64, generator=g)
    c2 = torch.rand(R + 3, F, generator=g)
    rows = torch.tensor([9, 0, 4, 4, 2, 7, 1])                   # any rows of q, c2, repeats allowed
    kxr = fx[None, :].expand_as(kr).reshape(-1)[flat]
    kyr = fy[:, None].expand_as(kr).reshape(-1)[flat]
    ph = TWO_PI / (b * 4.0)
    ex, ey = torch.exp(-1j * ph * 1.5 * kxr), torch.exp(-1j * ph * 1.5 * kyr)
    one = fs.score_row_bytes(J, F)
    c_all, p_all = fs._score_rows(vol, A, keep, rows, q, c2, ex, ey, budget=10 * R * one)
    for rc in (1, 2, 3):
        assert fs.score_rows_chunk(rc * one + one // 2, J, F) == rc
        c_b, p_b = fs._score_rows(vol, A, keep, rows, q, c2, ex, ey, budget=rc * one + one // 2)
        # (the same GEMMs per row: equal up to the BLAS's float32 summation order for another batch count)
        assert torch.allclose(c_b, c_all, rtol=1e-6, atol=1e-6 * float(c_all.abs().max()))
        assert torch.allclose(p_b, p_all, rtol=1e-6, atol=1e-6 * float(p_all.abs().max()))
    c_e, p_e = _score_rows_elementwise(vol, A, keep, rows, q, c2, ex, ey)
    assert c_all.shape == c_e.shape == (R, J, 9) and p_all.shape == p_e.shape == (R, J)
    assert torch.allclose(c_all, c_e, rtol=1e-4, atol=1e-4 * float(c_e.abs().max()))
    assert torch.allclose(p_all, p_e, rtol=1e-4, atol=1e-5 * float(p_e.abs().max()))
    # double q / c2 / shift phases (a float64 sigma2): computed in the projections' float32, as the fused kernel does
    c_d, p_d = fs._score_rows(vol, A, keep, rows, q.to(torch.complex128), c2.double(), ex.to(torch.complex128),
                              ey.to(torch.complex128), budget=2 * one)
    assert c_d.dtype == p_d.dtype == torch.float32
    assert torch.allclose(c_d, c_all, rtol=1e-5, atol=1e-5 * float(c_all.abs().max()))
    assert torch.allclose(p_d, p_all, rtol=1e-5, atol=1e-5 * float(p_all.abs().max()))
    assert fs.score_rows_chunk(0, J, F) == 1                    # never fewer than one row
    s9 = fs.shift_grid9(ex, ey)                                 # splat.score's layout: s = (ay + 1) 3 + ax + 1
    assert torch.allclose(s9[(1 + 1) * 3 + 0 + 1], ey) and torch.allclose(s9[1 * 3 + 0], ex.conj())


def test_beam_search_levels_stay_within_a_small_budget(monkeypatch):
    """With little free memory (fastsearch._free mocked) every block of the levels' torch scoring holds at most the
    planned share of it (SCORE_ROWS_SHARE), the blocks are smaller than a level's rows, and the search returns what
    it returns with ample memory."""
    clf, refs, A_true, half = _case(n=12, seed=11)
    n = len(A_true)
    opts = fs.BeamOptions(screen_res_a=20.0, level_res_a=(14.0,), keep=(8, 4), polish_keep=(4, 2, 1),
                          final_step_deg=1.5)
    kw = dict(clf=clf, idx=torch.arange(n), A=torch.eye(3).expand(n, 3, 3).clone(), t=torch.zeros(n, 2), refs=refs,
              half=half, res_a=10.0, step_deg=10.0, log=lambda *a: None, opts=opts)
    seen = []
    real = fs._score_block

    def spy(P, q, c2, E9):
        seen.append(tuple(P.shape))
        return real(P, q, c2, E9)
    monkeypatch.setattr(fs, "_score_block", spy)
    A0, ll0, _, t0 = fs.beam_search(**kw)
    n_ample = len(seen)
    assert seen and max(r for r, _, _ in seen) > 8               # ample memory: a level's rows in one block
    small = 4e6
    monkeypatch.setattr(fs, "_free", lambda dev: small)
    seen.clear()
    A1, ll1, _, t1 = fs.beam_search(**kw)
    budget = fs.SCORE_ROWS_SHARE * small
    assert seen
    for r, J, F in seen:
        assert r * fs.score_row_bytes(J, F) <= budget or r == 1, (r, J, F, budget)
    assert len(seen) > n_ample                                   # the levels' rows split into blocks
    assert torch.allclose(A1, A0, atol=1e-5)                    # the same poses (arccos is too coarse at 0 deg)
    assert torch.allclose(ll1, ll0, rtol=1e-5, atol=1e-4) and torch.allclose(t1, t0, atol=1e-4)


def test_bounded_is_read_as_beam():
    """global_method "bounded" (the beam search's earlier name, in stored jobs, scripts and calls) is coerced to "beam",
    the form shows it as beam, and the job's references follow it."""
    from celeris import citations as cit, uimeta
    from celeris.jobs import Refine3DSettings
    from celeris.jobspec import coerce
    assert coerce(Refine3DSettings, {"global_method": "bounded"})["global_method"] == "beam"
    assert coerce(Refine3DSettings, {"global_method": "beam"})["global_method"] == "beam"
    assert coerce(Refine3DSettings, {"global_method": "grid"})["global_method"] == "grid"
    assert uimeta.TYPES["Refine3D"]["fields"]["global_method"]["means"] == {"bounded": "beam"}
    for m in ("beam", "bounded"):
        assert "galaz_montoya2016" in cit.keys_for("Refine3D", {"global_method": m})
    assert "galaz_montoya2016" not in cit.keys_for("Refine3D", {"global_method": "grid"})
