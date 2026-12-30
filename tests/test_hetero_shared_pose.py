# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""refine_particles with several models: one shared pose search per particle (shared_pose), the alignment band rule
as an argument (align_rule) and the early stop (early_stop) - all research arguments, off by default. A synthetic
two-state set (a common body, one state with an extra domain) on the CPU, ~3 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_hetero_shared_pose.py
"""
import pytest
import torch

from celeris import abinitio as ab
from celeris.engine import Optics, ctf_2d, freqs
from test_noise_start import APIX, B, BOX_A, DIAM, QUIET, _blobs, _coloured, _Loaded, _rotations

N = 240


def _two_states():
    """(common body, the body with an extra domain at its side)."""
    v0 = _blobs()
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    extra = torch.zeros(B, B, B)
    for c in ((9.0, 4.0, 0.0), (11.0, -3.0, 4.0), (8.0, 0.0, -6.0), (12.0, 2.0, -2.0)):
        extra += 1.5 * torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * 2.2 ** 2))
    extra = extra * ((x * x + y * y + z * z) < (0.8 * DIAM / 2 / APIX) ** 2).float()
    return v0, v0 + extra


def _data(n=N, noise=0.6, seed=1):
    """n particles, the first half of state 0, the rest of state 1: (clf, true poses, truth, state maps)."""
    maps = _two_states()
    A = _rotations(n, seed=7)
    truth = (torch.arange(n) >= n // 2).long()
    ctf_p = torch.zeros(n, 6)
    d = torch.linspace(9000.0, 20000.0, n)
    ctf_p[:, 0] = ctf_p[:, 1] = d[torch.randperm(n, generator=torch.Generator().manual_seed(seed))]
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(B, "cpu")
    c = ctf_2d(ctf_p, optics, fy, fx, BOX_A)
    s = torch.zeros(n, B, B)
    for k, v in enumerate(maps):
        V = ab.Volume(B, "cpu")
        V.set_real(v)
        rows = truth == k
        s[rows] = torch.fft.irfft2(V.project(A[rows]) * c[rows], s=(B, B), norm="forward")
    s = s / s.std()
    return _Loaded(s + noise * _coloured(n, seed), ctf_p, optics), A, truth, maps


def _inits(maps):
    out = []
    for v in maps:
        V = ab.Volume(B, "cpu")
        V.set_real(v)
        out.append(V)
    return out


def _run(clf, A, z0, maps, **kw):
    n = len(z0)
    A2 = A[:, None].expand(n, 2, 3, 3).contiguous()
    opts = dict(n_iter=3, res_start=12.0, step_start=2.0, step_min=1.0, sym="C1", rescue_frac=0.0, **QUIET)
    opts.update(kw)
    out = ab.refine_particles(clf, torch.arange(n), A2.clone(), torch.zeros(n, 2, 2), _inits(maps), z=z0.clone(), **opts)
    return out, [dict(h_) for h_ in ab.refine_particles.last_history]


@pytest.fixture(scope="module")
def data():
    return _data()


@pytest.fixture(scope="module")
def base(data):
    clf, A, truth, maps = data
    return _run(clf, A, truth, maps)


def _angle(A1, A2):
    return torch.rad2deg(torch.arccos((((A1 * A2).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))


def test_off_by_default_and_the_arguments_named(data, base):
    """Without the arguments nothing of them runs: no shared search in the record, no early stop, and the rule given
    as the module's own ("worst") is the same refinement, bit for bit."""
    clf, A, truth, maps = data
    (m0, A0, t0, z0, *_), h0 = base
    assert all("shared_pose" not in h_ and "early_stop" not in h_ for h_ in h0)
    assert ab.ALIGN_RES_RULE == "worst"
    (m1, A1, t1, z1, *_), h1 = _run(clf, A, truth, maps, shared_pose="", shared_keep=1, align_rule="worst",
                                    early_stop=0.0)
    assert ab.refine_particles.last_early_stop is None and ab.refine_particles.last_shared_pose is None
    assert torch.equal(A0, A1) and torch.equal(t0, t1) and torch.equal(z0, z1)
    assert all(torch.equal(a_, b_) for a_, b_ in zip(m0, m1))


@pytest.mark.parametrize("mode", ["class", "mean"])
def test_shared_pose_is_one_search_per_particle(data, base, mode, monkeypatch):
    """One search per particle: the local search projects the 27 rotations once and each model at the kept one (29
    slices per particle and pass, against 54 with a search per model); the classes stay with the states and the poses
    at the true ones as well as with a search per model."""
    clf, A, truth, maps = data
    (_, A0, _, z0, *_), _ = base
    real, count = ab.Volume.project, [0]

    def project(self, A_, *a, **k):
        count[0] += A_.reshape(-1, 3, 3).shape[0]
        return real(self, A_, *a, **k)
    monkeypatch.setattr(ab.Volume, "project", project)
    (_, A1, t1, z1, *_), h1 = _run(clf, A, truth, maps, shared_pose=mode)
    n_shared, rec = count[0], ab.refine_particles.last_shared_pose
    count[0] = 0
    _run(clf, A, truth, maps)
    assert n_shared < 0.6 * count[0], (n_shared, count[0])
    assert n_shared >= 3 * len(truth) * 29, n_shared
    assert all(h_["shared_pose"] == dict(mode=mode, keep=1) for h_ in h1), h1
    assert len(rec) == len(h1)
    ok0, ok1 = float((z0 == truth).float().mean()), float((z1 == truth).float().mean())
    assert ok1 >= 0.9 and ok1 >= ok0 - 0.03, (ok0, ok1)
    e0, e1 = _angle(A0, A).median(), _angle(A1, A).median()
    # (against the mean of two states that differ by a large domain the poses of both are pulled off by a step or
    # two - 2 deg here against 1 deg; against the particle's own class they stay)
    assert float(e1) <= (float(e0) + 0.5 if mode == "class" else 3.0), (float(e0), float(e1))


def test_shared_pose_class_scores_at_the_search_pose(data):
    """shared_pose class from wrong labels for a share of the particles: they are searched against the wrong model's
    reference and still scored in both at that pose - most return to their state."""
    clf, A, truth, maps = data
    z0 = truth.clone()
    flip = torch.arange(0, len(truth), 5)
    z0[flip] = 1 - z0[flip]
    (_, _, _, z1, *_), _ = _run(clf, A, z0, maps, shared_pose="class", n_iter=2)
    assert float((z1[flip] == truth[flip]).float().mean()) >= 0.8


def test_shared_keep_scores_the_kept_rotations(data):
    """shared_keep > 1: the models are compared over the search's best rotations (log-sum of the posterior); one pose
    for both models, the classes with the states."""
    clf, A, truth, maps = data
    (_, A1, t1, z1, *_), h1 = _run(clf, A, truth, maps, shared_pose="class", shared_keep=4, n_iter=2)
    assert h1[-1]["shared_pose"]["keep"] == 4
    assert float((z1 == truth).float().mean()) >= 0.9


def test_class_diff_with_the_mean_band_and_a_shared_search(data):
    """class_diff + align_rule mean + shared_pose mean run together: the band is never finer than the best model's
    own resolution allows and the classes stay with the states."""
    clf, A, truth, maps = data
    (_, A1, _, z1, *_), h1 = _run(clf, A, truth, maps, shared_pose="mean", class_diff=True, align_rule="mean")
    assert float((z1 == truth).float().mean()) >= 0.9
    (_, _, _, _, _, res_w, _), hw = _run(clf, A, truth, maps, class_diff=True)
    assert all(a_["align_res"] <= b_["align_res"] + 1e-6 for a_, b_ in zip(h1, hw)), (h1, hw)


def test_early_stop_ends_a_settled_refinement(data):
    """At the true poses and classes nothing moves: with early_stop the run ends after the first pass at the finest
    step that shows it; without, every iteration runs."""
    clf, A, truth, maps = data
    _, h0 = _run(clf, A, truth, maps, n_iter=6, shared_pose="class")
    assert len(h0) == 6 and ab.refine_particles.last_early_stop is None
    _, h1 = _run(clf, A, truth, maps, n_iter=6, shared_pose="class", early_stop=0.05)
    stop = ab.refine_particles.last_early_stop
    assert stop is not None and len(h1) == stop < 6 and h1[-1].get("early_stop"), (stop, h1)
    assert h1[-1]["step"] == 1.0 and h1[-1]["switched"] < 0.05


def test_hold_classes_keeps_the_given_classes_for_its_passes(data):
    """hold_classes 1: the first pass searches the poses and changes no class (wrong ones included); the classes are
    decided from the second pass on. Without it the first pass already moves particles."""
    clf, A, truth, maps = data
    z0 = truth.clone()
    flip = torch.arange(0, len(truth), 5)
    z0[flip] = 1 - z0[flip]
    (_, _, _, z1, *_), h1 = _run(clf, A, z0, maps, shared_pose="class", hold_classes=1, n_iter=1)
    assert torch.equal(z1, z0) and h1[0]["switched"] == 0
    (_, _, _, z2, *_), h2 = _run(clf, A, z0, maps, shared_pose="class", hold_classes=1, n_iter=2)
    assert h2[0]["switched"] == 0 and h2[1]["switched"] > 0 and not torch.equal(z2, z0)
    (_, _, _, z3, *_), h3 = _run(clf, A, z0, maps, hold_classes=2, n_iter=2)       # (with a search per model too)
    assert torch.equal(z3, z0)
    with pytest.raises(ValueError, match="hold_classes"):
        ab.refine_particles(clf, torch.arange(len(truth)), A[:, None].expand(-1, 2, 3, 3).contiguous(),
                            torch.zeros(len(truth), 2, 2), _inits(maps), hold_classes=1, n_iter=1, **QUIET)


def test_class_labels0_starts_from_the_classes_own_half_maps(data):
    """class_labels0: the first pass aligns to the given classes' half maps (reconstructed at the given poses: the
    band from their FSC, not res_start), the noise spectrum is measured, and with class_prior the first pass has the
    prior - the shares given or the classes'."""
    clf, A, truth, maps = data
    n = len(truth)
    z0 = truth.clone()
    z0[::9] = 1 - z0[::9]
    kw = dict(n_iter=1, res_start=12.0, step_start=2.0, step_min=1.0, sym="C1", rescue_frac=0.0, **QUIET)
    A2 = A[:, None].expand(n, 2, 3, 3).contiguous()
    out = ab.refine_particles(clf, torch.arange(n), A2.clone(), torch.zeros(n, 2, 2), _inits(maps), class_labels0=z0,
                              class_prior=[0.7, 0.3], **kw)
    h = ab.refine_particles.last_history
    assert h[0]["align_res"] != 12.0 and ab.refine_particles.last_noise_start is not None
    lpi = ab.refine_particles.last_lpi
    assert lpi is not None and lpi[0] > lpi[1]                  # (the shares given: 0.7 against 0.3)
    assert float((out[3] == truth).float().mean()) >= 0.85
    ab.refine_particles(clf, torch.arange(n), A2.clone(), torch.zeros(n, 2, 2), _inits(maps), class_labels0=z0,
                        class_prior=True, **kw)
    lpi = ab.refine_particles.last_lpi
    sh = torch.bincount(z0, minlength=2).float() / n            # (the start classes' own shares)
    assert lpi is not None and torch.allclose(lpi[0] - lpi[1], (torch.log(sh[0]) - torch.log(sh[1])) * (
        lpi[0] / torch.log(sh[0] + 5e-5)), atol=1e-3)
    ab.refine_particles(clf, torch.arange(n), A2.clone(), torch.zeros(n, 2, 2), _inits(maps), z=z0, class_prior=True, **kw)
    assert ab.refine_particles.last_lpi is None                 # (without class_labels0: no prior in the first pass)
    for bad in (dict(class_labels0=z0[:-1]), dict(class_labels0=z0 + 1), dict(class_labels0=z0, class_prior=[1.0])):
        with pytest.raises(ValueError, match="class_labels0|class_prior"):
            ab.refine_particles(clf, torch.arange(n), A2.clone(), torch.zeros(n, 2, 2), _inits(maps), **dict(kw, **bad))


def test_shared_pose_with_symmetry_relaxation(data):
    """Relaxed iterations: the one search covers every copy of the pose (two-fold copies here: 54 hypotheses once, not
    per model); a particle whose pose was put on the other copy comes back to its own."""
    clf, A, truth, maps = data
    ops = torch.stack([torch.eye(3), torch.diag(torch.tensor([-1.0, -1.0, 1.0]))])
    A_c = A.clone()
    A_c[::4] = A_c[::4] @ ops[1]                        # every fourth pose on the other copy (the maps are not C2)
    (_, A1, _, z1, *_), h1 = _run(clf, A_c, truth, maps, shared_pose="class", relax_ops=ops, relax_iters=1, n_iter=2)
    assert h1[0]["shared_pose"]["mode"] == "class"
    assert float((_angle(A1[::4], A[::4]) < 10).float().mean()) >= 0.9
    assert float((z1 == truth).float().mean()) >= 0.9


def test_refusals(data):
    clf, A, truth, maps = data
    with pytest.raises(ValueError, match="shared_pose"):
        _run(clf, A, truth, maps, shared_pose="best")
    with pytest.raises(ValueError, match="soft models"):
        _run(clf, A, truth, maps, shared_pose="class", soft=True)
    with pytest.raises(ValueError, match="coarse"):
        _run(clf, A, truth, maps, shared_pose="mean", coarse=0.5)
    with pytest.raises(ValueError, match="align_rule"):
        _run(clf, A, truth, maps, align_rule="median")
    with pytest.raises(ValueError, match="class_diff"):
        _run(clf, A, truth, maps, align_rule="mean")
    with pytest.raises(ValueError, match="early_stop"):
        _run(clf, A, truth, maps, early_stop=2.0)
