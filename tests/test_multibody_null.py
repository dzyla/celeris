# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MultiBody's motion check: each principal motion's scores are correlated between two
independent estimates of every particle's body poses (disjoint halves of the image frequencies). Pose noise with a
shaped covariance - which the two half sets share, so their PCAs agree - reads ~0; a real motion reads high."""
import numpy as np
import torch

from celeris.multibody import MultiBodyResult, from_rotvec, motion_reliability, principal_motions, reliable_cut


def _result(rng, n, motion):
    """Two bodies; noise sd 4 / 3 / 1 and 5.5 / 2 / 1 deg about x / y / z (anisotropic: shaped by the bodies), the
    split estimates' noise independent; motion: body 2 turns by theta about z, body 1 by -theta / 2 (in both)."""
    th = rng.uniform(-12, 12, n) if motion else np.zeros(n)
    sd = np.array([[4.0, 3.0, 1.0], [5.5, 2.0, 1.0]])

    def est(scale):
        rv = np.zeros((n, 2, 3))
        rv[:, 0, 2], rv[:, 1, 2] = -th / 2, th
        rv += scale * sd * rng.standard_normal((n, 2, 3))
        Q = from_rotvec(torch.deg2rad(torch.as_tensor(rv.reshape(-1, 3), dtype=torch.float32))).reshape(n, 2, 3, 3)
        return Q, torch.as_tensor(0.2 * rng.standard_normal((n, 2, 3)), dtype=torch.float32)

    Q, d = est(1.0)
    r = MultiBodyResult(A=None, t=None, Q=Q, d=d, maps=[None, None], maps_unmasked=[], masks=[], centres_a=None,
                        fsc=[], res=[], consensus=[], split=[est(1.4), est(1.4)])
    return r


def test_pose_noise_reads_zero_and_a_hinge_reads_high():
    rng = np.random.default_rng(0)
    n = 6000
    still = _result(rng, n, False)
    p = principal_motions(still)
    r0 = motion_reliability(still, p, 3)
    hinge = _result(rng, n, True)
    ph = principal_motions(hinge)
    r1 = motion_reliability(hinge, ph, 3)
    cut = reliable_cut(n)
    print("one state", np.round(r0, 3), "hinge", np.round(r1, 3), "cut", round(cut, 3))
    assert max(abs(x) for x in r0) < cut                      # shaped pose noise: every motion is noise
    assert r1[0] > 0.5 and max(abs(x) for x in r1[1:]) < cut  # the hinge, and nothing else
    # the half sets' PCAs agree on the shaped noise all the same (why the check is not a half-set one)
    h = rng.permutation(n) % 2
    from celeris.multibody import _features
    X, _ = _features(still.Q, still.d, [0, 1])
    X = X.numpy()
    V = [np.linalg.svd(X[h == k] - X[h == k].mean(0), full_matrices=False)[2] for k in (0, 1)]
    assert abs(float(V[0][0] @ V[1][0])) > 0.9


def _random_rotations(rng, n):
    q = rng.standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    m = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w),
                  1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w),
                  1 - 2 * (x * x + y * y)], 1).reshape(n, 3, 3)
    return torch.as_tensor(m, dtype=torch.float32)


def test_motion_series_moves_a_body_as_far_as_its_hinge_does():
    """Body 2 (centre 20 A from the box centre) turns about z by -20 .. 20 deg about a hinge 30 A from its centre, the
    particles seen from every direction; the result holds what a refinement can: the part of each displacement seen in
    its image. The maps along motion 1 must move the body's centre as far as that turn does - with the displacement as
    stored it moved 2 / 3 of the way (6.1 A for 9.0)."""
    from celeris.multibody import mask_centre_vox, motion_series, seen_share
    rng = np.random.default_rng(0)
    n, b, apix = 3000, 48, 2.0
    A = _random_rotations(rng, n)
    cvox = np.array([10, 0, 0])
    c = cvox * apix
    hinge = c - np.array([30.0, 0.0, 0.0])
    th = rng.uniform(-20, 20, n)
    rv = np.zeros((n, 2, 3))
    rv[:, 1, 2] = th
    Q = from_rotvec(torch.deg2rad(torch.as_tensor(rv.reshape(-1, 3), dtype=torch.float32))).reshape(n, 2, 3, 3).float()
    d_true = torch.einsum("nij,j->ni", Q[:, 1] - torch.eye(3), torch.as_tensor(c - hinge, dtype=torch.float32))
    seen = torch.einsum("nij,nj->ni", A, d_true)
    seen[:, 2] = 0                                            # the image shows no move along the view
    d = torch.zeros(n, 2, 3)
    d[:, 1] = torch.einsum("nji,nj->ni", A, seen)
    r_ = torch.arange(b) - b // 2
    z, y, x = torch.meshgrid(r_, r_, r_, indexing="ij")

    def blob(cv, s=2.0):
        return torch.exp(-((x - cv[0]) ** 2 + (y - cv[1]) ** 2 + (z - cv[2]) ** 2) / (2 * s * s)).float()
    m1, m2 = blob([-8, 0, 0]), blob(cvox)
    masks = [(blob([-8, 0, 0], 4.0) > 0.05).float(), (blob(cvox, 4.0) > 0.05).float()]
    res = MultiBodyResult(A=torch.einsum("nij,nbjk->nbik", A, Q), t=None, Q=Q, d=d, maps=[[m1, m1], [m2, m2]],
                          maps_unmasked=[], masks=masks, fsc=[], res=[], consensus=[], box=b, box_a=b * apix,
                          centres_a=np.array([np.array(mask_centre_vox(m))[::-1] * apix for m in masks]))
    M = seen_share(res).numpy()
    np.testing.assert_allclose(M, np.eye(3) * 2 / 3, atol=0.03)       # uniform views show 2 / 3 of a displacement
    p = principal_motions(res)
    sc = p["scores"][:, 0].numpy()
    slope = np.polyfit(sc, th, 1)
    frames = motion_series(res, p, 0, n_frames=3, span_sd=1.5)
    for v, zz in zip(frames, (-1.5, 0.0, 1.5)):
        if zz == 0:
            continue
        w = (v * (x > 0)).clamp_min(0)                        # body 2
        com = np.array([float((w * q).sum() / w.sum()) for q in (x, y, z)]) * apix
        a = np.radians(np.polyval(slope, zz * float(p["sd"][0])))
        want = hinge + np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ (c - hinge)
        assert abs(com[1] - want[1]) < 0.08 * abs(want[1]), (zz, com, want)   # (not 6.1 for 9.0 A)


def _hinge_seen(rng, n, noise_deg=1.5, noise_a=0.6):
    """One motion, seen as the images see it: body 2 turns by theta (-20 .. 20 deg) about an axis through a hinge 30 A
    from its centre, so its centre moves by (R - 1)(c - h); each particle's random view A measures that displacement
    in its image plane only (d = A^T (dx, dy, 0), as multibody_refine stores it). Body 1 is still. The main estimate
    and the two split estimates carry independent pose noise."""
    from celeris import abinitio as ab
    th = rng.uniform(-20, 20, n)
    axis = np.array([0.2, 0.9, 0.4]) / np.linalg.norm([0.2, 0.9, 0.4])
    lever = torch.tensor([30.0, 0.0, 0.0], dtype=torch.float64)
    g = torch.Generator().manual_seed(int(rng.integers(1 << 30)))
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360 - 180, torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360 - 180).double()
    R = from_rotvec(torch.deg2rad(torch.as_tensor(th[:, None] * axis[None]))).double()
    move = (R @ lever) - lever                                     # (n, 3) the centre's true displacement, map frame

    def est(scale):
        rv = np.zeros((n, 2, 3))
        rv[:, 1] = th[:, None] * axis[None]
        rv += scale * noise_deg * rng.standard_normal((n, 2, 3))
        Q = from_rotvec(torch.deg2rad(torch.as_tensor(rv.reshape(-1, 3)))).reshape(n, 2, 3, 3).float()
        d3 = torch.zeros(n, 2, 3, dtype=torch.float64)
        d3[:, 1] = move
        img = (A[:, None] @ d3[..., None])[..., 0]                 # image frame; its z is not measured
        img[..., :2] += scale * noise_a * torch.as_tensor(rng.standard_normal((n, 2, 2)))
        img[..., 2] = 0
        return Q, (A.transpose(1, 2)[:, None] @ img[..., None])[..., 0].float()
    Q, d = est(1.0)
    Ab = (A[:, None] @ Q.double()).float()
    return MultiBodyResult(A=Ab, t=None, Q=Q, d=d, maps=[None, None], maps_unmasked=[], masks=[], centres_a=None,
                           fsc=[], res=[], consensus=[], split=[est(1.4), est(1.4)]), th


def test_one_motion_seen_from_many_views_is_one_motion():
    """A body centre's displacement is measured in the image plane only. With its unmeasured part left at 0 in the
    PCA's features, one hinge motion gave a second "motion" - the view-dependent rest of the first one's displacement
    - that reproduced between the two split-frequency estimates (a function of the true angle and the view, not of the
    noise): the simulated hinge of tests/test_wph_multibody.py read r 0.84 at 1.9 % of the variance and was marked
    "reproducible". principal_motions now fills that part from a low-rank model of the features (_fill_unseen): one
    reproducible motion, the others at the level of pose noise."""
    rng = np.random.default_rng(1)
    n = 4000
    r, th = _hinge_seen(rng, n)
    cut = reliable_cut(n)
    old = principal_motions(r, rank=0)                       # the features as stored (the PCA before)
    r_old = motion_reliability(r, old, 3)
    new = principal_motions(r)
    r_new = motion_reliability(r, new, 3)
    c_old = abs(np.corrcoef(old["scores"][:, 0].numpy(), th)[0, 1])
    c_new = abs(np.corrcoef(new["scores"][:, 0].numpy(), th)[0, 1])
    print("unseen part left at 0: split r", np.round(r_old, 3), "shares", np.round(old["share"][:3].numpy(), 4),
          "|r(motion 1, angle)|", round(c_old, 3), "| filled:", np.round(r_new, 3), np.round(new["share"][:3].numpy(), 4),
          round(c_new, 3), "cut", round(cut, 3))
    assert r_old[0] > 0.9 and r_old[1] > cut                 # the defect: a second reproducible motion
    assert r_new[0] > 0.9 and max(abs(x) for x in r_new[1:]) < cut, r_new
    assert float(new["share"][0]) > float(old["share"][0]) and c_new >= c_old - 0.005 and c_new > 0.97


def test_seed_register_without_measurable_variance_scores_nothing():
    """A group map with no density in the body's mask (or a flat template) has no variance to correlate with: the
    fit scores 0 and keeps the body where it is. The variances' product underflowed in float32 (1e-30 x 1e-30 = 0):
    division by zero before. An empty mask holds no body: no fit either."""
    from celeris.multibody import seed_register
    n = 16
    M = torch.zeros(n, n, n)
    M[4:12, 4:12, 4:12] = 1.0
    piv = torch.full((3,), 8.0)
    for T, G, Mk in ((torch.ones(n, n, n), torch.zeros(n, n, n), M),                   # flat template, empty map
                     (torch.randn(n, n, n, generator=torch.Generator().manual_seed(1)), torch.zeros(n, n, n), M),
                     (torch.ones(n, n, n), torch.randn(n, n, n), torch.zeros(n, n, n))):  # empty mask
        f = seed_register(T, Mk, G, piv, max_deg=5.0, steps=((5.0, None),))
        assert f["score"] == 0.0 and f["score0"] == 0.0, f
        assert torch.allclose(f["Q"], torch.eye(3)) and float(f["d"].abs().max()) == 0.0
    G = torch.roll(M * torch.randn(n, n, n, generator=torch.Generator().manual_seed(2)), 1, 0)
    f = seed_register(torch.roll(G, -1, 0), M, G, piv, max_deg=5.0, steps=((5.0, None),))
    assert f["score"] > 0.99, f                                       # an ordinary fit still finds its shift


def test_learned_prior_width_counts_the_search_step():
    """A motion smaller than the search step leaves every particle on the grid's centre point (second moment 0): the
    learned width must not fall to its floor while the step is coarse (it did: a +-4 deg hinge at a 5 deg first step
    came back 30 times too small), and it is the posterior's own width once the step is fine."""
    import math
    import torch
    from celeris import multibody as mb
    zero = torch.zeros(2)
    assert torch.allclose(mb.learned_width_deg(zero, 5.0), torch.full((2,), 5.0 / math.sqrt(12)))
    assert float(mb.learned_width_deg(zero, 5.0)[0]) > 4 * mb.PRIOR_MIN_DEG
    assert torch.allclose(mb.learned_width_deg(zero, 0.5), torch.full((2,), mb.PRIOR_MIN_DEG))
    m2 = torch.tensor([3 * 4.0 ** 2])                           # sd 4 deg per component
    assert abs(float(mb.learned_width_deg(m2, 1.0)[0]) - math.sqrt(16 + 1 / 12)) < 1e-5


def test_a_prior_at_its_floor_after_a_coarse_first_step_is_said():
    from celeris import multibody as mb
    hist = [dict(step_deg=5.0, prior_deg=[0.9, 1.1]), dict(step_deg=1.0, prior_deg=[mb.PRIOR_MIN_DEG, 2.4])]
    w = mb.prior_floor_warnings(hist, [], "learned")
    assert len(w) == 1 and w[0].startswith("body 1:") and "step_deg" in w[0]
    assert mb.prior_floor_warnings(hist, [0], "learned") == []          # sent back to the consensus: nothing claimed
    assert mb.prior_floor_warnings(hist, [], "fixed") == []
    fine = [dict(step_deg=1.0, prior_deg=[mb.PRIOR_MIN_DEG, 0.5])]
    assert mb.prior_floor_warnings(fine, [], "learned") == []
