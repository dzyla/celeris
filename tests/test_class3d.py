# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""3D classification without alignment (class3d.py) on simulated particles with a known answer (needs a CUDA GPU).

Two conformations of one object - with and without an extra domain, 30 / 70 - are projected at random known
orientations with noise and written as one .mrcs stack. Classification at the true poses must recover the
conformation of each particle, over the whole particle and with a focus mask on the variable domain (signal
subtraction of the rest on the fly), close to what the true maps themselves allow (0.98 at this noise: one E-step
against the true maps); at a lower SNR the default start (variability components) must still find the split, where
random subsets often do not; with symmetry expansion, every copy of a C2 particle whose domain sits on one of its
two subunits must find that subunit, and the half-set check on the copies (each copy in its particle's half) must
reproduce those classes and not classes of a set with one state. The Class3D job's particle table must work for Select and as the poses of
Refine3D (classes=(k,)) like a HeteroRefine's.

    pytest -q tests/test_class3d.py
"""
import os

import mrcfile
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import class3d as c3
from celeris.session import Session

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE, SHARE = 64, 4.0, 3000, 3.0, 0.3
_r = np.random.default_rng(7)
BASE = [tuple(_r.uniform(-12, 12, 3)) + (_r.uniform(2.0, 3.5), _r.uniform(0.6, 1.2)) for _ in range(14)]
DOMAIN = [(17.0, 4.0, 2.0, 2.5, 1.0), (19.0, -1.0, -2.0, 2.2, 0.9), (15.0, 8.0, -3.0, 2.0, 0.8)]   # px from the centre
FOCUS_A = (17.0 * APIX, 4.0 * APIX, 0.0, 40.0)                                                        # x, y, z, radius (A)


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _c2(blobs):
    """The object made C2 about z (blob (x, y, z) -> (-x, -y, z))."""
    return list(blobs) + [(-x, -y, z, s, a) for x, y, z, s, a in blobs]


def _simulate(path, vols, labels, seed=4):
    """Projections of vols[labels[i]] at random orientations, one noise level for all (an absent domain is absent
    signal), written as an .mrcs stack. Returns the orientations."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(seed)
    n = len(labels)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    img = torch.empty((n, BOX, BOX), device=dev)
    for k, v in enumerate(vols):
        V = ab.Volume(BOX, dev)
        V.set_real(v.to(dev))
        sel = torch.nonzero(torch.as_tensor(labels) == k).squeeze(1)
        img[sel.to(dev)] = torch.fft.irfft2(V.project(A[sel].to(dev)), s=(BOX, BOX), norm="forward")
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g).to(dev)
    with mrcfile.new(path) as m:
        m.set_data(img.cpu().numpy().astype(np.float32))
        m.voxel_size = APIX
    return A


def _accuracy(z, truth, K):
    """Share of particles in the class matched to their conformation (best one-to-one matching of classes)."""
    from scipy.optimize import linear_sum_assignment
    C = np.zeros((K, int(truth.max()) + 1))
    np.add.at(C, (np.asarray(z), np.asarray(truth)), 1)
    r, c = linear_sum_assignment(-C)
    return C[r, c].sum() / len(z)


@pytest.fixture(scope="module")
def mixture(tmp_path_factory):
    d = tmp_path_factory.mktemp("class3d")
    labels = (np.random.default_rng(3).random(N) < SHARE).astype(int)          # 1 = with the domain
    A = _simulate(str(d / "particles.mrcs"), [_volume(BASE), _volume(BASE + DOMAIN)], labels)
    s = Session(str(d / "work"), log=lambda *a: None)
    s.load(str(d / "particles.mrcs"), diameter=200, max_res=8, gpus="0")
    s.clf._wait_loaded(N)
    return s.clf, A, labels, d


def _focus_mask(b):
    """A soft sphere on the variable domain (box b, same 256 A field of view)."""
    apix = BOX * APIX / b
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r * apix, r * apix, r * apix, indexing="ij")
    d = torch.sqrt((x - FOCUS_A[0]) ** 2 + (y - FOCUS_A[1]) ** 2 + (z - FOCUS_A[2]) ** 2)
    return (0.5 + 0.5 * torch.cos(torch.pi * ((d - FOCUS_A[3]) / 12).clamp(0, 1)))


def test_classes_recovered(mixture):
    """Check whole-particle classification by domain presence with the variability start and hard assignments.
    Reference accuracies for this mixture are 0.979 with the true maps and 0.967 with a random-subset start."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    r = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, n_iter=15, log=lambda *a: None)
    acc = _accuracy(r.z.numpy(), labels, 2)
    print(f"\n[class3d] whole particle, K=2: accuracy {acc:.3f}, iterations {r.iterations}")
    assert acc > 0.95, acc
    k_dom = int(np.bincount(r.z.numpy()[labels == 1], minlength=2).argmax())
    assert abs(float((r.z == k_dom).float().mean()) - SHARE) < 0.05
    # Compare the two class maps at the domain site.
    b = r.box
    m = _focus_mask(b) > 0.5
    dens = [float(r.maps[k][m].mean() / r.maps[k][r.maps[k] > 0].mean()) for k in range(2)]
    assert dens[k_dom] > 2 * dens[1 - k_dom], dens
    # figures and the job's report on a plain folder
    figs = c3.class3d_report(str(d), "test", "C1", clf.box_a, clf.box_a / b, r, r.z.numpy(), r.post.numpy(),
                             [m_.numpy() for m_ in r.maps], ["class 1", "class 2"], [8.0, 9.0], {}, [0, 1])
    for f in ("map_views.png", "progress.png", "views_classes.png"):
        assert f in figs["figures"] and os.path.isfile(os.path.join(d, f))


def test_leave_fold_out_and_difference_filter(mixture):
    """Check the effect of excluding each particle's fold from its reference in one E-step from the true partition.
    On 1,500 simulated particles, accuracy is 0.997 with the self-term and 0.978 without it (true maps, 0.979).
    With the default start, check classification accuracy and map finiteness using folds and the difference filter."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    kw = dict(log=lambda *a: None)
    z0 = torch.as_tensor(labels).long()
    with_self = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, n_iter=1, z0=z0, **kw)
    loo = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, n_iter=1, z0=z0, loo_folds=4, **kw)
    a_self, a_loo = _accuracy(with_self.z.numpy(), labels, 2), _accuracy(loo.z.numpy(), labels, 2)
    print(f"\n[class3d] true partition, one E-step: self in {a_self:.3f}, left out {a_loo:.3f}")
    assert a_loo < a_self
    assert a_loo > 0.95
    r = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, n_iter=15, loo_folds=4, diff_filter=True, **kw)
    acc = _accuracy(r.z.numpy(), labels, 2)
    print(f"[class3d] folds + difference filter, default start: {acc:.3f}")
    assert acc > 0.95, acc
    for m in r.maps:                              # the final maps are made from every particle, as without the folds
        assert m is not None and bool(torch.isfinite(m).all())


def test_split_merge_keeps_only_better_held_out_fits(mixture):
    """Check that split_merge records each proposed move and keeps it only if the held-out log-likelihood rises.
    The classification must have valid labels whether the move is accepted or rejected."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    r = c3.classify(clf, torch.arange(N), A, t, 3, 12.0, n_iter=8, loo_folds=4, diff_filter=True, split_merge=1,
                    log=lambda *a: None)
    assert r.z.shape == (N,) and int(r.z.max()) < 3 and r.history[-1].get("cv_loglik") is not None
    moves = c3.classify.last_split_merge
    assert isinstance(moves, list) and len(moves) <= 1
    for m in moves:
        assert (m["cv_change"] > 0) == m["kept"]


def test_variability_band(mixture):
    """Check that var_res_a at or finer than the E-step resolution preserves the default assignments.
    At 30 A, check recovery of the simulated 30 / 70 domain split."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    kw = dict(n_iter=15, log=lambda *a: None)
    r0 = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, **kw)
    r1 = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, var_res_a=12.0, **kw)
    assert torch.equal(r0.z, r1.z)
    r3 = c3.classify(clf, torch.arange(N), A, t, 2, 30.0, **kw)        # var_res_a finer than res_a (the job's default
    r4 = c3.classify(clf, torch.arange(N), A, t, 2, 30.0, var_res_a=20.0, **kw)    # 20 at res_a 30): the start as before
    assert torch.equal(r3.z, r4.z)
    r2 = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, var_res_a=30.0, **kw)
    acc = _accuracy(r2.z.numpy(), labels, 2)
    print(f"\n[class3d] variability start from 30 A: accuracy {acc:.3f}")
    assert acc > 0.95, acc


def test_focused_with_subtraction(mixture):
    """Check classification accuracy with a mask on the variable domain and the external consensus signal subtracted
    at each pose. For K=3 with a consensus start, check domain class purity and recall (0.92 and 1.00 on this mixture)."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    cons = c3.classify(clf, torch.arange(N), A, t, 1, 12.0, n_iter=1, log=lambda *a: None)
    b = cons.box
    r = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, n_iter=15, focus=_focus_mask(b), subtract=cons.maps[0],
                    log=lambda *a: None)
    acc = _accuracy(r.z.numpy(), labels, 2)
    print(f"\n[class3d] focus mask + subtraction, K=2: accuracy {acc:.3f}")
    assert acc > 0.95, acc
    r3 = c3.classify(clf, torch.arange(N), A, t, 3, 12.0, n_iter=15, focus=_focus_mask(b), subtract=cons.maps[0],
                     init_maps=[cons.maps[0]] * 3, soft=False, log=lambda *a: None)
    z = r3.z.numpy()
    k_dom = int(np.bincount(z[labels == 1], minlength=3).argmax())
    purity = float((labels[z == k_dom] == 1).mean())
    recall = float((z[labels == 1] == k_dom).mean())
    print(f"[class3d] focus, K=3 hard, consensus start: domain class purity {purity:.3f}, recall {recall:.3f}, "
          f"sizes {np.bincount(z, minlength=3).tolist()}")
    assert purity > 0.9 and recall > 0.9, (purity, recall)


def test_symmetry_expansion(tmp_path):
    """Check domain assignments for individual C2 copies and class reproducibility across half sets.
    In the simulation, 40 % of particles carry the domain on one randomly chosen subunit. The control has no domain."""
    n = 2000
    rng = np.random.default_rng(5)
    has = rng.random(n) < 0.4
    side = rng.integers(0, 2, n)
    labels = np.where(has, 1 + side, 0)                       # 0: no domain, 1: on subunit 0, 2: on the C2 copy
    base = _c2(BASE[:8])
    rotd = [(-x, -y, z, s, a) for x, y, z, s, a in DOMAIN]
    vols = [_volume(base), _volume(base + DOMAIN), _volume(base + rotd)]
    A = _simulate(str(tmp_path / "c2.mrcs"), vols, labels, seed=6)
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(str(tmp_path / "c2.mrcs"), diameter=200, max_res=8, gpus="0")
    clf = s.clf
    clf._wait_loaded(n)
    X = ab.symmetry_ops("C2")
    rows = torch.arange(n).repeat_interleave(2)
    A_r = (A[:, None] @ X[None]).reshape(-1, 3, 3)
    t_r = torch.zeros(2 * n, 2)
    cons = c3.classify(clf, torch.arange(n), A, torch.zeros(n, 2), 1, 12.0, n_iter=1, sym="C2", log=lambda *a: None)
    r = c3.classify(clf, torch.arange(n), A_r, t_r, 2, 12.0, rows=rows, n_iter=15, focus=_focus_mask(cons.box),
                    subtract=cons.maps[0], log=lambda *a: None)
    # copy c of particle i carries the domain in the masked site if the domain sits on subunit c
    truth = np.zeros(2 * n, int)
    truth[0::2] = labels == 1
    truth[1::2] = labels == 2
    acc = _accuracy(r.z.numpy(), truth, 2)
    print(f"\n[class3d] C2 expansion, focused: copy accuracy {acc:.3f} ({2 * n} copies)")
    assert acc > 0.9, acc
    # the half-set check on the copies: each copy in its particle's half, each half classified alone
    half = torch.randperm(n, generator=torch.Generator().manual_seed(1)) % 2
    kw = dict(rows=rows, n_iter=15, focus=_focus_mask(cons.box), subtract=cons.maps[0], log=lambda *a: None)
    hr = c3.half_reproducibility(clf, torch.arange(n), A_r, t_r, 2, 12.0, half, **kw)
    print(f"[class3d] C2 expansion, half sets: r {[p['r'] for p in hr['pairs']]}")
    assert hr["reproduced"] == 2, hr
    # Check half-set reproducibility in a single-state control with no domain on any copy.
    A0 = _simulate(str(tmp_path / "c2_none.mrcs"), [_volume(base)], np.zeros(n, int), seed=6)
    s0 = Session(str(tmp_path / "work0"), log=lambda *a: None)
    s0.load(str(tmp_path / "c2_none.mrcs"), diameter=200, max_res=8, gpus="0")
    s0.clf._wait_loaded(n)
    cons0 = c3.classify(s0.clf, torch.arange(n), A0, torch.zeros(n, 2), 1, 12.0, n_iter=1, sym="C2", log=lambda *a: None)
    kw.update(subtract=cons0.maps[0])
    hr0 = c3.half_reproducibility(s0.clf, torch.arange(n), (A0[:, None] @ X[None]).reshape(-1, 3, 3), t_r, 2, 12.0,
                                  half, **kw)
    print(f"[class3d] C2 expansion, one state, half sets: r {[p['r'] for p in hr0['pairs']]}")
    assert hr0["reproduced"] == 0, hr0


def test_copies_start_first_components_only(tmp_path):
    """Symmetry copies as rows: the variability start clusters the first min(K - 1, 4) components only (the copies
    share their image's noise; the later components' skewness screen counted rows). One row per particle: up to
    VAR_COMPONENTS are computed and screened as before."""
    n = 400
    rng = np.random.default_rng(5)
    labels = (rng.random(n) < 0.4).astype(int)
    base = _c2(BASE[:8])
    A = _simulate(str(tmp_path / "c2c.mrcs"), [_volume(base), _volume(base + DOMAIN)], labels, seed=6)
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(str(tmp_path / "c2c.mrcs"), diameter=200, max_res=8, gpus="0")
    s.clf._wait_loaded(n)
    X = ab.symmetry_ops("C2")
    rows = torch.arange(n).repeat_interleave(2)
    A_r = (A[:, None] @ X[None]).reshape(-1, 3, 3)
    lines = []
    c3.classify(s.clf, torch.arange(n), A_r, torch.zeros(2 * n, 2), 2, 12.0, rows=rows, n_iter=1, log=lines.append)
    assert c3.classify.last_components["coef"].shape[1] == 1
    assert not any("variability component 2:" in str(x) for x in lines)
    lines = []
    c3.classify(s.clf, torch.arange(n), A, torch.zeros(n, 2), 2, 12.0, n_iter=1, log=lines.append)
    assert any(f"variability component {c3.VAR_COMPONENTS}:" in str(x) for x in lines)


def test_copies_loglik_marginal_vs_best():
    """The copy marginalised (log of the mean of the copies' likelihoods) and the best copy choose different classes
    for one row: class 0 fits one copy well and the other badly, class 1 fits both a little worse."""
    ll0 = torch.tensor([[0.0, -100.0]])
    ll1 = torch.tensor([[-0.3, -0.3]])
    (m0, s0), (m1, _) = c3.copies_loglik(ll0, True), c3.copies_loglik(ll1, True)
    (b0, _), (b1, _) = c3.copies_loglik(ll0, False), c3.copies_loglik(ll1, False)
    assert float(m1) > float(m0) and abs(float(m0) - np.log(0.5)) < 1e-6 and int(s0) == 0
    assert float(b0) > float(b1)


def _simulate_shifted(path, vols, labels, shifts_a, seed):
    """_simulate with each image shifted by shifts_a (n, 2) A (x, y), the shift classify's poses carry."""
    from celeris.engine import TWO_PI
    from celeris.engine import freqs
    dev = gpu.default()
    g = torch.Generator().manual_seed(seed)
    n = len(labels)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    fy, fx = freqs(BOX, dev)
    t = torch.as_tensor(shifts_a, dtype=torch.float32, device=dev)
    img = torch.empty((n, BOX, BOX), device=dev)
    for k, v in enumerate(vols):
        V = ab.Volume(BOX, dev)
        V.set_real(v.to(dev))
        sel = torch.nonzero(torch.as_tensor(labels) == k).squeeze(1).to(dev)
        ph = torch.exp(-1j * TWO_PI / (BOX * APIX) * (fx[None, None, :] * t[sel, 0, None, None]
                                                       + fy[None, :, None] * t[sel, 1, None, None]))
        img[sel] = torch.fft.irfft2(V.project(A[sel.cpu()].to(dev)) * ph, s=(BOX, BOX), norm="forward")
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g).to(dev)
    with mrcfile.new(path) as m:
        m.set_data(img.cpu().numpy().astype(np.float32))
        m.voxel_size = APIX
    return A


def test_relaxed_symmetry(tmp_path):
    """relax_sym's copy marginalisation on a C2 particle whose domain sits on one subunit in 40 % of the particles,
    shifted images (up to 6 A), at poses that put each particle at a random C2 copy (as a consensus refined with the
    symmetry, or a C1 one that cannot tell the copies apart, leaves them). The plain classification sees the domain on
    the wrong subunit in half of its particles (accuracy 0.78 on the CPU); with the copy marginalised > 0.9, with the
    held-out folds too. The poses returned put every domain particle at one and the same copy relative to its true
    pose (the class map holds the domain at one site)."""
    n = 1500
    rng = np.random.default_rng(5)
    labels = (rng.random(n) < 0.4).astype(int)
    base = _c2(BASE[:8])
    shifts = rng.uniform(-6, 6, (n, 2))
    A = _simulate_shifted(str(tmp_path / "c2r.mrcs"), [_volume(base), _volume(base + DOMAIN)], labels, shifts, seed=6)
    X = ab.symmetry_ops("C2")
    Ag = A @ X[torch.as_tensor(rng.integers(0, 2, n))]
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(str(tmp_path / "c2r.mrcs"), diameter=200, max_res=8, gpus="0")
    s.clf._wait_loaded(n)
    t = torch.as_tensor(shifts, dtype=torch.float32)
    kw = dict(n_iter=10, log=lambda *a: None)
    plain = c3.classify(s.clf, torch.arange(n), Ag, t, 2, 12.0, **kw)
    rel = c3.classify(s.clf, torch.arange(n), Ag, t, 2, 12.0, relax_ops=X, relax_sum=True, **kw)
    loo = c3.classify(s.clf, torch.arange(n), Ag, t, 2, 12.0, relax_ops=X, relax_sum=True, loo_folds=4,
                      diff_filter=True, **kw)
    a_p, a_r, a_l = (_accuracy(r.z.numpy(), labels, 2) for r in (plain, rel, loo))
    print(f"\n[class3d] C2 domain at a random copy: plain {a_p:.3f}, relax_sym {a_r:.3f}, with folds {a_l:.3f}")
    assert a_r > 0.9 and a_r > a_p + 0.05 and a_l > 0.9, (a_p, a_r, a_l)
    # the domain class's map holds the domain at one subunit's site, not half at each (reconstructed at the copies)
    k_dom = int(np.bincount(rel.z.numpy()[labels == 1], minlength=2).argmax())
    b = rel.box
    m_ = rel.maps[k_dom]
    site = _focus_mask(b) > 0.5
    mate = torch.flip(site, dims=(1, 2))                                       # the C2 copy of the site (x, y -> -x, -y)
    d_site, d_mate = float(m_[site].mean()), float(m_[mate].mean())
    assert max(d_site, d_mate) > 2 * min(d_site, d_mate) and max(d_site, d_mate) > 0, (d_site, d_mate)
    # K 1: every particle in one class, the copies still move after the first iterations - convergence counts them
    one = c3.classify(s.clf, torch.arange(n), Ag, t, 1, 12.0, relax_ops=X, relax_sum=True, **kw)
    assert one.history[1]["changed"] > 0, one.history[:3]
    soft = c3.classify(s.clf, torch.arange(n), Ag, t, 2, 12.0, relax_ops=X, relax_sum=True, soft=True, **kw)
    assert _accuracy(soft.z.numpy(), labels, 2) > 0.85
    for r in (rel, loo):
        k_dom = int(np.bincount(r.z.numpy()[labels == 1], minlength=2).argmax())
        dom = np.flatnonzero((labels == 1) & (r.z.numpy() == k_dom))
        rel_ = A[dom].transpose(1, 2) @ r.A[dom]                      # true pose -> returned pose: I or the C2 operator
        which = torch.stack([(rel_ - X_).abs().amax((1, 2)) for X_ in X], 1).argmin(1)
        share = float(torch.bincount(which, minlength=2).max()) / len(dom)
        assert share > 0.9, share


def _fake_runs(maps_by_half, shares_by_half, live_by_half=None):
    from types import SimpleNamespace
    live_by_half = live_by_half or [list(range(len(m))) for m in maps_by_half]
    return [(SimpleNamespace(maps=list(m)), torch.tensor(w, dtype=torch.float32), list(lv))
            for m, w, lv in zip(maps_by_half, shares_by_half, live_by_half)]


def test_half_class_r_without_classes():
    """The half-set comparison with no class left in a half set (every class under REPRO_MIN_ROWS) or one: no
    comparison, no crash."""
    b = 16
    m = [torch.randn(b, b, b) for _ in range(3)]
    kw = dict(box_a=2.0 * b, res_a=4.0, bi=b, sph=torch.ones(b, b, b))
    for live in ([[], []], [[0], []], [[0], [1]], [[], [0, 1]]):
        C, out = c3.half_class_r(_fake_runs([m, m], [[0.3, 0.3, 0.4]] * 2, live), **kw)
        assert C is None and out["reproduced"] == 0 and out["pairs"] == [], (live, out)
    C, out = c3.half_class_r(_fake_runs([m, m], [[0.3, 0.3, 0.4]] * 2), **kw)
    assert C.shape == (3, 3) and np.allclose(np.diag(C), 1.0, atol=1e-5)


def test_moved_share_counts_diffuse_copies():
    """relax_sym's convergence: a diffuse soft row (K 12, its winning posterior 0.09) whose chosen copies all move
    counts as moved; a hard row whose copy in its own class moves too; an unchanged row not."""
    K = 12
    z = torch.zeros(3, dtype=torch.long)
    W = torch.full((3, K), 1.0 / K)
    W[1] = torch.nn.functional.one_hot(torch.tensor(0), K).float()
    sb_prev = torch.zeros(3, K, dtype=torch.long)
    sb = sb_prev.clone()
    sb[0] = 1                                        # row 0: every class's copy moved (diffuse posteriors)
    sb[1, 0] = 1                                     # row 1: its class's copy moved (hard)
    sb[2, 5] = 1                                     # row 2: hard in class 0, a copy moved in another class only
    W[2] = torch.nn.functional.one_hot(torch.tensor(0), K).float()
    assert abs(c3.moved_share(z, z, sb, sb_prev, W) - 2.0 / 3.0) < 1e-6


def test_copies_halves_by_particle():
    """Copies written as images (a particle key repeated): given halves that split a particle's copies are made one
    (the first copy's), and the fallback split draws per particle."""
    h, moved = c3.key_halves([0, 1, 1, 0, 1], [7, 7, 3, 3, 9])
    assert h.tolist() == [0, 0, 1, 1, 1] and moved == 2
    f = c3.fallback_halves(8, [1, 1, 2, 2, 3, 3, 4, 4], 0)
    assert all(int(f[i]) == int(f[i + 1]) for i in range(0, 8, 2))
    assert torch.equal(c3.fallback_halves(8, None, 3), torch.randperm(8, generator=torch.Generator().manual_seed(10)) % 2)


def test_fallback_halves_keep_the_generator_sequence():
    """classify's half split without halves is drawn from its own generator, so its later draws (a random start, the
    consensus start's noise) are those of the earlier version: randperm(n) % 2, then the next randperm. A new generator
    with the same seed made the random start equal to the halves (each starting class one half set)."""
    for seed in (0, 5):
        g1 = torch.Generator().manual_seed(seed + 7)
        h1 = c3.fallback_halves(40, None, seed, g1)
        nxt1 = torch.randperm(40, generator=g1)
        g2 = torch.Generator().manual_seed(seed + 7)
        h2 = torch.randperm(40, generator=g2) % 2
        nxt2 = torch.randperm(40, generator=g2)
        assert torch.equal(h1, h2) and torch.equal(nxt1, nxt2)
        assert not torch.equal(nxt1 % 2, h1)


def test_copies_halves_never_empty_a_half():
    """Materialised copies whose given halves split every particle: first copies all in half 0 would leave half 1
    empty - split again by particle instead (rule copies_resplit); a partial correction is copies_redone; nothing to
    do: no rule; copies of one particle: refused (no two half sets)."""
    key = [1, 1, 2, 2, 3, 3]
    h, rule, moved = c3.copies_halves([0, 1, 0, 1, 0, 1], key, 0)
    assert rule == "copies_resplit" and moved == 3 and set(h.tolist()) == {0, 1}
    assert all(h[i] == h[i + 1] for i in range(0, 6, 2))
    h, rule, moved = c3.copies_halves([0, 1, 1, 1, 0, 0], key, 0)
    assert rule == "copies_redone" and moved == 1 and h.tolist() == [0, 0, 1, 1, 0, 0]
    h, rule, moved = c3.copies_halves([0, 0, 1, 1, 0, 0], key, 0)
    assert rule is None and moved == 0
    with pytest.raises(ValueError, match="two half sets need two particles"):    # copies of one particle only
        c3.copies_halves([0, 1], [4, 4], 0)
    with pytest.raises(ValueError, match="two half sets need two particles"):    # ... also when nothing would move
        c3.copies_halves([0, 0], [7, 7], 0)
    from celeris import validation as vl
    assert "copies_resplit" in vl.RESPLITS


def test_ended_empty_note_without_half_runs():
    """relax_sym: no half set was classified on its own, so a class that ended empty is not reported with the half
    sets' class counts."""
    rec = dict(pairs=[], reproduced=None, not_assessed=True, note=c3.RELAX_NOT_ASSESSED)
    ended, warns = c3.classes_ended_empty([200, 0], 200, 200, rec)
    assert ended == [2] and "half sets" not in rec["ended_empty_note"]
    rec2 = dict(pairs=[], reproduced=0, classes_half1=1, classes_half2=1)
    c3.classes_ended_empty([200, 0], 200, 200, rec2)
    assert "half sets classified on their own kept 1 / 1" in rec2["ended_empty_note"]


def _fake_project(jobs_):
    from types import SimpleNamespace

    class P:
        def job(self, r):
            import re
            m_ = re.search(r"id=(\d+)", str(r))         # (a job object passed on as a reference: frames.frame_of)
            return jobs_[int(r.id if hasattr(r, "id") else m_.group(1) if m_ else str(r).split(":")[0])]

        def summary_of(self, j):
            return getattr(j, "summary", {})

        def table(self, j, name):
            if getattr(j, "columns", None) is None:
                raise KeyError(name)
            return SimpleNamespace(columns=list(j.columns))
    return P()


def _refuse_warn(J, particles, poses):
    s = c3.Class3DSettings(relax_sym="C2")
    P = _fake_project(J)
    return c3.relax_input_refusal(P, particles, poses, s), c3.relax_ancestry_warning(P, particles, poses)


def test_relax_input_refusal_direct_ancestry_warns():
    """relax_sym refuses only on the particles / poses jobs themselves (copies, re-centred images, a region frame, a
    copy column); jobs further up warn: an expansion nine jobs up, a re-centring Subtract (queued too) behind a
    Select, a re-centred refinement behind a VolumeTools. A Select's particle count that equals the id of an
    unrelated SymExpand job is not a reference."""
    from types import SimpleNamespace as N
    J = {}
    J[1] = N(id=1, name="001_symexpand", type="SymExpand", params={}, inputs=[], status="finished")
    J[2] = N(id=2, name="002_extract", type="Extract", params={}, inputs=[], status="finished")
    for i in range(3, 13):                                  # a chain of ten refinements on the SymExpand poses
        J[i] = N(id=i, name=f"{i:03d}_refine3d", type="Refine3D", params={"particles": 2, "poses": i - 1 if i > 3 else 1},
                 inputs=[2, i - 1 if i > 3 else 1], status="finished")
    why, warn = _refuse_warn(J, 2, 12)
    assert why is None and "001_symexpand" in warn and "symmetry-expanded" in warn, (why, warn)
    assert "001_symexpand" in _refuse_warn(J, 2, 1)[0]                      # the SymExpand's poses themselves
    J[12].columns = ["uid", "copy", "rot"]                                  # (its own rows are copies: a copy column)
    assert "copy column" in _refuse_warn(J, 2, 12)[0]
    J[12].columns = None
    J[100] = N(id=100, name="100_symexpand", type="SymExpand", params={}, inputs=[], status="finished")
    J[101] = N(id=101, name="101_select", type="Select", params={"particles": 100, "source": 2}, inputs=[2],
               status="finished")
    assert _refuse_warn(J, 101, 101) == (None, None)
    J[102] = N(id=102, name="102_subtract", type="Subtract", params={"particles": 2, "recentre": True}, inputs=[2],
               status="queued")
    J[103] = N(id=103, name="103_select", type="Select", params={"source": 102}, inputs=[102], status="finished")
    assert "re-centred" in _refuse_warn(J, 102, 2)[0]                       # the re-centred images themselves
    why, warn = _refuse_warn(J, 103, 103)
    assert why is None and "102_subtract" in warn, (why, warn)
    assert c3.relax_input_refusal(_fake_project(J), 102, 102, c3.Class3DSettings()) is None   # relax off
    J[104] = N(id=104, name="104_refine3d", type="Refine3D", params={"particles": 102, "poses": 102}, inputs=[102],
               status="finished")
    J[105] = N(id=105, name="105_volumetools", type="VolumeTools",
               params={"map": 104, "particles": 102, "aligned_to": 104, "move_poses": True}, inputs=[104],
               status="finished")
    why, warn = _refuse_warn(J, 2, 105)
    assert why is None and "102_subtract" in warn, (why, warn)
    # a region frame recorded on the poses used: refused (frames.frame_of)
    J[106] = N(id=106, name="106_localrefine", type="LocalRefine", params={"particles": 2}, inputs=[2],
               status="finished", summary={"frame": {"kind": "region", "centre_a": [10.0, 0.0, 0.0]}})
    assert "region's frame" in _refuse_warn(J, 2, 106)[0]


def test_relax_review_chains():
    """The chains of the seventh review: SubParticles -> ParticleSets (stacks written) -> Extract warns; imported copy
    numbers refuse the import's particles and warn behind a Select; a reverted re-centring Subtract (the original
    images and frame) neither refuses nor warns, and one that kept every copy refuses; a join of a clean selection and
    a re-centred one warns; the original extraction and refinement pass."""
    from types import SimpleNamespace as N
    J = {1: N(id=1, name="001_extract", type="Extract", params={}, inputs=[], status="finished"),
         2: N(id=2, name="002_refine3d", type="Refine3D", params={"particles": 1}, inputs=[1], status="finished")}
    assert _refuse_warn(J, 1, 2) == (None, None)
    # 1. Refine3D -> SubParticles -> ParticleSets(write) -> its Extract
    J[3] = N(id=3, name="003_subparticles", type="SubParticles", params={"poses": 2, "particles": 1}, inputs=[2, 1],
             status="finished")
    J[4] = N(id=4, name="004_particlesets", type="ParticleSets", params={"particles": [3], "stacks": "write"},
             inputs=[3], status="finished")
    J[5] = N(id=5, name="005_stacks", type="Extract", params={"joined": 4, "made_by": 4, "micrographs": 1},
             inputs=[1, 3], status="finished")
    assert "003_subparticles" in _refuse_warn(J, 3, 2)[0]                   # SubParticles' own images
    why, warn = _refuse_warn(J, 5, 2)
    assert why is None and "003_subparticles" in warn, (why, warn)
    # 2. an expanded, re-centred Subtract exported and imported: the import keeps the copy numbers' count
    J[6] = N(id=6, name="006_extract_imported", type="Extract", params={"imported": True, "imported_copies": 120},
             inputs=[], status="finished")
    J[7] = N(id=7, name="007_select", type="Select", params={"source": 6}, inputs=[6], status="finished")
    assert "symmetry copies" in _refuse_warn(J, 6, 2)[0]
    why, warn = _refuse_warn(J, 7, 2)
    assert why is None and "006_extract_imported" in warn, (why, warn)
    # ... through a Class2D and a Select of it (warns); the ImportParticles job holding the poses (refused)
    J[20] = N(id=20, name="020_importparticles", type="ImportParticles", params={"imported_copies": 120}, inputs=[],
              status="finished")
    J[21] = N(id=21, name="021_class2d", type="Class2D", params={"particles": 6}, inputs=[6], status="finished")
    J[22] = N(id=22, name="022_select", type="Select", params={"source": 21}, inputs=[21], status="finished")
    why, warn = _refuse_warn(J, 22, 2)
    assert why is None and "006_extract_imported" in warn, (why, warn)
    assert "020_importparticles" in _refuse_warn(J, 22, 20)[0]
    # 3. Subtract(recentre) -> Subtract(revert, copies best): the original images in the original frame
    J[8] = N(id=8, name="008_subtract", type="Subtract", params={"particles": 1, "poses": 2, "recentre": True},
             inputs=[1, 2], status="finished", summary={"recentred": True, "mask_centre_a": [12.0, 0.0, 0.0]})
    J[9] = N(id=9, name="009_refine3d", type="Refine3D", params={"particles": 8, "poses": 8}, inputs=[8],
             status="finished", summary={"frame": {"kind": "region", "centre_a": [12.0, 0.0, 0.0]}})
    J[10] = N(id=10, name="010_revert", type="Subtract", params={"particles": 8, "poses": 9, "source": 1,
                                                                 "subtracted": 8, "revert": True, "copies": "best",
                                                                 "recentre": True, "sym_expand": "C2"},
              inputs=[8, 9], status="finished", summary={"reverted": True, "recentred": False, "copies": 1})
    assert _refuse_warn(J, 10, 10) == (None, None)
    J[10].summary = {"reverted": True, "recentred": False, "copies": 2}      # copies "all": every copy a row
    assert "symmetry copies" in _refuse_warn(J, 10, 10)[0]
    # 4. a join of a clean selection and a re-centred Subtract's selection, poses of the original refinement
    J[11] = N(id=11, name="011_select", type="Select", params={"source": 2}, inputs=[2], status="finished")
    J[12] = N(id=12, name="012_select", type="Select", params={"source": 9}, inputs=[9], status="finished")
    J[13] = N(id=13, name="013_particlesets", type="ParticleSets", params={"particles": [11, 12]}, inputs=[11, 12],
              status="finished")
    why, warn = _refuse_warn(J, 13, 2)
    assert why is None and ("008_subtract" in warn or "009_refine3d" in warn), (why, warn)
    # Job objects as references (class3d_job's callers): the same refusals
    assert "symmetry copies" in _refuse_warn(J, J[6], J[2])[0]
    assert c3._job_ids([J[6], "7:2", 3, None, ""]) == [6, 7, 3]


def test_relax_ancestry_walk_visits_each_job_once():
    """One walk for both roots, each job read once: a clean chain of 1,001 jobs with the two roots on it."""
    from types import SimpleNamespace as N
    J = {1: N(id=1, name="001_extract", type="Extract", params={}, inputs=[], status="finished")}
    for i in range(2, 1002):
        J[i] = N(id=i, name=f"{i:04d}_refine3d", type="Refine3D", params={"particles": 1, "poses": i - 1},
                 inputs=[1, i - 1], status="finished")
    for j_ in J.values():
        j_.path = f"/fake/jobs/{j_.id:04d}"
    P = _fake_project(J)
    calls = {"job": 0, "summary": 0}
    job0 = P.job

    def job(r):
        calls["job"] += 1
        return job0(r)

    def summary_of(j):                      # (as Project.summary_of: the job looked up again)
        calls["summary"] += 1
        return getattr(job(j), "summary", {})

    def summary_file(path):
        calls["summary"] += 1
        return getattr(J[int(path.split("/")[-2])], "summary", {})
    P.job, P.summary_of, P._summary_file = job, summary_of, summary_file
    assert c3.relax_ancestry_warning(P, 1000, 1001) is None
    assert calls["summary"] <= 1001 and calls["job"] <= 1001 + 2, calls


def test_relax_refusal_through_map_processing():
    """The sixth review's chain: a re-centring Subtract -> Refine3D -> VolumeTools (move_poses) -> Refine3D on the
    original extraction -> Sharpen (refine) -> VolumeTools (poses_from a record): the re-centred ancestry is found
    through every kind of reference (catalog inputs, a type's inputs, settings that name jobs) and warns."""
    from types import SimpleNamespace as N
    J = {1: N(id=1, name="001_extract", type="Extract", params={}, inputs=[], status="finished"),
         2: N(id=2, name="002_subtract", type="Subtract", params={"particles": 1, "recentre": True}, inputs=[1],
              status="queued"),
         3: N(id=3, name="003_refine3d", type="Refine3D", params={"particles": 2}, inputs=[2], status="finished"),
         4: N(id=4, name="004_volumetools", type="VolumeTools",
              params={"map": 3, "particles": 2, "aligned_to": 3, "poses_from": 3, "move_poses": True}, inputs=[3],
              status="finished"),
         5: N(id=5, name="005_refine3d", type="Refine3D", params={"particles": 1, "poses": 4}, inputs=[1],
              status="finished"),
         6: N(id=6, name="006_sharpen", type="Sharpen", params={"refine": 5}, inputs=[], status="finished"),
         7: N(id=7, name="007_volumetools", type="VolumeTools", params={"map": 6, "poses_from": 5, "op": "shift"},
              inputs=[], status="finished")}
    why, warn = _refuse_warn(J, 1, 7)
    assert why is None and "002_subtract" in warn, (why, warn)
    J[2].params["recentre"] = False                     # the same chain on plain (not re-centred) Subtract images
    assert _refuse_warn(J, 1, 7) == (None, None)


def test_relax_refusal_random_chains():
    """Random chains of jobs that carry poses or maps, each referring to the one before by a catalog input, its type's
    input setting (without a catalog input too) or a run-time record beside the catalog input: a re-centring Subtract
    or a SymExpand at the start warns from the end (no refusal: the end job holds neither); a plain extraction at the
    start passes."""
    import random
    from types import SimpleNamespace as N
    from celeris.jobinputs_core import _reg
    reg = _reg()
    kinds = ["Refine3D", "LocalRefine", "Reconstruct", "VolumeTools", "Sharpen", "Select", "Class3D", "HeteroRefine",
             "CtfRefine", "DensityModify"]
    rnd = random.Random(11)
    for trial in range(60):
        for start in ("Subtract", "SymExpand", "Extract"):
            J = {1: N(id=1, name="001_extract", type="Extract", params={}, inputs=[], status="finished")}
            p0 = {"Subtract": {"particles": 1, "recentre": True}, "SymExpand": {"poses": 1, "sym": "C2"},
                  "Extract": {}}[start]
            J[2] = N(id=2, name=f"002_{start.lower()}", type=start, params=dict(p0), inputs=[1], status="finished"
                     if start != "Subtract" else "queued")
            for i in range(3, 3 + rnd.randint(1, 8)):
                t = rnd.choice(kinds)
                prev = J[i - 1]
                spec = reg.get(t)
                key = spec.inputs[0].name if spec is not None and spec.inputs else "source"
                how = rnd.choice(["input", "setting", "setting_input", "record_input"])
                params = {}
                if how in ("setting", "setting_input"):
                    params[key] = prev.id
                if how == "record_input":       # (a run-time record beside the catalog input: VolumeTools' kind)
                    params["poses_from"] = prev.id
                    params["particles"] = 100   # (and a count under a name another type uses for a job)
                ins = [prev.id] if how in ("input", "setting_input", "record_input") else []
                J[i] = N(id=i, name=f"{i:03d}_{t.lower()}", type=t, params=params, inputs=ins, status="finished")
            end = max(J)
            why, warn = _refuse_warn(J, 1, end)
            assert why is None, (trial, start, why)
            if start == "Extract":
                assert warn is None, (trial, [(j.type, j.params, j.inputs) for j in J.values()], warn)
            else:
                assert warn and "002_" in warn, (trial, start, warn)


def test_turned_anchor_composes_with_the_copy():
    """A LocalRefine anchor turned with the copy a particle was given: anchor S when the pose went from A to A S, with
    rotations that do not commute."""
    g = torch.Generator().manual_seed(1)
    n = 20
    ang = lambda: torch.rand(n, generator=g) * 360 - 180       # noqa: E731
    A = ab.euler_to_matrix(ang(), torch.rand(n, generator=g) * 180, ang())
    An = ab.euler_to_matrix(ang(), torch.rand(n, generator=g) * 180, ang())
    X = ab.symmetry_ops("D2")
    k = torch.randint(0, 4, (n,), generator=g)
    rot, tilt, psi = ab.matrix_to_euler(An)
    out = c3.turned_anchor(dict(anchor_rot=rot.numpy(), anchor_tilt=tilt.numpy(), anchor_psi=psi.numpy()),
                           A, A @ X[k], X)
    got = ab.euler_to_matrix(torch.as_tensor(out["anchor_rot"]), torch.as_tensor(out["anchor_tilt"]),
                             torch.as_tensor(out["anchor_psi"]))
    assert float((got - An @ X[k]).abs().max()) < 1e-4


def test_relax_sym_memory_and_region_refusals(mixture, monkeypatch):
    """A group whose one particle at its copies does not fit the E-step's budget is refused (the batch is bounded by
    the budget, no minimum over it); images in a re-centred region's frame are refused, also when the poses only
    carry the frame record and the centre lies on an axis of the group (the poses may have been turned since)."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    monkeypatch.setattr(c3, "_free", lambda dev: 1e5)
    with pytest.raises(ValueError, match="relaxed symmetry"):
        c3.classify(clf, torch.arange(300), A[:300], t[:300], 2, 12.0, relax_ops=ab.symmetry_ops("I"),
                    relax_sum=True, n_iter=1, log=lambda *a: None)
    monkeypatch.undo()
    from types import SimpleNamespace
    from celeris import frames
    q = SimpleNamespace(name="q")
    monkeypatch.setattr(frames, "frame_of", lambda project, j: {"kind": "region", "centre_a": [40.0, 0.0, 0.0]})
    assert "re-centred" in c3.relax_region_refusal(None, q, q, None, ab.symmetry_ops("C2"), 2.0, "C2")
    monkeypatch.setattr(frames, "frame_of", lambda project, j: {"kind": "region", "centre_a": [0.0, 0.0, 40.0]})
    # (on the C2 axis in the consensus frame, but a refinement can have turned the poses: no region frame is taken)
    assert "re-centred" in c3.relax_region_refusal(None, q, q, None, ab.symmetry_ops("C2"), 2.0, "C2")
    monkeypatch.setattr(frames, "frame_of", lambda project, j: None)
    assert c3.relax_region_refusal(None, q, q, None, ab.symmetry_ops("C2"), 2.0, "C2") is None


def test_copies_start_cap_four_components(mixture):
    """Symmetry copies as rows with K 5: the first min(K - 1, 4) = 4 components only; repeated indices in idx (copies
    of one image without rows) likewise."""
    clf, A, labels, d = mixture
    n = 400
    X = ab.symmetry_ops("C2")
    rows = torch.arange(n).repeat_interleave(2)
    A_r = (A[:n, None] @ X[None]).reshape(-1, 3, 3)
    c3.classify(clf, torch.arange(n), A_r, torch.zeros(2 * n, 2), 5, 12.0, rows=rows, n_iter=1, log=lambda *a: None)
    assert c3.classify.last_components["coef"].shape[1] == 4
    lines = []
    c3.classify(clf, torch.arange(n).repeat(2), A_r, torch.zeros(2 * n, 2), 2, 12.0, n_iter=1, log=lines.append)
    assert c3.classify.last_components["coef"].shape[1] == 1
    assert not any("variability component 2:" in str(x) for x in lines)


def test_relax_sym_refusals():
    """relax_sym with sym_expand, a symmetry imposed on the maps, helical classes or an unknown group is refused by the
    settings check (make, check_job, an edit of a queued job); C1 or empty is off."""
    for kw in (dict(sym_expand="C2"), dict(sym="C2"), dict(helical_rise_a=4.75, helical_twist_deg=-1.0)):
        with pytest.raises(ValueError):
            c3.check_class3d(c3.Class3DSettings(relax_sym="C2", **kw))
    with pytest.raises(ValueError):
        c3.check_class3d(c3.Class3DSettings(relax_sym="Q7"))
    for off in ("", "C1"):
        c3.check_class3d(c3.Class3DSettings(relax_sym=off, sym_expand="C2"))
        assert not c3.relax_on(c3.Class3DSettings(relax_sym=off))
    from celeris.jobspec import coerce
    assert coerce(c3.Class3DSettings, {"relax_sym": " d 2"})["relax_sym"] == "D2"
    assert coerce(c3.Class3DSettings, {"relax_sym": " "})["relax_sym"] == ""


def test_low_snr_start(tmp_path):
    """Check recovery of the simulated domain split with the variability start at noise level 5.
    Reference accuracies are 0.90 with the true maps and 0.51-0.71 with random-subset starts."""
    labels = (np.random.default_rng(3).random(N) < SHARE).astype(int)
    global NOISE
    keep, NOISE = NOISE, 5.0
    try:
        A = _simulate(str(tmp_path / "p.mrcs"), [_volume(BASE), _volume(BASE + DOMAIN)], labels)
    finally:
        NOISE = keep
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(str(tmp_path / "p.mrcs"), diameter=200, max_res=8, gpus="0")
    s.clf._wait_loaded(N)
    r = c3.classify(s.clf, torch.arange(N), A, torch.zeros(N, 2), 2, 12.0, log=lambda *a: None)
    acc = _accuracy(r.z.numpy(), labels, 2)
    print(f"\n[class3d] noise 5, variability start: accuracy {acc:.3f}")
    assert acc > 0.8, acc


def test_variability_start_several_starts(tmp_path):
    """Compare the minimum classification accuracy across seeds for one and four power iteration starts
    on a simulated 50 / 50 mixture at noise level 5."""
    labels = (np.random.default_rng(3).random(N) < 0.5).astype(int)
    global NOISE
    keep, NOISE = NOISE, 5.0
    try:
        A = _simulate(str(tmp_path / "p.mrcs"), [_volume(BASE), _volume(BASE + DOMAIN)], labels)
    finally:
        NOISE = keep
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(str(tmp_path / "p.mrcs"), diameter=200, max_res=8, gpus="0")
    s.clf._wait_loaded(N)
    acc = {}
    for vs in (1, 4):
        for sd in (1002, 1012, 1015):
            r = c3.classify(s.clf, torch.arange(N), A, torch.zeros(N, 2), 2, 12.0, seed=sd, var_starts=vs,
                            log=lambda *a: None)
            acc[vs, sd] = _accuracy(r.z.numpy(), labels, 2)
    print("\n[class3d] one / four variability starts:", {k: round(v, 3) for k, v in acc.items()})
    assert min(acc[4, sd] for sd in (1002, 1012, 1015)) > 0.865, acc
    assert min(acc[1, sd] for sd in (1002, 1012, 1015)) < 0.855, acc        # (the case the starts are for)


def test_class3d_table_for_select_and_refine(tmp_path):
    """A Class3D job's table (uid, pose, cls, prob_k, half, used; symmetry-expanded: one row per copy) works for
    Select (select_classes) and as the poses of Refine3D with classes=(k,) (_posed_particles), as a HeteroRefine's."""
    from celeris import jobs, jobspec
    from test_project import _synthetic_project
    rng = np.random.default_rng(1)
    prj, pj, ex = _synthetic_project(tmp_path, rng)
    e = prj.particles(ex)
    n = len(e)
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "fake")
    prj.set_status(ref, "finished", dict(resolution_a=8.0))
    c = jobs.new_job(prj, "Class3D", {"particles": ex.id, "poses": ref.id}, {"n_classes": 2, "sym_expand": "C2"})
    assert c.type == "Class3D" and c.params["poses"] == ref.id and c.params["reference"] == ref.id
    assert jobspec.settings_of(c, c3.Class3DSettings).sym_expand == "C2"
    uid = np.repeat(e["uid"].to_numpy(), 2)
    cls = np.zeros(2 * n, np.int16)
    cls[1::2] = np.arange(n) % 2                    # copy 1 of every other particle in class 2
    z = np.zeros(2 * n, np.float32)
    prj.table(c, "particles").write(dict(uid=uid, rot=z, tilt=z, psi=z, shift_x_a=z + 1, shift_y_a=z - 1, cls=cls,
                                         fit=z + 0.1, half=np.zeros(2 * n, np.uint8), used=np.ones(2 * n, bool),
                                         prob_1=1 - cls.astype(np.float32), prob_2=cls.astype(np.float32),
                                         copy=np.tile([0, 1], n).astype(np.uint8)),
                                    np.repeat(e["movie_id"].to_numpy(), 2))
    prj.set_status(c, "finished", dict(classes=[dict(cls=1, particles=int((cls == 0).sum())),
                                                dict(cls=2, particles=int((cls == 1).sum()))]))
    assert "K2" in jobspec.key_of("Class3D", prj.summary_of(c))
    sel = jobs.select_classes(prj, c, [2])
    assert len(prj.selected_uids(sel)) == (np.arange(n) % 2).sum()
    r = jobs.refine3d_job(prj, ex, c, c, jobs.Refine3DSettings(classes=(2,)))
    src, poses, t_start, half, n_dup, dist = jobs._posed_particles(prj, r, ex, c, (2,), log=lambda *a: None)
    assert src.N + n_dup == (np.arange(n) % 2).sum() and (poses["cls"] == 1).all()
    assert np.allclose(t_start, [[1.0, -1.0]], atol=1e-3)            # same extraction: the shift is the pose's
    # as run_refine3d / run_local_refine call it for a classification's poses: the image index too (they failed:
    # "not enough values to unpack (expected 7, got 6)" - expand is False for class jobs)
    src, poses, t_start, half, n_dup, dist, img = jobs._posed_particles(prj, r, ex, c, (2,), log=lambda *a: None,
                                                                        expand=False, with_img=True)
    assert len(img) == len(t_start) and img.max() < src.N


def test_tiny_start_class_reseeded():
    """Check that reseeding a class of two outliers preserves minimum class sizes across all classes.
    Each class needs at least max(20, 1 % of the rows) in total and half that minimum per half set."""
    g = torch.Generator().manual_seed(0)
    R, K = 4139, 12
    Z = torch.randn((R, 4), generator=g)
    Z[:2] += 12.0                                         # two outliers
    cen = torch.cat([Z[:2].mean(0, keepdim=True), torch.randn((K - 1, 4), generator=g)])
    lab = torch.cdist(Z, cen).argmin(1)
    assert int((lab == 0).sum()) == 2
    half = torch.randperm(R, generator=g) % 2
    msgs = []
    new = c3.reseed_small(Z, lab, cen, half, log=msgs.append)
    counts = torch.bincount(new, minlength=K)
    min_n = max(20, int(np.ceil(0.01 * R)))
    assert int(counts.min()) >= min_n, counts.tolist()
    for h in (0, 1):
        assert int(torch.bincount(new[half == h], minlength=K).min()) >= min_n // 2, h
    assert msgs and "class 1 2 ->" in msgs[0], msgs
    # classes that were large enough keep their particles, apart from the ones given away
    assert float((new == lab).float().mean()) > 0.95


def test_kmeans_starts_degenerate_coordinates():
    """Identical or repeated variability coordinates: no NaN from k-means++, labels in range, the log says so; bad input
    is a clear error."""
    from celeris.class3d import kmeans_starts
    logs = []
    lab, cen = kmeans_starts(torch.zeros(50, 2), 4, 0, log=logs.append)
    assert lab.shape == (50,) and torch.isfinite(cen).all() and int(lab.max()) < 4
    assert "only 1 distinct" in logs[0]
    z = torch.tensor([[0.0, 0.0], [1.0, 1.0]]).repeat(20, 1)
    logs.clear()
    lab, _ = kmeans_starts(z, 4, 0, log=logs.append)
    assert len(torch.unique(lab)) == 2 and "only 2 distinct" in logs[0]
    with pytest.raises(ValueError, match="fewer particles"):
        kmeans_starts(torch.zeros(3, 2), 4, 0)
    with pytest.raises(ValueError, match="not finite"):
        kmeans_starts(torch.tensor([[float("nan"), 0.0]] * 10), 2, 0)
    g = torch.Generator().manual_seed(1)
    z = torch.cat([torch.randn(100, 2, generator=g) + c for c in (-9.0, 9.0)])      # the ordinary case still separates
    lab, _ = kmeans_starts(z, 2, 0)
    assert lab[:100].unique().numel() == 1 and lab[100:].unique().numel() == 1 and lab[0] != lab[100]


def test_half_reproducibility(mixture, tmp_path):
    """Check that independent half sets reproduce both classes of the two-state mixture.
    For the single-state control without the domain, no class should reproduce at K=2 or K=3."""
    clf, A, labels, d = mixture
    half = torch.randperm(N, generator=torch.Generator().manual_seed(1)) % 2
    hr = c3.half_reproducibility(clf, torch.arange(N), A, torch.zeros(N, 2), 2, 12.0, half, log=lambda *a: None)
    print(f"\n[class3d] two states: half-set r {[p['r'] for p in hr['pairs']]}")
    assert hr["reproduced"] == 2 and min(p["r"] for p in hr["pairs"]) > 0.5, hr
    A0 = _simulate(str(tmp_path / "one.mrcs"), [_volume(BASE), _volume(BASE)], labels)
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(str(tmp_path / "one.mrcs"), diameter=200, max_res=8, gpus="0")
    s.clf._wait_loaded(N)
    for K in (2, 3):
        hr = c3.half_reproducibility(s.clf, torch.arange(N), A0, torch.zeros(N, 2), K, 12.0, half, log=lambda *a: None)
        print(f"[class3d] one state, K {K}: half-set r {[p['r'] for p in hr['pairs']]}")
        assert hr["reproduced"] == 0, hr


def test_mixture_start_unequal_sizes():
    """The variability coordinates of a 30 / 70 mixture are cut at the valley by the mixture start (the classes keep
    their sizes) where k-means cuts a noisy two-state cloud in halves; one round cloud: no likelihood gain worth its parameters (delta_bic < 0)."""
    g = torch.Generator().manual_seed(0)
    R = 20000
    lab = (torch.rand(R, generator=g) < 0.3).long()
    nvar = torch.full((R, 2), 0.5)
    Z = torch.randn((R, 2), generator=g) * 0.7 + torch.stack([lab * 2.4, torch.zeros(R)], 1)
    sd = Z.std(0)
    Z = (Z - Z.mean(0)) / sd
    new, cen, info = c3.mixture_starts(Z, nvar / sd ** 2, 2, 0, log=lambda *a: None)
    small = int(torch.bincount(new).argmin())
    assert abs(float((new == small).float().mean()) - 0.3) < 0.04, info
    acc = max(float((new == lab).float().mean()), float((new != lab).float().mean()))
    assert acc > 0.9, (acc, info)
    Zn = torch.randn((R, 2), generator=g)
    info = c3.mixture_starts(Zn, torch.full((R, 2), 0.5), 2, 0, log=lambda *a: None)[2]
    assert info["delta_bic"] < 0, info
    # the penalty counts what K classes add to one: K - 1 means (d each) and K - 1 weights - the spread is one, shared
    # (it was (K - 1)(2 d + 1): a spread per class, 2 ln R = 19.8 too much here)
    import math
    assert c3.BIC_SPREADS == 0
    assert abs(info["delta_bic"] - (2 * info["loglik_gain"] - 3 * math.log(R))) < 0.25, info


def test_var_res_a_default_new_jobs_only():
    """var_res_a 20 is the default of new Class3D jobs (settings version 2); a stored job of version 1
    keeps the start it ran with (0 = over res_a, unless it set var_res_a); presets get today's default."""
    from types import SimpleNamespace
    from celeris import jobpresets as jp
    from celeris.jobspec import params_of, settings_of
    S = c3.Class3DSettings
    assert S().var_res_a == 20.0 and params_of(S())["settings_version"] == S.VERSION >= 2
    old = lambda **p: settings_of(SimpleNamespace(params=p), S)                         # noqa: E731
    assert old(n_classes=3).var_res_a == 0.0                                            # before the field existed
    assert old(n_classes=3, var_res_a=0.0, settings_version=1).var_res_a == 0.0
    assert old(n_classes=3, var_res_a=20.0, settings_version=1).var_res_a == 20.0       # set by its user: kept
    assert old(n_classes=3, settings_version=2).var_res_a == 20.0
    assert old(n_classes=3, var_res_a=0.0, settings_version=2).var_res_a == 0.0
    p = jp.check(dict(type="Class3D", name="saved before", version=1, values=dict(n_classes=3)))
    assert p["values"] == dict(n_classes=3) and not p["problems"], p                    # not a migrate-filled 0
    for b in jp.BUILTIN:
        if b["type"] == "Class3D":
            assert "var_res_a" not in b["values"]


def test_start_core_first_references(mixture, monkeypatch):
    """start_core (research switch): the first reconstruction holds each starting class's core only (mixture posterior
    >= the threshold); a class whose core is under START_CORE_MIN starts from all its rows; every particle is still
    classified and the domain recovered. Off (0): no posteriors kept, no weights made."""
    clf, A, labels, d = mixture
    msgs = []
    r = c3.classify(clf, torch.arange(N), A, torch.zeros(N, 2), 2, 12.0, n_iter=15, loo_folds=8, diff_filter=True,
                    start_core=0.9999, log=msgs.append)
    assert _accuracy(r.z.numpy(), labels, 2) > 0.95 and len(r.z) == N
    assert [m for m in msgs if "classes' cores" in m], msgs
    q, w = c3.mixture_starts.last_q, c3.classify.last_start_weights
    assert q.shape == (N, 2) and torch.allclose(q.sum(1), torch.ones(N), atol=1e-4)
    conf = q.max(1).values
    assert w.shape == (N,) and set(w.unique().tolist()) <= {0.0, 1.0}
    assert bool((w[conf >= 0.9999] == 1).all())                     # the cores are in
    assert float(w.sum()) < N or bool((conf >= 0.9999).all())        # rows below the threshold left out (if any)
    monkeypatch.setattr(c3, "START_CORE_MIN", (10 ** 9, 0.0))       # no core big enough: every class from all its rows
    c3.classify(clf, torch.arange(N), A, torch.zeros(N, 2), 2, 12.0, n_iter=2, loo_folds=8, diff_filter=True,
                start_core=0.9999, log=lambda *a: None)
    assert bool((c3.classify.last_start_weights == 1).all())
    c3.mixture_starts.last_q = c3.classify.last_start_weights = None
    c3.classify(clf, torch.arange(N), A, torch.zeros(N, 2), 2, 12.0, n_iter=2, log=lambda *a: None)
    assert c3.mixture_starts.last_q is None and c3.classify.last_start_weights is None


def test_class_difference_r_is_the_real_space_correlation():
    """jobs.class_difference_r correlates class differences on the half spectrum (rfftn): its kx = 0 column stands for
    itself only, every other column for itself and its Hermitian mate, so the band's weight there must be sqrt(0.5) on
    each factor. With 0.5 on each (0.25 on the products), a difference that varies along y and z only - all its power
    at kx = 0 - read r 0.46 instead of the real-space 0.62."""
    from celeris.jobs import class_difference_r
    from celeris.maputil import kgrid3
    g = torch.Generator().manual_seed(0)
    b = 32
    common = torch.randn(b, b, 1, generator=g).expand(b, b, b)          # constant along x
    halves = [(common + torch.randn(b, b, b, generator=g), common + torch.randn(b, b, b, generator=g)),
              (-common + torch.randn(b, b, b, generator=g), -common + torch.randn(b, b, b, generator=g))]
    out = class_difference_r(halves, [0.5, 0.5], torch.ones(b, b, b), float(b), 1e9, b / 15.5)
    band = (kgrid3(b, "cpu") <= 15.5).float()
    lp = lambda v: torch.fft.irfftn(torch.fft.rfftn(v) * band, s=v.shape)           # noqa: E731
    for k, p in enumerate(out["pairs"]):
        d1 = lp(halves[k][0] - 0.5 * (halves[0][0] + halves[1][0]))
        d2 = lp(halves[k][1] - 0.5 * (halves[0][1] + halves[1][1]))
        r = float((d1 * d2).sum() / ((d1 * d1).sum() * (d2 * d2).sum()).sqrt())
        assert abs(p["r"] - r) < 2e-3, (p, r)


def test_sym_expand_hint_only_for_a_stated_symmetry():
    """A focused classification of a particle the user stated to be symmetric (its sym, or the poses' refinement
    symmetry) without sym_expand gets the note; C1, no mask, sym_expand set or SymExpand poses: none."""
    from celeris.class3d import sym_expand_hint
    h = sym_expand_hint("12", "", "C1", "D2", "Refine3D")
    assert h and "sym_expand D2" in h and "4 copies" in h
    assert sym_expand_hint("12", "", "C4", None, "Refine3D") and "sym_expand C4" in sym_expand_hint("12", "", "C4", None)
    assert sym_expand_hint("", "", "C1", "D2", "Refine3D") is None            # not focused
    assert sym_expand_hint("12", "D2", "C1", "D2", "Refine3D") is None        # already expanded
    assert sym_expand_hint("12", "", "C1", "C1", "Refine3D") is None          # nothing stated
    assert sym_expand_hint("12", "", "C1", "D2", "SymExpand") is None         # the poses are copies already


def test_halves_own_subtraction_new_jobs_only():
    """Settings version 3: check_halves' subtraction per half set (each half's own consensus half map) for new jobs;
    a job stored at version 2 or earlier keeps the full consensus in both half checks, as it ran."""
    from celeris.class3d import Class3DSettings
    assert Class3DSettings.VERSION >= 3 and Class3DSettings().halves_own_subtraction is True
    assert Class3DSettings.migrate(dict(n_classes=3), 2)["halves_own_subtraction"] is False
    assert Class3DSettings.migrate(dict(n_classes=3, halves_own_subtraction=True), 2)["halves_own_subtraction"] is True
    assert "halves_own_subtraction" not in Class3DSettings.migrate(dict(n_classes=3), 3)


def test_focus_split_warnings_say_noise_first():
    """Focused HeteroRefine's split verdict as job warnings (the job page's Checks): not reproduced -> a warning that
    starts 'the split into classes may be noise'; reproduced -> none; not measured -> says so and that it may be noise,
    a focused Class3D's own check quoted as that job's verdict on its own partition, never as the result's."""
    from celeris.jobs import focus_split_warnings
    pairs = [dict(cls=1, r=-0.03, share=0.6), dict(cls=2, r=-0.03, share=0.4)]
    w = focus_split_warnings(dict(pairs=pairs, reproduced=0, band_a=[4.7, 4.2]), False)
    assert len(w) == 1 and w[0].startswith("the split into classes may be noise") and "-0.03" in w[0]
    good = [dict(cls=1, r=0.72, share=0.5), dict(cls=2, r=0.72, share=0.5)]
    assert focus_split_warnings(dict(pairs=good, reproduced=2, band_a=[4.7, 4.2]), True) == []
    nb = dict(pairs=[], reproduced=0, band_a=[4.9, 6.6], note="no band beyond 4.9 A", no_band=True)
    w = focus_split_warnings(dict(nb, start_check=dict(job="008_class3d_x", reproduced=5, classes=5)), None)
    assert len(w) == 1 and "not measured" in w[0] and "may be noise" in w[0] and "008_class3d_x" in w[0]
    assert "not on this result" in w[0]
    w = focus_split_warnings(dict(nb), None)
    assert "may be noise" in w[0] and "not measured" in w[0]
    assert focus_split_warnings(None, None) == []


def test_focus_check_does_not_pass_shared_start_information():
    """Focused HeteroRefine's half-set check (the two-mask branch): class differences both half sets
    inherit from the shared start references - held below the start's resolution, or in the shells the first iteration
    still compared them at - must not read as reproduced; a real difference inside the focus mask must. The old order
    (mask, then band) leaks the coarse shared difference into the band through the mask's own spectrum."""
    import torch
    from celeris.jobs import class_difference_r, focus_check_band, focus_difference_r, focus_shared_shell
    from celeris.maputil import kgrid3
    b, apix, res_start = 48, 2.0, 12.0
    box_a = b * apix
    g = torch.Generator().manual_seed(0)
    kk = kgrid3(b, "cpu")
    x = torch.arange(b, dtype=torch.float32) - b // 2
    rr = ((x[:, None, None] - 8) ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2).sqrt()
    focus = (rr <= 6).float()                                       # a small region, hard edge

    def field(k_lo, k_hi, amp):
        f = torch.fft.rfftn(torch.randn(b, b, b, generator=g))
        return torch.fft.irfftn(f * ((kk >= k_lo) & (kk < k_hi)).float(), s=(b, b, b)) * amp

    base = field(0, b / 2, 1.0)

    def halves(shared):                       # two classes, opposite shared differences, independent noise per half
        return [tuple(base + sgn * shared + field(0, b / 2, 1.0) for _ in (0, 1)) for sgn in (1, -1)]

    kb = focus_check_band(box_a, b, focus_shared_shell(box_a, b, res_start), [4.0, 4.0])
    assert kb is not None and kb[0] > 1.15 * box_a / res_start + 3      # beyond the first iteration's last shell
    r_ = lambda out: max(abs(d["r"]) for d in out["pairs"])            # noqa: E731
    # 1. shared below res_start: masking first leaks it; band first does not
    hk = halves(field(0, box_a / res_start, 30.0))
    old_masked = class_difference_r(hk, [0.5, 0.5], focus, box_a, res_start, box_a / kb[1])
    old_open = class_difference_r(hk, [0.5, 0.5], torch.ones_like(focus), box_a, res_start, box_a / kb[1])
    new = focus_difference_r(hk, [0.5, 0.5], focus, box_a, *kb)
    assert r_(old_open) < 0.15 and r_(old_masked) > 0.3 and r_(new) < 0.15, (old_open, old_masked, new)
    # 2. shared out to the first iteration's last shell (the start low-pass's tail, compared at iteration 1)
    hk = halves(field(0, kb[0] - 1.0, 30.0))
    assert r_(focus_difference_r(hk, [0.5, 0.5], focus, box_a, *kb)) < 0.15
    # 3. a real difference inside the focus mask, at every resolution: reproduced
    real = torch.fft.irfftn(torch.fft.rfftn(field(0, b / 2, 3.0) * focus), s=(b, b, b))
    out = focus_difference_r(halves(real), [0.5, 0.5], focus, box_a, *kb)
    assert out["reproduced"] == 2 and min(d["r"] for d in out["pairs"]) > 0.5, out


def _focus_fields(b, apix, seed):
    import torch
    from celeris.maputil import kgrid3
    g = torch.Generator().manual_seed(seed)
    kk = kgrid3(b, "cpu")

    def field(k_lo, k_hi, amp):
        f = torch.fft.rfftn(torch.randn(b, b, b, generator=g))
        return torch.fft.irfftn(f * ((kk >= k_lo) & (kk < k_hi)).float(), s=(b, b, b)) * amp
    x = torch.arange(b, dtype=torch.float32) - b // 2
    rr = ((x[:, None, None] - 8) ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2).sqrt()
    return field, (rr <= 6).float()


def test_focus_check_band_follows_the_shared_searches():
    """The band starts beyond every shell compared with the references both half sets shared: the
    first iteration's alignment with its alignment factor, and a global search against the starts. Box 48 at 2 A/px,
    start 12 A, align_res_factor 2: the first search reaches shell 21.4, so a difference shared out to it passed the
    factor-1 band (r 0.999); now there is no band (not measured)."""
    from celeris.jobs import focus_check_band, focus_difference_r, focus_shared_shell
    b, apix, res_start = 48, 2.0, 12.0
    box_a = b * apix
    k1 = focus_shared_shell(box_a, b, res_start)
    k2 = focus_shared_shell(box_a, b, res_start, align_factor=2.0)
    assert abs(k1 - (1.15 * box_a / res_start + 3)) < 1e-6 and abs(k2 - 21.4) < 1e-6
    assert focus_shared_shell(box_a, b, res_start, global_res_a=6.0) == box_a / 6.0    # global search: box / res
    # (box 128 at 2 A/px, start 12 A, global 9 A, factor 0.5 - the global search scores through
    # shell 28.44 whatever the factor; the factor-scaled reach gave 19.36)
    assert abs(focus_shared_shell(256.0, 128, 12.0, align_factor=0.5, global_res_a=9.0) - 256.0 / 9.0) < 1e-6
    old_band = focus_check_band(box_a, b, k1, [4.0, 4.0])
    assert old_band is not None and focus_check_band(box_a, b, k2, [4.0, 4.0]) is None
    field, focus = _focus_fields(b, apix, 0)
    base = field(0, b / 2, 1.0)
    shared = field(0, k2, 30.0)                  # what a factor-2 first search let both halves inherit
    hk = [tuple(base + sg * shared + field(0, b / 2, 1.0) for _ in (0, 1)) for sg in (1, -1)]
    assert min(d["r"] for d in focus_difference_r(hk, [0.5, 0.5], focus, box_a, *old_band)["pairs"]) > 0.9


def test_focus_check_leaves_decoys_out_of_the_mean():
    """Two real classes of the same signal and a populated noise-only decoy: with the decoy in the
    mean, the real classes share its contrast and read reproduced (r 0.946); without it they do not."""
    import torch
    from celeris.jobs import focus_check_band, focus_difference_r, focus_shared_shell
    b, apix = 48, 2.0
    box_a = b * apix
    field, focus = _focus_fields(b, apix, 1)
    kb = focus_check_band(box_a, b, focus_shared_shell(box_a, b, 12.0), [4.0, 4.0])
    sig = field(0, b / 2, 3.0)
    hk = [tuple(sig + field(0, b / 2, 1.0) for _ in (0, 1)) for _ in range(2)]
    hk.append(tuple(torch.zeros_like(sig) + field(0, b / 2, 1.0) for _ in (0, 1)))       # the decoy: noise only
    with_ = focus_difference_r(hk, [0.25, 0.25, 0.5], focus, box_a, *kb)
    without = focus_difference_r(hk, [0.25, 0.25, 0.5], focus, box_a, *kb, exclude=[2])
    assert min(d["r"] for d in with_["pairs"][:2]) > 0.5
    assert [d["cls"] for d in without["pairs"]] == [1, 2] and max(abs(d["r"]) for d in without["pairs"]) < 0.15


def test_class_check_leaves_decoys_out_of_the_mean():
    """The unfocused HeteroRefine half-set check (class_difference_r) as the focused one: a populated noise-only decoy
    in the share-weighted mean gave two real classes of one signal its contrast in both halves (reproduced, r > 0.5)
    - the decoys were dropped from the pairs only after the differences were formed. exclude leaves them out of the
    mean too."""
    import torch
    from celeris.jobs import class_difference_r
    b, apix = 48, 2.0
    box_a = b * apix
    field, _ = _focus_fields(b, apix, 1)
    sig = field(0, b / 2, 3.0)
    hk = [tuple(sig + field(0, b / 2, 1.0) for _ in (0, 1)) for _ in range(2)]
    hk.append(tuple(torch.zeros_like(sig) + field(0, b / 2, 1.0) for _ in (0, 1)))       # the decoy: noise only
    ones = torch.ones(b, b, b)
    with_ = class_difference_r(hk, [0.25, 0.25, 0.5], ones, box_a, 20.0, 4.0)
    without = class_difference_r(hk, [0.25, 0.25, 0.5], ones, box_a, 20.0, 4.0, exclude=[2])
    assert min(d["r"] for d in with_["pairs"][:2]) > 0.5
    assert [d["cls"] for d in without["pairs"]] == [1, 2] and max(abs(d["r"]) for d in without["pairs"]) < 0.15


def test_focus_split_verdict_never_from_a_collapse_or_without_a_band():
    """split_reproduced: a collapsed split (a class below the particle floor) is not measured even
    when its pairs read reproduced; no band of its own -> not measured (no stand-in verdict from the start partition)."""
    from celeris.jobs import focus_split_verdict
    rep = lambda: dict(pairs=[dict(cls=1, r=0.7), dict(cls=2, r=0.7)], reproduced=2)       # noqa: E731
    assert focus_split_verdict(rep(), [25000, 25000], 250) is True
    r_ = rep()
    assert focus_split_verdict(r_, [50000, 0], 250) is None and "collapsed" in r_["note"]
    assert focus_split_verdict(rep(), [30000, 20000, 10], 250, decoys={3}) is True           # a decoy may empty
    assert focus_split_verdict(dict(pairs=[], reproduced=0, no_band=True, note="no band"), [25000, 25000], 250) is None
    assert focus_split_verdict(dict(pairs=[dict(cls=1, r=0.1), dict(cls=2, r=0.1)], reproduced=0), [30000, 20000],
                               250) is False
    assert focus_split_verdict(None, [1, 1], 250) is None
    # relax_sym: the halves were registered on their agreement - never a verdict, even with pairs that read reproduced
    reg = dict(rep(), symmetry_registered=True, role="diagnostic")
    assert focus_split_verdict(reg, [25000, 25000], 250) is None
    from celeris.jobs import SYMMETRY_REGISTERED_NOTE, focus_split_warnings
    w = focus_split_warnings(dict(pairs=[], reproduced=0, no_band=True, symmetry_registered=True,
                                  note=SYMMETRY_REGISTERED_NOTE, role="diagnostic"), None)
    assert "diagnostic" in w[0] and SYMMETRY_REGISTERED_NOTE in w[0] and "may be noise" in w[0]
    w = focus_split_warnings(dict(pairs=[dict(cls=1, r=0.1), dict(cls=2, r=0.1)], reproduced=0, band_a=[4.7, 4.2]),
                             False)
    assert "diagnostic" in w[0]


def test_focus_mode_refuses_recentred_images():
    """The refusal is decided by the images: a re-centring Subtract's images re-centred off the box
    centre are refused with any poses (the Subtract's or the consensus refinement's: references and masks would be cut
    about the wrong centre), a selection of them too; a region at the box centre (identity frame) and the full-box
    particles run; the message does not suggest other poses."""
    from types import SimpleNamespace as NS
    from celeris.jobs import focus_frame_refusal
    sub = NS(id=12, name="012_subtract", type="Subtract")
    sel = NS(id=13, name="013_select", type="Select")
    ext = NS(id=4, name="004_extract", type="Extract")

    sel.params = dict(source=12)
    sub.params, ext.params = {}, {}

    def project(centre):
        jobs_ = {12: sub, 13: sel, 4: ext}
        return NS(summary_of=lambda j: dict(recentred=True, mask_centre_a=centre) if j is sub else {},
                  ancestor=lambda j, types: sub if j is sel else None, job=lambda ref: jobs_[int(ref)])
    refine = NS(name="009_refine3d", type="Refine3D")
    msg = focus_frame_refusal(project([12.0, -4.0, 0.0]), NS(focus_mask="7"), refine, sub)
    assert msg and "re-centred" in msg and "poses" not in msg.split(" - ")[-1]
    assert focus_frame_refusal(project([12.0, -4.0, 0.0]), NS(focus_mask="7"), sub, sel)          # a selection of them
    assert focus_frame_refusal(project([12.0, -4.0, 0.0]), NS(focus_mask="7"), sub, ext) is None  # full-box particles
    assert focus_frame_refusal(project([0.0, 0.0, 0.0]), NS(focus_mask="7"), refine, sub) is None  # identity frame
    assert focus_frame_refusal(project([12.0, -4.0, 0.0]), NS(focus_mask=""), refine, sub) is None  # not focused


def test_focus_refusal_follows_the_particles_input_not_the_nearest_branch():
    """An alignment job as the particles input: its particles branch Select -> Class2D -> re-centred
    Subtract holds the images, while its poses / reference branch has a nearer Extract. The image source is found along
    the particles input (jobinputs.images_of, through the Select to the job it selected from) - refused; the lineage's
    nearest particle job (the Extract) would have let it run."""
    from types import SimpleNamespace as NS
    from celeris.jobs import _image_source, focus_frame_refusal
    sub = NS(id=12, name="012_subtract", type="Subtract", params={})
    c2d = NS(id=15, name="015_class2d", type="Class2D", params=dict(particles=12))
    sel = NS(id=13, name="013_select", type="Select", params=dict(source=15))
    ext = NS(id=4, name="004_extract", type="Extract", params={})
    ref = NS(id=9, name="009_refine3d", type="Refine3D", params=dict(particles=4))
    hr = NS(id=20, name="020_initialmodel", type="Refine3D", params=dict(particles=13, poses=9, reference=9))
    jobs_ = {j.id: j for j in (sub, c2d, sel, ext, ref, hr)}
    prj = NS(job=lambda r: jobs_[int(getattr(r, "id", r))],
             summary_of=lambda j: dict(recentred=True, mask_centre_a=[10.0, 0.0, 0.0]) if j is sub else {},
             ancestor=lambda j, types: ext)                       # the nearest particle job on any branch
    assert _image_source(prj, hr) is sub
    assert focus_frame_refusal(prj, NS(focus_mask="7"), ref, hr)
    assert _image_source(prj, NS(id=21, name="021_refine3d", type="Refine3D", params=dict(particles=4))) is ext


def test_focus_check_needs_an_iteration_of_each_half():
    """n_iter 0: the half maps are the starting references, identical in both halves - the check
    over the band read r 1.0 (reproduced) from their low-pass tail. It is not measured without an alignment iteration
    after the shared start; one iteration or more, and no registration: measured."""
    import torch
    from celeris.jobs import (NO_OWN_ITERATION_NOTE, focus_check_band, focus_check_skip, focus_difference_r,
                              focus_shared_shell, focus_split_verdict)
    from celeris.maputil import kgrid3
    b, apix = 48, 2.0
    box_a = b * apix
    kk = kgrid3(b, "cpu")
    g = torch.Generator().manual_seed(0)
    x = torch.arange(b, dtype=torch.float32) - b // 2
    rr = ((x[:, None, None] - 8) ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2).sqrt()
    focus = (rr <= 6).float()
    lp = torch.exp(-torch.log(torch.tensor(2.0)) * (kk / (box_a / 12.0)) ** 2)        # the start's Gaussian low-pass
    refs = [torch.fft.irfftn(torch.fft.rfftn(torch.randn(b, b, b, generator=g)) * lp, s=(b, b, b)) for _ in (0, 1)]
    halves = [(r_, r_.clone()) for r_ in refs]                                        # both halves = the start
    kb = focus_check_band(box_a, b, focus_shared_shell(box_a, b, 12.0), [4.0, 4.0])
    leak = focus_difference_r(halves, [0.5, 0.5], focus, box_a, *kb)
    assert leak["reproduced"] == 2 and min(d["r"] for d in leak["pairs"]) > 0.99
    rec = focus_check_skip(0, 0.0)
    assert rec["note"] == NO_OWN_ITERATION_NOTE and focus_split_verdict(rec, [25000, 25000], 250) is None
    assert focus_check_skip(12, 0.0) is None and focus_check_skip(12, 21.8)["symmetry_registered"]


def test_dashboard_diagnostic_split_follows_the_stored_verdict():
    """The dashboard's key number for focused HeteroRefine's diagnostic check follows the
    summary's split_reproduced: none (a collapse, no band, registration) -> 'not measured' and the reason, never 'N of
    N' from the pairs that survived."""
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    src = (Path(__file__).parents[1] / "celeris/web/dash.js").read_text(encoding="utf-8")
    fn = src[src.index("function diagnosticSplit("):src.index("const CHECK_RANK =")]
    subprocess.run([node, "-e", fn + r"""
const assert = require('node:assert/strict');
const pairs = [{cls: 1, r: 0.7}, {cls: 2, r: 0.7}];
let [v, c] = diagnosticSplit({split_reproduced: null, reproducibility: {role: 'diagnostic', pairs, reproduced: 2,
  note: 'not measured: class 3 ended with fewer than 250 particles (the split collapsed)'}});
assert.equal(v, 'not measured'); assert.match(c, /collapsed/); assert.match(c, /diagnostic/);
[v, c] = diagnosticSplit({reproducibility: {role: 'diagnostic', pairs: [], reproduced: 0,
  note: 'not measured, symmetry registered between halves'}});
assert.equal(v, 'not measured'); assert.match(c, /symmetry registered/);
[v, c] = diagnosticSplit({split_reproduced: true, reproducibility: {role: 'diagnostic', pairs, reproduced: 2}});
assert.equal(v, '2 of 2');
[v, c] = diagnosticSplit({split_reproduced: false, reproducibility: {role: 'diagnostic', pairs, reproduced: 0}});
assert.equal(v, '0 of 2'); assert.match(c, /not reproduced/);
"""], check=True, capture_output=True, text=True, timeout=15, encoding="utf-8")


def test_focus_check_excludes_the_symmetry_registration_shells():
    """Relaxed symmetry turns half 2 into half 1's frame by the operator under which the halves
    agree best (abinitio.relax_half_operator) - a choice made on the shells the check would then call reproduced. D2,
    box 48 at 2 A/px, a D2-symmetric signal common to both classes and independent noise per class and half (one
    state): after the registration the class differences agree more between the halves in the shells it compared
    (5 seeds: mean r -0.004 -> 0.153 here; a second construction -0.04 -> 0.43); the check therefore starts beyond
    them (focus_shared_shell registration_shell) - here nothing is left: not measured."""
    import numpy as np
    import torch
    from celeris import abinitio as ab
    from celeris.jobs import focus_check_band, focus_difference_r, focus_shared_shell
    from celeris.maputil import kgrid3
    b, apix, res_start = 48, 2.0, 12.0
    box_a = b * apix
    ops = ab.symmetry_ops("D2")
    kk = kgrid3(b, "cpu")
    x = torch.arange(b, dtype=torch.float32) - b // 2
    rr = (x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2).sqrt()
    focus = (rr <= 4).float()
    k_reg = float(min(b // 2, box_a / max(4.0, 2.2 * apix)))          # the registration's shells (classes at 4 A)
    k_lo = focus_shared_shell(box_a, b, res_start) + 2.0
    k_hi = b / 2.1
    before, after = [], []
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)

        def field(amp, k_hi_=b / 2):
            f = torch.fft.rfftn(torch.randn(b, b, b, generator=g))
            return torch.fft.irfftn(f * (kk < k_hi_).float(), s=(b, b, b)) * amp
        sig = field(1.0, 14.0)
        fl = lambda t, *ds: [t := torch.roll(t.flip(d_), 1, d_) for d_ in ds][-1]   # noqa: E731 - i -> -i about b // 2
        sig = (sig + fl(sig, 1, 2) + fl(sig, 0, 2) + fl(sig, 0, 1)) / 4                    # 2-folds about x, y, z
        sig = sig * (rr <= 16).float()
        halves = [[sig + field(1.0) * (rr <= 3).float() for _ in (0, 1)] for _ in (0, 1)]   # noise: few voxels
        r0 = focus_difference_r([tuple(h) for h in halves], [0.5, 0.5], focus, box_a, k_lo, k_hi)
        before.append(min(d["r"] for d in r0["pairs"]))
        reg = []
        for h0, h1 in halves:
            v0, v1 = (ab.Volume(b, "cpu", pad=2, grid_correct=False) for _ in (0, 1))
            v0.set_real(h0)
            v1.set_real(h1)
            k_, _ = ab.relax_half_operator(v0, v1, ops, k_reg)
            if k_ != 0:
                v1.rotate(ops[k_])
            reg.append((v0.real(), v1.real()))
        r1 = focus_difference_r(reg, [0.5, 0.5], focus, box_a, k_lo, k_hi)
        after.append(min(d["r"] for d in r1["pairs"]))
    assert np.mean(after) > np.mean(before) + 0.1, (before, after)
    assert focus_check_band(box_a, b, focus_shared_shell(box_a, b, res_start, registration_shell=k_reg),
                            [4.0, 4.0]) is None


def test_hetero_gate_needs_the_reference_seeds_of_the_runs(tmp_path):
    """The test bed's gate reads the seeds each run recorded: reference runs that both recorded
    seed 0 against candidate seeds 0 / 1 fail the case; matching seeds pass it."""
    import importlib.util
    import json
    import os
    import sys
    from types import SimpleNamespace as NS
    here = os.path.join(os.path.dirname(__file__), "..", "scripts")
    sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location("hetero_testbed", os.path.join(here, "hetero_testbed.py"))
    tb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tb)

    def write(case, arm, seed, rec_seed, **kw):
        d = tmp_path / case / "runs" / arm / f"full_s{seed}"
        d.mkdir(parents=True, exist_ok=True)
        if arm == "c3mv3":
            (d / "run.json").write_text(json.dumps(dict(seed=rec_seed, reproducibility=dict(reproduced=2))), encoding="utf-8")
        else:
            (d / "score.json").write_text(json.dumps(dict(
                seed=rec_seed, n=50000, class_sizes=[25000, 25000], split_reproduced=True,
                check_halves=dict(pairs=[dict(cls=1, r=0.6), dict(cls=2, r=0.6)], reproduced=2, band_a=[4.7, 4.2]))), encoding="utf-8")
    for s_ in (0, 1):
        write("d10", "fhr7", s_, s_)
        write("d10", "c3mv3", s_, 0)                     # both reference runs recorded seed 0
    out = tmp_path / "gate.json"
    tb.cmd_gate(NS(data=str(tmp_path), arm="fhr7", real_arm="", out=str(out)))
    row = next(r for r in json.loads(out.read_text(encoding="utf-8"))["rows"] if r["case"] == "d10")
    assert row["verdict"].startswith("fail (the reference arm's recorded seeds")
    write("d10", "c3mv3", 1, 1)
    tb.cmd_gate(NS(data=str(tmp_path), arm="fhr7", real_arm="", out=str(out)))
    row = next(r for r in json.loads(out.read_text(encoding="utf-8"))["rows"] if r["case"] == "d10")
    assert row["verdict"] == "pass", row


def test_hetero_gate_requires_measured_controls(tmp_path):
    """The gate passes only with its controls measured: n00 not measured, or every case not
    measured, fails; only a listed exception (EMPIAR-10076, its Nyquist) may read not measured."""
    import importlib.util
    import json
    import os
    import sys
    from types import SimpleNamespace as NS
    here = os.path.join(os.path.dirname(__file__), "..", "scripts")
    sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location("hetero_testbed", os.path.join(here, "hetero_testbed.py"))
    tb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tb)
    ok_r = dict(pairs=[dict(cls=1, r=0.6), dict(cls=2, r=0.6)], reproduced=2, band_a=[4.7, 4.2])
    null_r = dict(pairs=[dict(cls=1, r=0.01), dict(cls=2, r=0.01)], reproduced=0, band_a=[4.7, 4.2])
    nb = dict(pairs=[], reproduced=0, band_a=[4.9, 6.9], no_band=True, note="no band beyond 4.9 A")

    def build(root, unmeasured):
        for c in tb.DEV_CASES + tb.HELD_CASES + ("e10076",):
            k = 5 if c == "e10076" else 2
            ref_rep = 0 if c in ("n00", "h05") else k
            for s_ in (0, 1):
                d = root / c / "runs" / ("c3m" if c == "e10076" else "c3mv3") / f"full_s{s_}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "run.json").write_text(json.dumps(dict(seed=s_, reproducibility=dict(reproduced=ref_rep))), encoding="utf-8")
                d = root / c / "runs" / "fhr8" / f"full_s{s_}"
                d.mkdir(parents=True, exist_ok=True)
                ch = nb if c in unmeasured else (null_r if c in ("n00",) else ok_r)
                (d / "score.json").write_text(json.dumps(dict(seed=s_, n=50000, class_sizes=[25000] * 2, check_halves=ch)), encoding="utf-8")

    def gate(unmeasured):
        root = tmp_path / ("_".join(sorted(unmeasured)) or "none")
        build(root, unmeasured)
        out = root / "gate.json"
        tb.cmd_gate(NS(data=str(root), arm="fhr8", real_arm="", out=str(out)))
        return json.loads(out.read_text(encoding="utf-8"))
    assert gate({"e10076"})["passed"] is True                           # the listed exception only
    assert gate({"e10076", "n00"})["passed"] is False                   # the null control not measured
    every = set(tb.DEV_CASES + tb.HELD_CASES + ("e10076",))
    g_ = gate(every)
    assert g_["passed"] is False and all(r["verdict"] != "pass" for r in g_["rows"])


def test_hetero_start_from_classes_rule():
    """HeteroRefine start (settings version 6; "auto" the default): K copies of one map with poses start from a 3D classification at the
    poses ("auto" -> "classes": copies differ by noise only, the heterogeneity benchmark's mixtures split by it at ARI
    0.000 - 0.006); different maps, helical classes, a focus mask, decoys or particles without poses keep the
    references; older jobs keep "references" (migrate)."""
    from types import SimpleNamespace
    from celeris.jobs import HeteroRefineSettings as H, hetero_start
    from celeris.jobspec import settings_of
    q = SimpleNamespace(name="009_refine3d")
    L = SimpleNamespace(new=np.zeros(5, bool))
    s = H(references=("9", "9", "9"))
    assert H.VERSION >= 6
    s = H(references=("9", "9", "9"), start="auto")
    assert hetero_start(s, q, None, L) == "classes"
    assert hetero_start(H(references=("9", "12")), q, None, L) == "references"
    assert hetero_start(H(references=("9", "decoy")), q, None, L) == "references"
    assert hetero_start(H(references=("9", "9"), focus_mask="15"), q, None, L) == "references"
    assert hetero_start(s, q, [dict(rise_a=4.75)], L) == "references"
    assert hetero_start(s, None, None, None) == "references"
    assert hetero_start(s, q, None, SimpleNamespace(new=np.array([False, True]))) == "references"
    assert hetero_start(H(references=("9", "12"), start="classes"), q, None, L) == "classes"
    with pytest.raises(ValueError):
        hetero_start(H(references=("9", "9"), start="classes", focus_mask="15"), q, None, L)
    old = settings_of(SimpleNamespace(params=dict(references=["9", "9"], settings_version=5)), H)
    assert old.start == "references"
    # the defaults (changed in place: no old jobs to keep): start auto, class_prior and final_classes on
    assert H().start == "auto" and H().class_prior and H().final_classes


def test_hetero_start_settings_honoured_or_refused():
    """With start classes a set res_start_a would not be used: refused (at make and at run); settings the final
    classification cannot honour (drop_frac, a view limit, a set mask) leave final_classes out, never dropped."""
    from types import SimpleNamespace
    from celeris.jobs import HeteroRefineSettings as H, hetero_start, final_classes_blockers
    q = SimpleNamespace(name="009_refine3d")
    L = SimpleNamespace(new=np.zeros(5, bool))
    with pytest.raises(ValueError, match="res_start_a"):
        hetero_start(H(references=("9", "9"), res_start_a=12.0), q, None, L)
    assert hetero_start(H(references=("9", "12"), res_start_a=12.0), q, None, L) == "references"
    assert final_classes_blockers(H()) == []
    assert final_classes_blockers(H(drop_frac=0.1)) == ["drop_frac"]
    assert final_classes_blockers(H(limit_tilt_deg=30.0)) == ["limit_tilt"]
    assert final_classes_blockers(H(mask="15")) == ["mask 15"]


def test_partition_scored_with_its_own_shares(mixture):
    """final_classes scores both partitions alike: pi_from_z0 starts the class prior at the partition's own shares
    (the first E-step's held-out log-likelihood of an 80/20 split read the uniform prior's KL penalty otherwise)."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    z0 = torch.as_tensor(labels).long()
    cv = []
    for flag in (False, True):
        r = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, z0=z0, n_iter=1, loo_folds=4, diff_filter=True,
                        pi_from_z0=flag, log=lambda *a: None)
        cv.append(r.history[-1]["cv_loglik"])
    share = float((z0 == 1).float().mean())
    if abs(share - 0.5) > 0.05:       # (unequal shares: the uniform prior costs; equal: no difference)
        assert cv[1] > cv[0]
    else:
        assert abs(cv[1] - cv[0]) < 1e-3 * abs(cv[0]) + 50


def test_loo_settings_old_jobs_and_focus_mask():
    """Check that settings version 3 and a focus mask each disable loo_folds, diff_filter and split_merge.
    Without a mask, split_merge requires one row per particle."""
    from types import SimpleNamespace
    from celeris.jobspec import settings_of
    S = c3.Class3DSettings
    assert S.VERSION >= 4
    old = settings_of(SimpleNamespace(params=dict(n_classes=3, settings_version=3)), S)
    assert (old.loo_folds, old.diff_filter, old.split_merge) == (0, False, 0)
    s = S(loo_folds=8, diff_filter=True, split_merge=2)
    assert c3.loo_args(s, None, None) == dict(loo_folds=8, diff_filter=True, split_merge=2)
    assert c3.loo_args(s, torch.ones(4, 4, 4), None) == dict(loo_folds=0, diff_filter=False, split_merge=0)
    assert c3.loo_args(s, None, torch.arange(6))["split_merge"] == 0


def test_folds_by_physical_image():
    """loo_folds: rows that are the same image (symmetry copies, a caller's repeated indices) share one fold, so no copy
    is in a reference another copy of it is scored against (15 of 16 repeated images had copies in different
    folds when the folds were drawn per row)."""
    idx = torch.tensor([5, 9, 5, 3, 9, 9, 7, 3])                  # repeated host indices
    rows = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4])        # and rows repeating them again
    f = c3.fold_of_rows(idx, rows, 4, 11)
    img = idx[rows]
    for u in img.unique():
        assert len(f[img == u].unique()) == 1, (int(u), f[img == u].tolist())
    big = c3.fold_of_rows(torch.arange(4000) % 1000, torch.arange(4000), 8, 3)
    counts = torch.bincount(big, minlength=8)
    assert int(counts.min()) > 300        # the images spread over every fold


def test_fold_store_on_host_same_classes(mixture):
    """The folds' accumulators kept in host memory (when they do not fit the GPU) give the same classification as
    on the device."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    out = []
    for where in ("gpu", "host"):
        c3.FOLD_STORE = where
        try:
            r = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, n_iter=4, loo_folds=4, diff_filter=True,
                            log=lambda *a: None)
        finally:
            c3.FOLD_STORE = None
        out.append(r.z)
    assert float((out[0] == out[1]).float().mean()) > 0.999


def test_half_reproducibility_keeps_main_box(monkeypatch):
    """The half-set runs never work at a larger box than the main run's: a 1024 A box at 6 A asks 2 (box_a / res_a + 6) =
    354 px, more than the particles' 320 px and the 276 px the GPU's memory allowed the main run (a real Class3D ran
    out of memory there after its main classification had finished)."""
    from types import SimpleNamespace
    seen = []

    class Stop(Exception):
        pass

    def fake_classify(*a, final_box=None, **k):
        seen.append(final_box)
        raise Stop

    monkeypatch.setattr(c3, "classify", fake_classify)
    clf = SimpleNamespace(box_a=1024.0, bmax=320)
    half = torch.arange(80) % 2       # 40 per half, just enough to run the check
    args = (clf, torch.arange(80), torch.eye(3).expand(80, 3, 3), torch.zeros(80, 2), 3, 6.0, half)
    for final_box, want in ((276, 276), (None, 320)):
        with pytest.raises(Stop):
            c3.half_reproducibility(*args, final_box=final_box, log=lambda *a: None)
        assert seen[-1] == want
    clf.box_a = 320.0                     # a fine box: the band's own box, below the main run's
    with pytest.raises(Stop):
        c3.half_reproducibility(*args, final_box=276, log=lambda *a: None)
    assert seen[-1] == 2 * int(np.ceil(320 / 6 + 6))


def test_class_priors_auto_holds_them_equal_for_copies():
    """class_priors auto: the populations as priors for whole particles, equal priors for symmetry copies; a value
    other than auto / on / off is refused in the settings check."""
    from celeris.class3d import Class3DSettings, check_class3d, use_priors
    assert use_priors("auto", False) and not use_priors("auto", True)
    assert use_priors("on", True) and not use_priors("off", False)
    with pytest.raises(ValueError, match="class_priors"):
        check_class3d(Class3DSettings(class_priors="maybe"))
    with pytest.raises(ValueError, match="class_priors"):
        use_priors("maybe", False)
    assert use_priors(" Auto ", False)


def test_anchor_shift_in_a_region_frame_moves_with_the_anchor_orientation():
    """A Class3D on re-centred images at a LocalRefine's poses moves the poses into the region's frame (t + (A c)_xy)
    and carries the chain's origin (anchor_*) on as an offset from the pose's shift - so the origin moved by the
    current orientation's (A c)_xy, not its own (A_anc c)_xy: off by ((A - A_anc) c)_xy. Now the origin's shift in
    the region frame is its consensus-frame shift + (A_anc c)_xy."""
    import torch
    from celeris import abinitio as ab
    from celeris.class3d import anchor_shift_columns
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([50.0, 0.0, 0.0], 1.0, 64)
    n = 5
    g = torch.Generator().manual_seed(3)
    rot, tilt, psi = (torch.rand(n, generator=g).double() * 90 for _ in range(3))
    A = ab.euler_to_matrix(rot, tilt, psi).float()
    a_rot, a_tilt, a_psi = rot + 15.0, tilt - 10.0, psi + 5.0       # the chain's origin, 10-20 deg away
    A_anc = ab.euler_to_matrix(a_rot, a_tilt, a_psi).float()
    t = torch.randn(n, 2, generator=g) * 3
    t_anc = torch.randn(n, 2, generator=g) * 3
    poses = dict(shift_x_a=t[:, 0].numpy(), shift_y_a=t[:, 1].numpy(), anchor_rot=a_rot.numpy(),
                 anchor_tilt=a_tilt.numpy(), anchor_psi=a_psi.numpy(), anchor_shift_x_a=t_anc[:, 0].numpy(),
                 anchor_shift_y_a=t_anc[:, 1].numpy())
    out = anchor_shift_columns(poses, rf.shifts(A, t), A, rf)
    want = rf.shifts(A_anc, t_anc).numpy()
    got = np.stack([out["anchor_shift_x_a"], out["anchor_shift_y_a"]], 1)
    assert np.allclose(got, want, atol=1e-3), np.abs(got - want).max()
    plain = anchor_shift_columns(poses, t, A, None)                 # no region frame: the offset as before
    assert np.allclose(plain["anchor_shift_x_a"], t_anc[:, 0].numpy(), atol=1e-5)
