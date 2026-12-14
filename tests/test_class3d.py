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
Refine3D (classes=(k,)) like a HeteroRefine's. ~10 s.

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
    """Whole particle, default settings (variability start, hard): the domain splits the particles. Measured 0.978
    (true maps: 0.979; random-subset start 0.967, soft 0.973)."""
    clf, A, labels, d = mixture
    t = torch.zeros(N, 2)
    r = c3.classify(clf, torch.arange(N), A, t, 2, 12.0, n_iter=15, log=lambda *a: None)
    acc = _accuracy(r.z.numpy(), labels, 2)
    print(f"\n[class3d] whole particle, K=2: accuracy {acc:.3f}, iterations {r.iterations}")
    assert acc > 0.95, acc
    k_dom = int(np.bincount(r.z.numpy()[labels == 1], minlength=2).argmax())
    assert abs(float((r.z == k_dom).float().mean()) - SHARE) < 0.05
    # the class with the domain has density there, the other not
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
    """loo_folds: one E-step from the true partition's reconstructions no longer profits from each particle's own
    noise in its class's reference (with it the accuracy exceeds what the true maps give); diff_filter with the folds
    classifies the mixture from the default start at least as well as the default (heterogeneity
    benchmark). Measured on 1,500 of these particles: true partition
    0.997 with the self-term, 0.978 without (true maps 0.979); default start 0.987, folds + difference filter 0.981."""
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
    """split_merge: after the EM a merge / split move is tried and kept only when the held-out log-likelihood rises
    (a split only of a class whose own variability coordinates hold two populations by BIC); the result is a valid
    classification either way and records its moves (EMPIAR-10076 K 5, a seed whose start merged the 1.8 % class:
    ARI 0.683 -> 0.831 with the moves)."""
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
    """var_res_a: the variability start from the low frequencies only. At or below the E-step resolution it is the
    default start exactly; at 30 A the 30 / 70 domain split is still found (the benchmark case it is for, a 95 / 5
    mixture of 40,000 particles: records/benchmarks/heterogeneity.md)."""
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
    """Focus mask on the variable domain, the consensus outside it subtracted at each pose (measured 0.972); a K=3
    run from the consensus + noise must still put the domain particles in one class (measured purity 0.92, recall
    1.00: the particles without the domain fill the other two classes)."""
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
    """A C2 particle with the extra domain on one of its two subunits (a random one per particle, 40 % of the
    particles have it): expanded over C2 and focused on one subunit's domain site, every copy is classified on its
    own - the copies that carry the domain are found, also in particles whose other copy is empty. Measured: 0.976."""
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
    # one state (no domain on any copy): the copies' classes do not come back from the half sets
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


def test_low_snr_start(tmp_path):
    """Noise 5 (true maps: 0.90 of particles right): the variability start finds the split (measured 0.844-0.859 over
    3 seeds; 0.893 with the mixture start); random subsets mostly split by noise (0.51-0.71)."""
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
    """One random start of the power iteration sometimes stays off the main direction for all its passes: a 50 / 50
    set at noise 5, seeds 1000-1019 with one start: 17 at 0.874-0.881, seeds 1002 / 1012 / 1015 at 0.84 / 0.82 / 0.83;
    with 4 starts (the one with the largest explained chi^2 after 3 passes goes on) all 20 at 0.875-0.883."""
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
    """The variability start's k-means can give a class a handful of outliers (beta-gal, 4,139 particles, K 12: a
    class of 2, one of its half sets empty): such a class is filled from the rows nearest its centre, to at least
    max(20, 1 % of the rows) and half of that per half set, without taking another class below that."""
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
    """Equal classes with confident posteriors come from one population as easily as from two (hard classification
    freezes its first partition: CB1, K 4, four ~25 % classes of identical maps); the half sets classified on their own
    tell them apart. Two states: the class difference comes back in both halves (r 0.63 measured); one state (the same
    particles without the domain), K 2 / 3: r < REPRO_MIN for every class."""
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
    """Settings version 4 (loo_folds, diff_filter, split_merge): a job stored before keeps the E-step it ran with (0 /
    off / 0); with a focus mask the three stay off (inside a small mask the self-term is small and the folds cost the
    smaller class: test bed o50 0.217 -> 0.199), and split_merge needs one row per particle."""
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
    half = torch.arange(10) % 2
    args = (clf, torch.arange(10), torch.eye(3).expand(10, 3, 3), torch.zeros(10, 2), 3, 6.0, half)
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
