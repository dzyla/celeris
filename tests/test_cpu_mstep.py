# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""2D classification on the CPU keeps its M-step in float32 (engine.Classifier2D._mdt): PyTorch's CPU half-precision
GEMM is tens of times slower than float32 (the M-step's bmm at box 74, K25: 0.81 vs 0.014 s on 4 cores), so the fp16
tensor-core M-step of the GPU (Params.mstep_fp16) made a CPU-only Class2D (a Raspberry Pi, CELERIS_DEVICE=cpu) spend
most of its time there. GPU runs keep fp16.

    pytest -q tests/test_cpu_mstep.py
"""
import numpy as np
import pytest
import torch

from celeris import engine
from celeris.engine import Classifier2D, Optics, Params

BOX, APIX = 24, 10.0


class _Source:
    kind, polarity_hint, parts = None, None, None

    def __init__(self, images):
        self.images = images
        self.N, self.box, self.apix = len(images), BOX, APIX
        self.ctf = np.zeros((self.N, 6), np.float32)
        self.optics = Optics(voltage_kv=300.0, cs_mm=2.7, q0=0.1, no_ctf=True)

    def chunks(self, threads=8, shuffle_seed=None, native16=False):
        for i in range(0, self.N, 200):
            g = np.arange(i, min(i + 200, self.N))
            yield g, self.images[g]


def _images(n=600):
    g = torch.Generator().manual_seed(2)
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    shapes = torch.stack([torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 8.0) for cx, cy in ((-4, 0), (4, 3))])
    lab = torch.randint(0, 2, (n,), generator=g)
    return (shapes[lab] + 0.5 * torch.randn(n, BOX, BOX, generator=g)).numpy().astype(np.float32)


def _run(images, hard_pose=True, **kw):
    p = Params(n_classes=2, diameter_a=160.0, max_res_a=25.0, seed=1, polarity=1, n_iter=3, n_full_iter=1,
               hard_pose=hard_pose, **kw)
    clf = Classifier2D(_Source(images), p, devices=["cpu"], log=lambda *a: None)
    clf.run()
    return clf


@pytest.mark.parametrize("hard_pose", [True, False])
def test_cpu_mstep_is_float32_and_the_same_with_or_without_the_fp16_flag(hard_pose):
    """Both E-step forms (hard poses; the full posterior, whose M-step GEMMs carry every pose's weight)."""
    im = _images()
    a = _run(im, hard_pose)                         # mstep_fp16 True (the default): float32 on the CPU
    b = _run(im, hard_pose, mstep_fp16=False)
    assert a._mdt == torch.float32 and b._mdt == torch.float32
    assert torch.isfinite(a.classes).all()
    assert torch.equal(a.cls, b.cls)                 # (class sums: the CPU's threaded GEMMs differ in the last bits)
    assert torch.allclose(a.classes, b.classes, rtol=1e-3, atol=1e-6 * float(a.classes.abs().max()))


def test_gpu_keeps_the_fp16_mstep():
    """The choice is by device: GPU runs keep fp16 (unchanged), the CPU gets float32 whatever the flag."""
    assert engine.mstep_dtype(True, "cuda:0") == torch.float16 and engine.mstep_dtype(True, "mps") == torch.float16
    assert engine.mstep_dtype(True, "xpu:1") == torch.float16 and engine.mstep_dtype(False, "cuda:0") == torch.float32
    assert engine.mstep_dtype(True, "cpu") == engine.mstep_dtype(True, torch.device("cpu")) == torch.float32


def test_more_classes_than_particles_is_refused():
    """K classes from fewer than K particles (no starting references): the starting sample was empty (Na // K = 0),
    so every starting class was 0 / 0 = NaN. Refused now, naming both numbers; an empty selection too."""
    im = _images(60)
    clf = Classifier2D(_Source(im), Params(n_classes=2, diameter_a=160.0, max_res_a=25.0, seed=1, polarity=1, n_iter=2,
                                           n_full_iter=1), devices=["cpu"], log=lambda *a: None)
    with pytest.raises(ValueError, match="4 classes from 3 particles"):
        clf.run(active=np.arange(3), n_classes=4)
    with pytest.raises(ValueError, match="no particles"):
        clf.run(active=np.arange(0), n_classes=2)
    clf.run(active=np.arange(8), n_classes=4)           # K <= Na still runs
    assert torch.isfinite(clf.classes).all()


def test_isac_and_stability_restore_the_automatic_pose_and_prior_rules():
    """run_isac / stability.run_seeds fix the pose / prior mode of their first run for their later runs: they turned
    the classifier's automatic rules off for good, so a Session that ran ISAC on a subset kept that subset's soft
    poses and class prior for a later classification of every particle. Restored when they return (or fail)."""
    from celeris.isac import run_isac
    from celeris.stability import run_seeds
    im = _images(400)
    clf = Classifier2D(_Source(im), Params(n_classes=2, diameter_a=160.0, max_res_a=25.0, seed=1, polarity=1, n_iter=2,
                                           n_full_iter=1), devices=["cpu"], log=lambda *a: None)
    assert clf._auto_hard and clf._auto_prior
    run_isac(clf, seeds=2, particles_per_class=150, max_generations=1, log=lambda *a: None)
    assert clf._auto_hard and clf._auto_prior
    run_seeds(clf, np.arange(300), 2, [1, 2], 160.0, log=lambda *a: None)
    assert clf._auto_hard and clf._auto_prior


def test_seeded_classes_from_fewer_particles_are_finite_and_deep2d_takes_a_one_particle_pool():
    """Templates fill classes a small selection cannot (deep2D's pools): 3 particles, 4 classes, one in-memory seed gave
    three NaN starting classes (each random start averaged Na // K = 0 particles), and the seeds' power scale with
    them. Each random start is now one particle, in turn after the templates' classes, checked as the run starts (its
    EM overwrote the NaN starts later). More classes than particles and templates together, or an empty template stack,
    are refused. deep2D's last pool of one particle asked for two classes and was refused: one class now."""
    from celeris.deep2d import _classify
    im = _images(60)
    clf = Classifier2D(_Source(im), Params(n_classes=2, diameter_a=160.0, max_res_a=25.0, seed=1, polarity=1, n_iter=2,
                                           n_full_iter=1), devices=["cpu"], log=lambda *a: None)
    clf.run(active=np.arange(60), n_classes=2)
    starts = []
    real_init = Classifier2D.init_classes

    def init(self):
        real_init(self)
        starts.append(self.classes.clone())
    Classifier2D.init_classes = init
    try:
        clf.init_images = im[:1]
        clf.run(active=np.arange(3), n_classes=4)
        assert torch.isfinite(starts[-1]).all() and float(starts[-1].abs().flatten(1).amax(1).min()) > 0
        assert torch.isfinite(clf.classes).all()
        clf.run(active=np.arange(1), n_classes=1)
        assert torch.isfinite(starts[-1]).all() and torch.isfinite(clf.classes).all()
    finally:
        Classifier2D.init_classes = real_init
    clf.init_images = im[:1]
    with pytest.raises(ValueError, match=r"5 classes from 3 particles and 1 template"):
        clf.run(active=np.arange(3), n_classes=5)       # 3 particles + 1 template: 4 classes at most
    clf.init_images = np.zeros((0, BOX, BOX), np.float32)
    with pytest.raises(ValueError, match="templates hold no image"):
        clf.run(active=np.arange(3), n_classes=2)
    clf.init_images = None
    t, imgs = _classify(clf, np.arange(1), 20, 3, None, None, 160.0)
    assert len(imgs) == 1 and np.isfinite(imgs).all()


def test_the_fine_search_scores_with_the_coarse_stages_objective(monkeypatch):
    """Hard poses with local refinement and particle_scale: the coarse stage scores a hypothesis by
    max_a 2a CC - a^2 d = CC^2 / d (each particle's amplitude fitted), the fine stage scored 2 CC - d (unit amplitude)
    and compared the two in one class posterior. CC^2 / d does not depend on a reference's scale, so with both stages
    on it, a class average multiplied by 3 leaves every particle's class posterior where it was; with the fine stage on
    2 CC - d it moved."""
    stored = {}
    real_store = Classifier2D._store

    def rec_store(self, idx, cls, psi, offsets, maxprob, nsig, loglik, cpost):
        stored[self._tag].append((np.asarray(idx).copy(), cpost.T.clone()))
        return real_store(self, idx, cls, psi, offsets, maxprob, nsig, loglik, cpost)
    im = _images(400)
    clf = _run(im, True, particle_scale=True, local_refine=True)
    state = {k: v.clone() for k, v in vars(clf).items() if torch.is_tensor(v)}
    monkeypatch.setattr(Classifier2D, "_store", rec_store)
    calls = []
    real_refine = Classifier2D._batch_refine
    monkeypatch.setattr(Classifier2D, "_batch_refine", lambda self, *a, **k: calls.append(1) or real_refine(self, *a, **k))
    post = {}
    for tag, scale in (("plain", 1.0), ("scaled", 3.0)):
        for k, v in state.items():
            setattr(clf, k, v.clone())
        clf.classes[0] *= scale
        if clf.classes_h is not None:
            clf.classes_h[:, 0] *= scale
        clf._tag, stored[tag] = tag, []
        clf.iterate(clf.p.n_iter - 1)
        idx = np.concatenate([i for i, _ in stored[tag]])
        post[tag] = torch.cat([c for _, c in stored[tag]])[np.argsort(idx)]
    assert calls                                                    # the fine stage ran
    assert torch.allclose(post["plain"], post["scaled"], atol=1e-3)
