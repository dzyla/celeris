# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Minority-class coverage and posterior conservation, on CPU or the chosen GPU."""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris.class2d_support import signal_summary, stratified_sample
from celeris.engine import Classifier2D, Optics, Params


def test_stratified_null_covers_a_tiny_class_and_restores_population_shares():
    idx = np.arange(100_000)
    lab = np.zeros(len(idx), dtype=np.int64)
    lab[-100:] = 1
    chosen, weights = stratified_sample(idx, lab, cap=1000, seed=7)
    assert len(chosen) == len(np.unique(chosen)) == 1000
    assert np.all(np.diff(chosen) > 0)
    rare = lab[chosen] == 1
    assert rare.sum() >= 64
    assert min(np.sum(chosen[rare] % 2 == 0), np.sum(chosen[rare] % 2 == 1)) >= 32
    assert np.average(rare, weights=weights) == pytest.approx(.001)
    again, again_weights = stratified_sample(idx, lab, cap=1000, seed=7)
    np.testing.assert_array_equal(chosen, again)
    np.testing.assert_array_equal(weights, again_weights)


@pytest.mark.parametrize("cap", [1, 5, 99, 100, 200])
def test_stratified_sampling_respects_tight_caps_and_one_sided_classes(cap):
    idx = np.arange(100)
    labels = idx % 7
    labels[idx % 2 == 0] += 10  # several classes contain just one half
    chosen, weights = stratified_sample(idx, labels, cap=cap)
    assert len(chosen) == min(cap, len(idx))
    assert len(np.unique(chosen)) == len(chosen)
    assert np.isfinite(weights).all() and (weights >= 1).all()


def test_signal_summary_rejects_insufficient_or_unstable_support():
    assert signal_summary([20.] * 15)["lower"] is None
    assert signal_summary([20.] * 32)["lower"] == 20
    gains = np.r_[np.full(16, -20.), np.full(16, 40.)]
    assert signal_summary(gains)["lower"] < 10
    assert signal_summary([np.nan, np.inf])["n"] == 0


def test_diagnostic_restores_visited_rows_without_cancelling_an_async_stop():
    clf = Classifier2D.__new__(Classifier2D)
    clf.offsets = torch.zeros(100,2)
    clf.cpost = torch.zeros(100,5)
    clf.stop_requested = False
    snap = clf._snapshot(rows=torch.tensor([2,4]))
    clf.offsets[2] = 7
    clf.cpost[4] = .2
    clf.offsets[3] = 9  # outside the diagnostic, must not be rolled back
    clf.stop_requested = True
    clf._restore(snap)
    assert torch.equal(clf.offsets[2],torch.zeros(2))
    assert torch.equal(clf.cpost[4],torch.zeros(5))
    assert torch.equal(clf.offsets[3],torch.full((2,),9.))
    assert clf.stop_requested


@pytest.mark.parametrize("evidence", [False, True])
@pytest.mark.parametrize("preserve_rare", [False, True])
def test_posteriors_match_reconstruction_in_both_profiles(evidence, preserve_rare):
    """Uniform four-way ambiguity: refining one class must not give it all the mass.

    Zero references give equal class evidence independently of the input. Each
    class must receive one quarter of the same CTF-weighted image and population.
    A broken particle contributes zero to every accumulator and posterior.
    """
    dev = gpu.default()
    K, n, b = 4, 3, 8
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = Params(n_classes=K, refine_classes=1, refine_classes_max=1, max_offset_a=10, preserve_rare=preserve_rare)
    clf.dev, clf.box_a, clf.optics = dev, 32., Optics(300., 2.7, .1, no_ctf=True)
    clf.psi_target = None
    saved = {}
    clf._store = lambda *args: saved.update(cp=args[-1].clone(), cls=args[1].clone())
    zero = torch.zeros(1, device=dev)
    shifts = torch.tensor([-1., 0., 1.], device=dev)
    fy = torch.fft.fftfreq(b, device=dev) * b
    fx = torch.fft.rfftfreq(b, device=dev) * b
    c = dict(b=b, b_al=b, T1=1, C=1, Cmax=1, R=1, tg=zero, psi=zero,
             dpsi=torch.tensor([-1., 0., 1.], device=dev), sg=shifts, temp=1., by_evidence=evidence,
             w8=torch.ones(b, b//2+1, device=dev), kmask_a=torch.ones(b, b//2+1, device=dev),
             refs_x=torch.zeros(1, b//2+1, K, b, dtype=torch.complex64, device=dev),
             up_al=torch.zeros(1, K, 2*b, 2*b, device=dev), logprior_k=torch.zeros(K, device=dev),
             Exf=torch.exp(-2j*torch.pi/clf.box_a*fx[:, None]*shifts),
             EyfT=torch.exp(-2j*torch.pi/clf.box_a*shifts[:, None]*fy))
    g = torch.Generator(device=dev).manual_seed(3)
    x = torch.fft.rfft2(torch.randn(n, b, b, generator=g, device=dev), norm="forward")
    ct = torch.ones_like(x.real)
    params = torch.zeros(n, 6, device=dev)
    clf.ctf_p = params.cpu()
    acc = dict(num=torch.zeros(K,b,b,device=dev), den=torch.zeros(K,b,b//2+1,device=dev),
               pop=torch.zeros(K,device=dev), res=torch.zeros(b,b//2+1,device=dev),
               enc=torch.zeros((),device=dev), sumx2=torch.zeros(b,b//2+1,device=dev))
    bad = torch.tensor([False, False, True], device=dev)
    clf._batch_refine(dev, c, torch.arange(n), acc, x, x, ct, ct, params,
                      torch.zeros(n,2,device=dev), torch.zeros(K,n,device=dev),
                      torch.zeros(K,n,dtype=torch.long,device=dev), bad, 0, chunk=2)
    expected = torch.full((K,n), 1./K, device=dev)
    expected[:, -1] = 0
    if not preserve_rare:
        # The ordinary profile is the engine as it was before the rare-particle profile: the stored posterior is
        # over all classes, the reconstruction takes the refined classes (here one per particle) renormalised.
        torch.testing.assert_close(saved["cp"], expected)
        torch.testing.assert_close(acc["pop"].sum(), torch.tensor(2., device=dev))
        assert int((acc["pop"] > 0).sum()) <= 2 and torch.isfinite(acc["res"]).all()
        return
    torch.testing.assert_close(saved["cp"], expected)
    torch.testing.assert_close(acc["pop"], expected.sum(1))
    torch.testing.assert_close(acc["den"], expected.sum(1)[:,None,None].expand_as(acc["den"]))
    active = expected.sum(1) > 0
    averages = acc["num"][active] / expected.sum(1)[active,None,None]
    torch.testing.assert_close(averages, averages[:1].expand_as(averages))
    assert (acc["num"][~active] == 0).all()
    assert acc["num"].abs().sum() > 0
    assert torch.isfinite(acc["res"]).all()


@pytest.mark.parametrize("hard_pose", [False, True])
def test_small_supported_class_survives_reseeding_and_null_restores_state(hard_pose):
    """Oracle initialization isolates survival from the separate discovery problem."""
    from scripts.class2d_rare_benchmark import recovery, synthetic
    src, labels, _, _ = synthetic(n=2400, fraction=.025, seed=31)
    prm = Params(n_classes=3, diameter_a=200, max_res_a=12, n_iter=10,
                 n_full_iter=3, hard_pose=hard_pose, polarity=1, preserve_rare=True)
    clf = Classifier2D(src, prm, devices=[gpu.default()], log=lambda *a:None)
    clf.init_images = src.templates
    clf.run(seed=0)
    assert recovery(clf, labels)["rare_recall"] >= .9
    protected = [e for e in clf.rare_diagnostics if e["action"] == "protected"]
    assert protected, clf.rare_diagnostics
    before_post = clf.cpost.clone()
    before = (clf.classes.clone(), clf.cls.clone(), clf.offsets.clone(),
              clf._small_visits.clone(), list(clf.rare_diagnostics), dict(clf._signal_cache))
    clf.noise_null(cap=300)
    for saved, actual in zip(before[:4], (clf.classes,clf.cls,clf.offsets,clf._small_visits)):
        assert torch.equal(saved, actual)
    assert before[4] == clf.rare_diagnostics and before[5] == clf._signal_cache
    assert torch.equal(before_post,clf.cpost)
    assert not clf._null_running


def test_rare_profile_and_named_settings_reach_mcp_job(monkeypatch):
    from types import SimpleNamespace
    from celeris import jobs, mcp_server
    captured = {}

    def create(project, particles, settings, label):
        captured["settings"] = settings
        return SimpleNamespace(name="001_class2d")

    monkeypatch.setattr(mcp_server,"_p",lambda:object())
    monkeypatch.setattr(jobs,"class2d_job",create)
    monkeypatch.setattr(mcp_server,"_background_job",lambda *a:None)
    mcp_server.classify_job("004_extract",n_classes=37,max_res_a=9.,diameter_a=180.,seeds=3,preserve_rare=True)
    s = captured["settings"]
    assert (s.n_classes,s.min_per_class,s.max_res_a,s.diameter_a,s.seeds) == (37,250,9.,180.,3)
    assert jobs.class2d_params(s)["preserve_rare"]



def test_a_failed_signal_check_does_not_defer_the_next_runs_checks(monkeypatch):
    """A small-class signal check that failed is tried again reseed_signal_every iterations later - within its run.
    The iterations start at 0 in every run on a loaded classifier (Session, stability, a Live round): the last
    failure's iteration number of one run deferred the next run's checks until that number was passed again."""
    from scripts.class2d_rare_benchmark import synthetic
    src, labels, _, _ = synthetic(n=1200, fraction=.025, seed=31)
    prm = Params(n_classes=3, diameter_a=200, max_res_a=12, n_iter=8, n_full_iter=3, hard_pose=False, polarity=1,
                 preserve_rare=True)
    clf = Classifier2D(src, prm, devices=[gpu.default()], log=lambda *a: None)
    clf.init_images = src.templates
    tried = []

    def fails(*a, iteration=None, **k):
        tried.append(iteration)
        raise RuntimeError("no null (injected)")
    monkeypatch.setattr(clf, "noise_null", fails)
    clf.run(seed=0)
    assert tried and clf._signal_failed == tried[-1] > 0
    small = int(torch.bincount(clf.cls, minlength=3).argmin())
    clf._set_active(None)                       # (what the next run() starts with)
    tried.clear()
    assert clf._small_class_signal(0, {small}, torch.arange(clf.N)) == {small}
    assert tried == [0]                         # tried at once (and failed again: the class kept), not deferred
