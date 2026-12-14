# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""DeepPick (the learned picker, picknet.py): trained on half of the particles of synthetic micrographs (dark discs with
an off-centre lump, among dark structureless blobs of another size and noise), it finds the unlabelled particles and
those of an unseen micrograph, and prefers them over the decoy blobs (CPU, ~1 min)."""
import numpy as np
import pytest
import torch

from celeris import deeppick as dp
from celeris import picking as pk
from celeris import picknet as pn


def _micrograph(rng, n_part=40, n_junk=40, size=1600, apix=4.0, d=120.0):
    img = np.zeros((size, size), np.float32)
    yy, xx = np.mgrid[:size, :size]
    r = d / 2 / apix
    pts, junk = [], []
    while len(pts) + len(junk) < n_part + n_junk:
        c = rng.uniform(2 * r + 10, size - 2 * r - 10, 2)
        if all(np.hypot(*(c - q)) > 2.2 * r for q in pts + junk):
            (pts if len(pts) < n_part else junk).append(c)
    for x, y in pts:          # particle: a disc with a lump at a random angle
        a = rng.uniform(0, 2 * np.pi)
        img += np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / r ** 2) ** 3)
        img += 0.8 * np.exp(-((xx - x - 0.6 * r * np.cos(a)) ** 2 + (yy - y - 0.6 * r * np.sin(a)) ** 2) / (0.3 * r) ** 2)
    for x, y in junk:         # junk: a smaller, smooth blob of similar total contrast
        img += 1.5 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (0.45 * r) ** 2)
    img = -img + rng.normal(0, 1.2, img.shape).astype(np.float32)      # dark particles
    return torch.as_tensor(img), apix, np.array(pts)[:, ::1] * apix, np.array(junk) * apix


def test_picker_synthetic():
    """Fine-tuning from random weights on half of the particles of three micrographs: finds the unlabelled half and those of
    an unseen micrograph, the decoys named as negatives far less; the automatic threshold keeps most held-back particles."""
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    d = 120.0
    mics = [_micrograph(rng) for _ in range(4)]
    get = lambda m: (mics[m][0], mics[m][1], None)                                    # noqa: E731
    pos = {m: mics[m][2][::2] for m in range(3)}
    neg = {m: mics[m][3] for m in range(3)}
    net, th, tr = pn.fine_tune(None, get, [0, 1, 2], pos, neg, d, None, True, 250, 0, torch.device("cpu"), log=lambda *a: None)
    assert 0 < th < 1 and tr["negatives"] == 3 * 40
    mic, apix, pts, junk = mics[3]                                      # unseen micrograph
    img, wa = pn.prepare(mic, apix, d)
    c = pn.candidates(pn.score_map(net, img), img, wa, d)
    keep = c.score >= th
    _, found = pk.match(c.xy_a[keep], pts, 0.3 * d)
    _, fooled = pk.match(c.xy_a[keep], junk, 0.3 * d)
    assert found.mean() > 0.7, found.mean()
    assert fooled.mean() < 0.5 * found.mean(), (fooled.mean(), found.mean())
    mic, apix, pts, _ = mics[0]                                         # the unlabelled half of a training micrograph
    img, wa = pn.prepare(mic, apix, d)
    c = pn.candidates(pn.score_map(net, img), img, wa, d)
    _, f2 = pk.match(c.xy_a[c.score >= th], pts[1::2], 0.3 * d)
    assert f2.mean() > 0.7, f2.mean()


def test_label_map():
    lab = pn.label_map((64, 64), 10.0, 160.0, np.array([[320.0, 320.0]]), np.array([[100.0 + 8 * 10, 500.0]]))
    assert lab[32, 32] == pn.LAB_POS and lab[32, 32 + 6] == pn.LAB_IGN and lab[50, 18] == pn.LAB_NEG
    assert lab[0, 0] == pn.LAB_OUT and lab[12, 50] == pn.LAB_UNL


def test_held_out_labels_preserve_positives_and_bounds():
    lab = pn.label_map((64, 64), 1.0, 10.0, np.array([[20.0, 20.0]]),
                       bounds_a=(10.0, 64.0, 10.0, 64.0),
                       ignore_a=np.array([[22.0, 20.0], [12.0, 20.0]]))
    assert lab[20, 20] == pn.LAB_POS      # a nearby held-out particle cannot erase a training positive
    assert lab[20, 12] == pn.LAB_OUT      # nor make padding usable
    assert lab[20, 26] == pn.LAB_IGN      # held-out particles are not trained as background


def test_training_crop_padding_is_excluded():
    from celeris import gpu
    dev = torch.device(gpu.default())
    sample = pn.Sample(torch.ones(16, 16), torch.full((16, 16), pn.LAB_POS, dtype=torch.uint8), 0.1)
    images, lab, prior = pn._batch([sample], torch.ones(1), torch.Generator().manual_seed(0),
                                  1, 64, 0, dev, aug=False)
    assert images.shape == (1, 1, 64, 64) and prior.tolist() == pytest.approx([0.1])
    assert images.device.type == dev.type and sample.img.device.type == "cpu"
    assert lab[0, 32, 32] == pn.LAB_POS and lab[0, 0, 0] == pn.LAB_OUT
    assert set(lab.unique().tolist()) == {pn.LAB_POS, pn.LAB_OUT}


def test_train_with_host_samples():
    from celeris import gpu
    dev = torch.device(gpu.default())
    image = torch.randn(48, 48, generator=torch.Generator().manual_seed(8))
    labels = torch.zeros(48, 48, dtype=torch.uint8)
    labels[18:30, 18:30] = pn.LAB_POS
    sample = pn.Sample(image.half(), labels, 0.1)
    net = pn.PickNet((8, 8, 8, 8, 8))
    before = net.head.weight.detach().clone()
    pn.train([sample], net, steps=3, batch=2, crop=32, jitter=0, loss_kind="bce", device=dev, log=lambda *a: None)
    assert sample.img.device.type == "cpu" and next(net.parameters()).device.type == dev.type
    assert not torch.equal(before, net.head.weight.detach().cpu())
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_fine_tune_spills_training_maps_to_host(monkeypatch):
    from celeris import gpu
    dev = torch.device(gpu.default())
    monkeypatch.setattr(pn, "TRAIN_CACHE_BYTES", 0)
    observed = []
    def capture(samples, net, *args, **kwargs):
        observed.extend(samples)
        assert kwargs["device"] == dev
        return net.eval()
    monkeypatch.setattr(pn, "train", capture)
    image = torch.randn(128, 128, generator=torch.Generator().manual_seed(3))
    points = {0: np.array([[40.0, 40.0], [80.0, 80.0]])}
    pn.fine_tune(pn.PickNet((8, 8, 8, 8, 8)).to(dev), lambda m: (image, 1.0, None), [0], points, {},
                 24.0, None, True, 5, 0, dev, log=lambda *a: None)
    assert len(observed) == 1 and observed[0].img.device.type == "cpu"
    assert observed[0].img.dtype == torch.float16 and observed[0].lab.dtype == torch.uint8


def test_general_and_old_jobs(tmp_path):
    """The general route needs a diameter and no particles; an old job's parameters (threshold 0.5, expected_per_micrograph) load."""
    from celeris.jobspec import settings_of
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", {}, [], "mc")
    with pytest.raises(ValueError):
        dp.deeppick_job(p, mc, None, dp.DeepPickSettings())
    j = dp.deeppick_job(p, mc, None, dp.DeepPickSettings(diameter_a=120.0))
    assert p.job(j.id).params["positives"] is None
    old = p.new_job("DeepPick", dict(micrographs=mc.id, positives=mc.id, diameter_a=150.0, expected_per_micrograph=0.0, train_micrographs=0,
                                     steps=600, threshold=0.5, min_dist_frac=0.5, max_std=2.0, max_mean=3.0, dark=True, seed=0, curate=0, gpus="auto"), [mc], "old")
    s = settings_of(p.job(old.id), dp.DeepPickSettings)
    assert s.threshold == 0.5 and s.steps == 600


def test_labels_on_non_square_micrographs():
    """5760 x 4092 at 1 A/px for a 200 A particle is 460 x 328 px: 12.522 A/px in x, 12.476 in y. Labels at a particle
    5700 A along x landed 2 px past it (y's pixel size used for x); the training picks are where the particles are."""
    img, wa = dp.prepare(torch.zeros(4092, 5760), 1.0, 200.0)
    assert img.shape == (328, 460) and abs(wa.x - 5760 / 460) < 1e-9 and abs(float(wa) - 4092 / 328) < 1e-9
    from celeris import picknet as pn
    img, wa = pn.prepare(torch.zeros(4092, 5760), 1.0, 200.0, npx=16)
    lab = pn.label_map(img.shape, wa, 0.1, np.array([[5000.0, 3000.0]]))
    y, x = (int(round(v)) for v in np.argwhere(lab == pn.LAB_POS).mean(0))
    assert (x, y) == (round(5000 / wa.x), round(3000 / float(wa))) == (399, 240), (x, y)


def test_pu_loss_nonnegative_branch():
    logit = torch.tensor([5.0, 5.0, 5.0, 5.0], requires_grad=True)     # everything called positive
    pos = torch.tensor([True, False, False, False])
    unl = torch.tensor([True, True, True, True])
    loss, neg = dp.pu_loss(logit, pos, unl, pi=0.25)
    assert float(neg.detach()) > 0 and float(loss.detach()) > 0
    # the labelled positive called positive, the rest negative, a large prior: the unlabelled-negative risk goes
    # below zero (the network would be fitting the positives inside the unlabelled set) and the step descends on -risk
    loss, neg = dp.pu_loss(torch.tensor([5.0, -5.0, -5.0, -5.0]), pos, unl, pi=0.9)
    assert float(neg) < 0 and float(loss) == -float(neg)


def test_deeppick_curate_input(tmp_path):
    """A DeepPick job with a Curate job (as a Pick job's curate) has it as an input, so it waits for it, and keeps it in
    its parameters, where Extract and the run look for it."""
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", {}, [], "mc")
    pos = p.new_job("Select", {}, [mc], "pos")
    cur = p.new_job("Curate", {"micrographs": mc.id}, [mc], "cur")
    j = dp.deeppick_job(p, mc, pos, dp.DeepPickSettings(diameter_a=100.0, curate=cur.id))
    assert cur.id in p.job(j.id).inputs and p.job(j.id).params["curate"] == cur.id
    j2 = dp.deeppick_job(p, mc, pos, dp.DeepPickSettings(diameter_a=100.0))
    assert cur.id not in p.job(j2.id).inputs
