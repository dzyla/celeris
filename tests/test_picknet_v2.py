# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Architecture experiments: local context, exact crop geometry and bounded inference before real-data trials."""
import numpy as np
import pytest
import torch

from celeris import picknet as pn, picknet_v2 as v2


@pytest.mark.parametrize("compact,norm,offsets", [(False, "pixel", False), (True, "group", False),
                                                 (True, "pixel", False), (True, "pixel", True)])
def test_variant_trains_and_preserves_shape(compact, norm, offsets):
    torch.manual_seed(1)
    net = v2.PickNetV2(compact, norm, offsets)
    x = torch.randn(2, 1, 48, 64)
    if offsets:
        score, flow = net(x, return_offsets=True)
        assert flow.shape == (2, 2, 48, 64)
        loss = score.square().mean() + (flow - 1.).square().mean()
    else:
        score = net(x)
        loss = score.square().mean()
    assert score.shape == (2, 48, 64)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_local_norm_is_independent_of_image_extent():
    x = torch.randn(2, 24, 40, 56)
    norm = v2.PixelNorm(24)
    torch.testing.assert_close(norm(x)[..., 8:32, 12:44], norm(x[..., 8:32, 12:44]), atol=1e-6, rtol=1e-5)


def test_compact_tiled_inference_matches_full_image():
    torch.manual_seed(3)
    net = v2.PickNetV2(offsets=True).eval()
    # Make offset output nonzero to check stitching of both heads.
    torch.nn.init.normal_(net.offset.weight, std=0.01)
    image = torch.randn(272, 392)
    a, ao = v2.infer(net, image)
    b, bo = v2.infer(net, image, tiled=True, core=128, halo=128)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(ao, bo, atol=2e-5, rtol=2e-5)


def test_baseline_inference_is_unchanged():
    net = pn.PickNet().eval()
    image = torch.randn(72, 84)
    probability, flow = v2.infer(net, image)
    torch.testing.assert_close(probability, pn.score_map(net, image))
    assert flow is None


def test_augmented_offset_targets_describe_one_center():
    image = torch.randn(64, 64)
    positions = np.array([[31.2, 30.7]])
    lab = pn.label_map(image.shape, 1., 24., positions)
    sample = pn.Sample(image, torch.from_numpy(lab), 0.1)
    center = v2.center_map(image.shape, positions, 1., 24.)
    torch.manual_seed(5)
    _, labels, _, geometry = pn._batch([sample], torch.ones(1), torch.Generator().manual_seed(7),
                                       8, 32, 0.2, torch.device("cpu"), return_geometry=True)
    targets = v2.offset_targets([center], geometry, 32, "cpu")
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    centers = targets + torch.stack([xx, yy])[None]
    for i in range(8):
        mask = labels[i] == pn.LAB_POS
        assert mask.sum() > 5
        assert centers[i, :, mask].std(1).max() < 1e-4


def test_optional_geometry_does_not_change_training_batches():
    sample = pn.Sample(torch.randn(64, 64), torch.zeros(64, 64, dtype=torch.uint8), 0.1)
    torch.manual_seed(4)
    a = pn._batch([sample], torch.ones(1), torch.Generator().manual_seed(9), 3, 32, 0.2, "cpu")
    torch.manual_seed(4)
    b = pn._batch([sample], torch.ones(1), torch.Generator().manual_seed(9), 3, 32, 0.2, "cpu", return_geometry=True)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)


def test_label_map_bounds_near_the_corner():
    """A valid region (bounds_a) under half a diameter from the top / left corner: its inner slice's end index went
    negative and numpy counted it from the far edge, so rows / columns well outside the bounds were marked inside."""
    from celeris import picknet as pn
    wa, d = 4.0, 120.0                                   # half a diameter: 15 px
    lab = pn.label_map((64, 64), wa, d, np.zeros((0, 2)), bounds_a=(0.0, 64 * wa, 0.0, 5 * wa))
    assert (lab == pn.LAB_OUT).all()
    lab = pn.label_map((64, 64), wa, d, np.zeros((0, 2)), bounds_a=(0.0, 5 * wa, 0.0, 64 * wa))
    assert (lab == pn.LAB_OUT).all()
    lab = pn.label_map((64, 64), wa, d, np.zeros((0, 2)))  # the whole image: a 15 px border out
    assert (lab[15:49, 15:49] != pn.LAB_OUT).all() and (lab[:15] == pn.LAB_OUT).all()


@pytest.mark.parametrize("pad", [40, 200])
def test_valid_area_from_the_raw_micrograph(pad, monkeypatch):
    """DeepPick's inside column and the particle-count estimate found the padded border with valid_bounds on the
    PREPARED image, where the filters leave no constant rows: a micrograph padded by 40 - 200 px read as all real, and
    picks on the padding counted as inside. The raw micrograph's bounds, in the prepared image's pixels, are used."""
    from celeris import picking as pk
    g = np.random.default_rng(0)
    core = torch.as_tensor(g.normal(size=(1024 - 2 * pad, 1024 - 2 * pad)).astype(np.float32))
    mic = torch.nn.functional.pad(core[None, None], (pad, pad, pad, pad), mode="replicate")[0, 0]
    apix, d = 1.0, 150.0
    img, wa = pn.prepare(mic, apix, d, None, None, True)
    assert pk.valid_bounds(img) == (0, img.shape[1], 0, img.shape[0])       # (why: nothing found after prepare)
    b = pn.raw_bounds(mic, apix, wa)
    want = pad * apix / float(wa)
    np.testing.assert_allclose(b, [want, img.shape[1] - want, want, img.shape[0] - want], atol=1.0)
    # the estimate's peaks: only those inside the given bounds (half a diameter in) count - a point on the padding
    # but past the edge margin where the padding is wider than it (else the margin alone would drop it)
    e = 0.5 * d / float(wa)
    p0 = 0.5 * (want + e) if want > e + 2 else 2.0
    xy = np.array([[p0, p0], [img.shape[1] / 2, img.shape[0] / 2]]) * float(wa)
    monkeypatch.setattr(pn, "score_map", lambda net, im: torch.zeros_like(im))
    monkeypatch.setattr(pn, "candidates", lambda prob, im, wa_, d_, f: pk.Candidates(
        xy, np.array([0.9, 0.9], np.float32), np.ones(2, np.float32), np.zeros(2, np.float32)))
    got = pn._peaks_labelled(None, [(img, wa, b)], 0.0, d, "cpu")
    assert len(got[0]) == 1
    if want > e + 2:                                 # without the raw bounds the margin alone keeps the padded point
        assert len(pn._peaks_labelled(None, [(img, wa, None)], 0.0, d, "cpu")[0]) == 2
    # the saved inside column (deeppick: inside_bounds of the raw micrograph's valid_bounds)
    from celeris.pipeline_movie import inside_bounds
    assert list(np.asarray(inside_bounds(pk.valid_bounds(mic), apix, xy), bool)) == [False, True]


@pytest.mark.parametrize("shape", [(100, 511), (511, 100), (99, 101)])
def test_an_odd_sized_micrograph_at_its_own_sampling_is_prepared(shape):
    """A micrograph of an odd width already at the working sampling (4 A/px, 60 A particles: 2.5 A/px wanted): its
    working size rounded up past the image (511 -> 512) and the spectrum's 256 columns met a grid of 257."""
    img, wa = pn.prepare(torch.randn(*shape), apix=4.0, diameter_a=60.0)
    assert img.shape[0] <= shape[0] and img.shape[1] <= shape[1] and torch.isfinite(img).all()
    assert float(wa) >= 4.0 and wa.x >= 4.0


@pytest.mark.parametrize("shape", [(100, 511), (99, 101)])
def test_the_blob_and_older_pickers_prepare_an_odd_sized_micrograph(shape):
    from celeris import deeppick, picking
    for prep in (picking.prepare, deeppick.prepare):
        img, wa = prep(torch.randn(*shape), apix=4.0, diameter_a=60.0)
        assert img.shape[0] <= shape[0] and img.shape[1] <= shape[1] and torch.isfinite(img).all()


def test_the_only_positive_is_trained_on_not_held_back():
    """One hand pick and a seed whose draw holds it back: it was left out of the labels and the network trained on no
    positive. Every positive drawn back means none is held: the one given is trained on."""
    seed = next(s for s in range(100) if np.random.default_rng(s).random(1)[0] < pn.HOLD_BACK)
    mic = torch.randn(256, 256)
    get = lambda m: (mic, 2.0, None)                                       # noqa: E731
    samples, held, n_pos, n_neg = pn.training_set(get, [1], {1: [[256.0, 256.0]]}, {}, 60.0, None, True, seed, "cpu")
    assert n_pos == 1 and sum(len(xy) for _, xy in held) == 0
    assert (samples[0].lab == 1).any()
    many = {1: [[100.0 + 40 * i, 256.0] for i in range(10)]}
    s2, h2, n2, _ = pn.training_set(get, [1], many, {}, 60.0, None, True, seed, "cpu")
    b = np.random.default_rng(seed).random(10) < pn.HOLD_BACK
    assert n2 == int((~b).sum()) and sum(len(xy) for _, xy in h2) == int(b.sum())   # (as before when some are left)


def test_a_trained_network_without_held_back_positives_keeps_its_own_fallback_threshold():
    """One or two positives (none held back): a trained (BCE / nnPU) network's threshold is TRAINED_FALLBACK_THRESHOLD,
    not the GE-trained general model's lower GENERAL_THRESHOLD."""
    net = pn.PickNet((8, 8, 8, 8, 8))
    assert pn.held_back_threshold(net, [], [], 120.0, "cpu", n_neg=5) == pytest.approx(pn.TRAINED_FALLBACK_THRESHOLD)
    assert pn.TRAINED_FALLBACK_THRESHOLD == pytest.approx(0.3) and pn.GENERAL_THRESHOLD < pn.TRAINED_FALLBACK_THRESHOLD
