# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Non-neural boxer: independent-example discrimination, conservative fallback and persistent model identity."""
import numpy as np
import torch

from celeris import boxer as bx
from celeris import picking as pk


def _examples(seed, n=90):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2 == 0
    x = rng.normal(0, 0.15, (n, len(bx.FEATURES)))
    x[:, 0] = rng.uniform(0.35, 0.75, n)              # template similarity alone is uninformative
    x[:, 1] = 0.6 - y * 0.35 + rng.normal(0, 0.05, n)
    x[:, 2] += np.where(y, 0.7, -0.7)
    groups = np.array([f"block{i // 6}" for i in range(n)])
    return x, y, groups


def test_corrections_generalize_to_unseen_examples():
    x, y, groups = _examples(0)
    model, scores, diagnostic = bx.fit(x[y], x[~y], groups[y], groups[~y])
    assert model is not None and diagnostic["active"] and len(scores) == len(x)
    assert model["coef"][0] >= 0 and model["coef"][1] <= 0
    test, truth, _ = _examples(173, n=240)
    base, improved = bx.metrics(truth, test[:, 0]), bx.metrics(truth, bx.predict(model, test))
    assert improved["ap"] > base["ap"] + 0.3
    assert improved["false_accept"] < 0.1
    # The tensor map used before NMS implements exactly the fitted CPU scorer.
    maps = tuple(torch.from_numpy(test[:, i].reshape(12, 20).astype(np.float32)) for i in range(len(bx.FEATURES)))
    np.testing.assert_allclose(bx.score_map(model, maps).numpy().ravel(), bx.predict(model, test), atol=2e-7)


def test_sparse_or_uninformative_corrections_keep_template_scoring():
    x, y, groups = _examples(0)
    assert bx.fit(x[y][:5], x[~y], groups[y][:5], groups[~y])[0] is None
    assert bx.fit(x[y], x[~y], ["same"] * y.sum(), ["same"] * (~y).sum())[0] is None
    constant = np.full((30, len(bx.FEATURES)), 0.5)
    model, _, diagnostic = bx.fit(constant, constant, [str(i) for i in range(30)], [str(i) for i in range(30)])
    assert model is None and not diagnostic["active"]
    x[:, 0] = np.where(y, 0.8, 0.2)
    assert bx.fit(x[y], x[~y], groups[y], groups[~y])[0] is None   # keep an already perfect template ranking


def test_bundle_is_bound_to_templates_and_version(tmp_path):
    x, y, groups = _examples(1)
    model = bx.fit(x[y], x[~y], groups[y], groups[~y])[0]
    templates = np.ones((2, 32, 32), np.float32)
    negatives = np.zeros((1, 32, 32), np.float32)
    path = str(tmp_path / "boxer.npz")
    bx.save(path, model, negatives, 3.0, templates, 7)
    assert bx.load(path, templates, 3.0, 7) is not None
    assert bx.load(path, templates, 3.0, 8) is None
    assert bx.load(path, templates + 0.1, 3.0, 7) is None
    assert bx.load(path, templates, 4.0, 7) is None
    bx.save(path, model, negatives * np.nan, 3.0, templates, 7)
    assert bx.load(path, templates, 3.0, 7) is None


def test_feature_sampling_uses_physical_axes_and_missing_annotations():
    wa = pk.WorkApix(2.0, 3.0)
    score = torch.zeros(12, 14)
    score[6, 8] = 0.9
    maps = (score,) + tuple(torch.full_like(score, float(i)) for i in range(1, len(bx.FEATURES)))
    x = bx.sample(maps, score, [[24.0, 12.0], [-100.0, -100.0]], wa, 3.0)
    np.testing.assert_allclose(x[0], [0.9, 1, 2, 3, 4, 5, 6, 7])
    assert np.isnan(x[1]).all()


def test_rejected_peak_is_removed_before_neighbor_suppression(monkeypatch):
    image = torch.zeros(64, 64)
    rr = torch.sqrt((torch.arange(64)[:, None] - 32.) ** 2 + (torch.arange(64)[None] - 32.) ** 2)
    raw = image.clone()
    raw[32, 32], raw[32, 38] = 0.9, 0.7
    def maps(*args, **kwargs):
        return raw.clone(), torch.ones_like(image), rr, torch.fft.rfft2(image), torch.zeros_like(image, dtype=torch.long)
    monkeypatch.setattr(pk, "prepare", lambda *a, **kw: (image, 1.0))
    monkeypatch.setattr(pk, "template_score_maps", maps)
    templates = np.ones((1, 16, 16), np.float32)
    before = pk.template_candidates(image, 1.0, 20.0, templates, 1.0)
    def reject(im, wa, score, *args):
        score[32, 32] = 0
        return score
    after = pk.template_candidates(image, 1.0, 20.0, templates, 1.0, score_transform=reject)
    assert len(before.score) == len(after.score) == 1
    assert before.xy_a[0, 0] == 32 and after.xy_a[0, 0] == 38
