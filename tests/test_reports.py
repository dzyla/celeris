# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every 3D report figure and data file is drawn from synthetic inputs (no GPU work): a figure bug must not cost a
finished refinement."""
import os

import numpy as np
import torch

from celeris.abinitio import euler_to_matrix
from celeris.jobs import refinement_report


def _inputs(n=600, b=32, K=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rand(n, generator=g) * 180,
                        torch.rand(n, generator=g) * 360)
    hist = [dict(it=i + 1, align_res=10.0 - i, step=2.0 / (i + 1), moved=0.3 / (i + 1), switched=0.1 / (i + 1),
                 pops=[n // K] * K, res=[8.0 - i * 0.5] * K, seconds=10.0 * (i + 1)) for i in range(4)]
    f = np.clip(1.2 - np.linspace(0, 1.5, b // 2 + 1), 0, 1)
    maps = [np.random.default_rng(seed + k).standard_normal((b, b, b)).astype(np.float32) for k in range(K)]
    masks = [np.ones((b, b, b), np.float32) for _ in range(K)]
    return A, hist, f, maps, masks


def _files(d):
    return sorted(os.listdir(d))


def test_refine3d_report(tmp_path, monkeypatch):
    from celeris import plotstyle
    monkeypatch.setattr(plotstyle, "THEMES", ("dark", "light"))      # both themes drawn when asked
    A, hist, f, maps, masks = _inputs()
    n = len(A)
    out = refinement_report(str(tmp_path), "test", "D7", 100.0, 100.0 / 32, A, A, torch.zeros(n, 2),
                            np.random.rand(n), np.random.rand(n) > 0.1, hist,
                            fsc=dict(corrected=f, unmasked=f * 0.9, masked=f, sphere_masked=f), resolution_a=6.0,
                            maps=maps, masks=masks)
    fs = _files(tmp_path)
    for x in ("fsc.png", "fsc.light.png", "fsc.json", "fsc.star", "fsc.xml", "views.png", "views.json",
              "progress.png", "particles.png", "map_views.png", "map_views.light.png"):
        assert x in fs, x
    assert 0 < out["scf"] <= 1 and out["history"] == hist


def test_hetero_report(tmp_path):
    A, hist, f, maps, masks = _inputs(K=3)
    n = len(A)
    cls = np.arange(n) % 3
    out = refinement_report(str(tmp_path), "test", "C1", 100.0, 100.0 / 32, A, A, torch.zeros(n, 2),
                            np.random.rand(n), np.ones(n, bool), hist,
                            fsc={f"class{k + 1}": f for k in range(3)}, resolution_a=6.0, maps=maps, masks=masks,
                            cls=cls, class_labels=["class 1", "class 2", "class 3"], class_res=[6.0, 7.0, float("nan")])
    assert "views_classes.png" in _files(tmp_path) and len(out["class_views"]) == 3


def test_refine3d_makes_no_curve_its_report_drops(tmp_path):
    """With the half maps refinement_report writes its own FSC set (fscset.report_halves) and reads none of the
    caller's set curves: the job does not compute an uncorrected masked FSC and a second corrected soft-sphere FSC
    (a whole phase-randomised correction of the final half maps) only to have them dropped."""
    import inspect
    import json

    from celeris import jobs_refine3d
    A, hist, f, _, _ = _inputs(n=200)
    n, b = len(A), 32
    g = torch.Generator().manual_seed(1)
    r = torch.arange(b, dtype=torch.float32) - b // 2
    rr = (r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2).sqrt()
    sig = (rr < 8).float() * torch.randn((b,) * 3, generator=g)
    h1, h2 = sig + 0.3 * torch.randn((b,) * 3, generator=g), sig + 0.3 * torch.randn((b,) * 3, generator=g)
    mask = torch.clamp((11 - rr) / 3, 0, 1)
    got = []
    for k, extra in enumerate(({}, dict(masked=np.full(b // 2 + 1, 0.123), sphere_masked=np.full(b // 2 + 1, 0.123)))):
        d = tmp_path / str(k)
        d.mkdir()
        refinement_report(str(d), "test", "C1", 100.0, 100.0 / b, A, A, torch.zeros(n, 2), np.random.rand(n),
                          np.ones(n, bool), hist, fsc=dict(corrected=f, unmasked=f, **extra), resolution_a=8.0,
                          maps=[(0.5 * (h1 + h2) * mask).numpy()], masks=[mask.numpy()], halves=[(h1, h2)],
                          corrected=torch.as_tensor(f, dtype=torch.float32), diameter_a=50.0, directional=False,
                          log=lambda *a: None)
        got.append(json.load(open(d / "fsc.json")))
    assert got[0] == got[1] and "0.123" not in json.dumps(got[1])
    src = inspect.getsource(jobs_refine3d._refine3d_round)
    assert "sphere_fsc(" not in src and "masked=fsc_msk" not in src
