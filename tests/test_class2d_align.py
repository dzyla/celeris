# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D `align` (engine Params.align): what is aligned - both (default), rotation only (no shifts), shift only (angle
fixed at 0) or shift only with the angle fixed to each particle's membrane normal (shift_membrane). Synthetic particles on
the CPU:

    CELERIS_DEVICE=cpu pytest -q tests/test_class2d_align.py
"""
import types

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from celeris import engine, gpu, jobs
from celeris.engine import Classifier2D, Params


def _particles(n=600, b=64, apix=4.0, noise=1.2, off_a=0.0, seed=3, membrane=True):
    """Two particle types (an elongated bar and a bar with a bulge, no CTF), the in-plane angle of each tied to its
    membrane normal (normal = psi - 90, as engine membrane_psi_sigma_deg's target), optionally off-centre by off_a."""
    g = torch.Generator().manual_seed(seed)
    labels = np.arange(n) % 2
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    specs = [[(-9, 0, 3, 1), (0, 0, 3, 1), (9, 0, 3, 1)], [(-9, 0, 3, 1), (0, 0, 3, 1), (9, 0, 3, 1), (9, 8, 4, 1.4)]]
    bases = torch.stack([sum(a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)) for cx, cy, s, a in sp)
                         for sp in specs])
    psi = torch.rand(n, generator=g) * 360
    phi = torch.rand(n, generator=g) * 2 * np.pi
    off = torch.stack([torch.cos(phi), torch.sin(phi)], 1) * off_a / apix
    fy, fx = engine.freqs(b, "cpu")
    rot = F.grid_sample(bases[labels, None], engine.rot_grid(psi, b, b), align_corners=False)[:, 0]
    phase = fy[:, None] * off[:, 1, None, None] + fx[None] * off[:, 0, None, None]
    sig = torch.fft.irfft2(torch.fft.rfft2(rot) * torch.exp(-2j * torch.pi / b * phase), s=(b, b))
    images = (sig + noise * torch.randn(sig.shape, generator=g)).numpy()

    class Source:
        N, box, polarity_hint = n, b, "white"

        def chunks(self, **kwargs):
            for s in range(0, n, 256):
                yield np.arange(s, min(n, s + 256)), images[s:s + 256]

    src = Source()
    src.apix, src.optics = apix, engine.Optics(300., 2.7, .1, no_ctf=True)
    src.ctf = np.tile(np.array([0, 0, 0, 0, 0, 1], np.float32), (n, 1))
    src.parts = pd.DataFrame({"celMembraneNormalDeg": (psi.numpy().astype(np.float64) - 90.0)}) if membrane \
        else pd.DataFrame({"x": np.zeros(n)})
    return src, labels, psi.numpy()


def _run(src, align, n_iter=4, K=2, **kw):
    lines = []
    prm = Params(diameter_a=180, max_res_a=14, seed=0, n_iter=n_iter, n_full_iter=n_iter, batch_per_class=0,
                 hard_pose=True, align=align, polarity=1, **kw)
    clf = Classifier2D(src, prm, devices=[gpu.default()], log=lines.append)
    clf.run(n_classes=K, seed=0)
    return clf, lines


def test_default_is_both_and_nothing_is_passed():
    assert Params().align == "both" and jobs.Class2DSettings().align == "both"
    assert "align" in jobs.SEARCH_KEYS and jobs.class2d_search(jobs.Class2DSettings()) == {}
    assert jobs.class2d_search(jobs.Class2DSettings(align="Rotation")) == dict(align="rotation")
    with pytest.raises(ValueError, match="align 'both2'"):
        jobs.class2d_search(jobs.Class2DSettings(align="both2"))
    with pytest.raises(ValueError, match="align 'x'"):
        engine.resolve_search(Params(align="x"))


def test_refusals():
    none = types.SimpleNamespace(parts={})
    with pytest.raises(ValueError, match="no membrane normals"):
        jobs.class2d_params(jobs.Class2DSettings(align="shift_membrane"), none)
    assert jobs.class2d_params(jobs.Class2DSettings(align="shift"), none)["align"] == "shift"
    for kw in (dict(align="shift", membrane_psi_sigma_deg=10.0), dict(align="shift_membrane", helical="on")):
        with pytest.raises(Exception, match="align|membrane_psi"):
            jobs.class2d_combinations(jobs.Class2DSettings(**kw))
    jobs.class2d_combinations(jobs.Class2DSettings(align="rotation", membrane_psi_sigma_deg=10.0))   # fine together
    src, _, _ = _particles(n=64, membrane=False)
    with pytest.raises(ValueError, match="no membrane normals"):
        _run(src, "shift_membrane", n_iter=1)


def test_rotation_only_keeps_every_particle_at_its_pick_and_searches_no_shifts():
    src, labels, psi = _particles(off_a=0.0)
    clf, lines = _run(src, "rotation", precenter_a=-1.0, trans_far_a=-1.0)      # (both off by this mode)
    s = clf._iter_settings(2)
    assert s["tgrid"].tolist() == [0.0] and s["n_rot"] > 16
    assert float(clf.offsets.abs().max()) == 0.0
    assert any("no shift search" in x for x in lines if x.startswith("[search]")), lines
    both, _ = _run(src, "both")
    assert both._iter_settings(2)["tgrid"].numel() > 1
    assert float(both.offsets.abs().max()) > 0.0                                 # (the other mode does move them)
    # the rotations are still found: classes by type
    acc = max((clf.cls.numpy() == labels).mean(), (clf.cls.numpy() != labels).mean())
    assert acc > 0.85, acc


def test_shift_only_fixes_the_angle_and_has_one_rotation():
    src, labels, psi = _particles(off_a=24.0)
    clf, lines = _run(src, "shift")
    s = clf._iter_settings(2)
    assert s["n_rot"] == 1 and s["psi"].tolist() == [0.0]
    assert float(clf.psi.abs().max()) == 0.0
    assert float(clf.offsets.abs().max()) > 0.0                                  # shifts are searched
    assert any("psi step 360.00 deg" in x for x in lines if x.startswith("[search]")), lines


def test_shift_membrane_fixes_the_angle_to_the_membrane_normal_and_matches_the_full_grid():
    src, labels, psi = _particles(off_a=0.0)
    clf, lines = _run(src, "shift_membrane")
    s = clf._iter_settings(3)
    R = s["n_rot"]
    step = 360.0 / R
    want = np.round(np.remainder(psi, 360.0) / step) % R * step                  # the grid angle nearest the target
    got = clf.psi.numpy()
    assert np.allclose(np.remainder(got, 360.0), want, atol=1e-3), (got[:5], want[:5])
    acc = max((clf.cls.numpy() == labels).mean(), (clf.cls.numpy() != labels).mean())
    assert acc > 0.9, acc                                  # every particle sits at its normal: the types separate

    # the batch that searches only the rotations of its own particles gives what the whole grid with a prior pinning
    # each particle to its angle gives
    def whole_grid(self, dev, c, idx, acc):
        R = c["R"]
        r_own = (torch.round(self._fixed_psi[torch.as_tensor(idx)] / (360.0 / R)).long() % R).to(dev)
        c2 = dict(c, rot_fixed=False, rot_allow=torch.arange(R, device=dev)[None, :] == r_own[:, None])
        return self._batch_all(dev, c2, idx, acc)
    orig = Classifier2D._batch
    Classifier2D._batch = whole_grid
    try:
        ref, _ = _run(src, "shift_membrane")
    finally:
        Classifier2D._batch = orig
    assert np.array_equal(ref.cls.numpy(), clf.cls.numpy())
    assert np.allclose(ref.psi.numpy(), clf.psi.numpy())
    assert np.allclose(ref.offsets.numpy(), clf.offsets.numpy(), atol=1e-3)
    assert np.allclose(ref.classes.cpu().numpy(), clf.classes.cpu().numpy(), atol=1e-3 * float(clf.classes.abs().max()))


def test_exported_poses_are_what_was_searched(tmp_path):
    """RELION particles written from each mode: rotation only - origins exactly 0 and angles anywhere; shift only - angle
    0; shift_membrane - rlnAnglePsi = -(grid angle nearest the membrane normal turned up); shifts written as searched."""
    from celeris import cli
    from celeris.star import read_star
    src, labels, psi = _particles(off_a=24.0)
    src.blocks = {}
    for align in ("rotation", "shift", "shift_membrane"):
        src.blocks = {"particles": src.parts}
        clf, _ = _run(src, align, n_iter=3)
        cli.write_relion_particles(str(tmp_path), clf, src, name=align)
        df = read_star(str(tmp_path / f"{align}.star"))["particles"]
        ox, oy, ps = (df[c].to_numpy(float) for c in ("rlnOriginXAngst", "rlnOriginYAngst", "rlnAnglePsi"))
        assert np.allclose(ox, -clf.offsets.numpy()[:, 0], atol=1e-3) and np.allclose(oy, -clf.offsets.numpy()[:, 1], atol=1e-3)
        assert np.allclose(np.remainder(-ps, 360.0), np.remainder(clf.psi.numpy(), 360.0), atol=1e-3)
        if align == "rotation":
            assert np.abs(ox).max() == 0.0 and np.abs(oy).max() == 0.0
        elif align == "shift":
            assert np.abs(ps).max() == 0.0 and np.abs(ox).max() > 0.0
        else:
            R = clf.history[-1]["n_rot"]
            want = np.round(np.remainder(psi, 360.0) / (360.0 / R)) % R * (360.0 / R)
            assert np.allclose(np.remainder(-ps, 360.0), want, atol=1e-3)


def test_a_fixed_angle_given_after_loading_is_refused_with_an_angle_prior():
    """Session.classify(align=...) sets the mode on a loaded classifier: with the segments' angle prior loaded, a
    fixed angle of 0 lies outside most particles' prior (183 of 300 particles had non-finite likelihoods and the run
    kept its old classes); refused as at load."""
    src, _, psi = _particles(n=120, membrane=False)
    src.parts = pd.DataFrame({"rlnAnglePsiPrior": (-psi).astype(np.float64)})
    prm = Params(diameter_a=180, max_res_a=14, seed=0, n_iter=1, n_full_iter=1, batch_per_class=0, hard_pose=True,
                 polarity=1, psi_prior_sigma_deg=10.0)
    clf = Classifier2D(src, prm, devices=[gpu.default()], log=lambda *a: None)
    for mode in ("shift", "shift_membrane"):
        clf.p.align = mode
        engine.resolve_search(clf.p)
        with pytest.raises(ValueError, match=f"align {mode} fixes the in-plane angle"):
            clf.run(n_classes=2, seed=0)
    clf.p.align = "rotation"                                  # (the angle stays free: fine with the prior)
    clf.run(n_classes=2, seed=0)
    assert bool(torch.isfinite(clf.classes).all())
