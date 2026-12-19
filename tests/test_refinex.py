# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""refine_particles' ref_prior hook (RefineX: density-modified alignment references) keeps the gold standard: the hook
sees each half's map and changes only the references, so an identity hook changes nothing, a hook that spoils one
half's reference leaves the other half's poses exactly as they were, and the FSC returned is the one of the two half
reconstructions from the images. Simulated particles (no CTF), ~1 min on the CPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_refinex.py
"""
import mrcfile
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris.session import Session

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE = 48, 4.0, 800, 1.0
_r = np.random.default_rng(3)
BLOBS = [tuple(_r.uniform(-10, 10, 3)) + (_r.uniform(1.5, 3.0), _r.uniform(0.6, 1.2)) for _ in range(12)]


def _volume():
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(BOX, BOX, BOX)
    for cx, cy, cz, s, a in BLOBS:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    dev = gpu.default()
    g = torch.Generator().manual_seed(5)
    vol = _volume()
    V = ab.Volume(BOX, dev)
    V.set_real(vol.to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    img = torch.fft.irfft2(V.project(A.to(dev)), s=(BOX, BOX), norm="forward")
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g).to(dev)
    d = tmp_path_factory.mktemp("refinex")
    path = d / "particles.mrcs"
    with mrcfile.new(str(path)) as m:
        m.set_data(img.cpu().numpy().astype(np.float32))
        m.voxel_size = APIX
    s = Session(str(d / "work"), log=lambda *a: None)
    s.load(str(path), diameter=120, max_res=10, gpus="0")
    clf = s.clf
    clf._wait_loaded(clf.N)
    # starting poses: the truth, a little perturbed, and the true map blurred
    Ap = ab.local_rotations(3.0, 1)
    A0 = Ap[torch.randint(len(Ap), (N,), generator=g)] @ A
    return clf, A0, vol


def _run(setup, n_iter=2, **kw):
    clf, A0, vol = setup
    idx = torch.arange(N)
    t0 = torch.zeros(N, 2)
    half = torch.arange(N) % 2
    out = ab.refine_particles(clf, idx, A0, t0, [vol], n_iter=n_iter, res_start=20.0, half=half, pad=2,
                              log=lambda *a: None, **kw)
    return out, half


def _close_fsc(f, f_ref):
    """f (as returned, zero beyond the reconstruction limit) equals the half reconstructions' FSC f_ref."""
    f, f_ref = f.cpu(), f_ref.cpu()
    k = min(int((f != 0).nonzero().max()) + 1, len(f_ref))
    assert k > 5 and torch.allclose(f[:k], f_ref[:k], atol=1e-4)


def test_identity_hook_changes_nothing(setup):
    calls = []

    def ident(x, h, it, ctx):
        calls.append((h, it, ctx["stage"], ctx["halves"][h] is x))
        return x

    (m0, A0, t0, _, f0, r0, v0), _ = _run(setup)
    (m1, A1, t1, _, f1, r1, v1), _ = _run(setup, ref_prior=ident)
    assert calls and all(c[3] for c in calls) and {c[2] for c in calls} == {"half"}
    assert {c[0] for c in calls} == {0, 1}
    assert torch.equal(A0, A1) and torch.equal(t0, t1)
    # the maps up to the GPU's non-deterministic accumulation order (index_add_)
    # (the FSC too: its noise-level tail moved by ~1e-4 in 3 of 12 GPU runs, failing allclose's default tolerance)
    assert torch.allclose(f0, f1, atol=2e-3) and r0 == r1
    assert torch.allclose(m0, m1, rtol=0, atol=1e-4 * float(m0.abs().max()))


def test_one_half_reference_never_reaches_the_other(setup):
    """A hook that spoils half 2's reference (only) leaves half 1's poses exactly as without the hook (two iterations:
    the hook acts on the second alignment): the halves' references are separate. The reported FSC is the one of the returned half reconstructions."""
    def spoil(x, h, it, ctx):
        if h == 1:
            g = torch.Generator(device=x.device).manual_seed(it)
            return x + 3 * x.std() * torch.randn(x.shape, generator=g, device=x.device)
        return None

    (_, A0, t0, _, _, _, _), half = _run(setup, n_iter=2)
    (_, A1, t1, _, f1, _, v1), _ = _run(setup, n_iter=2, ref_prior=spoil)
    h0, h1 = half == 0, half == 1
    assert torch.equal(A0[h0], A1[h0]) and torch.equal(t0[h0], t1[h0])
    assert not torch.equal(A0[h1], A1[h1])
    clf = setup[0]
    b = clf.bmax
    sphere = ab.fsc_sphere(b, ab.mask_diameter(clf), clf.box_a / b, gpu.default())     # no solvent mask: the corrected sphere
    f_ref = ab.corrected_masked_fsc(v1[0][0].real(), v1[0][1].real(), sphere)
    _close_fsc(f1[0], f_ref)


def test_denmod_references_run_and_fsc_is_the_images(setup):
    """RefineX in a refinement: the hook runs every iteration below from_a (from the second: the first aligns against
    the start map), each half modified from its own map (its own noise sample at the global per-shell level), and the
    FSC returned is the half reconstructions' (not the modified references')."""
    from celeris.denmod import reference_prior
    hook = reference_prior(from_a=100.0, log=lambda *a: None)
    (maps, A, t, _, f, res, vols), _ = _run(setup, n_iter=2, ref_prior=hook)
    assert len(hook.history) == 1
    rec = hook.history[0]
    assert rec["estimator"] == "within-half (fscadd)" and "cross_validated_a" not in rec and len(rec["halves"]) == 2
    assert all(h["applied"] and h["own_resolution_a"] > 0 and h["noise"] == "own particles split"
               and h.get("noise_level_window") == "sphere" for h in rec["halves"]), rec
    clf = setup[0]
    b = clf.bmax
    sphere = ab.fsc_sphere(b, ab.mask_diameter(clf), clf.box_a / b, gpu.default())     # no solvent mask: the corrected sphere
    f_ref = ab.corrected_masked_fsc(vols[0][0].real(), vols[0][1].real(), sphere)
    _close_fsc(f[0], f_ref)
    assert res[0] < 20.0


def test_local_reg_each_half_from_its_own_map(setup, monkeypatch):
    """local_reg: every call regularises one half's map from that half's own raw map (h is the map the half's own
    reconstruction gave, never the other half's), the other half enters only as the global FSC curve, and the FSC
    returned is still the half reconstructions'."""
    from celeris import localreg
    seen = []
    orig = localreg.local_regularise

    def spy(x, *a, **k):
        seen.append((x, k.get("h"), k.get("fsc")))
        return orig(x, *a, **k)
    monkeypatch.setattr(localreg, "local_regularise", spy)
    (maps, A, t, _, f, res, vols), _ = _run(setup, n_iter=3, local_reg=True, solvent_from_a=40.0)
    assert seen and len(seen) % 2 == 0
    for i in range(0, len(seen), 2):
        (x0, h0, f0), (x1, h1, f1) = seen[i], seen[i + 1]
        assert h0 is not h1 and x0 is not x1 and f0 is f1          # one curve for both, each half its own map
    assert any("local_reg" in r for r in ab.refine_particles.last_history)
    clf = setup[0]
    b = clf.bmax
    sphere = ab.fsc_sphere(b, ab.mask_diameter(clf), clf.box_a / b, gpu.default())
    f_ref = ab.corrected_masked_fsc(vols[0][0].real(), vols[0][1].real(), sphere)
    _close_fsc(f[0], f_ref)


def test_reference_prior_takes_only_the_measured_settings():
    from dataclasses import replace

    from celeris.denmod import REFERENCE_SETTINGS, DensityModifySettings, reference_prior
    reference_prior(REFERENCE_SETTINGS, log=lambda *a: None)
    for bad in (DensityModifySettings(), replace(REFERENCE_SETTINGS, local_center_a=16.0),
                replace(REFERENCE_SETTINGS, prior="library")):
        with pytest.raises(ValueError):
            reference_prior(bad, log=lambda *a: None)


def test_denmod_references_with_local_reg(setup, monkeypatch):
    """RefineX with local_reg: the gains measured on the raw half (h) and applied to the modified map (x), with the
    modified map's per-shell weights (the images' SNR + its own gain); the mask-weighted references run; the FSC is the
    half reconstructions'."""
    from celeris import localreg
    from celeris.denmod import reference_prior
    seen = []
    orig = localreg.local_regularise

    def spy(x, *a, **k):
        seen.append((k.get("h") is not None and k.get("h") is not x, k.get("weights") is not None))
        return orig(x, *a, **k)
    monkeypatch.setattr(localreg, "local_regularise", spy)
    hook = reference_prior(from_a=100.0, log=lambda *a: None)
    (maps, A, t, _, f, res, vols), _ = _run(setup, n_iter=3, ref_prior=hook, local_reg=True, solvent_from_a=40.0,
                                             local_reg_opts=dict(mask_floor=0.3))
    assert len(hook.history) >= 1 and seen and any(a and w for a, w in seen), seen
    clf = setup[0]
    b = clf.bmax
    sphere = ab.fsc_sphere(b, ab.mask_diameter(clf), clf.box_a / b, gpu.default())
    f_ref = ab.corrected_masked_fsc(vols[0][0].real(), vols[0][1].real(), sphere)
    _close_fsc(f[0], f_ref)
