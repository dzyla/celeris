# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A dynamic-mask refinement (refine_particles, solvent_mask "auto") whose last iteration ran in the sphere ends as a run
that never left the sphere: a masked iteration that reads coarser than solvent_from_a sends the next one to the sphere,
and when that was the last, keeping the last masked iteration's mask (made from older halves) for the final map,
mask.mrc and fsc.json while reporting the sphere's number would flip the headline with the parity of the last
iteration (EMPIAR-10671 C1 at 10-18 A: 11-12.5 vs 16.6-18.7 A). last_mask is None after such a run, the job
makes its report mask from the final map (jobs.report_mask) and both resolution keys come from it; InitialModel too.
The halves and poses do not change (the mask is reset after the loop only). Simulated particles (no CTF), ~1 min on
the CPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_refine_report_mask.py
"""
import mrcfile
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris import jobs as J
from celeris import refinecore as rc
from celeris.fscset import rise_guard
from celeris.maputil import read_mrc, resolution_from_fsc
from celeris.session import Session

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE = 48, 4.0, 800, 0.45
NOISE_IM = 0.2
_r = np.random.default_rng(3)
BLOBS = [tuple(_r.uniform(-10, 10, 3)) + (_r.uniform(1.5, 3.0), _r.uniform(0.6, 1.2)) for _ in range(12)]


def _volume():
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(BOX, BOX, BOX)
    for cx, cy, cz, s, a in BLOBS:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _make(tmp_path_factory, noise):
    dev = gpu.default()
    g = torch.Generator().manual_seed(5)
    vol = _volume()
    V = ab.Volume(BOX, dev)
    V.set_real(vol.to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    img = torch.fft.irfft2(V.project(A.to(dev)), s=(BOX, BOX), norm="forward")
    img = img / img.std() + noise * torch.randn(img.shape, generator=g).to(dev)
    d = tmp_path_factory.mktemp("reportmask")
    path = d / "particles.mrcs"
    with mrcfile.new(str(path)) as m:
        m.set_data(img.cpu().numpy().astype(np.float32))
        m.voxel_size = APIX
    s = Session(str(d / "work"), log=lambda *a: None)
    s.load(str(path), diameter=120, max_res=10, gpus="0")
    s.clf._wait_loaded(s.clf.N)
    Ap = ab.local_rotations(3.0, 1)
    A0 = Ap[torch.randint(len(Ap), (N,), generator=g)] @ A
    return s, A0, vol


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    return _make(tmp_path_factory, NOISE)


@pytest.fixture(scope="module")
def setup_im(tmp_path_factory):
    """Less noise: InitialModel's refinement reaches the dynamic mask (< 15 A) on this set only below ~0.3."""
    return _make(tmp_path_factory, NOISE_IM)


def _spoiling(monkeypatch, spoil=True):
    """A log for refine_particles and corrected_masked_fsc patched so that the masked FSC of each run's second-last
    solve is cut to its first 3 shells (it reads ~64 A, coarser than solvent_from_a): the last iteration then runs in
    the sphere with that mask still held. The alignment after solve k is logged as "particles it k + 1/n"."""
    orig = ab.corrected_masked_fsc
    state = {"spoil": False}
    lines = []

    def log(*a, **k):
        msg = " ".join(map(str, a))
        lines.append(msg)
        if "particles it " in msg:
            k_, n_ = msg.split("particles it ")[1].split(":")[0].split("/")
            state["spoil"] = spoil and int(k_) == int(n_) - 1

    def fake(h1, h2, mask, *a, **k):
        f = orig(h1, h2, mask, *a, **k)
        if state["spoil"]:
            f = f.clone()
            f[3:] = 0
        return f

    monkeypatch.setattr(ab, "corrected_masked_fsc", fake)
    return log, lines, orig


def _refine(setup, monkeypatch, spoil):
    s, A0, vol = setup
    log, lines, orig = _spoiling(monkeypatch, spoil)
    out = ab.refine_particles(s.clf, torch.arange(N), A0, torch.zeros(N, 2), [vol], n_iter=3, res_start=10.0,
                              half=torch.arange(N) % 2, pad=2, solvent_mask="auto", log=log)
    monkeypatch.setattr(ab, "corrected_masked_fsc", orig)
    return out, lines


class _Job:
    def __init__(self, d):
        self.d = d

    def out(self, name):
        return str(self.d / name)


def _files(setup, out, d):
    """Refine3D's file and headline stage (jobs.run_refine3d): model_files with the run's last mask, the corrected FSC
    in the mask written, and the headline as the job takes it."""
    clf = setup[0].clf
    maps, A, t, _, f, res, vols = out
    b, box_a = clf.bmax, clf.box_a
    apix = box_a / b
    h1, h2 = vols[0][0].real(), vols[0][1].real()
    last = ab.refine_particles.last_mask
    smask = rc.model_files(_Job(d), clf, maps[0], h1, h2, apix, res[0], mask=last)
    res_sol = resolution_from_fsc(rise_guard(ab.corrected_masked_fsc(h1, h2, smask))[0], box_a)
    rep = ab.refine_particles.last_res_reported[0]
    resolution_a = rep if last is not None else res_sol          # jobs.run_refine3d's headline
    return smask, res_sol, resolution_a, (maps[0], h1, h2, apix, res[0])


def test_last_iteration_in_the_sphere_reports_in_a_mask_of_the_final_map(setup, monkeypatch, tmp_path):
    out, lines = _refine(setup, monkeypatch, spoil=True)
    hist = ab.refine_particles.last_history
    assert "mask" in hist[-2] and "mask" not in hist[-1]          # the scenario: masked, then the sphere last
    assert ab.refine_particles.last_mask is None                  # ends as a run that never left the sphere
    assert ab.refine_particles.last_masks == [None]
    assert any("the last iteration ran in the sphere" in x for x in lines)
    smask, res_sol, resolution_a, (map_, h1, h2, apix, res0) = _files(setup, out, tmp_path)
    clf = setup[0].clf
    fresh = J.report_mask(map_, apix, res0, h1, h2, ab.mask_diameter(clf), record={})
    written, _ = read_mrc(str(tmp_path / "mask.mrc"))
    assert np.allclose(written, fresh.cpu().numpy(), atol=1e-6)    # mask.mrc = report_mask of the final map
    assert resolution_a == res_sol                                 # resolution_a == resolution_solvent_mask_a
    # the final map's weighting is the corrected sphere curve, as before
    b = clf.bmax
    f = out[4][0].cpu()
    f_sph = ab.corrected_masked_fsc(h1, h2, ab.fsc_sphere(b, ab.mask_diameter(clf), clf.box_a / b, gpu.default()))
    k = int((f != 0).nonzero().max()) + 1
    assert torch.allclose(f[:k], f_sph.cpu()[:k], atol=1e-4)


def test_every_iteration_masked_is_as_before(setup, monkeypatch, tmp_path):
    out, lines = _refine(setup, monkeypatch, spoil=False)
    assert "mask" in ab.refine_particles.last_history[-1]
    last = ab.refine_particles.last_mask
    assert last is not None
    assert not any("the last iteration ran in the sphere" in x for x in lines)
    smask, res_sol, resolution_a, _ = _files(setup, out, tmp_path)
    assert torch.equal(smask, last)                                # the job's mask: the last iteration's, as before
    assert ab.refine_particles.last_res_reported[0] == pytest.approx(resolution_from_fsc(out[4][0], setup[0].clf.box_a))


def test_initial_model_headline_in_its_solvent_mask(setup_im, monkeypatch, tmp_path):
    """InitialModel (abinitio.run): a run whose refinement ended in the sphere reports resolution_a from its solvent
    mask's FSC, as resolution_solvent_mask_a (before: the sphere's number unless solvent_mask was "sphere"; on this
    set 14.77 against 16.0 A in the held mask)."""
    s = setup_im[0]
    s.classify("k8", K=8, n_iter=8)
    log, lines, orig = _spoiling(monkeypatch, True)
    # every iteration under the dynamic mask (solvent_from_a 20 A), so the spoiled second-last solve is a masked one:
    # at 15 A this set's resolutions alternate 14.8 / 16.0 A, and on a GPU (scatter-adds summed in a varying order) a
    # run's third solve was as often in the sphere as not - then nothing was spoiled and the test failed by chance
    real = ab.refine_particles

    def refine(*a, **k):
        k["solvent_from_a"] = 20.0
        return real(*a, **k)           # (its refine_particles.last_* land on this wrapper: the module's name)
    monkeypatch.setattr(ab, "refine_particles", refine)
    summ = ab.run(s.clf, s.results["k8"], str(tmp_path / "im"), ab.AbinitioParams(n_starts=2, sgd_iter=6, n_iter=4,
                                                                                  drop_frac=0.0), log=log)
    monkeypatch.setattr(ab, "corrected_masked_fsc", orig)
    assert any("the last iteration ran in the sphere" in x for x in lines)
    hist = ab.refine_particles.last_history
    assert "mask" in hist[-2] and "mask" not in hist[-1]
    assert ab.refine_particles.last_masks == [None]
    assert summ["resolution_a"] == summ["resolution_solvent_mask_a"]


def test_dynamic_mask_lowpass_is_as_before(setup, monkeypatch):
    """refine_particles' dynamic masks keep the old low-pass, min(15, max(8, 1.5 x res)) (masking.lowpass_dynamic): at
    12 A it is 15 A, not auto_mask's lowpass_for (18 A) - the alignment masks and poses of SPA refinements unchanged."""
    from celeris import masking as mk
    assert mk.lowpass_dynamic(12.0) == 15.0 and mk.lowpass_for(12.0, 48 * 4.0) == 18.0
    for r in (3.0, 8.0, 10.0, 12.0, 14.9):
        assert mk.lowpass_dynamic(r) == min(15.0, max(8.0, 1.5 * r))
    real, calls = mk.auto_mask, []

    def spy(vmap, apix, res_a=None, lowpass_a=None, **kw):
        calls.append((res_a, lowpass_a))
        return real(vmap, apix, res_a=res_a, lowpass_a=lowpass_a, **kw)
    monkeypatch.setattr(mk, "auto_mask", spy)
    s, A0, vol = setup
    ab.refine_particles(s.clf, torch.arange(N), A0, torch.zeros(N, 2), [vol], n_iter=2, res_start=12.0,
                        half=torch.arange(N) % 2, pad=2, solvent_mask="auto", log=lambda *a: None)
    assert calls, "no dynamic mask was made"
    for r, lp in calls:
        assert lp == mk.lowpass_dynamic(r), (r, lp)
