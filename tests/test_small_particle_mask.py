# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A small particle in a large box: the dynamic mask's crossing set by the mask correction (abinitio.measurable_mask).

Synthetic half maps: blobs within a 60 A particle in a 214 A box (EMPIAR-10250 haemoglobin's geometry), signal shell
powers from that refinement's half maps, noise per shell from its half difference and concentrated on the particle
(standard deviation 1 + AMP exp(-r^2 / 2 R^2), as in reconstructions: there the half difference's 12 - 24 A band had
3.9x the standard deviation at the centre that it had 100 A out). The phase-randomised halves spread that noise over
the box, so inside a mask of ~2 % of it their FSC overstates the mask's own correlation and the corrected FSC falls
below 0.143 shells before the true FSC in the same mask does (or the run drops to the unmasked FSC). measurable_mask
grows the mask until the crossing is not set by the correction. A 140 A particle in the same box keeps its mask and
its curve unchanged.

    CELERIS_DEVICE=cpu PYTHONPATH=. pytest -q tests/test_small_particle_mask.py
"""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris.maputil import kgrid3
from celeris.masking import auto_mask

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX_A = 214.4
# per-shell signal and noise power of the haemoglobin refinement (box 192 at 1.117 A = 214 A, shells 0 - 48: the
# same frequencies as this grid's shells)
S_HB = [3e4, 1.3e5, 2.7e5, 2.4e5, 9.6e4, 2.6e4, 2.1e4, 1.4e4, 8.5e3, 5.5e3, 4.0e3, 2.4e3, 1.2e3, 500, 210, 180, 200,
        170, 110, 70, 40, 29, 24, 21, 12, 6.6, 4.8, 2.2, 0.22, 0.22] + [0.0] * 19
N_HB = [72, 460, 490, 290, 280, 160, 120, 100, 85, 90, 120, 150, 160, 150, 130, 120, 120, 130, 130, 130, 140, 140, 140,
        130, 130, 130, 130, 130, 120, 120, 130, 140, 130, 140, 150, 140, 140, 150, 150, 160, 170, 170, 170, 170, 170,
        180, 180, 180, 180]


def _halves(radius_a, n=64, noise=1.0, amp=8.0, seed=0):
    N, APIX = n, BOX_A / n
    dev = gpu.default()
    g = np.random.default_rng(seed)
    r = torch.arange(N, dtype=torch.float32, device=dev) - N // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(N, N, N, device=dev)
    for _ in range(80):
        c = g.normal(size=3)
        c = c / np.linalg.norm(c) * g.uniform(0, 1) ** (1 / 3) * radius_a / APIX
        v += torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * (1.5 / APIX) ** 2))
    k = kgrid3(N, dev)
    hb = torch.round(k).long().clamp_max(48)
    prof = lambda L: torch.tensor(L, device=dev, dtype=torch.float32)[hb]
    sh, m, _ = ab._fsc_shells(N, dev)
    cnt = torch.zeros(N // 2 + 1, device=dev).index_add_(0, sh, torch.ones(len(sh), device=dev))
    shell = torch.round(k).long().clamp_max(N // 2)

    def spow(a):
        f = torch.fft.rfftn(a).reshape(-1)[m]
        return torch.zeros(N // 2 + 1, device=dev).index_add_(0, sh, f.abs() ** 2) / cnt

    def shaped(w, L):
        return torch.fft.irfftn(torch.fft.rfftn(w) * torch.sqrt(prof(L) / spow(w)[shell].clamp_min(1e-30)), s=w.shape)

    sig = shaped(v, S_HB)
    gg = torch.Generator().manual_seed(seed + 7)
    env = 1 + amp * torch.exp(-(x ** 2 + y ** 2 + z ** 2) * APIX ** 2 / (2 * radius_a ** 2))
    n1, n2 = (noise * shaped(torch.randn(v.shape, generator=gg).to(dev), N_HB) * env for _ in range(2))
    h1, h2 = sig + n1, sig + n2

    def truth(mask):
        ps, pn = spow(sig * mask), 0.5 * (spow(n1 * mask) + spow(n2 * mask))
        return ps / (ps + pn)

    def make(e):
        return auto_mask((h1 + h2) / 2, APIX, res_a=10.0, halves=((h1 - h2) / 2, None), k_sigma=5.0, lowpass_a=15.0,
                         extend_a=float(e))
    return h1, h2, make, truth


@pytest.mark.parametrize("n, noise, amp, before", [(64, 1.0, 8.0, "unmasked"), (64, 2.0, 6.0, "biased")])
def test_small_particle_mask_grows_to_a_measured_crossing(n, noise, amp, before):
    h1, h2, make, truth = _halves(30.0, n, noise, amp)
    m0 = make(3.0)
    assert float(m0.mean()) < 0.03                               # the default dynamic mask: ~2 % of the box
    info = {}
    f0 = ab.corrected_masked_fsc(h1, h2, m0, info=info, note=False)
    k0, kt0 = ab._crossing_shell(f0), ab._crossing_shell(truth(m0))
    if before == "unmasked":                                     # before: rule 2 -> the unmasked FSC
        assert info.get("source") == "unmasked"
    else:                                                        # before: >= 5 shells coarser than the truth there
        assert info.get("source") != "unmasked" and k0 <= kt0 - 5
    mk, f, rec = ab.measurable_mask(make, h1, h2, m0, 3.0)
    assert rec is not None and rec["grown_a"] > 0 and not rec["fallback"]
    assert (getattr(f, "fsc_info", None) or {}).get("source") != "unmasked"
    assert float(mk.mean()) > float(m0.mean())
    k, kt = ab._crossing_shell(f), ab._crossing_shell(truth(mk))
    assert k >= k0 and abs(k - kt) <= 3                          # within 3 shells of the truth in the grown mask
    assert not ab._mask_decides(f, f.fsc_random, f.fsc_info, f.fsc_info["k_r"])


def _same_records(a, b):
    """History records equal; on a GPU their numbers within the rounding they are stored at (a threshold_sigma of 13.72
    vs 13.71 from maps that differ by float rounding: _same)."""
    if not gpu.is_gpu(gpu.default()):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_records(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_records(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) <= max(0.011, 1e-3 * abs(float(b)))
    return a == b


def _same(a, b):
    """Identical on the CPU; on a GPU within float rounding: its scatter-adds (bincount / index_add_ with atomics) sum in
    a varying order, so even two identical calls differ (corrected_masked_fsc on an RTX 5090: 1.5e-8; two refinements
    with the same settings: 3.6e-7 of a map whose peak is 1.6)."""
    if not gpu.is_gpu(gpu.default()):                  # (the device they were computed on; refinements' maps come back
        return torch.equal(a, b)                       # on the host)
    return torch.allclose(a, b, rtol=1e-5, atol=1e-6 * max(1.0, float(b.abs().max())))


def test_large_particle_mask_and_curve_unchanged():
    h1, h2, make, truth = _halves(70.0)
    m0 = make(3.0)
    mk, f, rec = ab.measurable_mask(make, h1, h2, m0, 3.0)
    assert rec is None and mk is m0
    ref = ab.corrected_masked_fsc(h1, h2, m0, note=False)
    assert _same(f, ref)


def test_steep_fsc_of_a_normal_particle_is_not_grown():
    """The negative control: halves sharing one map up to a hard 20 A edge (a refinement's first masked iterations
    from a merged, low-passed start; binned data near Nyquist) and independent beyond it, a 140 A particle. The
    crossing lies one shell past k_r where f_r is high, so the correction 'decides' it - but f_r <= f_m below k_r
    (no noise concentrated on the particle): not grown, mask and curve as before."""
    h1, h2, _, _ = _halves(70.0)
    n, apix, dev = h1.shape[0], BOX_A / h1.shape[0], h1.device
    lp = (kgrid3(n, dev) / (n * apix) <= 1 / 20.0).float()
    fl = lambda x, w: torch.fft.irfftn(torch.fft.rfftn(x) * w, s=x.shape)
    c = fl((h1 + h2) / 2, lp)
    g = torch.Generator().manual_seed(3)
    sd = float(((h1 + h2) / 2).std())
    a1, a2 = (c + fl(torch.randn(h1.shape, generator=g).to(dev) * sd, 1 - lp) for _ in range(2))

    def make(e):
        return auto_mask((a1 + a2) / 2, apix, res_a=20.0, halves=((a1 - a2) / 2, None), k_sigma=5.0, lowpass_a=15.0,
                         extend_a=float(e))
    m0 = make(3.0)
    f0 = ab.corrected_masked_fsc(a1, a2, m0, note=False)
    assert ab._mask_decides(f0, f0.fsc_random, f0.fsc_info, f0.fsc_info["k_r"])   # the old trigger fires here
    assert ab._mask_bias(f0) <= ab.BIAS_MIN
    mk, f, rec = ab.measurable_mask(make, a1, a2, m0, 3.0, first=f0)
    assert mk is m0 and f is f0 and rec is not None and not rec["tried"] and rec["grown_a"] == 0


def test_report_mask_grows_as_the_dynamic_mask():
    """jobs.report_mask (Reconstruct, Sieve, ParticleCurve, Class3D classes, runs ending in the sphere) grows its mask
    by the same rule, so a job at a refinement's poses measures as the refinement did; off with CELERIS_MASK_GROW=0."""
    from celeris import jobs as J
    h1, h2, _, truth = _halves(30.0, 64, 2.0, 6.0)
    apix = BOX_A / 64
    rec = {}
    m = J.report_mask((h1 + h2) / 2, apix, 10.0, h1, h2, 70.0, record=rec, log=lambda *a: None)
    assert rec.get("grown_a", 0) > 0 and rec["grow"]["tried"]
    k = ab._crossing_shell(ab.corrected_masked_fsc(h1, h2, m, note=False))
    assert abs(k - ab._crossing_shell(truth(m))) <= 3


def test_report_mask_off(monkeypatch):
    from celeris import jobs as J
    h1, h2, _, _ = _halves(30.0, 64, 2.0, 6.0)
    rec_on, rec_off = {}, {}
    m_on = J.report_mask((h1 + h2) / 2, BOX_A / 64, 10.0, h1, h2, 70.0, record=rec_on, log=lambda *a: None)
    monkeypatch.setenv("CELERIS_MASK_GROW", "0")
    m_off = J.report_mask((h1 + h2) / 2, BOX_A / 64, 10.0, h1, h2, 70.0, record=rec_off, log=lambda *a: None)
    assert "grow" not in rec_off and rec_on.get("grown_a", 0) > 0
    assert float(m_off.mean()) < float(m_on.mean())


# ------------------------------------------------------------------------------- refine_particles (projected images)

RBOX, RAPIX, RN = 48, 4.0, 600


@pytest.fixture(scope="module")
def refine_setup(tmp_path_factory):
    """A 40-blob particle ~80 A across in a 192 A box (a normal particle: the trigger does not fire), projections with
    noise, poses 3 deg off (as tests/test_refine_report_mask.py)."""
    import mrcfile
    from celeris.session import Session
    dev = gpu.default()
    g = torch.Generator().manual_seed(5)
    rr = np.random.default_rng(3)
    r = torch.arange(RBOX, dtype=torch.float32) - RBOX // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    vol = torch.zeros(RBOX, RBOX, RBOX)
    for _ in range(12):
        cx, cy, cz = rr.uniform(-10, 10, 3)
        s, a = rr.uniform(1.5, 3.0), rr.uniform(0.6, 1.2)
        vol += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    V = ab.Volume(RBOX, dev)
    V.set_real(vol.to(dev))
    rot, psi = torch.rand(RN, generator=g) * 360 - 180, torch.rand(RN, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(RN, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    img = torch.fft.irfft2(V.project(A.to(dev)), s=(RBOX, RBOX), norm="forward")
    img = img / img.std() + 0.45 * torch.randn(img.shape, generator=g).to(dev)
    d = tmp_path_factory.mktemp("smallmask")
    with mrcfile.new(str(d / "particles.mrcs")) as m:
        m.set_data(img.cpu().numpy().astype(np.float32))
        m.voxel_size = RAPIX
    s = Session(str(d / "work"), log=lambda *a: None)
    s.load(str(d / "particles.mrcs"), diameter=120, max_res=10, gpus="0")
    s.clf._wait_loaded(s.clf.N)
    Ap = ab.local_rotations(3.0, 1)
    return s, Ap[torch.randint(len(Ap), (RN,), generator=g)] @ A, vol


def _run(setup, **kw):
    s, A0, vol = setup
    out = ab.refine_particles(s.clf, torch.arange(RN), A0, torch.zeros(RN, 2), [vol], n_iter=2, res_start=10.0,
                              half=torch.arange(RN) % 2, pad=2, solvent_mask="auto", log=lambda *a: None, **kw)
    return out[0][0].cpu(), ab.refine_particles.last_history


def test_refine_large_particle_mask_grow_on_off_identical(refine_setup, monkeypatch):
    calls = []
    real = ab.measurable_mask

    def spy(*a, **k):
        r = real(*a, **k)
        calls.append(r[2])
        return r
    monkeypatch.setattr(ab, "measurable_mask", spy)
    m_on, h_on = _run(refine_setup, mask_grow=True)
    assert calls and all(c is None for c in calls)               # measured, never decided by the correction
    m_off, h_off = _run(refine_setup, mask_grow=False)
    assert _same(m_on, m_off)
    assert _same_records([h.get("mask") for h in h_on], [h.get("mask") for h in h_off])


def test_refine_env_off_restores_the_old_path(refine_setup, monkeypatch):
    calls = []
    monkeypatch.setattr(ab, "measurable_mask", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(AssertionError))
    monkeypatch.setenv("CELERIS_MASK_GROW", "0")
    _run(refine_setup)                                           # mask_grow None: the environment's choice
    assert not calls


def test_refine_grown_extension_reaches_reference_masks(refine_setup, monkeypatch):
    """A growth forced (measurable_mask returns make(extend_a + 6)): the history's mask record carries it and each
    half's reference mask is made with the grown extension too."""
    from celeris import masking as mk
    real_am, seen, state = mk.auto_mask, [], {"after": False}

    def am(*a, **k):
        if state["after"]:
            seen.append(k.get("extend_a"))
        return real_am(*a, **k)
    monkeypatch.setattr(mk, "auto_mask", am)

    def forced(make, h1, h2, mask, extend_a, first=None, **k):
        state["after"] = True
        seen.append("F")
        m = make(extend_a + 6.0)
        f = ab.corrected_masked_fsc(h1, h2, m, note=False)
        return m, f, dict(bias=0.01, tried=True, grown_a=6.0, extend_a=extend_a + 6.0, k_r=1, cross=[None, None],
                          f_r=[None, None], share=[float(mask.mean()), float(m.mean())], fallback=False)
    monkeypatch.setattr(ab, "measurable_mask", forced)
    _, hist = _run(refine_setup, mask_grow=True)
    recs = [h["mask"][0] for h in hist if h.get("mask") and h["mask"][0]]
    assert recs and all(r["grown_a"] == 6.0 and r["extend_a"] == 9.0 for r in recs)
    starts = [i for i, x in enumerate(seen) if x == "F"]
    assert len(starts) == len(recs)
    for i in starts:                    # each growth: the grown mask, then both halves' reference masks, at 9 A
        assert seen[i + 1:i + 4] == [9.0, 9.0, 9.0]
