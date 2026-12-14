# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's shrinkage of per-particle defocus offsets toward the micrograph plane (CPU, instant)."""
import numpy as np

from celeris.ctfrefine import _shrink


def _sim(tau, n=50000, seed=0):
    """Offsets about the plane: real ones (sd tau) plus each particle's measurement noise; the two half-band
    estimates carry twice the noise variance each, the full band their average."""
    rng = np.random.default_rng(seed)
    true = rng.normal(0, tau, n) if tau else np.zeros(n)
    sig = rng.uniform(15, 200, n)
    na, nb = rng.normal(0, np.sqrt(2) * sig), rng.normal(0, np.sqrt(2) * sig)
    curv = 7.0 / sig ** 2                             # the score peak's sharpness: any scale
    return true, true + (na + nb) / 2, na - nb, curv


def test_shrink_recovers_spread_and_beats_plane_and_raw():
    true, delta, gap, curv = _sim(50)
    out, info = _shrink(delta, np.zeros(len(true)), curv, np.zeros(len(true), bool), gap)
    assert 40 < info["tau_a"] < 60, info
    err = lambda v: float(np.sqrt(np.mean((v - true) ** 2)))
    assert err(out) < err(np.zeros(len(true))) and err(out) < err(delta)


def test_shrink_to_the_plane_when_offsets_are_noise():
    true, delta, gap, curv = _sim(0)
    out, info = _shrink(delta, np.zeros(len(true)), curv, np.zeros(len(true), bool), gap)
    assert info["tau_a"] < 25 and float(np.sqrt(np.mean(out ** 2))) < 10, info     # (a small bias at 0: 15 A)


def test_shrink_keeps_offsets_measured_well():
    """Real spread much larger than the noise (beta-gal-like heights in the ice): the offsets mostly stay."""
    true, delta, gap, curv = _sim(150)
    out, info = _shrink(delta, np.zeros(len(true)), curv, np.zeros(len(true), bool), gap)
    assert info["weight_median"] > 0.6, info


def test_optics_headline_numbers():
    """The optics fit's numbers reach the summary's top level (the job page shows those): the largest beam tilt over
    the exposure groups, the magnification anisotropy, the Cs error, whether the images were corrected."""
    from celeris.ctfrefine import optics_numbers
    o = dict(beam_tilt_mrad=[[0.03779, -0.00823], [0.3, 0.4]], anisotropy_pct=0.1526, cs_delta_mm=0.3919,
             corrected=False, applied_gain_pct=0.0118)
    n = optics_numbers(o)
    assert n == dict(optics_corrected=False, optics_fit_gain_pct=0.0118, beam_tilt_mrad=0.5, beam_tilt_groups=2,
                     mag_anisotropy_pct=0.153, cs_error_mm=0.392)     # (groups: the page says "of 2 groups")
    assert optics_numbers({}) == dict(optics_corrected=False, optics_fit_gain_pct=None)


def test_non_finite_offsets_left_to_the_plane():
    """Particles from a damaged movie (frames with NaN) gave NaN offsets and the per-micrograph plane fit's SVD failed
    (LinAlgError: the whole job): they are marked untrusted and the plane is fitted to the rest."""
    from celeris.ctfrefine import _finite, _plane_fit
    rng = np.random.default_rng(1)
    n = 200
    xy = rng.uniform(-1, 1, (n, 2))
    delta = 300.0 + 100.0 * xy[:, 0] - 50.0 * xy[:, 1] + rng.normal(0, 5, n)
    delta[:7] = np.nan
    cc0, cc1, curv = rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.uniform(0.1, 1, n)
    cc1[7] = np.inf
    gap = rng.normal(0, 10, n)
    at_edge = np.zeros(n, bool)
    d, c0, c1, cu, g, edge, bad = _finite(delta, cc0, cc1, curv, gap, at_edge)
    assert bad.sum() == 8 and edge[:8].all() and not edge[8:].any()
    assert all(np.isfinite(a).all() for a in (d, c0, c1, cu, g))
    sel = np.flatnonzero(~edge)
    coef, _ = _plane_fit(xy[sel], d[sel])
    assert np.allclose(coef, [300, 100, -50], atol=3)
    same = _finite(d, c0, c1, cu, None, edge)
    assert not same[-1].any() and same[4] is None


def test_particles_without_a_position_left_out_of_the_planes():
    """Particles whose micrograph row was dropped (Project.forget of a movie made again while an extraction still held
    them) have NaN coordinates: the plane fit's lstsq failed on them (LinAlgError) and with it the job. They are left
    out of the fit, take the plane's offset, and are counted."""
    from celeris.ctfrefine import _micrograph_planes
    rng = np.random.default_rng(2)
    n = 120
    ctr = rng.uniform(0, 4000, (n, 2))
    mov = np.repeat([3, 5], n // 2)
    delta = np.where(mov == 3, 200.0, -100.0) + 0.05 * (ctr[:, 0] - 2000) + rng.normal(0, 2, n)
    ctr[[1, 2, 70]] = np.nan
    at_edge = np.zeros(n, bool)
    at_edge[10] = True
    plane, per, lost = _micrograph_planes(ctr, mov, delta, at_edge)
    assert lost == 3 and np.isfinite(plane).all() and len(per) == 2
    assert per[0]["n"] == n // 2 - 3 and per[1]["n"] == n // 2 - 1
    ok = np.isfinite(ctr).all(1)
    assert np.abs(plane[ok] - delta[ok]).max() < 10
    assert abs(per[0]["tilt_a_per_um"][0] - 500) < 20                  # 0.05 A / A over 1e4 A units
    few = _micrograph_planes(ctr[:6], mov[:6], delta[:6], at_edge[:6])[0]   # < 8 particles: the positioned ones' median
    assert np.allclose(few, np.median(delta[:6][ok[:6]]))


def test_even_orders_above_six_are_refused_only_where_they_would_be_applied(tmp_path):
    """check_ctf_refine took any even order >= 4 and the fit used it, but the CTF every later job reads
    (engine.quartic_phase) has the u^4 and u^6 terms only: an 8th-order fit was scored and accepted, then dropped
    when applied. Refused where even terms are applied (an even family fitted, optics_images on_the_fly) - at make
    and when a job queued before runs; a fit only reported (no even family, or stacks) keeps any even order."""
    import pytest
    from celeris.ctfrefine import CtfRefineSettings, check_ctf_refine, run_ctf_refine
    from celeris.project import Project
    check_ctf_refine(CtfRefineSettings(even_zernike=6, fit_spherical=True))
    check_ctf_refine(CtfRefineSettings(even_zernike=8))                                  # reported only
    check_ctf_refine(CtfRefineSettings(even_zernike=8, fit_astig4=True, optics_images="stacks"))
    with pytest.raises(ValueError, match="even_zernike 8"):
        check_ctf_refine(CtfRefineSettings(even_zernike=8, fit_spherical=True))
    with pytest.raises(ValueError, match="even_zernike 5"):
        check_ctf_refine(CtfRefineSettings(even_zernike=5))
    prj = Project(str(tmp_path / "p"))
    job = prj.new_job("CtfRefine", dict(refine=1, particles=1, even_zernike=8, fit_tetrafoil=True), [], "queued")
    with pytest.raises(ValueError, match="even_zernike 8"):
        run_ctf_refine(prj, job.id, log=lambda *a: None)


def test_small_micrograph_plane_leaves_out_untrusted_offsets():
    """With fewer than 8 trusted particles a micrograph's plane was the median of ALL its offsets, search-edge and
    damaged-image ones (offset 0, marked at the edge) among them: 7 offsets of +100 A and 8 rejected zeros gave a
    plane of 0. The median is of the trusted offsets; none trusted: 0 (no change)."""
    import numpy as np
    from celeris.ctfrefine import _micrograph_planes
    n = 15
    ctr = np.random.default_rng(0).uniform(0, 4000, (n, 2))
    delta = np.r_[np.full(7, 100.0), np.zeros(8)]
    edge = np.r_[np.zeros(7, bool), np.ones(8, bool)]
    plane, _, _ = _micrograph_planes(ctr, np.zeros(n, int), delta, edge)
    assert np.allclose(plane, 100.0)
    plane, _, _ = _micrograph_planes(ctr, np.zeros(n, int), np.full(n, 500.0), np.ones(n, bool))
    assert np.allclose(plane, 0.0)
    # particles without a position are left out of the fit, and so of the median: one positioned at +100 A, seven
    # positionless at -100 A, none at the search edge (the median was -100); none positioned: no change
    c2 = ctr[:8].copy()
    c2[1:] = np.nan
    plane, _, _ = _micrograph_planes(c2, np.zeros(8, int), np.r_[100.0, np.full(7, -100.0)], np.zeros(8, bool))
    assert np.allclose(plane, 100.0)
    c2[0] = np.nan
    plane, _, _ = _micrograph_planes(c2, np.zeros(8, int), np.full(8, -100.0), np.zeros(8, bool))
    assert np.allclose(plane, 0.0)
