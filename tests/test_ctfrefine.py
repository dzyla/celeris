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


def test_grouped_passes_equal_the_per_movie_scans():
    """The per-micrograph work of CtfRefine / SubParticles in one sorted pass (jobs_sources.rows_by / lookup) gives
    what the scan of every particle per micrograph and the dict lookup per row gave (kept here as the oracles): the
    same rows in the same order, the same values, micrographs without particles and unknown movies included."""
    from celeris.ctfrefine import _micrograph_planes, _movie_groups
    from celeris.jobs_sources import lookup, rows_by
    from celeris.subparticles import _parent_groups
    rng = np.random.default_rng(5)
    for n, nm in ((0, 3), (1, 1), (400, 1), (3000, 37), (3000, 900)):
        mov = rng.integers(10, 10 + nm, n).astype(np.int64) * 7
        # rows of each movie
        u, rows = rows_by(mov)
        assert np.array_equal(u, np.unique(mov)) and len(rows) == len(u)
        for m, r in zip(u, rows):
            assert np.array_equal(r, np.flatnonzero(mov == m))
        # an exposure group per movie: its first particle's
        groups = rng.integers(0, 5, n)
        assert [int(g) for g in _movie_groups(groups, mov)] == [int(groups[np.flatnonzero(mov == m)[0]]) for m in np.unique(mov)]
        # a value per table row from a per-movie dict, with a default for movies it does not hold
        tab_movie = np.r_[mov, rng.integers(0, 10 + nm, 50) * 7 + rng.integers(0, 2, 50)].astype(np.int32)
        umov = np.unique(mov)
        mi = {int(m): k for k, m in enumerate(umov)}
        assert np.array_equal(lookup(umov, np.arange(len(umov), dtype=np.int64), tab_movie, -1),
                              np.array([mi.get(int(m), -1) for m in tab_movie], np.int64))
        mg = dict(zip(umov.tolist(), [int(g) for g in _movie_groups(groups, mov)]))
        og = lookup(umov, np.asarray(_movie_groups(groups, mov), np.int64), tab_movie, 0).astype(np.int16)
        assert np.array_equal(og, np.array([mg.get(int(m), 0) for m in tab_movie], np.int16)) and og.dtype == np.int16
        # SubParticles: the parents of each micrograph with a sub-particle, in stack order
        slices = rng.permutation(n)
        ri = rng.integers(0, n, n // 3) if n else np.zeros(0, np.int64)
        order = np.lexsort((slices, mov))
        old = [order[mov[order] == m] for m in np.unique(mov)]
        old = [g for g in old if np.isin(g, ri).any()]
        new = _parent_groups(mov, slices, ri)
        assert len(new) == len(old) and all(np.array_equal(a, b) for a, b in zip(new, old))
        # the per-micrograph planes
        if n:
            ctr = rng.uniform(0, 4000, (n, 2))
            ctr[rng.random(n) < 0.05] = np.nan
            delta, edge = rng.normal(0, 200, n), rng.random(n) < 0.1
            plane, per, lost = _micrograph_planes(ctr, mov, delta, edge)
            p0, per0, lost0 = _planes_by_scan(ctr, mov, delta, edge)
            assert np.array_equal(plane, p0) and per == per0 and lost == lost0


def _planes_by_scan(ctr, mov, delta, at_edge):
    """ctfrefine._micrograph_planes as it was: a scan of every particle per micrograph."""
    from celeris.ctfrefine import _plane_fit
    fin = np.isfinite(ctr).all(1)
    plane = np.zeros_like(delta)
    per = []
    for m in np.unique(mov):
        on = mov == m
        sel = np.flatnonzero(on & ~at_edge & fin)
        if len(sel) >= 8:
            c0 = ctr[sel].mean(0)
            coef, pred = _plane_fit((ctr[sel] - c0) / 1e4, delta[sel])
            pm = coef[0] + ((ctr[on] - c0) / 1e4) @ coef[1:]
            plane[on] = np.where(np.isfinite(pm), pm, coef[0])
            r = delta[sel] - pred
            per.append(dict(movie=int(m), n=int(len(sel)), median_a=float(np.median(delta[sel])),
                            tilt_a_per_um=[float(coef[1]), float(coef[2])],
                            scatter_a=float(1.4826 * np.median(np.abs(r - np.median(r))))))
        else:
            ok = on & ~at_edge & fin
            plane[on] = np.median(delta[ok]) if ok.any() else 0.0
    return plane, per, int((~fin).sum())


def test_coarse_band_guard_refuses_optics_fitted_far_coarser_than_they_act():
    """Optics fitted in a band that ends far coarser than where they act are reported, not applied
    (ctfrefine.coarse_band): a start whose map reached 12.9 A fitted a large odd phase in 20-12.9 A, passed its
    held-out test and destroyed the map. The rule: (res_hi / OPTICS_ACT_A)^order <= OPTICS_MAX_GROWTH for each family
    that would be applied - coma / trefoil (order 3) to 9 A, the magnification (order 2) to 15.5 A, odd_zernike 5 and
    the even families (order 4 / 6) finer."""
    from celeris.ctfrefine import CtfRefineSettings, coarse_band, coarse_band_text
    s = CtfRefineSettings()
    odd = s.odd_families()
    assert coarse_band(3.1, s, odd, [], True) is None                     # a high-resolution map
    assert coarse_band(9.0, s, odd, [], True) is None                     # the limit for order 3: (9 / 3)^3 = 27
    g = coarse_band(12.9, s, odd, [], True)
    assert g is not None and g["refused"] == ["tilt", "trefoil"]          # (12.9 / 3)^3 = 79.5; mag (^2) 18.5 passes
    assert g["growth"]["tilt"] == 79.5 and g["band_end_needed_a"]["tilt"] == 9.0
    txt = coarse_band_text(g)
    assert "12.9 A" in txt and "not corrected" in txt and "9 A" in txt
    assert coarse_band(12.9, s, [], [], True) is None                     # magnification alone
    assert coarse_band(16.0, s, [], [], True)["refused"] == ["mag"]
    assert coarse_band(12.9, s, [], [], False) is None                    # nothing applied (defocus only)
    s5 = CtfRefineSettings(odd_zernike=5)                                 # order 5: to 3 x 27^(1/5) = 5.8 A
    assert coarse_band(5.5, s5, odd, [], False) is None and coarse_band(6.0, s5, odd, [], False) is not None
    assert coarse_band(7.0, s, odd, ["spherical"], False)["refused"] == ["spherical"]     # order 4: to 6.8 A
    assert coarse_band(7.0, s, odd, [], False) is None                    # even families not applied: not judged
    assert coarse_band(6.0, s, odd, ["spherical"], False) is None and \
        coarse_band(6.0, s, odd, ["spherical"], False, even_n=6)["refused"] == ["spherical"]    # an inherited 6th order
    g = coarse_band(16.0, s, [], [], True)                                # the band end it names passes (rounded down)
    assert g["band_end_needed_a"]["mag"] == 15.5 and coarse_band(15.5, s, [], [], True) is None


def test_bfactor_per_micrograph_is_the_default():
    """CtfRefine fits a B-factor and scale per micrograph by default (each applied behind its held-out test), with the
    images in the box-edge window (image_window auto); the 'Defocus only (fast)' preset turns it off. Fixed poses
    against the earlier default: synC truth FSC 4-3 A 0.518 -> 0.593, b1 0.6331 -> 0.6343, held-out H5 0.5200 ->
    0.5296 (records/benchmarks/ctfrefine-vs-others.md)."""
    from celeris import jobpresets as jp
    from celeris.ctfrefine import CtfRefineSettings, image_window, local_asked
    s = CtfRefineSettings()
    assert s.bfactor == "micrograph" and local_asked(s) and image_window(s)
    fast = CtfRefineSettings(**jp.get("CtfRefine", "Defocus only (fast)")["values"])
    assert fast.bfactor == "off" and not local_asked(fast) and not image_window(fast)


def test_recentred_images_keep_the_particle_window_on_auto():
    """A re-centring Subtract's images (box cut to the region) are read in the particle mask on image_window auto,
    with the local terms on: in the box-edge window every per-particle defocus search of the simulated two-domain
    case ended at the search edge (tests/test_subtract.py test_ctf_refine_of_recentred_images_projects_the_region:
    100 % against 26 %). image_window box still reads the box."""
    from celeris.ctfrefine import CtfRefineSettings, image_window
    s = CtfRefineSettings()
    assert image_window(s) and not image_window(s, recentred=True)
    assert image_window(CtfRefineSettings(image_window="box"), recentred=True)
    assert not image_window(CtfRefineSettings(image_window="particle"))
