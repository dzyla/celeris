# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The landmark solve's determinacy guards on synthetic observations (CPU, seconds): tilt groups that share no
landmark are refused without guide shifts and placed by them with one (never where the solver's gauge leaves them),
the tilt axis never leaves psi0 +- psi_range however the rounds re-centre and is flagged at the edge, and
align_tilt_series decides gold from the tilts nearest 0 deg as the engines do (a blank 0 deg image does not lose the
gold route)."""
import numpy as np
import pytest

from celeris import tomo_align as ta
from celeris.tomo_io import tilt_matrices

TILTS = np.arange(-60, 61, 3.0)                  # 41 tilts
PSI = 85.0


def _tracks(rng, T, n_tracks, length, cut=None, noise=3.0, psi=PSI, tilts=TILTS):
    """Landmarks followed over up to `length` neighbouring tilts each (at least 4); cut = k: every track ends at
    tilt k or starts after it (none spans k | k + 1)."""
    A = tilt_matrices(np.zeros(T), tilts, np.full(T, psi))
    sh = rng.normal(0, 60, (T, 2))
    sh[np.argmin(np.abs(tilts))] = 0
    rows, m = [], 0
    while m < n_tracks:
        a = int(rng.integers(0, T - 3))
        end = min(a + length, T)
        if cut is not None and a <= cut < end - 1:
            end = cut + 1
        if end - a < 4:
            continue
        P = rng.uniform(-1500, 1500, 3) * [1, 1, 0.15]
        for t in range(a, end):
            rows.append([m, t, *(A[t, :2] @ P + sh[t] + rng.normal(0, noise, 2))])
        m += 1
    return np.array(rows), A, sh


def test_tilt_groups_follow_shared_landmarks():
    obs = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [1, 2, 0, 0], [2, 4, 0, 0], [2, 5, 0, 0],
                    [3, 5, 0, 0], [3, 6, 0, 0], [4, 7, 0, 0], [4, 8, 0, 0], [5, 8, 0, 0], [5, 9, 0, 0],
                    [6, 9, 0, 0]], float)
    lab = ta.tilt_groups(obs, 11)
    assert lab[3] == -1 and lab[10] == -1                         # no observations
    assert len({lab[0], lab[1], lab[2]}) == 1 and len({lab[4], lab[5], lab[6]}) == 1
    assert len({lab[7], lab[8], lab[9]}) == 1
    assert lab[0] != lab[4] != lab[7] != lab[0]
    assert set(lab[lab >= 0]) == {0, 1, 2}


def test_unlinked_tilt_groups_refused_without_guide_and_placed_by_it():
    """41 tilts, 120 landmarks followed over 16 tilts, none across tilts 27 | 28 (a solve across them can leave a
    580-790 Å step there at a 3.4 Å residual)."""
    rng = np.random.default_rng(0)
    T = len(TILTS)
    obs, A, sh = _tracks(rng, T, 120, 16, cut=27)
    ref = int(np.argmin(np.abs(TILTS)))
    lab = ta.tilt_groups(obs, T)
    assert lab.max() == 1 and (lab[:28] == 0).all() and (lab[28:] == 1).all()
    with pytest.raises(ValueError, match="share no landmark"):
        ta.bundle_adjust(obs, TILTS, PSI, 120, ref, fit_psi=False)
    guide = sh + rng.normal(0, 5.0, sh.shape)                     # chained / coarse shifts: a few Å off
    sol = ta.bundle_adjust(obs, TILTS, PSI, 120, ref, fit_psi=False, guide=guide)
    _, diff = ta.gauge_difference(A, sol.shifts, sh)
    e = np.hypot(diff[:, 0], diff[:, 1])
    step = np.hypot(*(diff[28] - diff[27]))
    assert step < 10.0 and e.max() < 10.0
    assert len(sol.joined) == 1 and sol.joined[0]["tilts"] == list(range(28, T))
    q = ta.adjustment_quality(obs, sol.used, T)
    assert q["tilts_unlinked"] == T - 28 and q["tilts_unlinked"] > T / 4     # (the job's gate refuses this one)
    keep = ta.in_main_group(obs, T)
    assert keep.sum() and set(obs[keep, 1].astype(int)) == set(range(28))
    thin = np.concatenate([obs[obs[:, 1] < 28], obs[obs[:, 1] == 40][:2]])      # tilt 40 thin and unlinked
    q2 = ta.adjustment_quality(thin, np.ones(len(thin), bool), T)
    assert q2["tilts_thin"] + q2["tilts_unlinked"] + q2["tilts_missing"] == T - 28      # (each tilt counted once)
    # the residual is the same as without the join (the move is the gauge of the unlinked group)
    sol0 = ta.bundle_adjust(obs, TILTS, PSI, 120, ref, fit_psi=False, guide=np.zeros_like(sh))
    assert np.allclose(sol.resid[sol.used], sol0.resid[sol0.used], atol=1e-6)
    # a linked series is untouched by a guide
    obs2, A2, sh2 = _tracks(np.random.default_rng(1), T, 120, 16)
    a = ta.bundle_adjust(obs2, TILTS, PSI, 120, ref, fit_psi=False)
    b = ta.bundle_adjust(obs2, TILTS, PSI, 120, ref, fit_psi=False, guide=sh2 + 500.0)
    assert np.allclose(a.shifts, b.shifts) and not b.joined
    assert ta.adjustment_quality(obs2, b.used, T)["tilts_unlinked"] == 0


def test_psi_stays_inside_its_range_and_is_flagged_at_the_edge():
    """psi0 85, range 5: a true axis at 94 / 97 used to come back at 92.67 (the rounds re-centred past the range)."""
    T = len(TILTS)
    ref = int(np.argmin(np.abs(TILTS)))
    for truth in (94.0, 97.0):
        obs, A, sh = _tracks(np.random.default_rng(2), T, 80, 41, psi=truth, noise=1.0)
        sol = ta.bundle_adjust(obs, TILTS, 85.0, 80, ref, psi_range=5.0)
        assert sol.psi <= 90.0 + 1e-9 and sol.at_limit
        # a later adjustment around that psi keeps the first one's bounds, per-tilt angles too
        sol2 = ta.bundle_adjust(obs, TILTS, sol.psi, 80, ref, 1.0, psi_bounds=sol.psi_bounds)
        assert sol2.psi <= 90.0 + 1e-9 and sol2.at_limit
        sol3 = ta.bundle_adjust(obs, TILTS, sol.psi, 80, ref, 1.0, psi_bounds=sol.psi_bounds, angle_sigma_deg=0.25)
        assert sol3.psi <= 90.0 + 1e-9 and sol3.at_limit and abs(float(np.mean(sol3.dpsi))) < 1e-9
    obs, A, sh = _tracks(np.random.default_rng(3), T, 80, 41, psi=87.3, noise=1.0)
    sol = ta.bundle_adjust(obs, TILTS, 85.0, 80, ref, psi_range=5.0)
    assert abs(sol.psi - 87.3) < 0.1 and not sol.at_limit


def test_gold_decided_on_the_tilts_nearest_zero(monkeypatch):
    """A blank 0 deg image of a gold series: align_tilt_series keeps the gold route (two of the three tilts nearest
    0 deg show beads), as tomo_engines.beads_on_series decides; with beads on one tilt only it aligns without them."""
    T = len(TILTS)
    ims = [np.ones((64, 64), np.float32) for _ in range(T)]
    zero = int(np.argmin(np.abs(TILTS)))
    ims[zero] = np.zeros((64, 64), np.float32)

    def evidence(img, apix_img, fiducial_nm=10.0, apix=8.0, device=None):
        blank = not np.asarray(img).any()
        return dict(n_strong=0 if blank else 30, ncc=0.0 if blank else 0.9)
    seen = {}

    def route(images, apix_img, tilt_deg, psi0, s, dev, t0, log, angle_sigma_deg, coarse):
        seen["fiducial_nm"] = s.fiducial_nm
        n = len(tilt_deg)
        return ta.AlignResult(psi0, np.zeros((n, 2)), np.zeros((0, 3)), np.zeros((0, 5)), np.zeros(0),
                              np.zeros(0, bool), np.zeros(n), np.zeros((n, 2)), {}, np.full(n, psi0),
                              np.asarray(tilt_deg, float))
    monkeypatch.setattr(ta, "bead_evidence", evidence)
    monkeypatch.setattr(ta, "_align_by_landmarks", route)
    s = ta.TomoAlignSettings(apix=10.0, fiducial_nm=10.0, find_beads=True, axis_search=False)
    r = ta.align_tilt_series(ims, 10.0, TILTS, PSI, s, device="cpu")
    assert seen["fiducial_nm"] == 10.0 and r.info["method"] == "fiducials" and r.info["beads"]["used"]
    assert len(r.info["beads"]["tilts"]) >= 2
    near = np.argsort(np.abs(TILTS), kind="stable")[:3]
    for k in near[1:]:                                            # beads on none of the three: no gold
        ims[int(k)] = np.zeros((64, 64), np.float32)
    s2 = ta.TomoAlignSettings(apix=10.0, fiducial_nm=10.0, find_beads=True, axis_search=False,
                              patch_method="landmarks")
    r2 = ta.align_tilt_series(ims, 10.0, TILTS, PSI, s2, device="cpu")
    assert seen["fiducial_nm"] == 0.0 and not r2.info["beads"]["used"]
    # gold found but not followed (the tracker seeds on the blank 0 deg tilt): aligned as without gold
    ims[int(near[1])] = np.ones((64, 64), np.float32)
    ims[int(near[2])] = np.ones((64, 64), np.float32)
    calls = []

    def fails_on_gold(images, apix_img, tilt_deg, psi0, s, *a):
        calls.append(s.fiducial_nm)
        if s.fiducial_nm > 0:
            raise ValueError("tilt-series alignment failed: 0 landmarks left after tracking")
        return route(images, apix_img, tilt_deg, psi0, s, *a)
    monkeypatch.setattr(ta, "_align_by_landmarks", fails_on_gold)
    r3 = ta.align_tilt_series(ims, 10.0, TILTS, PSI, s2, device="cpu")
    assert calls == [10.0, 0.0] and r3.info["method"] == "patches" and not r3.info["beads"]["used"]
    assert "tracking_failed" in r3.info["beads"]
