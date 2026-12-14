# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPick filament_net on tubes packed side by side (`filament_arrays`, tomo_filnet.tracing_rules: DIR_FRAC /
LOBE_SEP / LOBE_ARRAY): ridges of a probability map 0.84, 1.1 and 1.4 widths apart (packed arrays) are each followed
as a filament of their own, with no trace between two tubes; the two unequal walls of ONE hollow tube stay one
filament, also beside a solid tube or another hollow tube; a weak lobe beside a ridge is still a side lobe, and a
weak neighbour 0.85 widths away is kept only in a regular array (a third trace beyond it at the same spacing); a
phase-randomised map scaled to a real network's P gives almost nothing; the checks fail with a broken tracer (seed
level, side-lobe rule); jobs made before settings version 6 keep the old rules. CPU, under a minute."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from filament_sim import dense, line, match  # noqa: E402

from celeris import tomo_filament as tf  # noqa: E402
from celeris import tomo_filnet as tfn  # noqa: E402
from celeris.tomo_filament import filament_picks  # noqa: E402
from celeris.tomo_pick import Tomogram, TomoPickSettings  # noqa: E402

SHAPE, W = (24, 160, 160), 8.0


def _ridges(paths, amps, sigma=0.2, noise=0.03, seed=0):
    """A probability map: Gaussian ridges (sigma x width) of the given peak values along the paths, + noise."""
    P = np.zeros(SHAPE, np.float32)
    for p, a in zip(paths, amps):
        V, d = tfn._near(SHAPE, dense(p)[:, ::-1], 0.8 * W)
        P[V[:, 0], V[:, 1], V[:, 2]] = np.maximum(P[V[:, 0], V[:, 1], V[:, 2]],
                                                  a * np.exp(-0.5 * (d / (sigma * W)) ** 2))
    g = np.random.default_rng(seed)
    return np.clip(P + g.normal(0, noise, SHAPE), 0, 1).astype(np.float32)


def _array(n, spacing):
    return [line((15, 20 + spacing * W * i, 12), (145, 20 + spacing * W * i, 12)) for i in range(n)]


def _trace(P, arrays: bool):
    df, ls, ar = tfn.tracing_rules(arrays)
    return tfn.trace_prob(tfn.prob_field(torch.as_tensor(P), W, dir_frac=df), lobe_sep=ls, lobe_array=ar)


def _found(P, arrays: bool, paths):
    """(paths followed over half their length, recall, precision, traces' offsets across in units of the spacing)."""
    fil = _trace(P, arrays)
    T = Tomogram(torch.zeros(SHAPE), (1.0, 1.0, 1.0))
    cols, _, _ = filament_picks("TS", T, fil, 0.5 * W, threshold=0.15)
    k = np.asarray(cols["keep"], bool)
    xyz = T.to_voxel(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][k])[:, ::-1]
    recall, precision, per = match(xyz, np.asarray(cols["sphere"])[k], paths, 0.3 * W)
    n = sum(1 for x in per if x is not None and x[2] > 0.5)
    return n, recall, precision, fil


@pytest.mark.parametrize("spacing", [0.84, 1.1, 1.4])
def test_packed_array_every_tube_followed(spacing):
    """Ten parallel ridges (peak P 0.5-0.9) 0.84 / 1.1 / 1.4 widths apart: every one followed with the array rules, no
    trace between two of them; the old rules (direction filter at the full width, which reads the array as a sheet)
    lose some (over 8 maps: 6-8 of 10 at 0.84 widths, 5-8 at 1.0-1.1)."""
    paths = _array(10, spacing)
    amps = np.random.default_rng(3).uniform(0.5, 0.9, 10)
    P = _ridges(paths, amps)
    n, recall, precision, fil = _found(P, True, paths)
    assert n == 10 and recall > 0.9 and precision > 0.95, (n, recall, precision)
    for q in fil.traces:                       # no doubled trace between tubes: each trace on a tube's axis
        y = np.median(q[:, 1])
        off = (y - 20) / (spacing * W)
        assert abs(off - round(off)) < 0.25, off
    n_old, _, _, _ = _found(P, False, paths)
    if spacing <= 1.1:                         # (at 1.4 widths these amplitudes are all followed either way)
        assert n_old < 10, n_old


def test_side_lobe_rule_keeps_array_neighbours():
    """A strong ridge (score 0.9) with a weak parallel ridge (0.4) 0.4 widths beside it (a side lobe): dropped with the
    array rules as before. The same weak ridge 0.85 widths away: dropped by the plain rule (within 2 widths, under 0.6 of
    the strong one's score) and, alone, by the array rules too (two unequal walls of one tube). The array rules keep it
    only in a regular array: a third parallel trace on the far side of the weak one (away from the strong one), one
    spacing on (within ARRAY_TOL 25 %), and not so strong that the weak ridge is its side lobe as well - not a third
    trace on the strong one's side, at 1.5 spacings, or with score 0.9 (an alternation of strong and weak ridges: the
    walls of hollow tubes in one orientation)."""
    a = np.array([[x, 70.0, 12.0] for x in np.arange(15, 146, 2.0)])
    off = 0.85
    cases = ((0.4, None, None, False), (off, None, None, False),
             (off, 2 * off, 0.5, True),             # an array: one spacing beyond the weak ridge
             (off, -off, 0.5, False),               # on the strong ridge's side
             (off, 2.5 * off, 0.5, False),          # gap 1.5 spacings: not regular
             (off, 2 * off, 0.9, False))            # strong, weak, strong: the weak one is a lobe of both
    for o, third_at, third_score, kept_new in cases:
        b = a + np.array([0, o * W, 0])
        traces, scores = [a, b], [np.full(len(a), 0.9), np.full(len(b), 0.4)]
        if third_at is not None:
            traces.append(a + np.array([0, third_at * W, 0]))
            scores.append(np.full(len(a), third_score))
        assert 1 not in tf._drop_shadows(traces, scores, W)                       # plain rule: a side lobe either way
        new = tf._drop_shadows(traces, scores, W, tfn.LOBE_SEP, tfn.LOBE_ARRAY)
        assert (1 in new) is kept_new, (o, third_at, third_score, new)


@pytest.mark.parametrize("weak", [0.4, 0.45])
@pytest.mark.parametrize("half", [0.4, 0.5])
def test_one_hollow_tube_stays_one_filament(half, weak):
    """One hollow tube whose P shows its two walls as parallel ridges +-0.4 / 0.5 widths from the axis with unequal
    peaks (0.8 and 0.4 / 0.45, as the missing wedge makes them): one filament with the array rules too, at the
    threshold floor 0.15 - the weaker wall is a side lobe unless a third parallel trace makes it an array. (Walls
    whose median P is above SHADOW_RATIO 0.6 of the stronger one's are two filaments under both rule sets.)"""
    y0 = 80.0
    walls = [line((15, y0 - half * W, 12), (145, y0 - half * W, 12)), line((15, y0 + half * W, 12), (145, y0 + half * W, 12))]
    for seed in range(4):
        P = _ridges(walls, [0.8, weak], sigma=0.15, seed=seed)
        fil = _trace(P, True)
        assert int(np.sum(fil.score >= 0.15)) == 1, (seed, fil.score)


SHAPE2, Y0 = (24, 200, 200), 90.0


def _tubes(specs, seed):
    """A probability map 200 px wide: ridges (path, peak, sigma x width) along x, + noise sd 0.03."""
    P = np.zeros(SHAPE2, np.float32)
    for p, a, s in specs:
        V, d = tfn._near(SHAPE2, dense(p)[:, ::-1], 1.0 * W)
        P[V[:, 0], V[:, 1], V[:, 2]] = np.maximum(P[V[:, 0], V[:, 1], V[:, 2]], a * np.exp(-0.5 * (d / (s * W)) ** 2))
    return np.clip(P + np.random.default_rng(seed).normal(0, 0.03, SHAPE2), 0, 1).astype(np.float32)


def _hollow(yc, weak=0.45, weak_side=+1):
    """One hollow tube: walls +-0.4 widths from its axis yc, peaks 0.8 and `weak` (the weak wall on weak_side)."""
    return [(line((15, yc - weak_side * 0.4 * W, 12), (185, yc - weak_side * 0.4 * W, 12)), 0.8, 0.15),
            (line((15, yc + weak_side * 0.4 * W, 12), (185, yc + weak_side * 0.4 * W, 12)), weak, 0.15)]


def _n_traces(P):
    return int(np.sum(_trace(P, True).score >= 0.15))


def test_hollow_tube_beside_a_solid_tube():
    """A hollow tube (walls 0.8 / 0.45) with a solid tube (peak 0.8) 1.4 widths from its axis on the weak wall's
    side: 2 filaments (the weak wall, between the strong wall and the solid tube at unequal gaps of 0.8 and 1.0
    widths, is no array member). A looser test (any third trace 0.65-1.5 spacings from either) gave 3."""
    solid = (line((15, Y0 + 1.4 * W, 12), (185, Y0 + 1.4 * W, 12)), 0.8, 0.2)
    for seed in range(3):
        assert _n_traces(_tubes(_hollow(Y0) + [solid], seed)) == 2, seed


@pytest.mark.parametrize("gap,weak,max_three", [(1.2, 0.45, 0), (1.6, 0.4, 0), (1.6, 0.45, 3)])
def test_two_hollow_tubes_side_by_side(gap, weak, max_three):
    """Two hollow tubes in the same orientation, axes 1.2 / 1.6 widths apart, over 8 maps: 2 filaments, never more than
    3. At 1.6 widths the four walls are evenly spaced (0.8 widths) and alternate strong / weak: the weak walls are side
    lobes of the strong ones on both sides. With weak walls of 0.45 at 1.6 widths 3 of 8 maps keep the outer weak wall
    (old rules: 2 in 8 of 8): its median P reaches 0.603 of its strong neighbour's, above SHADOW_RATIO 0.6 - the
    classical rule, most likely because the narrower direction filter raises a weak wall's median. Bound: at most 3 of
    8 maps with 3 traces."""
    n = [_n_traces(_tubes(_hollow(Y0, weak) + _hollow(Y0 + gap * W, weak), seed)) for seed in range(8)]
    assert all(k in (2, 3) for k in n) and sum(k == 3 for k in n) <= max_three, n


NULL_MEAN, NULL_SD = 0.025, 0.10   # a trained network's P on 25 tomograms of tubes: mean 0.013-0.032, sd 0.063-0.11


def _null_traces(seed_p=None) -> int:
    """Traces (score >= 0.15) on 4 phase-randomised copies of the arrays map, both rule sets: each copy has the arrays
    map's power spectrum and a real network P's mean and spread (some voxels reach the seed level 0.3, none forms a
    ridge). `seed_p` replaces the tracer's seed level (a broken tracer)."""
    paths = _array(10, 0.84)
    P = _ridges(paths, np.random.default_rng(3).uniform(0.5, 0.9, 10))
    F = np.fft.rfftn(P - P.mean())
    n = 0
    for seed in range(4):
        ph = np.fft.rfftn(np.random.default_rng(seed).normal(size=P.shape))
        Pn = np.fft.irfftn(np.abs(F) * ph / np.maximum(np.abs(ph), 1e-12), s=P.shape)
        Pn = np.clip(NULL_MEAN + (Pn - Pn.mean()) * (NULL_SD / Pn.std()), 0, 1).astype(np.float32)
        for arrays in (True, False):
            df, ls, ar = tfn.tracing_rules(arrays)
            fil = tfn.trace_prob(tfn.prob_field(torch.as_tensor(Pn), W, dir_frac=df),
                                 seed_p=tfn.CAND_SEED_P if seed_p is None else seed_p, lobe_sep=ls, lobe_array=ar)
            n += int(np.sum(fil.score >= 0.15))
    return n


def test_phase_randomised_array_gives_almost_no_filament():
    """Phase-randomised copies of the arrays map scaled to a real network P's statistics: at most a few short traces
    over 4 copies x 2 rule sets (measured 5: 3 + 2 on one copy, scores 0.33). The bound can fail: a tracer seeding at
    its follow level LOW_P 0.15 instead of CAND_SEED_P 0.3 traces 114 there."""
    n = _null_traces()
    assert n <= 8, n
    assert _null_traces(seed_p=tfn.LOW_P) > 4 * 8          # the same bound fails with a broken seed rule


def test_tests_fail_without_the_side_lobe_rule(monkeypatch):
    """The hollow-tube and side-lobe tests above fail when the side-lobe rule is switched off: the weaker wall of one
    hollow tube comes back as a second filament."""
    monkeypatch.setattr(tf, "_drop_shadows", lambda traces, scores, w, *a, **k: list(range(len(traces))))
    y0, half = 80.0, 0.4
    walls = [line((15, y0 - half * W, 12), (145, y0 - half * W, 12)), line((15, y0 + half * W, 12), (145, y0 + half * W, 12))]
    fil = _trace(_ridges(walls, [0.8, 0.45], sigma=0.15, seed=0), True)
    assert int(np.sum(fil.score >= 0.15)) == 2, fil.score


def test_older_jobs_keep_the_old_rules():
    """Settings version 6 added filament_arrays (on); a job's parameters from version 5 read it off."""
    assert TomoPickSettings.VERSION >= 6 and TomoPickSettings().filament_arrays is True
    old = TomoPickSettings.migrate({"mode": "filament_net"}, 5)
    assert old["filament_arrays"] is False
    assert TomoPickSettings.migrate({"mode": "filament_net", "filament_arrays": True}, 6).get("filament_arrays") is True
