# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picks on ice crystals, edges and carbon (celeris/junkpicks.py): what the region map says under a pick, the dark body
inside a rim, carbon beyond a hole edge and the two cases that look like it (a slope in the ice, a tear). CPU."""
import numpy as np
import pytest
import torch

from celeris import junknet as jn
from celeris import junkpicks as jp
from celeris import regions as rg
from celeris.junknet import JunkMap


def _map(n=60, **cls):
    """A region map of ice (17 A/px) with the given class probabilities: name -> [(slice, slice, p)]."""
    p = np.zeros((5, n, n), np.float32)
    for k, boxes in cls.items():
        for y, x, v in boxes:
            p[rg.CLASSES.index(k), y, x] = v
    p[0] = 1 - p[1:].sum(0)
    return rg.RegionMap(torch.as_tensor(p), 17.0, 17.0, (n * 17.0, n * 17.0), torch.zeros(n, n))


def _junk(n=60, *boxes):
    p = torch.zeros(n, n)
    for y, x, v in boxes:
        p[y, x] = v
    return JunkMap(p, 17.0, 17.0)


def test_junk_codes_name_the_region_and_a_map_of_junk_is_not_believed():
    s = slice
    rm = _map(contamination=[(s(5, 10), s(5, 10), 0.4)], edge=[(s(20, 23), s(0, 60), 0.9)], thick=[(s(30, 35), s(5, 10), 0.9)])
    jm = _junk(60, (s(5, 10), s(5, 10), 0.5), (s(20, 23), s(0, 60), 0.9), (s(40, 45), s(5, 10), 0.3))
    xy = (np.array([[7, 7], [7, 21], [7, 32], [7, 42], [50, 50]]) + 0.5) * 17.0         # x, y in map pixels
    assert jp.junk_codes(jm, rm, xy).tolist() == [1, 2, 0, 0, 0]      # ("thick" alone, and P(junk) below JUNK: kept)
    assert not jp.junk_codes(_junk(60, (s(0, 60), s(0, 50), 0.95)), rm, xy).any()


def test_junk_network_runs_on_any_size_and_keeps_the_positions():
    """The shipped weights load; the map covers the micrograph without the mirrored border; a dark blob is found where
    it is, on a micrograph with and without a mean, and broken values do not spread."""
    rng = np.random.default_rng(0)
    img = rng.normal(100, 4, (1000, 1400)).astype(np.float32)
    yy, xx = np.mgrid[:1000, :1400]
    img[(yy - 300) ** 2 + (xx - 900) ** 2 < 60 ** 2] -= 45                             # 4.25 A/px: 510 A across
    for m in (torch.as_tensor(img), torch.as_tensor(img - img.mean())):
        jm = jn.junk_prob(m, 4.25)
        assert jm.prob.shape == (250, 350) and abs(jm.apix_y - 17) < 0.1 and abs(jm.apix_x - 17) < 0.1
        assert jm.prob[jm.index([[900 * 4.25, 300 * 4.25]])].item() > jp.JUNK
        assert (jm.prob > jp.JUNK).float().mean() < 0.03
    small = jn.junk_prob(torch.as_tensor(img[:130, :170]), 4.25)
    assert torch.isfinite(small.prob).all() and small.prob.shape == (32, 42)
    img[0, :50] = 1e30
    assert torch.isfinite(jn.junk_prob(torch.as_tensor(img), 4.25).prob).all()


def _micrograph(level, n=400):
    rng = np.random.default_rng(0)
    img = rng.normal(100, 3, (n, n)).astype(np.float32)
    img[:, :150] *= level
    return torch.as_tensor(img)


def test_carbon_is_dark_and_its_hole_has_picks():
    xy = np.stack(np.meshgrid(np.arange(20, 780, 40.0), np.arange(20, 780, 40.0)), -1).reshape(-1, 2)
    on = xy[:, 0] < 260                                         # (2 A/px: carbon up to 300 A)
    picked = np.ones(len(xy), bool)
    ice = _map(47)
    c = jp.carbon_at(ice, _micrograph(0.85), 2.0, xy, picked, 40.0)
    assert c[on].all() and not c[xy[:, 0] > 380].any()
    assert not jp.carbon_at(ice, _micrograph(0.975), 2.0, xy, picked, 40.0).any()          # ice a little thicker there
    assert not jp.carbon_at(ice, _micrograph(0.85), 2.0, xy, on, 40.0).any()               # nothing on the bright side: a tear
    m = _micrograph(0.85)
    assert not jp.carbon_at(ice, m - m.mean(), 2.0, xy, picked, 40.0).any()                # no level to compare
    film = _map(47, film=[(slice(None), slice(18, 47), 0.9)])                         # a support film beside good ice
    assert not jp.carbon_at(film, _micrograph(0.85), 2.0, xy, picked, 40.0).any()
    both = _map(47, film=[(slice(None), slice(None), 0.9)])                  # the map calls all of it film: no better ice
    assert jp.carbon_at(both, _micrograph(0.85), 2.0, xy, picked, 40.0)[on].all()


def test_region_column_is_zero_on_junk():
    s = slice
    rm, jm = _map(contamination=[(s(5, 10), s(5, 10), 0.9)]), _junk(60, (s(5, 10), s(5, 10), 0.9))
    xy = np.array([[7.5 * 17, 7.5 * 17], [40 * 17.0, 40 * 17.0]])
    mic = torch.as_tensor(np.random.default_rng(0).normal(100, 3, (510, 510)).astype(np.float32))
    v = jp.region_column(rm, mic, 2.0, xy, np.ones(2), np.ones(2, bool), 200.0, jm=jm)
    assert v[0] == 0 and v[1] > 0.9 and v.dtype == np.float32
    assert rm.ice_margin(xy, 100.0)[0] > 0.9                    # (what the limit saw before: ice beside the crystal)
    back = rg.from_compact(rm.compact(full=True), "cpu")        # MotionCtf's stored map: the same answer
    assert jp.region_column(back, mic, 2.0, xy, np.ones(2), np.ones(2, bool), 200.0, jm=jm)[0] == 0
    assert len(jp.region_column(rm, mic, 2.0, np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool), 200.0)) == 0


def test_a_map_that_takes_the_best_picks_for_junk_is_not_used():
    """High-contrast particles read as small crystals: the rule stays off when the best-scoring picks are the ones it
    would remove, and works when the junk is the minority or scores low."""
    n = 40
    picked, score = np.ones(n, bool), np.linspace(1, 0, n)
    assert jp.particles_as_junk(np.arange(n) < 8, score, picked)                  # 8 of the best 10
    assert not jp.particles_as_junk(np.arange(n) >= 20, score, picked)            # half of all, none of the best
    assert not jp.particles_as_junk(np.arange(n) < 5, score, picked)              # half of the best: not more than half
    assert not jp.particles_as_junk(np.ones(5, bool), np.ones(5), np.ones(5, bool))       # too few to tell
    assert not jp.particles_as_junk(np.arange(n) < 8, score, np.arange(n) >= 8)   # candidates that are no picks
    s = slice
    rm = _map(contamination=[(s(5, 10), s(5, 10), 0.9)])
    mic = torch.as_tensor(np.random.default_rng(0).normal(100, 3, (510, 510)).astype(np.float32))
    xy = np.array([[7.5 * 17, 7.5 * 17]] * 8 + [[40 * 17.0, 40 * 17.0]] * 12)
    on = np.arange(20) < 8
    jm = _junk(60, (s(5, 10), s(5, 10), 0.9))
    assert (jp.junk_reason(rm, mic, 2.0, xy, np.where(on, 0.1, 1.0), np.ones(20, bool), 200.0, jm=jm) == np.where(on, 1, 0)).all()
    assert not jp.junk_reason(rm, mic, 2.0, xy, np.where(on, 1.0, 0.1), np.ones(20, bool), 200.0, jm=jm).any()


def test_picks_on_carbon_can_be_kept():
    """pick_on_carbon: a sample that adsorbs to the film keeps its picks there; a crystal that both networks see still
    goes."""
    s = slice
    xy = np.stack(np.meshgrid(np.arange(20, 780, 40.0), np.arange(20, 780, 40.0)), -1).reshape(-1, 2)
    mic, ones, score = _micrograph(0.85), np.ones(len(xy), bool), np.linspace(0, 1, len(xy))
    jm = JunkMap(torch.zeros(47, 47), 17.0, 17.0)
    jm.prob[:, :15], jm.prob[20:24, 30:34] = 0.9, 0.9                                  # the film, and a spot in the hole
    rm = _map(47, contamination=[(s(4, 8), s(4, 8), 0.9)])
    col, row = (xy / 17).astype(int).T
    crystal = (row >= 4) & (row < 8) & (col >= 4) & (col < 8)
    spot = (row >= 20) & (row < 24) & (col >= 30) & (col < 34)
    off = jp.junk_reason(rm, mic, 2.0, xy, score, ones, 40.0, jm=jm) > 0
    on = jp.junk_reason(rm, mic, 2.0, xy, score, ones, 40.0, jm=jm, on_carbon=True) > 0
    assert off[col < 15].all() and off[spot].all()
    inside = (row > 4) & (row < 7) & (col > 4) & (col < 7)                             # (the map is read between pixels)
    assert on[inside].all() and not on[spot].any() and not on[(col < 14) & ~crystal & (row != 3) & (row != 8) & (col != 3) & (col != 8)].any()


def _specks(seed=0):
    """A micrograph (2 A/px, 2,400 A) of 144 dark particles of 150 A, contrast 0.8 - 1.2, four of them specks of 4x."""
    rng = np.random.default_rng(seed)
    n, apix, d = 1200, 2.0, 150.0
    xy = np.stack(np.meshgrid(np.arange(100, 2400, 200.0), np.arange(100, 2400, 200.0)), -1).reshape(-1, 2)
    amp = rng.uniform(0.8, 1.2, len(xy))
    speck = np.zeros(len(xy), bool)
    speck[rng.choice(len(xy), 4, replace=False)] = True
    amp[speck] = 4.0
    yy, xx = np.mgrid[0:n, 0:n] * apix
    img = rng.normal(0, 1, (n, n)).astype(np.float32)
    for (x, y), a in zip(xy, amp):
        img -= (a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (d / 4) ** 2))).astype(np.float32)
    return torch.as_tensor(img), apix, d, xy, speck


def test_dark_specks_go_when_the_network_has_a_doubt():
    """A pick much darker than the micrograph's other picks, where P(junk) is above SPECK_P but below JUNK, is a speck;
    darkness alone (P(junk) low) or a doubt alone (ordinary contrast) removes nothing; light particles: the sign turns."""
    mic, apix, d, xy, speck = _specks()
    rm, ones, score = _map(142), np.ones(len(xy), bool), np.linspace(1, 0, len(xy))
    z = jp.speck_z(mic, apix, xy, ones, d)
    assert z[speck].min() > 10 and np.abs(np.median(z[~speck])) < 0.5 and z[~speck].max() < jp.SPECK_Z
    doubt = JunkMap(torch.full((142, 142), 0.35), 17.0, 17.0)
    why = jp.junk_reason(rm, mic, apix, xy, score, ones, d, jm=doubt)
    assert (why == np.where(speck, 1, 0)).all()
    sure = JunkMap(torch.full((142, 142), 0.1), 17.0, 17.0)
    assert not jp.junk_reason(rm, mic, apix, xy, score, ones, d, jm=sure).any()
    assert (jp.speck_z(-mic, apix, xy, ones, d, dark=False) == z).all()
    assert not jp.speck_z(mic, apix, xy, np.arange(len(xy)) < 5, d).any()          # too few picks to tell


def test_pick_on_carbon_keeps_the_region_column_of_a_pick_on_the_film():
    """pick_on_carbon: the column the job's limit reads is not the ice probability alone, so a pick on the film is kept."""
    s = slice
    rm = _map(film=[(s(10, 30), s(10, 30), 0.99)])
    mic = torch.as_tensor(np.random.default_rng(0).normal(100, 3, (1020, 1020)).astype(np.float32))
    xy = np.array([[20 * 17.0, 20 * 17.0]])
    args = (rm, mic, 2.0, xy, np.ones(1), np.ones(1, bool), 200.0)
    assert jp.region_column(*args)[0] < 0.05
    assert jp.region_column(*args, on_carbon=True)[0] >= 0.5


def test_a_missing_junk_network_file_is_a_plain_refusal(tmp_path, monkeypatch):
    """junknet.pt gone from the installation: the picking step stops with one sentence that says which file and how to
    restore it - no torch / pickle traceback."""
    from celeris import regions
    monkeypatch.setattr(jn, "WEIGHTS", str(tmp_path / "junknet.pt"))
    monkeypatch.setattr(jn, "_models", {})
    with pytest.raises(FileNotFoundError) as e:
        jn.load_model(device="cpu")
    msg = str(e.value)
    assert "junknet.pt" in msg and "Install Celeris again" in msg and "region_filter" in msg
    monkeypatch.setattr(regions, "WEIGHTS", str(tmp_path / "regions.pt"))
    monkeypatch.setattr(regions, "_models", {}, raising=False)
    with pytest.raises(FileNotFoundError, match="regions.pt is not in this installation"):
        regions.load_model(device="cpu")
