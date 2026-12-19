# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Pick's blob shapes as a setting the user can choose, and the shape the automatic blob votes for (picking.shape_choice):
synthetic, CPU."""
import numpy as np
import pytest
import torch

from celeris import jobspec, uimeta
from celeris import picking as pk
from celeris import pipeline as pl


def test_every_blob_shape_is_a_choice_of_the_form():
    """The form lists auto, every picking.BLOB_SHAPES entry, the plain disk and log; coerce takes each (it refused
    "disk 0.6": the list held auto / disk / log only, though a job that voted stores such a name itself)."""
    f = uimeta.TYPES["Pick"]["fields"]["blob_shape"]
    offered = [c[0] for c in f["choices"]]
    assert offered[0] == "auto" and set(offered) == {"auto", "disk", "log", *pk.BLOB_SHAPES}
    assert len({c[1] for c in f["choices"]}) == len(offered)                 # each its own plain name
    for name in pk.BLOB_SHAPES:
        assert jobspec.coerce(pl.PickSettings, dict(blob_shape=name))["blob_shape"] == name
        assert pl._chosen_shape(name) == {name: pk.BLOB_SHAPES[name]}
    assert pl._chosen_shape("auto") is None
    with pytest.raises(ValueError):
        jobspec.coerce(pl.PickSettings, dict(blob_shape="disk 0.5"))


def _rings(rng, n=30, size=768, apix=4.0, d=200.0, noise=1.0):
    yy, xx = np.mgrid[:size, :size]
    r = d / 2 / apix
    img, pts = np.zeros((size, size), np.float32), []
    while len(pts) < n:
        c = rng.uniform([2 * r, 2 * r], [size - 2 * r, size - 2 * r])
        if all(np.hypot(*(c - q)) > 2.4 * r for q in pts):
            pts.append(c)
    for x, y in pts:
        img += np.exp(-0.5 * ((np.hypot(xx - x, yy - y) - 0.75 * r) / (0.15 * r)) ** 2)
    return torch.as_tensor(-img + rng.normal(0, noise, img.shape).astype(np.float32)), apix, np.array(pts) * apix, d


def test_a_named_shape_picks_with_that_shape_and_no_vote():
    mic, apix, pts, d = _rings(np.random.default_rng(3))
    for name in ("disk 0.6", "ring 0.75"):
        s = pl.PickSettings(diameter_a=d, blob_shape=name, region_filter=False)
        c = pl.pick_candidates(None, s, mic, apix, None, None)
        assert c.shape == name and list(c.shape_counts) == [name]
    ring = pl.pick_candidates(None, pl.PickSettings(diameter_a=d, blob_shape="ring 0.75"), mic, apix, None, None)
    hit, found = pk.match(ring.xy_a[ring.score >= ring.default_threshold], pts, 0.25 * d)
    assert found.mean() > 0.9                                               # rings found, on their centres


def test_shape_evidence_is_the_excess_over_its_poisson_spread():
    real = np.array([9.0, 8, 7, 6, 5, 2, 1.5, 1])
    null = np.array([3.0, 2.5, 1.2, 1.1])                                # two copies pooled
    # above 5: R 5, N 0 -> 5 / sqrt(6); above 2: R 6, N 1 (2 peaks of 2 copies) -> 5 / sqrt(8); the first is the largest
    assert pk.shape_evidence(real, null, 2) == pytest.approx(5 / np.sqrt(6))
    assert pk.shape_evidence(null, np.repeat(real, 2), 2) == 0.0         # nowhere more real peaks than null ones
    assert pk.shape_evidence(np.zeros(0), null, 2) == 0.0


def test_the_vote_sums_the_evidence_of_the_micrographs():
    """Rule "evidence": the sums over the micrographs choose, so many weak votes do not outvote clear ones (the count
    rule's majority chose the small disk on the beta-galactosidase tutorial: picking.SHAPE_RULES)."""
    mics = [{"disk 0.4": 5.1, "disk 0.6": 5.0}] * 5 + [{"disk 0.4": 4.0, "disk 0.6": 9.0}] * 3
    assert pk.shape_voted(mics) == "disk 0.6" and pk.SHAPE_RULE == "evidence"
    assert pk.shape_voted(mics, "count") == "disk 0.4"                   # the majority of per-micrograph bests
    v = pk.shape_vote(pk.shape_vote(None, mics[0]), mics[5])
    assert v == {"disk 0.4": 9.1, "disk 0.6": 14.0}


class _Job:
    def __init__(self):
        self.id, self.params = 1, dict(blob_shape="auto")


class _Project:
    def __init__(self):
        self.j = _Job()

    def job(self, _):
        return self.j

    def update_params(self, job, **kw):
        self.j.params.update(kw)


def test_a_job_chooses_after_shape_votes_micrographs_by_the_sums():
    p = _Project()
    for k in range(pl.SHAPE_VOTES):
        assert p.j.params["blob_shape"] == "auto" and pl.votes_in(p.j.params) == k
        pl._vote_shape(p, p.j, {"disk 0.4": 5.1, "disk 0.6": 5.0} if k < 5 else {"disk 0.4": 4.0, "disk 0.6": 9.0})
    assert p.j.params["blob_shape"] == "disk 0.6" and p.j.params["shape_voted"] == pl.SHAPE_VOTES
    assert p.j.params["shape_votes"] == {"disk 0.4": 37.5, "disk 0.6": 52.0}
    assert pl.votes_in(dict(shape_votes={"disk 0.4": 3, "ring 0.5": 2})) == 5     # a job voting before shape_voted


# EMPIAR-11377 (70S ribosomes, 270 A, packed densely): the shape evidence of every shape on the first 8 micrographs of
# the E2 panel's 200 (picking.shape_choice, 8 noise copies). The panel's Live session voted by counts: a 2 / 2 / 2 / 2
# tie that ring 0.75 won by dict order; the phase-randomised copies, which keep these particles' power, peak as high as
# the micrograph with that ring, so its threshold climbed to the top scores: 2,774 picks on 200 micrographs, recall
# 0.107 / precision 0.714 of the deposited particles within d/2. The evidence sums choose disk 0.6: a Pick job on the
# same micrographs kept 11,666, recall 0.564 / precision 0.892.
E11377_EVIDENCE = [
    {"disk 1.0": 1.06, "disk 0.8": 1.28, "disk 0.6": 1.57, "disk 0.4": 1.51, "ring 0.75": 0.71, "ring 0.5": 1.45},
    {"disk 1.0": 1.83, "disk 0.8": 1.68, "disk 0.6": 2.51, "disk 0.4": 2.82, "ring 0.75": 0.77, "ring 0.5": 2.06},
    {"disk 1.0": 0.90, "disk 0.8": 1.56, "disk 0.6": 2.84, "disk 0.4": 2.71, "ring 0.75": 0.71, "ring 0.5": 1.76},
    {"disk 1.0": 1.54, "disk 0.8": 1.78, "disk 0.6": 2.16, "disk 0.4": 2.02, "ring 0.75": 2.00, "ring 0.5": 2.03},
    {"disk 1.0": 1.28, "disk 0.8": 1.89, "disk 0.6": 2.25, "disk 0.4": 2.23, "ring 0.75": 1.50, "ring 0.5": 1.64},
    {"disk 1.0": 1.01, "disk 0.8": 2.15, "disk 0.6": 2.32, "disk 0.4": 2.01, "ring 0.75": 0.91, "ring 0.5": 2.43},
    {"disk 1.0": 1.48, "disk 0.8": 2.08, "disk 0.6": 2.30, "disk 0.4": 2.01, "ring 0.75": 1.06, "ring 0.5": 2.37},
    {"disk 1.0": 1.16, "disk 0.8": 2.73, "disk 0.6": 3.06, "disk 0.4": 3.10, "ring 0.75": 0.24, "ring 0.5": 2.62},
]


def test_dense_large_particles_vote_for_a_shape_that_stands_above_the_copies():
    """The automatic blob keeps too few particles when its shape's peaks do not stand above the noise copies' (the
    threshold then climbs to the top scores); the evidence vote does not take such a shape over ones that do. On the
    EMPIAR-11377 numbers: disk 0.6, in either order of arrival, and ring 0.75 has the lowest sum."""
    assert pl.SHAPE_VOTES == len(E11377_EVIDENCE)
    assert pk.shape_voted(E11377_EVIDENCE) == "disk 0.6"
    sums = {}
    for counts in E11377_EVIDENCE:
        sums = pk.shape_vote(sums, counts)
    assert min(sums, key=sums.get) == "ring 0.75"
    p = _Project()
    for counts in reversed(E11377_EVIDENCE):                               # the same micrographs in another order
        pl._vote_shape(p, p.j, counts)
    assert p.j.params["blob_shape"] == "disk 0.6"


def _lobed(rng, n=36, size=768, apix=4.0, d=200.0, noise=1.2):
    """Particles of two lobes 0.45 d apart at random angles: a disk much smaller than the particle sits on a lobe."""
    yy, xx = np.mgrid[:size, :size]
    r = d / 2 / apix
    img, pts = np.zeros((size, size), np.float32), []
    while len(pts) < n:
        c = rng.uniform([2 * r, 2 * r], [size - 2 * r, size - 2 * r])
        if all(np.hypot(*(c - q)) > 2.4 * r for q in pts):
            pts.append(c)
    for x, y in pts:
        a = rng.uniform(0, np.pi)
        for sg in (-1, 1):
            cx, cy = x + sg * 0.45 * r * np.cos(a), y + sg * 0.45 * r * np.sin(a)
            img += np.exp(-0.5 * (np.hypot(xx - cx, yy - cy) / (0.3 * r)) ** 2)
    return torch.as_tensor(-img + rng.normal(0, noise, img.shape).astype(np.float32)), apix, np.array(pts) * apix, d


def test_the_automatic_shape_centres_two_lobed_particles():
    rng = np.random.default_rng(11)
    counts, sets = [], []
    for k in range(3):
        mic, apix, pts, d = _lobed(rng)
        c = pk.blob_auto_candidates(mic, apix, d, seed=k)
        assert set(c.shape_counts) == set(pk.BLOB_SHAPES) and c.shape == max(c.shape_counts, key=c.shape_counts.get)
        counts.append(c.shape_counts)
        sets.append((mic, apix, pts, d))
    name = pk.shape_voted(counts)
    mic, apix, pts, d = sets[0]
    c = pk.blob_auto_candidates(mic, apix, d, shapes={name: pk.BLOB_SHAPES[name]})
    hit, found = pk.match(c.xy_a[c.score >= c.default_threshold], pts, 0.25 * d)
    assert found.mean() > 0.9, (name, found.mean())                      # on the particles' centres, not on a lobe
