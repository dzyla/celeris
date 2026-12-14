# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Two 3D picks closer than the uid hash's 0.1 Å rounding (RELION stars hold such pairs: EMPIAR-10164 job015's
start, 5 pairs in 30,596) got the same uid; TomoParticles.load keyed the tilt rows by (series, uid), so one particle
got both particles' 34 tilt rows and the other none, and TomoSet.load failed with "boolean index did not match ...
338692 vs 338675" whenever duplicate removal kept only one of a pair."""

import hashlib

import numpy as np
import pytest

from celeris import tomo_pick as tk
from celeris import tomo_refine as tf
from celeris import tomojobs
from test_tomo_refine import project_with_stacks, simulate


def _old_uids(name, X, salt=""):
    """particle_uids of earlier versions: the hash alone (picks tables written then hold shared uids)."""
    out = np.empty(len(X), np.int64)
    for i, p in enumerate(np.round(np.asarray(X, np.float64), 1)):
        h = hashlib.sha256(f"{name}|{p[0]:.1f}|{p[1]:.1f}|{p[2]:.1f}|{salt}".encode()).digest()
        out[i] = int.from_bytes(h[:8], "little") & ((1 << 63) - 1)
    return out


def test_near_identical_picks_get_distinct_uids():
    X = np.array([[-1306.2362, 86.1316, 938.9250], [-1306.2454, 86.1038, 938.8854], [10.0, 20.0, 30.0]])
    u = _old_uids("TS_01", X.astype(np.float32))
    t = tk.picks_table("TS_01", X, np.zeros(3))
    assert u[0] == u[1]                                   # the hash alone collides ...
    assert len(np.unique(t["uid"])) == 3                  # ... the picks table does not
    old = _old_uids("TS_01", X.astype(np.float32))
    assert t["uid"][0] == old[0] and t["uid"][2] == old[2]  # unique picks keep the uid they always had


@pytest.mark.parametrize("legacy", [False, True])
def test_duplicate_pick_extracts_and_loads(tmp_path, monkeypatch, legacy):
    if legacy:                                            # an extraction of an earlier version (as EMPIAR-10164's 028)
        monkeypatch.setattr(tk, "particle_uids", _old_uids)
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    X = np.r_[X, X[:1] + 0.03]                            # a second particle 0.05 Å from the first (other pose)
    sub, part = np.r_[sub, sub[:1]], np.r_[part, part[:1] + [0, 0, 40]]
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    u = np.asarray(P.table(j3.id, "particles").read()["uid"])
    assert len(np.unique(u)) == (n - 1 if legacy else n)
    S = tf.TomoSet.load(P, j3.id, images=False, dedup_a=60.0)     # one of the pair removed as a duplicate
    assert S.m == len(S.img_uid) and S.n == n - 1
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    S = tf.TomoSet.load(P, j4.id, images=False)
    assert S.n == n - 1 and S.m == len(S.img_uid)
    S = tf.TomoSet.load(P, j3.id, images=False, keep_duplicates=True)
    assert S.n == n and S.m == len(S.img_uid)
    # every image row belongs to its own particle
    tp = S.tp
    for i in range(tp.n):
        assert len(tp.frames(i)) == int(tp.particles["n_frames"][i])


def test_half_sets_given_by_uid(tmp_path):
    """TomoSet.load(halves=): a particle takes the half set given for its (series, uid) - a Live TomoRefine3D's round
    passes its best round's (tomo_refine._halves_of), so a particle stays in the half it was refined in when its picks
    were laid again with another split - and the set stays sorted by half (half_range)."""
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    S0 = tf.TomoSet.load(P, j3.id, images=False)
    h0 = S0.half.numpy()
    moved = {(int(S0.ts[i]), int(S0.uid[i])): 1 for i in np.flatnonzero(h0 == 0)[:3]}
    same = {(int(S0.ts[i]), int(S0.uid[i])): 1 for i in np.flatnonzero(h0 == 1)[:2]}
    S = tf.TomoSet.load(P, j3.id, images=False, halves={**moved, **same})
    assert S.halves_kept == 3 and S.n == S0.n
    h = S.half.numpy()
    assert (np.diff(h) >= 0).all()                        # half 0 first, then half 1
    p0, p1 = S.half_range(1)
    in1 = {(int(a), int(b)) for a, b in zip(S.ts[p0:p1], S.uid[p0:p1])}
    assert set(moved) <= in1 and set(same) <= in1
    assert int((h == 1).sum()) == int((h0 == 1).sum()) + 3


def test_particles_on_an_object_keep_their_neighbours(tmp_path, monkeypatch):
    """TomoSet.load without a duplicate_distance_a: particles on one object (sphere, surface: a 'sphere' id >= 0) are
    duplicates only within half their spacing on it, when that is less than 0.15 x the diameter (a lattice's
    neighbours stay: the de novo map's 500 Å diameter on HIV-1 Gag sphere picks removed 5,704 of 7,981 at 75 Å);
    without an object the diameter's rule; a distance given wins."""
    from scipy.spatial import cKDTree
    from celeris import tomo_extract
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    nn = float(np.median(cKDTree(X).query(X, k=2)[0][:, 1]))
    D = 2.0 * nn / tf.CROSS_HALF_FRAC                     # 0.15 x D = two grid steps: neighbours merge by the diameter
    S = tf.TomoSet.load(P, j3.id, images=False, diameter_a=D)
    assert S.duplicates["duplicates_removed"] > 0 and abs(S.duplicates["duplicate_distance_a"] - 2 * nn) < 0.11
    orig = tomo_extract.TomoParticles.load

    def on_one_sphere(*a, **k):
        tp = orig(*a, **k)
        tp.particles["sphere"] = np.zeros(tp.n, np.int64)
        return tp
    monkeypatch.setattr(tomo_extract.TomoParticles, "load", on_one_sphere)
    S = tf.TomoSet.load(P, j3.id, images=False, diameter_a=D)
    assert S.n == n and S.duplicates["duplicates_removed"] == 0
    assert abs(S.duplicates["duplicate_distance_a"] - 0.5 * nn) < 0.05 * nn
    sphere = np.where(np.arange(n) < n // 2, 0, -1)       # half of them on an object, half without: the diameter's rule

    def half_on_a_sphere(*a, **k):
        tp = orig(*a, **k)
        tp.particles["sphere"] = sphere[: tp.n].astype(np.int64)
        return tp
    monkeypatch.setattr(tomo_extract.TomoParticles, "load", half_on_a_sphere)
    S = tf.TomoSet.load(P, j3.id, images=False, diameter_a=D)
    assert abs(S.duplicates["duplicate_distance_a"] - 2 * nn) < 0.11
    monkeypatch.setattr(tomo_extract.TomoParticles, "load", on_one_sphere)
    S = tf.TomoSet.load(P, j3.id, images=False, diameter_a=D, dedup_a=1.5 * nn)
    assert abs(S.duplicates["duplicate_distance_a"] - 1.5 * nn) < 0.11 and S.duplicates["duplicates_removed"] > 0
