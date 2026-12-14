# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The strict duplicate rule: jobs.unique_points (picked OR aligned centres, filaments only across
filaments, best fit kept, deterministic), the Extract job's pass over its kept picks, the subtomogram distance, and the
half-set record's note when the expert override keep_duplicates is on. CPU, no project unless stated.

    pytest -q tests/test_duplicates.py
"""
from types import SimpleNamespace

import numpy as np

from celeris import jobs, validation
from celeris import pipeline as pl
from celeris import tomo_refine as tf


def test_best_fit_kept_per_micrograph():
    P = np.array([[0, 0], [5, 0], [100, 0], [0, 0], [5, 0]], float)
    keep = jobs.unique_points(P, [1, 1, 1, 2, 2], [1, 2, 3, 5, 1], 10)
    assert keep.tolist() == [False, True, True, True, False]           # same place, other micrograph: no duplicate


def test_picked_or_aligned():
    """Two picks far apart that aligned onto one particle, or two picks of one particle that aligned apart: both are
    one particle picked twice."""
    picked = np.array([[0.0, 0], [50, 0]])
    aligned = np.array([[0.0, 0], [3, 0]])
    assert jobs.unique_points(picked, [0, 0], [1, 2], 10).all()
    assert jobs.unique_points([picked, aligned], [0, 0], [1, 2], 10).tolist() == [False, True]
    assert jobs.unique_points([aligned, picked], [0, 0], [1, 2], 10).tolist() == [False, True]


def test_filament_segments_only_across_filaments():
    P = np.array([[0.0, 0], [5, 0]])
    assert jobs.unique_points(P, [1, 1], [1, 2], 10, group=[7, 7]).all()                 # one filament: overlap on purpose
    assert jobs.unique_points(P, [1, 1], [1, 2], 10, group=[7, 8]).tolist() == [False, True]   # a crossing / doubled trace


def test_greedy_deterministic_and_ties_by_uid():
    C = np.array([[0.0, 0], [8, 0], [16, 0]])
    assert jobs.unique_points(C, [0] * 3, [1, 3, 2], 10).tolist() == [False, True, False]
    assert jobs.unique_points(C, [0] * 3, [3, 1, 2], 10).tolist() == [True, False, True]
    assert jobs.unique_points(C[:2], [0, 0], [1, 1], 10, tie=[9, 3]).tolist() == [False, True]
    assert jobs.unique_points(C[:2], [0, 0], [np.nan, 0.0], 10).tolist() == [False, True]     # NaN fits last
    rng = np.random.default_rng(1)
    X, m, f = rng.uniform(0, 500, (400, 2)), rng.integers(0, 3, 400), rng.uniform(0, 1, 400)
    k = jobs.unique_points(X, m, f, 30)
    o = rng.permutation(400)
    assert np.array_equal(jobs.unique_points(X[o], m[o], f[o], 30), k[o])     # the order rows come in does not matter
    from scipy.spatial import cKDTree
    for b in range(3):                                                          # nothing left closer than dist
        Y = X[k & (m == b)]
        assert not len(cKDTree(Y).query_pairs(30))


def test_three_dimensional_per_tilt_series():
    X = np.array([[0.0, 0, 0], [0, 0, 20], [0, 0, 40], [0, 0, 20]])
    k = jobs.unique_points(X, [1, 1, 1, 2], [1, 2, 1, 1], 25)
    assert k.tolist() == [False, True, False, True]


def test_template_matching_depths_measure_in_3d():
    """Picks of single-image template matching carry a depth (defocus offset): two picks overlapping in the image whose
    centres with their depths are depth_sep or more apart in 3D are two particles stacked in the sample (lamellae: the
    253 pairs closer than 68 A in five images were 199 - 1341 A apart in depth), TemplateMatch's own rule - picked and
    aligned sets alike; a pair with a NaN depth (a particle no TemplateMatch picked) is judged in the image; without
    depths nothing changes."""
    picked = np.array([[0.0, 0], [30, 0], [0, 40], [500, 0], [520, 0]])
    aligned = picked + np.array([[0.0, 0], [0, 0], [0, 0], [0, 0], [-15, 0]])     # 5 lands on 4 in the image
    fit = [5.0, 4, 3, 2, 1]
    dz = np.array([0.0, 400.0, 30.0, 0.0, 600.0])
    depth = (dz, np.full(5, 205.0))
    m = np.zeros(5)
    assert jobs.unique_points(picked, m, fit, 68.0).tolist() == [True, False, False, True, False]
    assert jobs.unique_points(picked, m, fit, 68.0, depth=depth).tolist() == [True, True, False, True, True]
    assert jobs.unique_points([picked, aligned], m, fit, 68.0, depth=depth).tolist() == [True, True, False, True, True]
    dn = dz.copy()
    dn[1] = np.nan
    assert jobs.unique_points(picked, m, fit, 68.0, depth=(dn, depth[1])).tolist() == [True, False, False, True, True]
    keep, info = jobs.remove_duplicates(None, SimpleNamespace(params={}), None, np.arange(5), m, fit, aligned=aligned,
                                        picked=picked, dist=68.0, depth=depth, log=lambda *a: None)
    assert keep.tolist() == [True, True, False, True, True] and info["duplicates_removed"] == 1
    # the cross-half check judges pairs the same way: after the rule no kept pair is close, so no particle of one half
    # set has a near duplicate in the other however the halves fall
    rng = np.random.default_rng(3)
    P, z = rng.uniform(0, 3000, (600, 2)), rng.uniform(-600, 600, 600)
    zs = (z, np.full(600, 205.0))
    mv, f = rng.integers(0, 2, 600), rng.uniform(0, 1, 600)
    k = jobs.unique_points(P, mv, f, 68.0, depth=zs)
    assert k.sum() > jobs.unique_points(P, mv, f, 68.0).sum()                   # stacked pairs kept
    half = rng.integers(0, 2, int(k.sum()))
    assert not jobs.near_duplicates(P[k], mv[k], 68.0, group=half, depth=(z[k], zs[1][k])).any()
    assert jobs.near_duplicates(P[k], mv[k], 68.0, group=half).any()          # (in the image they would read as such)
    assert jobs.near_duplicates(np.array([[0.0, 0], [30, 0]]), np.zeros(2), 68.0, group=np.array([0, 1]),
                                depth=(np.array([0.0, 150.0]), np.full(2, 205.0))).all()   # 153 A in 3D: one particle


def test_depth_rule_never_keeps_what_the_image_rule_and_the_picker_drop():
    """The downstream rule keeps a pair the image rule drops only when the picker (tm2d_search.final_picks) would keep
    it too: centres with their depths >= depth_sep apart in 3D. An older TemplateMatch's pair 72 A apart in the image
    and 150 A in depth (161 A in 3D, inside depth_sep 205 A) aligned to 60 A apart is dropped as by the image rule.
    The cutoff is inclusive with or without depths (equal depths and a NaN depth at exactly dist alike)."""
    sep = np.full(2, 205.0)
    picked = np.array([[0.0, 0], [72, 0]])
    aligned = np.array([[0.0, 0], [60, 0]])
    two = np.zeros(2)
    assert jobs.unique_points([picked, aligned], two, [2.0, 1], 68.3).tolist() == [True, False]
    assert jobs.unique_points([picked, aligned], two, [2.0, 1], 68.3,
                              depth=(np.array([0.0, 150.0]), sep)).tolist() == [True, False]
    edge = np.array([[0.0, 0], [68, 0]])
    for depth in (None, (np.zeros(2), sep), (np.array([0.0, np.nan]), sep)):
        assert jobs.unique_points(edge, two, [2.0, 1], 68.0, depth=depth).tolist() == [True, False]
        assert jobs.near_duplicates(edge, two, 68.0, group=np.array([0, 1]), depth=depth).all()
    # random pairs closer than min_dist / 2 in the image, poses far apart: both stay downstream exactly when the
    # picker keeps both
    from celeris import tm2d_search
    rng = np.random.default_rng(5)
    import torch
    A = torch.as_tensor(np.stack([np.eye(3), np.diag([1.0, -1, -1])]))       # 180 deg apart
    for _ in range(300):
        r, d = rng.uniform(0, 68.0), rng.uniform(0, 260.0)
        xy, z = np.array([[0.0, 0], [r, 0]]), np.array([0.0, d])
        pick = tm2d_search.final_picks(xy, A, np.array([2.0, 1]), 136.0, dz=z, depth_a=205.0)
        down = jobs.unique_points(xy, two, [2.0, 1], 68.0, depth=(z, sep))
        assert pick.tolist() == down.tolist(), (r, d)


def test_record_says_the_check_was_in_3d():
    """The half-set record's near-duplicate check names the rule it applied: with template matching's depths, the
    centres with their depths."""
    ev = dict(job="x", resolution_a=4.0, box_a=300.0, split="new",
              leaks=dict(near_duplicates=0, near_particles=100, near_distance_a=68.3, near_with_depth=True))
    c = [x for x in validation.decide(ev)["checks"] if x["code"] == "no_near_duplicates"]
    assert c and "with their depths" in c[0]["text"]
    ev["leaks"] = dict(near_duplicates=0, near_particles=100, near_distance_a=68.3)
    c = [x for x in validation.decide(ev)["checks"] if x["code"] == "no_near_duplicates"]
    assert c and "depths" not in c[0]["text"]


def test_pick_depths_from_a_template_match(tmp_path):
    """jobs.pick_depths: (depth, depth_sep) by uid from the KEPT picks of every TemplateMatch in the particles'
    history (a join's inputs each from its own picker); NaN for a uid none of them kept, or kept by two at other depths;
    None for particles of other pickers or with depth_sep_frac 0. The uid is the one an Extract hashes from the float32
    picks centre, or the particles table's stored one where its rows are the kept picks. A job's depths are read once
    while its tables stay as they are (a re-centring Extract asks per micrograph)."""
    from celeris.project import particle_uids
    fps = {1: "fpA", 2: "fpB"}

    def uids(m, xy):
        return particle_uids(fps[m], np.asarray(xy, np.float32).reshape(-1, 2))

    p0, p1, q, p2 = [10.0, 20.0], [40.0, 20.0], [90.0, 20.0], [700.0, 300.0]
    reads = []

    class Tab:
        def __init__(self, d):
            self.d, self.columns = d, list(d)

        def read(self, cols=None):
            reads.append(1)
            return {c: self.d[c] for c in (cols or self.d) if c in self.d} | {"movie": self.d["movie"]}

    def picks(rows):                                  # (movie, xy, depth, keep)
        return dict(movie=np.array([r[0] for r in rows]), x_a=np.array([r[1][0] for r in rows], np.float32),
                    y_a=np.array([r[1][1] for r in rows], np.float32),
                    defocus_offset=np.array([r[2] for r in rows], np.float32), keep=np.array([r[3] for r in rows]))

    a_picks = picks([(1, p0, 0.0, True), (1, p1, 450.0, True), (1, q, 999.0, False), (2, p2, -120.0, True)])
    a_kept = {k: v[a_picks["keep"]] for k, v in a_picks.items()}
    a_parts = dict(uid=np.array([777, 778, 779]), movie=a_kept["movie"], x_a=a_kept["x_a"], y_a=a_kept["y_a"])
    b_picks = picks([(1, q, 300.0, True), (1, p1, 450.0, True), (1, p0, 50.0, True)])

    def project(sep_frac=0.6, other="TemplateMatch"):
        root = tmp_path / f"p{len(list(tmp_path.iterdir()))}"
        root.mkdir()                                   # (a folder per project: the depths are kept by job folder)
        J = {}
        for jid, typ, ins in ((6, "TemplateMatch", []), (8, other, []), (9, "Extract", [6]), (10, "Extract", [8]),
                              (20, "ParticleSets", [9, 10]), (30, "Pick", []), (31, "Extract", [30])):
            J[jid] = SimpleNamespace(id=jid, name=f"{jid:03d}_{typ.lower()}", type=typ, inputs=ins,
                                     path=str(root / f"{jid:03d}"),
                                     params=dict(diameter_a=300.0, depth_sep_frac=sep_frac))
        by_name = {j.name: j for j in J.values()}

        def job(ref):
            ref = getattr(ref, "id", ref)
            return J[ref] if ref in J else by_name[ref]

        def lineage(ref):
            out, todo = [], [job(ref).id]
            while todo:
                j = job(todo.pop(0))
                if j.name not in out:
                    out.append(j.name)
                    todo += j.inputs
            return out

        tabs = {(6, "picks"): Tab(a_picks), (6, "particles"): Tab(a_parts), (8, "picks"): Tab(b_picks),
                (8, "particles"): Tab(dict(movie=np.zeros(0)))}
        import pandas as pd
        return SimpleNamespace(job=job, lineage=lineage, table=lambda j, name: tabs[(job(j).id, name)],
                               movies=lambda: pd.DataFrame(dict(id=[1, 2], fingerprint=["fpA", "fpB"])))

    prj = project()
    uq = np.concatenate([uids(1, q), uids(1, p1), uids(1, p0), uids(2, p2), [12345, 777]])
    d, s = jobs.pick_depths(prj, 20, uq)                                     # the join: each input's own picker
    assert np.allclose(d[[0, 1, 3, 5]], [300.0, 450.0, -120.0, 0.0]) and np.isnan(d[[2, 4]]).all()
    assert np.allclose(s[[0, 1, 3, 5]], 180.0) and np.isnan(s[[2, 4]]).all()
    d6, _ = jobs.pick_depths(prj, 9, uq)                                     # one chain: its rejected candidate unused
    assert np.isnan(d6[0]) and np.allclose(d6[[1, 2, 3]], [450.0, 0.0, -120.0])
    assert np.array_equal(jobs.pick_depths(prj, [9, 10], uq)[0], d, equal_nan=True)
    n = len(reads)
    jobs.pick_depths(prj, prj.job(6), uq)                                    # read once while the tables stay
    assert len(reads) == n
    assert jobs.pick_depths(prj, 31, uq) is None                             # another picker
    assert jobs.pick_depths(project(0.0), 20, uq) is None                     # no depth rule in the picker
    d_, _ = jobs.pick_depths(project(other="Pick"), 20, uq)                   # B not a TemplateMatch: its picks unknown
    assert np.isnan(d_[0]) and np.allclose(d_[[1, 2]], [450.0, 0.0])
    assert jobs.pick_depths(None, 9, uq) is None


def test_override_keeps_and_counts():
    job = SimpleNamespace(params=dict(keep_duplicates=True))
    uid = np.array([11, 12, 13])
    c = np.array([[0.0, 0], [5, 0], [200, 0]])
    keep, info = jobs.remove_duplicates(None, job, None, uid, [1, 1, 1], [1, 2, 3], picked=c, dist=10, log=lambda *a: None)
    assert keep.all() and info == dict(duplicates_removed=0, duplicate_distance_a=10.0, duplicates_kept=1)
    keep, info = jobs.remove_duplicates(None, SimpleNamespace(params={}), None, uid, [1, 1, 1], [1, 2, 3], picked=c,
                                        dist=10, log=lambda *a: None)
    assert keep.tolist() == [False, True, True] and info["duplicates_removed"] == 1


def test_extract_leaves_out_duplicate_picks():
    """Extract: the kept picks of a micrograph without duplicates (two pickers merged, hand picks); TemplateMatch's
    picks closer than its spacing are particles at other depths and stay with the automatic distance (dedup_a -1 / 0),
    and a distance the user gives applies to them as to any picks."""
    job = SimpleNamespace(params=dict(dedup_a=50.0))
    xy = np.array([[0.0, 0], [30, 0], [200, 0], [220, 0], [400, 0]])
    k = np.array([True, True, True, False, True])
    sc = np.array([1, 2, 1, 9, 1.0])
    out = pl._extract_unique(None, job, SimpleNamespace(type="Pick"), xy, sc, k)
    assert out.tolist() == [False, True, True, False, True]
    for auto in (-1.0, 0.0):
        tm_auto = SimpleNamespace(params=dict(dedup_a=auto))
        assert np.array_equal(pl._extract_unique(None, tm_auto, SimpleNamespace(type="TemplateMatch"), xy, sc, k), k)
    out = pl._extract_unique(None, job, SimpleNamespace(type="TemplateMatch"), xy, sc, k)
    assert out.tolist() == [False, True, True, False, True]
    fil = np.array([1, 1, 2, 2, 3])
    out = pl._extract_unique(None, job, SimpleNamespace(type="Pick"), xy, None, np.ones(5, bool), fil)
    assert out.tolist() == [True, True, True, True, True]                       # segments of one filament stay


def test_subtomogram_distance():
    """0.15 x the diameter (lattices: HIV CA hexamers ~95 A apart in a ~200 A box are not duplicates), the one set
    wins; the cross-half check uses the same distance."""
    assert abs(tf.tomo_duplicate_distance(0, 230, 0) - 34.5) < 1e-9
    assert abs(tf.tomo_duplicate_distance(0, 0, 259.2) - tf.CROSS_HALF_FRAC * 0.8 * 259.2) < 1e-9
    assert tf.tomo_duplicate_distance(30, 230, 0) == 30


def test_sphere_picks_spacing():
    """object_spacing: the median distance to the nearest particle of the same object (sphere, surface, filament) per
    tilt series. HIV-1 Gag sphere picks 60 Å apart (TomoPick spheres' default, radii 300-650 Å): 56-57 Å, so half of it
    (28 Å) - not 0.15 x the de novo map's 500 Å diameter (75 Å, about one hexamer spacing) - is their duplicate
    distance (TomoSet.load); particles without an object (-1) give 0 (the diameter's rule)."""
    from celeris import tomo_pick as tk
    rng = np.random.default_rng(0)
    X, obj, ts = [], [], []
    for k, r in enumerate((300.0, 450.0, 650.0)):
        pos, _ = tk.sphere_poses(np.array([0.0, 0.0, 2000.0 * k]), r, 60.0, rng)
        X.append(pos), obj.append(np.full(len(pos), k)), ts.append(np.full(len(pos), k % 2))
    X, obj, ts = np.concatenate(X), np.concatenate(obj), np.concatenate(ts)
    sp = tf.object_spacing(X, ts, obj)
    assert 55.0 < sp < 58.0 and 0.5 * sp < tf.tomo_duplicate_distance(0, 500.0, 0) == 75.0
    assert tf.object_spacing(X, ts, np.full(len(X), -1)) == 0.0
    keep = jobs.unique_points(X, ts, np.zeros(len(X)), 0.5 * sp)
    assert keep.all()                                                    # half the spacing: no neighbour merged
    assert jobs.unique_points(X, ts, np.zeros(len(X)), 75.0).mean() < 0.6   # 0.15 x 500 A: neighbours merged


def test_record_notes_the_override():
    ev = dict(job="x", resolution_a=4.0, box_a=300.0, split="new", leaks=dict(duplicates_kept_setting=True,
                                                                              near_duplicates=0, near_particles=100))
    r = validation.decide(ev)
    assert any(x["code"] == "duplicates_kept" and x["status"] == "note" for x in r["reasons"])
    ev["leaks"] = dict(duplicates_kept_setting=True, near_duplicates=5, near_particles=100)    # 5 % across halves
    r = validation.decide(ev)
    assert r["status"] == "compromised"
    assert any(x["code"] == "near_duplicates_in_both_halves" for x in r["reasons"])


def test_one_distance_for_every_picks_job():
    """jobs.pick_duplicate_distance: the distance ImportPicks judges its picks by, and Extract / the 3D jobs judge
    their particles by (jobs.duplicate_distance). TemplateMatch: half its spacing (beta-gal 0.5 x 0.4 x 203.6 A)."""
    assert abs(jobs.pick_duplicate_distance("TemplateMatch", dict(diameter_a=203.6, min_dist_frac=0.4)) - 40.72) < 1e-9
    assert jobs.pick_duplicate_distance("Pick", dict(diameter_a=200.0)) == 100.0
    assert jobs.pick_duplicate_distance("ImportPicks", dict(diameter_a=200.0, min_distance_a=0.0)) == 100.0
    assert jobs.pick_duplicate_distance("ImportPicks", dict(diameter_a=200.0, min_distance_a=40.0)) == 40.0
    assert jobs.pick_duplicate_distance("Pick", dict(diameter_a=200.0, filament_width_a=100.0)) == 25.0


def test_recentring_rule_and_old_jobs(monkeypatch):
    """A re-centring Extract: automatic dedup_a = the 3D jobs' distance (jobs.duplicate_distance); a job made before
    settings version 3 keeps half the pick diameter, aligned centres only - its stored parameters run as made, and its
    settings migrate to dedup_a DEDUP_PICK_HALF (the same rule, said explicitly); 0 / a distance as given."""
    tm = SimpleNamespace(type="TemplateMatch", id=7, params=dict(diameter_a=203.6, min_dist_frac=0.4))
    calls = []
    from celeris import pipeline_movie  # (split: patched where used)
    for _mod in (pl, pipeline_movie):
        monkeypatch.setattr(_mod, "_dedup_distance", lambda project, job, pick_job: calls.append(job.id) or 40.72)
    new = SimpleNamespace(id=1, params=dict(recenter=5, dedup_a=-1.0, settings_version=3))
    assert pl._recenter_dedup(None, new, tm) == (40.72, False) and calls == [1]
    old = SimpleNamespace(id=2, params=dict(recenter=5, dedup_a=-1.0, settings_version=2))
    assert pl._recenter_dedup(None, old, tm) == (101.8, True)
    assert pl._recenter_dedup(None, SimpleNamespace(id=3, params=dict(recenter=5, dedup_a=pl.DEDUP_PICK_HALF,
                                                                      settings_version=3)), tm) == (101.8, True)
    assert pl._recenter_dedup(None, SimpleNamespace(id=4, params=dict(recenter=5, dedup_a=0.0, settings_version=3)),
                              tm) == (0.0, False)
    from celeris.jobspec import settings_of
    s = settings_of(SimpleNamespace(params=dict(recenter=5, dedup_a=-1.0, settings_version=2)), pl.ExtractSettings)
    assert s.dedup_a == pl.DEDUP_PICK_HALF
    s = settings_of(SimpleNamespace(params=dict(recenter=5, dedup_a=30.0, settings_version=2)), pl.ExtractSettings)
    assert s.dedup_a == 30.0
    s = settings_of(SimpleNamespace(params=dict(recenter=0, dedup_a=-1.0, settings_version=2)), pl.ExtractSettings)
    assert s.dedup_a == -1.0                    # not re-centred: -1 always was jobs.duplicate_distance
    assert pl.ExtractSettings().dedup_a == -1.0
    s = settings_of(SimpleNamespace(params=dict(recenter=5, dedup_a=-1.0, settings_version=pl.ExtractSettings.VERSION)),
                    pl.ExtractSettings)
    assert s.dedup_a == -1.0                    # a job of the current version: the 3D jobs' distance, as made
