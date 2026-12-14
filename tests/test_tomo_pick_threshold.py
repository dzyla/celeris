# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A TomoPick job's threshold changed on the job itself (pickthreshold, as a 2D Pick's; CPU, ~40 s): blob and spheres
picks on two simulated tomograms re-flagged from the stored candidates - no matching again -, tilt series and summary
written again (a following TomoExtract sees tilt_series.json change), Undo back to the automatic threshold exactly;
a running job only saves the change, and applies it itself (catch_up) before its next pass and while it waits; a
spheres job lays the particles again on the spheres kept. Touching spheres that form one object holding most of a
series' picks are split by a plane into the two half sets (tomo_pick.split_dominant)."""
import os

import numpy as np
import pytest

from celeris import pickthreshold as pth
from celeris import tomo_pick as tk
from celeris import tomojobs
from celeris.tomo_io import TiltSeriesSet

from test_tomo_pick_live import tomos  # noqa: F401 - the module fixture (two simulated tomograms)


def _stamp(P, j):
    st = os.stat(os.path.join(P.job(j.id).path, "tilt_series.json"))
    return st.st_mtime_ns, st.st_size


def _keep(P, j):
    return {t: np.asarray(c["keep"]).copy() for t, c in tk.load_picks(P, j, keep_only=False).items()}


def test_blob_threshold_on_the_same_job(tomos):          # noqa: F811
    P, j2 = tomos
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=50.0, ctf=False))
    s0 = tomojobs.tomo_registry()["TomoPick"].run(P, j)
    k0 = _keep(P, j)
    sc = np.concatenate([tk.load_picks(P, j, keep_only=False)[t]["score"] for t in k0])
    th = float(np.quantile(sc, 0.98))
    st0 = _stamp(P, j)
    out = pth.set_threshold(P, j.id, th)
    assert out["in_place"] and not out["pending"] and out["applied"]["picks"] == int((sc >= th).sum())
    jj = P.job(j.id)
    assert jj.params["threshold"] == th and jj.params["threshold_rev"] == 1 and not pth.pending(jj)
    assert P.summary_of(jj)["picks"] == int((sc >= th).sum()) < s0["picks"]
    src = TiltSeriesSet.load(P, jj)
    assert all(ser["pick_stats"]["threshold"] == round(th, 4) for ser in src.series)
    assert _stamp(P, j) != st0                       # (what a following TomoExtract waits for)
    pth.undo(P, j.id)                                # automatic again: each series' own threshold, exactly
    k1 = _keep(P, j)
    assert all((k1[t] == k0[t]).all() for t in k0) and P.summary_of(P.job(j.id))["picks"] == s0["picks"]
    st = pth.state(P, j.id)
    assert st["kind"] == "tomo" and st["threshold"] is None and st["micrographs"] == 2 and st["mode"] == "here"
    # running (a Live stage's job): the page only saves it; the job applies it
    P.set_status(P.job(j.id), "running")
    out = pth.set_threshold(P, j.id, th)
    assert out["pending"] and all((_keep(P, j)[t] == k0[t]).all() for t in k0)
    assert pth.catch_up(P, P.job(j.id))["picks"] == int((sc >= th).sum())
    assert not pth.pending(P.job(j.id))


def test_spheres_threshold_lays_particles_again(tomos):   # noqa: F811
    P, j2 = tomos
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                         dict(mode="spheres", radius_min_a=20.0, radius_max_a=40.0, shell_width_a=20.0, ctf=False,
                              spacing_a=15.0))
    tomojobs.tomo_registry()["TomoPick"].run(P, j)
    sp = tk.load_spheres(P, j)
    p0 = tk.load_picks(P, j)
    top = max(float(np.max(v["score"])) for v in sp.values())
    pth.set_threshold(P, j.id, top)                  # only the best sphere of all
    sp1 = tk.load_spheres(P, j)
    assert sum(int(v["keep"].sum()) for v in sp1.values()) == 1
    p1 = tk.load_picks(P, j)
    n1 = sum(len(c["x_a"]) for c in p1.values())
    assert 0 < n1 < sum(len(c["x_a"]) for c in p0.values())
    assert set(np.unique(np.concatenate([c["sphere"] for c in p1.values()]))) == {0}
    assert P.summary_of(P.job(j.id))["spheres"] == 1
    # a uid is the pick's position: one kept through the change is the same particle (position, subtomogram frame,
    # sphere centre), so poses carried by uid (a Live refinement's rounds) stay right; its half set may not (the split
    # by object is made again: TomoRefine3D's Live rounds keep their own, tomo_refine._halves_of)
    for t, c in p1.items():
        old = {int(u): i for i, u in enumerate(p0[t]["uid"])}
        shared = [(old[int(u)], k) for k, u in enumerate(c["uid"]) if int(u) in old]
        assert len(shared) == len(c["uid"])
        a, b = np.array(shared).T
        for col in ("x_a", "y_a", "z_a", "sub_rot", "sub_tilt", "sub_psi"):
            assert np.allclose(np.asarray(p0[t][col])[a], np.asarray(c[col])[b]), col
    pth.undo(P, j.id)                                # the automatic spheres and the same particles as picked
    p2 = tk.load_picks(P, j)
    for t, c in p0.items():
        assert np.allclose(c["x_a"], p2[t]["x_a"]) and (np.asarray(c["subset"]) == np.asarray(p2[t]["subset"])).all()


def test_threshold_refused_where_there_are_no_candidates(tomos):   # noqa: F811
    P, j2 = tomos
    j = P.new_job("TomoPick", dict(mode="membrane", tomograms=j2.id), [P.job(j2.id)], "membrane")
    with pytest.raises(ValueError, match="new job"):
        pth.set_threshold(P, j.id, 1.0)


def test_one_object_of_touching_spheres_is_split_between_the_halves():
    """Touching spheres are one object (picks on a shared membrane stay in one half), but an object holding most of a
    series' picks would put nearly all of them in one half (EMPIAR-10164 TS_43 at an automatic threshold: 56,760 /
    464): it is cut by a plane instead."""
    rng = np.random.default_rng(2)
    parts = []
    for k, c in enumerate([(0, 0, 0), (760, 0, 0), (1520, 0, 0), (2280, 0, 0), (6000, 0, 0)]):
        X, _ = tk.sphere_poses(np.array(c, float), 400.0 if k < 4 else 200.0, 100.0, rng)
        parts.append((X, np.full(len(X), k)))
    X = np.concatenate([p[0] for p in parts])
    sph = np.concatenate([p[1] for p in parts])
    assert len(np.unique(tk.sphere_groups(X, sph)[sph < 4])) == 1     # one chain of touching vesicles
    h = tk.sphere_halves(X, sph)
    n1, n2 = int((h == 1).sum()), int((h == 2).sum())
    assert min(n1, n2) > 0.35 * len(h), (n1, n2)
    big = sph < 4                                                       # the cut: one plane across the chain
    assert (X[big & (h == 1), 0].max() < X[big & (h == 2), 0].min()) or \
        (X[big & (h == 2), 0].max() < X[big & (h == 1), 0].min())
    # a balanced set of objects is left as it was: each object in one half
    Y = np.concatenate([tk.sphere_poses(np.array(c, float), 300.0, 100.0, rng)[0] for c in ((0, 0, 0), (3000, 0, 0),
                                                                                         (0, 3000, 0))])
    s3 = np.repeat([0, 1, 2], len(Y) // 3)
    h3 = tk.sphere_halves(Y, s3)
    assert all(len(np.unique(h3[s3 == k])) == 1 for k in range(3)) and set(np.unique(h3)) == {1, 2}


def test_unequal_halves_warn(tmp_path):
    """The extraction's summary (halves, a warning naming the series) and the Live card's Extract stage."""
    from celeris import livesta
    from celeris.project import Project
    from celeris.tomo_extract import half_counts
    h, w = half_counts([("TS_43", np.r_[np.ones(56760), np.full(464, 2)]), ("TS_03", np.r_[np.ones(5000),
                                                                                          np.full(5244, 2)])])
    assert h == [61760, 5708] and "unequal" in w and "TS_43: 56,760 / 464" in w
    assert half_counts([("a", np.r_[np.ones(100), np.full(90, 2)])])[1] is None
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex = P.new_job("TomoExtract", {}, ())
    P.set_status(ex, "finished", dict(particles=sum(h), halves=h, warnings=[w]))
    card = livesta._count(P, "tomo_extract", P.job(ex.id))
    assert card["halves"] == h and card["warn"] == w
    P.write_summary(P.job(ex.id), dict(particles=190, halves=[100, 90], warnings=[]))
    assert "warn" not in livesta._count(P, "tomo_extract", P.job(ex.id))


def _halves(P, j):
    return {(t, int(u)): int(h) for t, c in tk.load_picks(P, j, keep_only=False).items()
            for u, h in zip(c["uid"], c["subset"])}


@pytest.mark.parametrize("mode", ["spheres", "blob"])
def test_threshold_change_keeps_every_kept_uid_in_its_half(tomos, mode):   # noqa: F811
    """A threshold change on a TomoPick job moves no pick it keeps into the other half set (tomo_pick.inherit_halves,
    fill_halves): every consumer of the picks - TomoExtract, a refinement, a Live round - inherits stable halves. Before,
    spheres were split by object again on the particles kept and blob picks at the median x of the kept ones."""
    P, j2 = tomos
    st = dict(mode="spheres", radius_min_a=20.0, radius_max_a=40.0, shell_width_a=20.0, ctf=False, spacing_a=15.0) \
        if mode == "spheres" else dict(mode="blob", diameter_a=50.0, ctf=False)
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), st)
    tomojobs.tomo_registry()["TomoPick"].run(P, j)
    assert P.summary_of(P.job(j.id))[tk.HALVES_KEY]
    h0 = _halves(P, j)
    assert h0 and set(h0.values()) <= {1, 2}
    sc = np.concatenate([np.asarray(v["score"]) for v in (tk.load_spheres(P, j) if mode == "spheres"
                                                         else tk.load_picks(P, j, keep_only=False)).values()])
    seen = dict(h0)
    for th in (float(np.quantile(sc, 0.6)), float(np.quantile(sc, 0.2)), float(np.quantile(sc, 0.9))):
        pth.set_threshold(P, j.id, th)
        h = _halves(P, j)
        shared = set(h) & set(seen)
        assert shared and all(h[k] == seen[k] for k in shared), th
        seen.update(h)
    pth.undo(P, j.id)
    h = _halves(P, j)
    assert all(h[k] == seen[k] for k in h)


def test_new_picks_on_a_kept_object_join_its_half():
    """inherit_halves: a uid kept keeps its half; a new pick on an object (touching spheres) that holds kept ones
    takes the half of the nearest kept pick, so one membrane is never in both halves; a new object keeps its split."""
    X = np.r_[np.c_[np.arange(10.0) * 10, np.zeros(10), np.zeros(10)],          # object A: spheres 0 and 1
              np.c_[np.arange(10.0) * 10 + 95, np.zeros(10), np.zeros(10)],
              np.c_[np.arange(10.0) * 10, np.full(10, 5000.0), np.zeros(10)]]    # object B, far away
    sph = np.r_[np.zeros(10), np.ones(10), np.full(10, 2)].astype(np.int32)
    new = tk.picks_table("TS", X, np.ones(30), sphere=sph, subset=np.r_[np.full(10, 1), np.full(10, 2),
                                                                        np.full(10, 1)])
    old = {c: np.asarray(v)[:10] for c, v in new.items()}
    old["subset"] = np.full(10, 2, np.int8)                  # sphere 0 was in half 2 before
    out, moved = tk.inherit_halves(old, new)
    assert (out["subset"][:10] == 2).all()                   # kept uids: their half
    assert (out["subset"][10:20] == 2).all()                 # new picks on the same object: with them
    assert (out["subset"][20:] == 1).all()                   # a new object: its own split
    assert moved == 10                                       # sphere 0 differs from its own split


def test_old_sphere_job_keeps_old_halves_through_a_threshold_change(tomos):   # noqa: F811
    """A spheres job that picked before the per-uid record (pick_halves 1): a threshold change re-flags it the version-1 way -
    no record written, no halves_per_uid in its summary, so its extraction regroups by object as before."""
    P, j2 = tomos
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                         dict(mode="spheres", radius_min_a=20.0, radius_max_a=40.0, shell_width_a=20.0, ctf=False,
                              spacing_a=15.0))
    tomojobs.tomo_registry()["TomoPick"].run(P, j)
    rec = P.job(j.id).find(tk.HALVES_FILE)                   # made old: no record, no decision, no summary key
    os.remove(rec)
    jj = P.job(j.id)
    jj.params.pop(tk.HALVES_PARAM, None)
    P.update_params(jj, **{tk.HALVES_PARAM: None})
    P.write_summary(jj, {k: v for k, v in P.summary_of(jj).items() if k != tk.HALVES_KEY})
    sp = tk.load_spheres(P, j)
    top = sorted(float(x) for v in sp.values() for x in v["score"])
    pth.set_threshold(P, j.id, top[len(top) // 2])
    jj = P.job(j.id)
    assert jj.params.get(tk.HALVES_PARAM) == 1
    assert not jj.find(tk.HALVES_FILE)
    regroup = jj.type == "TomoPick" and jj.params.get("mode") in ("spheres", "annotations") and \
        not P.summary_of(jj).get(tk.HALVES_KEY)              # (TomoExtract's `regroup`, tomo_extract._extract_pass)
    assert regroup


def test_blob_threshold_splits_a_crowded_candidate_list():
    """Blob candidates of a crowded tomogram are mostly particles: the split (blob_threshold) lands between the two
    score populations, where median + 4 robust sd of the lower 80 % (auto_threshold) kept almost none."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0.05, 0.01, 1500)
    parts = rng.normal(0.12, 0.015, 3500)
    s = np.r_[noise, parts]
    th = tk.blob_threshold(s)
    assert 0.07 < th < 0.11
    assert (parts >= th).mean() > 0.9 and (noise >= th).mean() < 0.1
    assert (parts >= tk.auto_threshold(s)).mean() < 0.5        # the earlier rule: most particles below it


def test_blob_threshold_rule_setting_picks_the_rule():
    """blob_threshold split takes blob_threshold's split, noise the old candidate-noise rule."""
    rng = np.random.default_rng(1)
    s = np.r_[rng.normal(0.05, 0.01, 1500), rng.normal(0.12, 0.015, 3500)]
    cols = dict(score=s, x_a=np.zeros(len(s)), y_a=np.zeros(len(s)), z_a=np.zeros(len(s)))
    for rule, want in (("split", tk.blob_threshold(s)), ("noise", tk.auto_threshold(s))):
        st = tk.TomoPickSettings(mode="blob", diameter_a=280.0, blob_threshold=rule)
        _, th, info = tk._keep_series(st, dict(cols), {}, None)
        assert abs(th - want) < 1e-9 and info["how"] == ("blob_split" if rule == "split" else "auto")


def test_blob_threshold_edge_cases():
    """Scores that are not finite are left out (np.histogram refuses them), few finite scores take auto_threshold's
    rule, and equal scores give that score (all kept)."""
    rng = np.random.default_rng(2)
    s = np.r_[rng.normal(0.05, 0.01, 1500), rng.normal(0.12, 0.015, 3500)]
    assert tk.blob_threshold(np.r_[s, np.nan, np.inf, -np.inf]) == tk.blob_threshold(s)
    few = np.r_[rng.normal(0, 1, 10), np.full(30, np.nan)]
    assert tk.blob_threshold(few) == tk.auto_threshold(few[np.isfinite(few)])
    assert abs(tk.blob_threshold(np.full(50, 0.3)) - 0.3) < 1e-9
