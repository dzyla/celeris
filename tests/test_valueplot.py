# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Select by values on 2D plots (filtersel regions, valueplot_api): polygons tested per particle (inside / outside, on
log axes, holes by subtracting, invert), the 2D histogram's binning against numpy's, the Select job made from a
polygon holding exactly the particles inside it, its params making the same set again, the dashboard endpoints, and
a million particles binned and tested in well under a second each."""
import time

import numpy as np
import pandas as pd
import pytest

from celeris import filtersel as fs
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project

SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]
INNER = [[4, 4], [6, 4], [6, 6], [4, 6]]


def _df(x, y, **more):
    return pd.DataFrame(dict(uid=np.arange(len(x)), a=np.asarray(x, float), b=np.asarray(y, float), **more))


def test_polygon_inside_outside_holes_invert():
    df = _df([5, 1, 11, -1, 5, 9.9, np.nan], [5, 1, 5, 5, 11, 9.9, 5])
    box = dict(x="a", y="b", op="add", kind="box", poly=SQUARE)
    assert fs.region_mask(df, [box]).tolist() == [True, True, False, False, False, True, False]
    # a triangle: (1, 1) is inside its lower-left half, (9.9, 9.9) is not
    tri = dict(x="a", y="b", op="add", poly=[[0, 0], [10, 0], [0, 9]])
    assert fs.region_mask(df, [tri]).tolist() == [False, True, False, False, False, False, False]
    # a hole: the square minus the inner square; a second region adds (11, 5) back
    hole = [box, dict(x="a", y="b", op="sub", poly=INNER)]
    assert fs.region_mask(df, hole).tolist() == [False, True, False, False, False, True, False]
    plus = hole + [dict(x="a", y="b", op="add", poly=[[10.5, 4], [12, 4], [12, 6], [10.5, 6]])]
    assert fs.region_mask(df, plus).tolist() == [False, True, True, False, False, True, False]
    # starting with a subtraction: every particle but those inside; invert: the others
    assert fs.region_mask(df, [dict(x="a", y="b", op="sub", poly=INNER)]).tolist() == [False] + [True] * 6
    assert fs.region_mask(df, [box], invert=True).tolist() == [False, False, True, True, True, False, True]
    assert fs.region_mask(df, []).all()                                    # no region: everything
    # AND the ranges
    m = fs.mask(df, [dict(col="a", min=2, max=None)], [box])
    assert m.tolist() == [True, False, False, False, False, True, False]
    with pytest.raises(ValueError):
        fs.region_mask(df, [dict(x="a", y="nope", poly=SQUARE)])
    with pytest.raises(ValueError):
        fs.region_mask(df, [dict(x="a", y="b", poly=[[0, 0], [1, 1]])])


def test_polygon_on_log_axes():
    """A region drawn on a log axis has straight edges in log10, not in linear units: the same corners choose other
    particles on linear axes."""
    df = _df([10, 10, 0.0, 1000], [50, 20, 5, 5])
    tri = dict(x="a", y="b", xlog=True, ylog=True, op="add", poly=[[1, 1], [100, 1], [100, 1000]])
    # in log10: corners (0, 0), (2, 0), (2, 3); the edge y = 1.5 x; (1, log 50 = 1.70) is above it: outside,
    # (1, log 20 = 1.30) below it: inside; x = 0 is off a log axis; x = 1000 beyond the triangle
    assert fs.region_mask(df, [tri]).tolist() == [False, True, False, False]
    lin = dict(tri, xlog=False, ylog=False)                                 # the same corners in linear units
    assert fs.region_mask(df, [lin]).tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="above 0"):
        fs.check_regions(df, [dict(tri, poly=[[0, 1], [100, 1], [100, 1000]])])


def test_density_binning_matches_numpy():
    g = np.random.default_rng(1)
    x, y = g.normal(0, 1, 5000), g.gamma(2, 1, 5000)
    df = _df(x, y, cls=g.integers(0, 3, 5000).astype(float), v=g.uniform(0, 1, 5000))
    d = fs.density(df, "a", "b", bins=37, robust=False)
    h, xe, ye = np.histogram2d(x, y, bins=37, range=[[x.min(), x.max()], [y.min(), y.max()]])
    assert np.array_equal(np.asarray(d["counts"]), h.T) and d["shown"] == 5000
    assert np.allclose(d["xedges"], xe) and np.allclose(d["yedges"], ye)
    # robust range: 0.5 - 99.5 %, the particles beyond are off the plot (not piled into the edge bins)
    r = fs.density(df, "a", "b", bins=40)
    lo, hi = np.percentile(x, [0.5, 99.5])
    assert r["xr"] == pytest.approx([lo, hi]) and 4800 < r["shown"] < 5000 == r["n"]
    # log axes: edges in log10, the selection's counts within all counts
    keep = fs.mask(df, [dict(col="a", min=0, max=None)])
    lg = fs.density(df, "a", "b", bins=30, ylog=True, keep=keep)
    assert lg["yr"][0] == pytest.approx(np.percentile(np.log10(y), 0.5)) and lg["kept"] == int(keep.sum())
    assert (np.asarray(lg["sel"]) <= np.asarray(lg["counts"])).all() and np.asarray(lg["sel"]).sum() <= keep.sum()
    # colour: mean per bin, or the most common class per bin
    cm = fs.density(df, "a", "b", bins=8, robust=False, color="v")
    b = fs.bin_index(x, y, 8, 8, cm["xr"], cm["yr"])
    k0 = b == 0
    assert cm["cvalue"][0][0] == pytest.approx(df["v"][k0].mean(), abs=1e-5)
    ck = fs.density(df, "a", "b", bins=8, robust=False, color="v", keep=keep)          # a selection: its own mean
    top = int(np.bincount(b[(b >= 0) & keep]).argmax())
    assert ck["cvalue"][top // 8][top % 8] == pytest.approx(df["v"][(b == top) & keep].mean(), abs=1e-5)
    assert ck["cvalue"][0][0] is None                                     # (no selected particle in that bin)
    cc = fs.density(df, "a", "b", bins=8, robust=False, color="cls")
    assert cc["levels"] == [0.0, 1.0, 2.0] and cc["cvalue"][0][0] == np.bincount(df["cls"][k0].astype(int)).argmax()
    p = fs.points(df, "a", "b", keep, "cls", max_points=1000, seed=2)
    assert len(p["x"]) == 1000 and p["sampled"] and p["levels"] == [0.0, 1.0, 2.0]
    assert np.array_equal(p["sel"].astype(bool), keep[np.isin(df["uid"], p["uid"])])


def test_million_particles_fast():
    g = np.random.default_rng(0)
    n = 1_000_000
    df = _df(g.normal(0, 1, n), g.lognormal(0, 1, n), c=g.uniform(0, 1, n))
    lasso = dict(x="a", y="b", ylog=True, op="add",
                 poly=[[np.cos(t) * 1.5, 10 ** np.sin(t)] for t in np.linspace(0, 2 * np.pi, 120, endpoint=False)])
    fs.density(df.iloc[:1000], "a", "b")                                   # (imports)
    # CPU time of this process, not wall time: a loaded test machine (load 120, 14 workers) took 2.1 s of wall time
    t0 = time.process_time()
    keep = fs.mask(df, [dict(col="c", min=0.1, max=None)], [lasso, dict(lasso, op="sub", poly=INNER)])
    t_mask = time.process_time() - t0
    t0 = time.process_time()
    d = fs.density(df, "a", "b", bins=150, ylog=True, keep=keep, color="c")
    t_bin = time.process_time() - t0
    assert 0.2 * n < keep.sum() < 0.9 * n and d["kept"] == keep.sum()
    assert t_mask < 2.0 and t_bin < 2.0, (t_mask, t_bin)       # (0.1-0.2 s each on a workstation)


def _project(tmp_path, n=300, per_particle_defocus=False):
    """Import -> MotionCtf -> Extract with n particles of known score and position on two micrographs (and a defocus
    of their own, +-500 A about the micrograph's, with per_particle_defocus)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    prj = Project(str(tmp_path / "prj"))
    movies = []
    for i in range(2):
        f = tmp_path / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), 1.0, (4096, 4096),
                           pp.CTFFit(15000.0 + 5000 * i, 14000.0 + 5000 * i, 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=16, out_apix=4.0, box_a_used=64.0, particle_a=40.0),
                     [mc], "sim")
    g = np.random.default_rng(3)
    for i, mid in enumerate(mids):
        k = n // 3 if i == 0 else n - n // 3
        xy = g.uniform(100, 4000, (k, 2))
        cols = dict(score=g.uniform(0, 1, k).astype(np.float32))
        if per_particle_defocus:
            off = g.uniform(-500, 500, k)
            cols.update(defocus_u=(15000.0 + 5000 * i + off).astype(np.float32),
                        defocus_v=(14000.0 + 5000 * i + off).astype(np.float32))
        prj.add_particles(ex, mid, xy, g.standard_normal((k, 16, 16)).astype(np.float32), 4.0, columns=cols)
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=16))
    return prj, ex


def test_select_from_polygon_and_remake(tmp_path):
    prj, ex = _project(tmp_path)
    v = fs.values(prj, ex)
    assert {"score", "x_a", "y_a", "movie_id", "mic_particles", "defocus"} <= set(v.columns)
    hs = {h["name"]: h for h in fs.histograms(v)}
    assert hs["movie_id"]["categorical"] and hs["movie_id"]["levels"] == sorted(v["movie_id"].unique().tolist())
    assert hs["score"]["positive"] and not hs["score"]["categorical"]
    lasso = [[500, 0.1], [3500, 0.2], [3000, 0.9], [800, 0.7]]
    regions = [dict(x="x_a", y="score", op="add", kind="lasso", poly=lasso),
               dict(x="x_a", y="score", op="sub", kind="box", poly=[[1500, 0.3], [2500, 0.3], [2500, 0.6], [1500, 0.6]])]
    rules = [dict(col="y_a", min=1000.0, max=None)]
    from matplotlib.path import Path
    pts = v[["x_a", "score"]].to_numpy(np.float64)
    want = (Path(np.asarray(lasso, float)).contains_points(pts)
            & ~((pts[:, 0] >= 1500) & (pts[:, 0] <= 2500) & (pts[:, 1] >= 0.3) & (pts[:, 1] <= 0.6))
            & (v["y_a"].to_numpy() >= 1000))
    assert 10 < want.sum() < len(v) - 10
    sel = fs.select_by_values(prj, ex, rules, regions=regions)
    assert set(prj.selected_uids(sel)) == set(v["uid"][want])
    assert set(prj.selected_uids(sel, rejected=True)) == set(v["uid"][~want])
    p = prj.job(sel.id).params
    assert p["rules"] == [dict(col="y_a", min=1000.0, max=None)] and len(p["regions"]) == 2 and p["invert"] is False
    assert p["regions"][1]["op"] == "sub" and p["regions"][0]["poly"] == [[float(a), float(b)] for a, b in lasso]
    assert "lasso on x on the micrograph" in p["note"] and "minus box" in p["note"]
    again = fs.remake(prj, sel)
    assert again.id != sel.id and np.array_equal(np.sort(prj.selected_uids(again)), np.sort(prj.selected_uids(sel)))
    inv = fs.select_by_values(prj, ex, [], regions=regions, invert=True)
    inside = fs.region_mask(v, regions)
    assert set(prj.selected_uids(inv)) == set(v["uid"][~inside])
    # a Select of that Select narrows on its own particles
    v2 = fs.values(prj, sel)
    assert len(v2) == want.sum() and set(v2["uid"]) == set(v["uid"][want])
    with pytest.raises(ValueError, match="at least one"):
        fs.select_by_values(prj, ex, [], regions=[])
    with pytest.raises(ValueError, match="not made by values"):
        fs.remake(prj, ex)

    # the dashboard: count, density, points, gallery and Save through the endpoints
    from fastapi.testclient import TestClient
    from celeris import webapp
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    body = dict(job=ex.name, rules=rules, regions=regions)
    q = c.post("/api/project/filter", json=body).json()
    assert q == dict(kept=int(want.sum()), total=len(v))
    d = c.post("/api/project/valueplot/density", json=dict(body, x="x_a", y="score", bins=20, range="all")).json()
    assert np.asarray(d["counts"]).sum() == len(v) and np.asarray(d["sel"]).sum() == want.sum() == d["kept"]
    import base64
    pr = c.post("/api/project/valueplot/points", json=dict(body, x="x_a", y="score", color="movie_id")).json()
    xs = np.frombuffer(base64.b64decode(pr["x"]), np.float32)
    ss = np.frombuffer(base64.b64decode(pr["sel"]), np.uint8)
    assert len(xs) == len(v) == pr["count"] and np.array_equal(ss.astype(bool), want) and len(pr["levels"]) == 2
    assert np.allclose(xs, v["x_a"].to_numpy(np.float32))
    gal = c.post("/api/project/valueplot/gallery", json=dict(body, n=6)).json()
    assert len(gal["tiles"]) == 6 and gal["selected"] == want.sum()
    assert {t["uid"] for t in gal["tiles"]} <= set(v["uid"][want])
    # the Extract page's particles at both ends of a value: the n lowest and highest, sorted, each with its value
    cols = c.post("/api/project/valueplot/ends", json=dict(job=ex.name)).json()["columns"]
    assert cols[0]["name"] == "score" and not {"uid", "x_a", "movie_id"} & {x["name"] for x in cols}
    e = c.post("/api/project/valueplot/ends", json=dict(job=ex.name, col="score", n=4)).json()
    sc = np.sort(v["score"].to_numpy(np.float64))
    assert [t["value"] for t in e["low"]] == pytest.approx(sc[:4].tolist(), rel=1e-6)
    assert [t["value"] for t in e["high"]] == pytest.approx(sc[::-1][:4].tolist(), rel=1e-6)
    assert e["valid"] == len(v) and e["percentiles"]["p50"] == pytest.approx(float(np.median(sc)))
    assert not {t["uid"] for t in e["low"]} & {t["uid"] for t in e["high"]}
    assert c.post("/api/project/valueplot/ends", json=dict(job=ex.name, col="uid")).status_code == 400
    h1 = c.post("/api/project/valueplot/hist1d", json=body).json()
    assert h1["kept"] == want.sum() and all(sum(v) == want.sum() for v in h1["counts"].values())
    assert c.post("/api/project/valueplot/hist1d", json=dict(job=ex.name)).json()["counts"] == {}
    bad = c.post("/api/project/valueplot/density", json=dict(body, x="x_a", y="nope"))
    assert bad.status_code == 400
    s = c.post("/api/project/filter", json=dict(body, save=True, label="poly")).json()
    sj = prj.job(s["job"])
    assert set(prj.selected_uids(sj)) == set(v["uid"][want]) and sj.params["regions"][0]["kind"] == "lasso"


def test_micrograph_number_crowding_and_defocus_offset(tmp_path):
    """Values for the plots: the micrograph (number, a group to colour by), particles per micrograph, and with a
    per-particle defocus (CtfRefine, TemplateMatch's depth) the defocus relative to the micrograph's own; a copy of
    the micrograph's defocus has no offset to plot."""
    prj, ex = _project(tmp_path)
    v = fs.Values(prj, ex)
    mid = v["movie_id"]
    assert sorted(np.unique(mid).tolist()) == sorted(prj.movies()["id"].tolist())
    assert np.array_equal(v["mic_particles"], np.where(mid == mid[0], (mid == mid[0]).sum(), (mid != mid[0]).sum()))
    assert not v.has("defocus_offset_a")                                  # no per-particle defocus
    prj2, ex2 = _project(tmp_path / "b", per_particle_defocus=True)
    v2 = fs.Values(prj2, ex2)
    assert v2.has("defocus_offset_a")
    mi = prj2.micrographs(ex2.params["micrographs"])
    mic = dict(zip(mi["movie_id"].tolist(), (0.5 * (mi["defocus_u"] + mi["defocus_v"])).tolist()))
    want = v2["defocus"] - np.array([mic[m] for m in v2["movie_id"]])
    assert np.allclose(v2["defocus_offset_a"], want) and np.abs(want).max() > 100
    h = {c["name"]: c for c in fs.histograms(v2)}
    assert h["defocus_offset_a"]["label"] == "defocus relative to its micrograph (Å)"
    assert not h["defocus_offset_a"]["positive"] and h["movie_id"]["categorical"]
