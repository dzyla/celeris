# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The angular distribution: each test failed on an earlier version of the code, for the reason its docstring gives
(CPU; the page's part runs with node).

    CELERIS_DEVICE=cpu pytest -q tests/test_angdist_review.py
"""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from celeris import angdist, figjson, plots3d

WEB = os.path.join(os.path.dirname(figjson.__file__), "web")
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _node(script: str, data) -> dict:
    p = subprocess.run(["node", "-e", script, os.path.join(WEB, "angdist.js")], input=json.dumps(data),
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def test_an_export_is_bounded_by_its_whole_raster():
    """Only the width of a PNG was limited: a grid of 24 class maps 500 mm wide at 600 dpi (11,811 pixels across,
    allowed) is 33,000 pixels high - 390 million pixels in the dashboard's memory - and SVG / PDF, which rasterise the
    bins at 600 dpi or more, had no limit at all. Every format is refused past MAX_TOTAL_PIXELS, with the reason."""
    H = np.ones((72, 36))
    big = [dict(label=f"class {k + 1}", counts=H) for k in range(24)]
    for fmt in ("png", "svg", "pdf"):
        with pytest.raises(ValueError, match="million"):
            angdist.render(**angdist.clean(dict(panels=big, format=fmt, dpi=600, width_mm=500)))
    # the bound is the product, whatever the format: never more pixels than it, never fewer dpi than asked for
    assert angdist.raster_dpi("png", 300, (7.0, 4.0)) == 300
    assert angdist.raster_dpi("svg", 150, (7.0, 4.0)) == 600
    at = angdist.raster_dpi("pdf", 150, (7.0, 30.0))
    assert 150 <= at < 600 and 7.0 * 30.0 * at * at <= angdist.MAX_TOTAL_PIXELS * (1 + 1e-9)
    with pytest.raises(ValueError, match="at most"):
        angdist.raster_dpi("pdf", 600, (7.0, 30.0))
    # a paper's figure still draws: two columns at 600 dpi, one map and six
    assert angdist.render(**angdist.clean(dict(panels=big[:6], format="png", dpi=600, width_mm=180)))[:4] == b"\x89PNG"


def test_route_refuses_a_figure_too_large(tmp_path, monkeypatch):
    """... and the page gets a 400 with the reason, not a server out of memory."""
    pytest.importorskip("httpx")
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = np.ones((72, 36)).tolist()
    r = c.post("/api/project/angdist/image", json=dict(panels=[dict(counts=H)] * 24, format="pdf", dpi=600,
                                                       width_mm=500))
    assert r.status_code == 400 and "million" in r.text and "dpi" in r.text, r.text[:300]


def test_class_probabilities_are_the_weights(tmp_path, monkeypatch):
    """Histograms counted hard assignments and the saved counts were integers: a particle 51 % in a class counted as
    much as one 99 % in it. With weights a particle counts its probability, the counts stay fractions in the figure's
    data, and the class grid draws them."""
    monkeypatch.setenv("CELERIS_THEMES", "dark")
    rot, tilt = np.array([10.0, 10.0, 100.0]), np.array([60.0, 60.0, 120.0])
    H = angdist.histogram(rot, tilt, weights=[0.51, 0.99, 0.25])[0]
    assert H.sum() == pytest.approx(1.75) and H.max() == pytest.approx(1.5)
    rec = angdist.record(rot, tilt, "class 1", weights=[0.51, 0.99, 0.25])
    assert rec["n"] == 1.75 and np.asarray(rec["counts"]).sum() == pytest.approx(1.75)      # (not truncated to 1)
    assert isinstance(angdist.record(rot, tilt)["counts"][0][0], int)                       # counts of whole particles: ints
    rng = np.random.default_rng(0)
    r, t = rng.uniform(-180, 180, 400), np.rad2deg(np.arccos(rng.uniform(-1, 1, 400)))
    w = rng.uniform(0.3, 1.0, 400)
    path = str(tmp_path / "views_classes.png")
    plots3d.views_grid_figure(path, [("class 1", r, t, None, w), ("class 2", r, t, None, 1 - w)], "x")
    a = json.load(open(figjson.json_path(path), encoding="utf-8"))["angdist"]
    assert [p["n"] for p in a["panels"]] == [pytest.approx(w.sum(), abs=0.01), pytest.approx((1 - w).sum(), abs=0.01)]
    assert np.asarray(a["panels"][0]["counts"]).sum() == pytest.approx(w.sum(), abs=0.05)
    # the export takes them as they are
    assert angdist.render(**angdist.clean(dict(panels=a["panels"], format="png", dpi=100, width_mm=120)))[:4] == b"\x89PNG"


POLES = """
const A = require(process.argv[1]);
const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify({H: A.fromBins(d.idx, d.nlon, d.nlat, 'x'), notes: d.syms.map(s => A.symNote(s)), label: A.scaleOf([[[1, 1]]], 'log', 'uniform').label,
  top: A.scaleOf([d.one], 'log', 'uniform', true)}));
"""


def test_a_pole_is_one_direction():
    """Four poses at tilt 0 with rot 0, 90, 180 and -90 are one viewing direction, but fell into four bins by their rot
    (and tilt 180 likewise): the polar cap counts each of them evenly over the bins that meet at the pole, whatever
    the rot."""
    a = angdist.histogram([0, 90, 180, -90], [0, 0, 0, 0])[0]
    b = angdist.histogram([33, 33, 33, 33], [0, 0, 0, 0])[0]
    assert np.allclose(a, b) and a.sum() == pytest.approx(4)
    assert np.allclose(a[:, -1], 4 / 72) and not a[:, :-1].any()          # (the row at cos tilt = 1: all of it)
    s = angdist.histogram([0, 120], [180, 180])[0]
    assert np.allclose(s[:, 0], 2 / 72) and not s[:, 1:].any()
    from celeris import diagnostics as dg              # views.json keeps the shares (was: truncated to 0)
    assert np.asarray(dg.angular_histogram(np.array([0.0, 90.0]), np.array([0.0, 0.0]))["counts"]).sum() == pytest.approx(2, abs=1e-2)
    assert isinstance(dg.angular_histogram(np.array([10.0]), np.array([50.0]))["counts"][0][0], int)
    # just off the pole rot counts again
    assert angdist.histogram([0, 90], [1.0, 1.0])[0].max() == 1
    assert list(angdist.bin_index([5, 5, 5, np.nan], [0, 180, 90, 90])) == [angdist.NORTH, angdist.SOUTH,
                                                                             37 * 36 + 18, angdist.MISSING]


@node
def test_page_counts_the_servers_bins_and_says_the_same():
    """The page binned rounded angles itself: rot 4.96 was sent as 5.0 and crossed a bin edge, a missing angle (null)
    became 0 by JavaScript's isFinite, and its poles went by rot. It now counts the bin the server gives each pick
    (bin_index: one rule), null stays missing, and its words about symmetry and its label are the module's."""
    rng = np.random.default_rng(1)
    rot = np.concatenate([rng.uniform(-180, 180, 500), [4.96, 0, 77, 200, np.nan]])
    tilt = np.concatenate([np.rad2deg(np.arccos(rng.uniform(-1, 1, 500))), [90, 0, 0, 180, 90]])
    idx = angdist.bin_index(rot, tilt)
    assert idx[500] == 36 * 36 + 18                        # 4.96 deg: the bin below 5 (i = 36), not the one from 5 on
    one = np.zeros((360, 180)); one[3, 7] = 1
    syms = ["C1", "C4", "D2", "T", "O", "I", "c7", ""]
    out = _node(POLES, dict(idx=[None if v == angdist.MISSING else int(v) for v in idx] + [None, "5"], nlon=72, nlat=36,
                            syms=syms, one=one.tolist()))
    want = angdist.histogram(rot, tilt)[0]
    assert np.allclose(np.asarray(out["H"]["counts"]), want) and out["H"]["n"] == 504     # (null, "5", NaN: nowhere)
    assert want.sum() == pytest.approx(504)
    assert out["notes"] == [angdist.sym_note(s) for s in syms]
    assert out["label"] == angdist.QUANTITY_LABEL["uniform"]
    # full range reaches a lone particle in the finest bins the export takes (2^16 x uniform), not 1,024 x
    sc = angdist.scale_of([one], "log", "uniform", full=True)
    assert sc["vmax"] == 16 and out["top"]["vmax"] == 16 and angdist.values(one, "log", "uniform", sc)[3, 7] < 16
    from celeris import micview
    src = open(micview.__file__, encoding="utf-8").read()
    assert "angdist.bin_index(p[\"rot\"], p[\"tilt\"])" in src and "np.round(np.asarray(p[\"rot\"]" not in src
    assert "fromAngles" not in open(os.path.join(WEB, "angdist.js"), encoding="utf-8").read()


def test_the_legend_names_what_uniform_is():
    """Views spread evenly over the asymmetric unit of a C4 particle read about 4 x uniform, and nothing said that the
    reference is the whole sphere: the label, the figure's caption and the symmetry note say it, with the factor."""
    assert "over the whole sphere" in angdist.QUANTITY_LABEL["uniform"]
    for sym, n in (("C4", 4), ("D2", 4), ("D7", 14), ("T", 12), ("O", 24), ("I", 60)):
        assert angdist.sym_order(sym) == n and f"{n}× uniform" in angdist.sym_note(sym) and "whole sphere" in angdist.sym_note(sym)
    assert angdist.sym_note("C1") == "" and angdist.sym_note("") == "" and angdist.sym_order("X9") == 1
    rng = np.random.default_rng(2)                        # the number the note gives: one quarter of the sphere filled
    H = angdist.histogram(rng.uniform(0, 90, 200000), np.rad2deg(np.arccos(rng.uniform(-1, 1, 200000))))[0]
    d = angdist.density(H, "uniform")
    assert np.median(d[d > 0]) == pytest.approx(4.0, rel=0.05)


def _tm(tmp_path):
    from test_tm2d_job_review import _finished, _tm_project
    prj, mc, tj, (mid,) = _tm_project(tmp_path)
    n = 6
    r = dict(xy_a=np.array([(60.0 + 60 * k, 60.0 + 60 * k) for k in range(n)]), z=np.array([9.0, 9.2, 9.4, 12.0, 12.5, 13.0]),
             local_std=np.ones(n), mean=np.zeros(n), cc=np.ones(n), rot=np.array([10.0, 20, 30, 100, 110, 120]),
             tilt=np.array([30.0, 30, 30, 120, 120, 120]), psi=np.zeros(n), dz=np.zeros(n), ctf=(12000.0, 12000.0, 0.0),
             threshold=8.0)
    return prj, _finished(prj, tj, [mid], [r]), mid


def test_a_new_threshold_remakes_the_saved_distribution(tmp_path, monkeypatch):
    """Applying a threshold changed the kept picks and left tm.plot.json's angular distribution as the run drew it, so
    the page's whole-job map and a figure saved from it showed the earlier picks. The saved counts are the picks kept
    now; so are the ones the page asks for (job_panels)."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from celeris import pickthreshold
    prj, j, mid = _tm(tmp_path)
    js = j.out("tm.plot.json")
    stale = angdist.record([10, 20, 30, 100, 110, 120], [30, 30, 30, 120, 120, 120], "kept picks")
    json.dump(dict(axes=[], angdist=dict(sym="C1", whole=False, panels=[stale])), open(js, "w"))
    pickthreshold.set_threshold(prj, j, 11.0, choice="here")
    j = prj.job(j.id)
    keep = np.asarray(prj.table(j, "picks").read(["keep"])["keep"], bool)
    assert keep.sum() == 3
    p = json.load(open(js, encoding="utf-8"))["angdist"]["panels"][0]
    want = angdist.histogram([100, 110, 120], [120, 120, 120])[0]
    assert p["n"] == 3 and np.array_equal(np.asarray(p["counts"]), want)
    a = angdist.job_panels(prj, j)
    assert a["panels"][0]["n"] == 3 and np.array_equal(np.asarray(a["panels"][0]["counts"]), want) and not a["whole"]


def test_the_micrographs_picks_reach_the_page_as_bins(tmp_path, monkeypatch):
    """The payload of a micrograph's picks carried rot / tilt rounded to 0.1 deg for the page to bin; it carries each
    pick's bin."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from celeris import micview
    prj, j, mid = _tm(tmp_path)
    V = micview.picks_of(prj, j, prj.movie(mid)["stem"])["view"]
    assert set(V) == {"bin", "nlon", "nlat"} and (V["nlon"], V["nlat"]) == (angdist.NLON, angdist.NLAT)
    assert V["bin"] == angdist.bin_index([10, 20, 30, 100, 110, 120], [30, 30, 30, 120, 120, 120]).tolist()


def test_a_filter_preview_and_an_apply_redraw_the_orientations():
    """Trying a filter redrew the micrograph and the counts but not the angular map of its picks, and the whole job's
    map was read once from the saved file: a changed rule redraws it, an Apply asks for the job's picks again."""
    js = open(os.path.join(WEB, "tm.js"), encoding="utf-8").read()
    set_rules = re.search(r"const setRules = rl2 => \{([^\n]*)\};", js).group(1)
    side = re.search(r"const sidePlots = async \(\) => \{\n([^\n]*)", js).group(1)
    assert "sidePlots()" in set_rules and "angPlot(m)" in side          # (sidePlots draws the micrograph's map)
    assert len(re.findall(r"if \(!d\) \{[^\n]*return; \}\n\s*angJob\(\);", js)) == 1          # the one Apply (threshold, FDR)
    assert "/api/project/angdist/job?job=${j.id}&figure=tm" in js and "tm\\.plot\\.json" not in js


def test_a_job_without_saved_counts_still_gets_the_map(tmp_path, monkeypatch):
    """A figure drawn before its counts were kept (no "angdist" in its plot.json, or no plot.json) got no colour
    controls and no Save figure. The page asks for the counts of the job's stored poses: one map, or one per class
    with each particle counted by its probability of its class."""
    pytest.importorskip("httpx")
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    rng = np.random.default_rng(4)
    n = 60
    cols = dict(uid=np.arange(n, dtype=np.int64), rot=rng.uniform(-180, 180, n).astype(np.float32),
                tilt=rng.uniform(1, 179, n).astype(np.float32), psi=np.zeros(n, np.float32))
    r3 = prj.new_job("Refine3D", dict(sym="C2"), [], "r")
    prj.table(r3, "particles").write(cols, np.ones(n, np.uint32))
    cls = (np.arange(n) % 2).astype(np.int16)
    p1 = rng.uniform(0.5, 1.0, n).astype(np.float32)
    hr = prj.new_job("HeteroRefine", dict(sym="C1"), [], "h")
    prj.table(hr, "particles").write(dict(cols, cls=cls, prob_1=np.where(cls == 0, p1, 1 - p1).astype(np.float32),
                                          prob_2=np.where(cls == 1, p1, 1 - p1).astype(np.float32)), np.ones(n, np.uint32))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    a = c.get(f"/api/project/angdist/job?job={r3.id}&figure=views").json()
    assert a["sym"] == "C2" and a["whole"] and len(a["panels"]) == 1 and a["panels"][0]["n"] == n
    assert np.array_equal(np.asarray(a["panels"][0]["counts"]), angdist.histogram(cols["rot"], cols["tilt"])[0])
    b = c.get(f"/api/project/angdist/job?job={hr.id}&figure=views_classes").json()
    assert [p["label"] for p in b["panels"]] == ["class 1", "class 2"]
    assert b["panels"][0]["n"] == pytest.approx(float(p1[cls == 0].sum()), abs=0.01)       # by probability, not 30
    assert len(c.get(f"/api/project/angdist/job?job={hr.id}&figure=views").json()["panels"]) == 1
    assert c.get(f"/api/project/angdist/job?job={r3.id}&figure=tm").status_code == 404
    assert c.get(f"/api/project/angdist/job?job={r3.id}&figure=x").status_code == 400
    assert c.get("/api/project/angdist/job?job=999&figure=views").status_code == 404
    # the answer goes through the same export
    r = c.post("/api/project/angdist/image", json=dict(panels=b["panels"], format="svg", sym=b["sym"]))
    assert r.status_code == 200 and b"<svg" in r.content[:600]
    dash = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert len(re.findall(r"angDist\(box, await angSpec\(spec, j, f\)", dash)) == 3 and "await angSpec(null, j, f)" in dash


def test_the_export_is_drawn_in_the_figure_theme(monkeypatch):
    """The export set the theme by hand and named its page "white": it draws inside plotstyle.in_theme with the page
    colour plotstyle gives (the surface in the dark theme, the white sheet in the light one), and leaves the default
    theme behind even when drawing fails."""
    from celeris import plotstyle
    src = open(angdist.__file__, encoding="utf-8").read()
    assert '"white"' not in src and "plotstyle.in_theme(theme)" in src and "plotstyle.page()" in src
    H = np.ones((72, 36))
    for theme, want in (("light", plotstyle.PAPER), ("dark", plotstyle._TOKENS["dark"]["surface"])):
        import io
        from matplotlib import image as mi
        px = mi.imread(io.BytesIO(angdist.render([dict(counts=H)], "png", 80, 120, theme=theme)))[1, 1, :3]
        assert np.allclose(px, [int(want[i:i + 2], 16) / 255 for i in (1, 3, 5)], atol=0.01)
        assert plotstyle.T.name == plotstyle.DEFAULT
    monkeypatch.setattr(angdist, "figure", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError):
        angdist.render([dict(counts=H)], "png", 80, 120, theme="light")
    assert plotstyle.T.name == plotstyle.DEFAULT


def test_a_class_report_counts_by_class_probability(tmp_path):
    """The per-class maps of a refinement with classes counted every particle once. With the classes' probabilities
    (class_post) a particle counts its probability of its class; probabilities of another row count are ignored, not
    an error in a finished refinement's report."""
    import torch
    from test_reports import _inputs
    from celeris.jobs import refinement_report
    A, hist, f, maps, masks = _inputs(K=3)
    n = len(A)
    cls = np.arange(n) % 3
    post = np.full((n, 3), 0.2)
    post[np.arange(n), cls] = 0.6

    def panels(d, **k):
        os.makedirs(d)
        refinement_report(str(d), "test", "C1", 100.0, 100.0 / 32, A, A, torch.zeros(n, 2), np.random.rand(n),
                          np.ones(n, bool), hist, fsc={f"class{k + 1}": f for k in range(3)}, resolution_a=6.0,
                          maps=maps, masks=masks, cls=cls, class_labels=["class 1", "class 2", "class 3"],
                          class_res=[6.0, 7.0, float("nan")], **k)
        return json.load(open(os.path.join(d, "views_classes.plot.json"), encoding="utf-8"))["angdist"]["panels"]
    assert [p["n"] for p in panels(tmp_path / "w", class_post=post)] == [pytest.approx(0.6 * n / 3)] * 3
    assert [p["n"] for p in panels(tmp_path / "h")] == [n // 3] * 3
    assert [p["n"] for p in panels(tmp_path / "bad", class_post=post[:10])] == [n // 3] * 3
