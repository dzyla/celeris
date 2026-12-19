# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament traces are cut where they lie on contamination of the micrograph's region map (filament.cut_at_junk; Pick
with filament_width_a and FilamentNet, setting region_filter): on a simulated micrograph (4096 A square at 4 A/px,
22 A / 60 deg helices 100 A wide) one filament runs through a contamination disc and ends just past a small second
one, another lies far from both. With the map, no segment centre lies on contamination (the trace checked between
its vertices too), the crossing filament stays one filament with the disc as a gap in its track length (one id, one
score: its pieces in one half set), the short end piece beyond the small disc is dropped (shorter than the tracer's
minimum), and the far filament keeps every segment. A clean map (all ice) changes nothing, nor does the map's edge
class, nor a map calling nearly everything junk (not believed: Extract's junk columns NaN, kept by range rules). The
network tracer cuts the same way; through a project, Pick -> Extract keeps the cut filament's id, priors, half set and
junk columns. A traced filament Pick refuses a region_filter change; a map in memory is used only for its contrast; a
FilamentNet job made before the setting cuts as a new one would (off on stain).

    CELERIS_DEVICE=cpu pytest -q tests/test_filament_junk.py
"""
import numpy as np
import pytest
import torch

from celeris import filament as fl
from celeris import filamentnet as fn
from celeris import regions as rg
from celeris.engine import Optics

OPTICS = Optics(300.0, 2.7, 0.07)
APIX, N, WIDTH, STEP = 4.0, 1024, 100.0, 66.0
DISCS = [((2048.0, 1200.0), 250.0), ((3400.0, 1200.0), 60.0)]     # (centre (x, y) A, radius A): contamination
MAP_APIX = 16.0


class _Ctf:
    defocus_u = defocus_v = 15000.0
    angle = 0.0


def _unit(r0=32.0, ext=(14.0, 18.0, 11.0), step=4.0):
    g = np.arange(-20, 20.1, step)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    ok = (X / ext[0]) ** 2 + (Y / ext[1]) ** 2 + (Z / ext[2]) ** 2 <= 1
    return np.stack([X[ok] + r0, Y[ok], Z[ok]], 1)


def _region_map(discs=DISCS, cls="contamination") -> rg.RegionMap:
    """A region map (16 A/px) of ice with discs of class cls (no contrast gates: fi None)."""
    n = int(N * APIX / MAP_APIX)
    yy, xx = (np.mgrid[:n, :n] + 0.5) * MAP_APIX
    junk = np.zeros((n, n), bool)
    for (cx, cy), r in discs:
        junk |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    p = np.zeros((5, n, n), np.float32)
    p[0] = ~junk
    p[rg.CLASSES.index(cls)] = junk
    return rg.RegionMap(torch.as_tensor(p), MAP_APIX, MAP_APIX, (N * APIX, N * APIX))


def _disc_gap(xy_a: np.ndarray, discs=DISCS) -> np.ndarray:
    """Distance (A) of each position from the nearest disc's edge."""
    return np.min([np.hypot(xy_a[:, 0] - cx, xy_a[:, 1] - cy) - r for (cx, cy), r in discs], 0)


@pytest.fixture(scope="module")
def mic():
    layout = [dict(centre_a=(2148.0, 1200.0), angle_deg=0.0, length_a=3000.0),      # x 648 - 3648: through both discs
              dict(centre_a=(1300.0, 2900.0), angle_deg=90.0, length_a=1400.0)]     # far from them
    m, _ = fl.simulate_filaments((N, N), APIX, 22.0, 60.0, _unit(), sigma_a=4.0, noise=0.5, seed=1, layout=layout)
    return m


def _run(mic, regions=None, stats=None):
    return fl.filament_candidates(mic, APIX, WIDTH, STEP, ctf=_Ctf(), optics=OPTICS, regions=regions, stats=stats)


def test_cut_at_junk_splits_and_drops_short_pieces():
    rm = _region_map()
    wa = 10.0
    x = np.arange(648.0, 3648.0, 5.0) / wa                          # one straight trace along y = 1200 A (px)
    tr = np.stack([x, np.full_like(x, 120.0)], 1)
    far = np.stack([np.full(100, 130.0), np.linspace(220, 360, 100)], 1)
    for margin in (0.0, 1.0):                                       # (the shipped margin is filament.JUNK_MARGIN)
        st, org = {}, []
        out = fl.cut_at_junk([tr, far], wa, rm, WIDTH / wa, 300.0 / wa, margin=margin, stats=st, origin=org)
        assert st == dict(cut=1, dropped=0, pieces=2, untrusted=False)   # (the < 300 A beyond the small disc: dropped)
        assert out[2] is far                                        # untouched trace: the same array
        assert [o[0] for o in org] == [0, 0, 1] and org[0][1] == 0 and org[2][1] == 0   # pieces of trace 0, and where
        assert abs(org[1][1] * wa - (out[1][0, 0] * wa - 648.0)) < 1e-6                # the second starts along it
        left, right = out[0] * wa, out[1] * wa
        m = margin * WIDTH
        assert left[:, 0].max() < 2048 - 250 - m + MAP_APIX and right[:, 0].min() > 2048 + 250 + m - MAP_APIX
        assert right[:, 0].max() < 3400 - 60 - m + MAP_APIX
        assert _disc_gap(np.concatenate([left, right])).min() > m - MAP_APIX
    clean = _region_map([])
    assert fl.cut_at_junk([tr, far], wa, clean, WIDTH / wa, 300.0 / wa) == [tr, far]
    assert fl.cut_at_junk([tr], wa, None, WIDTH / wa, 300.0 / wa) == [tr]
    edge = _region_map(cls="edge")                                  # not cut at the map's edge class (it holds real
    assert fl.cut_at_junk([tr], wa, edge, WIDTH / wa, 300.0 / wa) == [tr]   # filaments: filament.JUNK_CLASSES)
    st = {}
    flood = _region_map([((2048.0, 2048.0), 4000.0)])               # junk everywhere: the map is not believed
    assert fl.cut_at_junk([tr, far], wa, flood, WIDTH / wa, 300.0 / wa, stats=st) == [tr, far] and st["untrusted"]


def test_a_diagonal_trace_is_checked_between_its_vertices():
    """Two clean vertices with a junk pixel's corner between them: the trace is cut there, no centre on junk."""
    rm = _region_map([])
    p = rm.prob.clone()
    p[:, 10, 10] = 0
    p[rg.CLASSES.index("contamination"), 10, 10] = 1                # one junk pixel: x, y 160 - 176 A
    rm = rg.RegionMap(p, MAP_APIX, MAP_APIX, rm.shape_a)
    wa = 1.0
    xs = np.array([0.0, 150.0, 171.0, 321.0])                       # on x + y = 321 A: through the pixel's corner at
    tr = np.stack([xs, 321.0 - xs], 1) / wa                         # (160.5, 160.5); (150, 171), (171, 150) are clean
    assert (rm.junk_distance(tr * wa, classes=("contamination",)) > 0).all()
    st = {}
    out = fl.cut_at_junk([tr], wa, rm, WIDTH / wa, 20.0 / wa, stats=st)
    assert st["cut"] == 1 and len(out) == 2
    for q in out:                                                   # centres every 0.5 A along the pieces: none on junk
        c = fl.place_segments([q], 0.5 / wa)[0][0] * wa
        assert (rm.junk_distance(c, classes=("contamination",)) > 0).all()


def test_traced_filament_is_cut_at_junk(mic):
    base = _run(mic)
    st = {}
    cut = _run(mic, _region_map(), st)
    assert _disc_gap(cut.xy_a).min() > fl.JUNK_MARGIN * WIDTH - MAP_APIX   # no candidate on contamination
    base, cut = base.subset(fl.select(base)), cut.subset(fl.select(cut))   # the filaments kept by default
    gb, gc = _disc_gap(base.xy_a), _disc_gap(cut.xy_a)
    horiz = lambda c: np.abs(c.xy_a[:, 1] - 1200) < 60                  # noqa: E731 - the crossing filament's segments
    assert (gb[horiz(base)] < 0).sum() > 5                          # without the map: segments on the big disc
    assert len(np.unique(base.filament_id[horiz(base)])) == 1
    assert gc.min() > fl.JUNK_MARGIN * WIDTH - MAP_APIX            # with it: none on contamination
    h = horiz(cut)
    ids = np.unique(cut.filament_id[h])
    assert len(ids) == 1 and st["cut"] >= 1 and st["pieces"] >= 2    # cut at the disc, the pieces one filament (one
    k = cut.filament_id == ids[0]                                   # half set): track lengths along the trace, the
    assert cut.track_len_a[k].min() == 0 and len(np.unique(cut.score[k])) == 1     # gap in them, one score
    o = np.argsort(cut.track_len_a[k])
    xs, tl = cut.xy_a[k][o, 0], cut.track_len_a[k][o]
    j = int(np.argmax(np.diff(xs)))
    assert xs[j] < 2048 - 250 + MAP_APIX and xs[j + 1] > 2048 + 250 - MAP_APIX and (np.diff(xs)[np.arange(len(xs) - 1) != j] < 1.5 * STEP).all()
    assert abs((tl[j + 1] - tl[j]) - (xs[j + 1] - xs[j])) < 5.0       # the gap: as far along the track as in space
    full = [t for t in cut.traces if np.isnan(t).any()]
    assert len(cut.traces) == len(np.unique(cut.filament_id)) and len(full) >= 1    # traces per filament, a NaN gap
    assert cut.xy_a[h, 0].max() < 3400 - 60 + MAP_APIX               # the end piece past the small disc: dropped
    v = lambda c: (np.abs(c.xy_a[:, 0] - 1300) < 60) & (c.xy_a[:, 1] > 1500)    # noqa: E731 - the far one: unchanged
    assert v(base).sum() > 10 and np.allclose(base.xy_a[v(base)], cut.xy_a[v(cut)])
    assert np.allclose(base.score[v(base)], cut.score[v(cut)])


def test_clean_map_changes_nothing(mic):
    base, clean = _run(mic), _run(mic, _region_map([]))
    a, b = base.columns(), clean.columns()
    assert set(a) == set(b)
    for k in a:
        assert np.allclose(np.asarray(a[k], np.float64), np.asarray(b[k], np.float64)), k


def test_network_traces_are_cut_at_junk():
    wa, n = 10.0, int(N * APIX / 10.0)
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    w = WIDTH / wa
    P = np.exp(-0.5 * ((yy - 120.0) / (w / 4)) ** 2) * ((xx > 70) & (xx < 340))     # one filament, x 700 - 3400 A
    P = torch.as_tensor(P[None].astype(np.float32))
    img = torch.randn(n, n, generator=torch.Generator().manual_seed(0))
    kw = dict(net=None, img=img, wa=wa, width_a=WIDTH, step_a=STEP, threshold=0.3, P=P)
    base = fn.candidates(**kw)
    st = {}
    cut = fn.candidates(**kw, regions=_region_map(), stats=st)
    assert len(np.unique(base.filament_id)) == 1 and (_disc_gap(base.xy_a) < 0).any()
    assert len(np.unique(cut.filament_id)) == 1 and st["junk"]["cut"] == 1 and st["junk"]["pieces"] == 2
    gap = np.diff(np.sort(cut.track_len_a)).max()
    assert gap > 2 * 250 - 2 * MAP_APIX                              # one filament with the disc as a gap in its track
    assert _disc_gap(cut.xy_a).min() > fl.JUNK_MARGIN * WIDTH - MAP_APIX
    clean = fn.candidates(**kw, regions=_region_map([]))
    assert np.allclose(base.xy_a, clean.xy_a)


def test_a_straight_filament_is_one_trace_whatever_the_rounding():
    """A seed at right angles on a traced filament started a trace across its width that turned along it: kept as a
    second filament in about one of eight maps differing by 1e-6 (and on GitHub's Windows machine)."""
    wa, n = 10.0, int(N * APIX / 10.0)
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    w = WIDTH / wa
    P0 = np.exp(-0.5 * ((yy - 120.0) / (w / 4)) ** 2) * ((xx > 70) & (xx < 340))
    img = torch.randn(n, n, generator=torch.Generator().manual_seed(0))
    for s in (17, 32, 33, 41, 42):                     # (two traces before trace_stack's OWN_WIDTHS)
        P = P0 * (1 + np.random.default_rng(s).normal(0, 1e-6, P0.shape))
        c = fn.candidates(net=None, img=img, wa=wa, width_a=WIDTH, step_a=STEP, threshold=0.3,
                          P=torch.as_tensor(P[None].astype(np.float32)))
        assert len(np.unique(c.filament_id)) == 1, s


def _bars(bars, w, n, angles):
    """An oriented score stack of straight bars (angle, half length, score, centre x, centre y)."""
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    S = np.zeros((len(angles), n, n), np.float32)
    for a, half, score, x0, y0 in bars:
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        u, v = (xx - x0) * c + (yy - y0) * s, -(xx - x0) * s + (yy - y0) * c
        for i, b in enumerate(angles):
            d = abs((b - a + 90) % 180 - 90)
            S[i] = np.maximum(S[i], score * np.exp(-0.5 * (v / (w / 4)) ** 2 - 0.5 * (d / 8) ** 2) * (np.abs(u) < half))
    return S


def test_a_filament_across_a_dense_bundle_stays():
    """Most of it lies on the bundle's filaments, some of it between them: it is a filament of its own."""
    w, n, angles = 16.0, 400, np.arange(0.0, 180.0, 7.5)
    bundle = [(0.0, 180.0, 1.0, 200.0, 50.0 + 20.0 * k) for k in range(16)]
    S = _bars(bundle + [(90.0, 160.0, 0.9, 200.0, 200.0)], w, n, angles)
    traces = fl.trace_stack(S, angles, w, 4.0, 0.5, 0.3, (4, n - 5, 4, n - 5), min_len_px=48.0)
    across = [t for t in traces if np.ptp(t[:, 1]) > 200 and np.ptp(t[:, 0]) < 20]
    assert len(traces) == 17 and len(across) == 1


def test_short_filaments_crossing_a_traced_one_stay():
    """A filament of just the minimum length keeps its trace where it crosses another, and one crossing at the same
    point at a third angle too: only a trace lying on a traced filament is that filament."""
    w, n, angles = 16.0, 240, np.arange(0.0, 180.0, 7.5)
    S = _bars(((0.0, 90.0, 1.0, 120, 120), (90.0, 30.0, 0.9, 120, 120), (45.0, 80.0, 0.8, 120, 120)), w, n, angles)
    traces = fl.trace_stack(S, angles, w, 4.0, 0.5, 0.3, (4, n - 5, 4, n - 5), min_len_px=48.0)
    got = sorted(round(float(np.degrees(np.arctan2(*(t[-1] - t[0])[::-1])) % 180)) % 180 for t in traces)
    assert len(got) == 3 and all(min(abs(g - a), 180 - abs(g - a)) < 8 for g, a in zip(got, (0, 45, 90)))


def test_pick_job_hands_the_map_to_the_tracer(tmp_path, monkeypatch):
    """A filament Pick job reads the micrograph's region map for the tracer with region_filter on (the default), not
    with it off; no P(ice) column on filaments."""
    from celeris import pipeline as pl
    from test_junk_mask import _movies
    from celeris.project import Project
    prj = Project(str(tmp_path))
    imp = prj.import_movies(_movies(tmp_path, n=1))
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=2.0, dose_total=40, patches=0, figures="none", ctf="none"))
    on = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=100.0, filament_width_a=100.0, figures="none"))
    off = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=100.0, filament_width_a=100.0, figures="none",
                                               region_filter=False))
    seen = []
    orig = fl.filament_candidates
    monkeypatch.setattr(fl, "filament_candidates", lambda *a, **k: seen.append(k.get("regions")) or orig(*a, **k))
    pl.run(prj, [mc, on], log=lambda *a: None)
    pl.run(prj, [off], log=lambda *a: None)
    assert len(seen) == 2 and isinstance(seen[0], rg.RegionMap) and seen[1] is None
    assert "region" not in prj.picks(prj.job(on.id), int(prj.movies().iloc[0]["id"]))
    ex = pl.extract_job(prj, off, pl.ExtractSettings(particle_a=130.0, box_px=48))
    assert pl.extract_junk_mode(prj, ex) == "columns"              # filament segments get the junk columns too


@pytest.fixture(scope="module")
def chain(mic, tmp_path_factory):
    """A project with the simulated micrograph as a MotionCtf job's, the region map (the discs) as its map:
    Pick (filament width, region_filter on) -> Extract (junk_mask auto). Returns (project, MotionCtf, Pick, Extract)."""
    from celeris import particlestore
    from celeris import pipeline as pl
    from celeris import pipeline_movie as pm
    from celeris import preprocess as pp
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("filjunk")
    f = tmp / "raw" / "fil_000.tif"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(bytes(4096))                         # a placeholder movie: the micrograph is written below
    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, amp_contrast=0.07, patch_ctf="off",
                                                   figures="none"))
    mid = int(prj.movies()["id"].iloc[0])
    path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
    prj.write_mrc(path, mic.cpu().numpy(), APIX, "float32")
    prj.add_micrograph(mc, mid, path, APIX, (N, N), pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    mp = pytest.MonkeyPatch()
    mp.setattr(pm, "regions_for", lambda *a, **k: _region_map())
    try:
        pj = pl.pick_job(prj, mc, pl.PickSettings(filament_width_a=WIDTH, filament_step_a=STEP, figures="none"))
        ex = pl.extract_job(prj, pj, pl.ExtractSettings(raw_box=96, box_px=48))
        pl.run(prj, [pj, ex], log=lambda *a: None)
    finally:
        mp.undo()
    return prj, prj.job(mc.id), prj.job(pj.id), prj.job(ex.id)


def test_a_cut_filament_stays_one_through_extract(chain):
    """With cutting on: the picks leave the disc out, the crossing filament keeps one id across the gap, and the
    extracted segments carry id, psi prior, track length and the junk columns; the half split keeps it in one half."""
    from celeris import filament as fl
    from celeris.jobs_sources import particle_source
    prj, mc, pj, ex = chain
    mid = int(prj.movies()["id"].iloc[0])
    z = prj.picks(pj, mid)
    k = np.asarray(z["keep"]) > 0
    xy = np.asarray(z["xy_a"])[k]
    assert k.sum() > 20 and _disc_gap(xy).min() > -MAP_APIX / 2                  # nothing kept on contamination
    df = prj.particles(ex)
    assert {"filament_id", "psi_prior_deg", "track_len_a", "junk_box", "junk_dist_a"} <= set(df.columns)
    h = (np.abs(df["y_a"] - 1200) < 60).to_numpy()
    assert (df["x_a"][h] < 2048).any() and (df["x_a"][h] > 2048).any()           # both sides of the disc kept ...
    assert df["filament_id"][h].nunique() == 1                                   # ... as one filament
    assert np.isfinite(df["junk_box"]).all() and np.isfinite(df["junk_dist_a"]).all()
    dpsi = (df["psi_prior_deg"][h].to_numpy() - df["psi_prior_deg"][h].iloc[0] + 90) % 180 - 90
    assert (np.abs(dpsi) < 20).all()                                             # along the axis (ends bend a little)
    near = h & (np.abs(df["x_a"] - 2048) < 320).to_numpy()
    assert near.any() and (df["junk_dist_a"][near] < 100).all() and (df["junk_box"][near] > 0).any()
    src = particle_source(prj, ex)
    key, _ = fl.split_groups(src.parts, None, float(src.box) * float(src.apix))
    halves = fl.half_sets(key)
    xs = np.asarray(src.parts["celUid"])
    hh = np.isin(xs, df["uid"][h].to_numpy())
    assert hh.sum() == h.sum() and len(np.unique(halves[hh])) == 1               # the pieces in one half set


def test_untrusted_map_gives_no_junk_values(chain, monkeypatch):
    """A region map calling nearly all of the micrograph junk: Extract's junk columns are NaN (not 1), and range rules
    on them keep such particles (filtersel.KEEP_MISSING); other columns' NaN still fall outside a range."""
    import pandas as pd
    from celeris import filtersel as fs
    from celeris import pipeline_movie as pm
    prj, mc, pj, ex = chain
    mid = int(prj.movies()["id"].iloc[0])
    monkeypatch.setattr(pm, "regions_for", lambda *a, **k: _region_map([((2048.0, 2048.0), 4000.0)]))
    ice, cols = pm._junk(prj, ex, mid, None, APIX, np.array([[100.0, 100.0], [2000.0, 1200.0]]))
    assert ice is None and np.isnan(cols["junk_box"]).all() and np.isnan(cols["junk_dist_a"]).all()
    df = pd.DataFrame(dict(junk_box=[0.0, np.nan, 0.9], junk_dist_a=[500.0, np.nan, 0.0], score=[1.0, np.nan, 1.0]))
    assert fs.mask(df, [dict(col="junk_box", max=0.2)]).tolist() == [True, True, False]
    assert fs.mask(df, [dict(col="junk_dist_a", min=100.0)]).tolist() == [True, True, False]
    assert fs.mask(df, [dict(col="score", min=0.5)]).tolist() == [True, False, True]
    # a control on the junk side (junk_box from a value, junk_dist_a up to one) does not admit unmeasured particles
    assert fs.mask(df, [dict(col="junk_box", min=0.5)]).tolist() == [False, False, True]
    assert fs.mask(df, [dict(col="junk_dist_a", max=100.0)]).tolist() == [False, False, True]
    assert fs.mask(df, [dict(col="junk_box", min=0.0, max=0.2)]).tolist() == [True, True, False]
    assert fs.mask(df, [dict(col="junk_box", min=0.1, max=0.95)]).tolist() == [False, False, True]
    from celeris.regions import JUNK_DIST_CAP_A                  # (the range form up to the cap = from a value)
    assert fs.mask(df, [dict(col="junk_dist_a", min=50.0, max=JUNK_DIST_CAP_A)]).tolist() == [True, True, False]
    assert fs.mask(df, [dict(col="junk_dist_a", min=50.0, max=300.0)]).tolist() == [False, False, False]
    # the page's preview counts as saving does (an all-NaN or one-valued junk column ruled on)
    from celeris.valueplot_api import selection
    d2 = pd.DataFrame(dict(junk_box=[0.8, np.nan]))
    assert selection(d2, [dict(col="junk_box", min=0.5)]).tolist() == fs.mask(d2, [dict(col="junk_box", min=0.5)]).tolist() == [True, False]
    # every map not believed: Extract's junk columns all NaN; a rule on them is not refused as "no value"
    from celeris import pipeline as pl
    ex2 = pl.extract_job(prj, pj, pl.ExtractSettings(raw_box=96, box_px=48), label="untrusted")
    pl.run(prj, [ex2], log=lambda *a: None)
    ex2 = prj.job(ex2.id)
    assert prj.particles(ex2)["junk_box"].isna().all()
    sj = fs.select_by_values(prj, ex2, [dict(col="junk_box", max=0.2), dict(col="junk_dist_a", min=50.0)])
    assert len(prj.selected_uids(sj)) == len(prj.particles(ex2))
    with pytest.raises(ValueError, match="no particle is inside"):
        fs.select_by_values(prj, ex2, [dict(col="junk_box", min=0.5)])
    v = fs.Values(prj, ex2)                                       # (the page's preview: the same rules as saving)
    assert not selection(v, [dict(col="junk_box", min=0.5)]).any()
    assert selection(v, [dict(col="junk_box", max=0.2)]).all()


def test_region_filter_of_a_traced_filament_pick_is_not_dropped(chain):
    """region_filter changed on a queued filament Pick that has traced micrographs: refused (the traces would stay
    as they were), not silently ignored; a threshold change still goes through."""
    from celeris import pipeline as pl
    from celeris import scheduler as sch
    prj, mc, pj, ex = chain
    q = pl.pick_job(prj, mc, pl.PickSettings(filament_width_a=WIDTH, filament_step_a=STEP, figures="none"))
    mid = int(prj.movies()["id"].iloc[0])
    prj.add_picks(q, mid, dict(xy_a=np.zeros((1, 2)), score=np.ones(1), filament_id=np.ones(1)), np.ones(1, bool), 1.0)
    prj.set_status(prj.job(q.id), "queued")                         # (queued again with picks made)
    with pytest.raises(ValueError, match="region_filter"):
        sch.change_settings(prj, q, dict(region_filter=False))
    assert prj.job(q.id).params["region_filter"] is True


def test_regions_for_checks_the_contrast_of_a_map_in_memory(chain, monkeypatch):
    """A map the MotionCtf stage left in memory is used only for the contrast it was made with."""
    from celeris import pipeline_movie as pm
    prj, mc, pj, ex = chain
    mid = int(prj.movies()["id"].iloc[0])
    light = _region_map([])
    light.dark = False
    made = []
    monkeypatch.setattr(rg, "region_map", lambda *a, **k: made.append(k.get("dark")) or _region_map([]))
    pm._mem_regions[(mc.id, mid)] = light
    try:
        img = torch.zeros(N, N)
        assert pm.regions_for(prj, mc, mid, img, APIX, dark=False) is light
        assert pm.regions_for(prj, mc, mid, img, APIX, dark=True) is not light and made == [True]
    finally:
        pm._mem_regions.clear()


def test_filamentnet_job_without_the_setting_follows_stain(monkeypatch):
    """A FilamentNet job made before region_filter: cutting as a new job would have it - off on stain."""
    import types
    from celeris import pipeline_settings as ps
    job = types.SimpleNamespace(params={})
    for stain in (True, False):
        monkeypatch.setattr(ps, "is_stain", lambda p, j, s=stain: s)
        assert fn.cuts_at_junk(None, job) is (not stain)
    assert fn.cuts_at_junk(None, types.SimpleNamespace(params=dict(region_filter=False))) is False


def test_dense_points_at_a_vertex_give_no_coincident_points():
    """A vertex a rounding error past a point of the dense check (the edge (100, 40) -> (102, 40 + 5e-8) at one point
    per px) is not doubled: no two consecutive points of a cut piece coincide, and the segments placed on it have
    finite directions and bends (a NaN psi prior before)."""
    rmap = _region_map([((2400.0, 80.0), 100.0)])
    wa = MAP_APIX / 8                                     # (the dense check one point per working px)
    for dt in (np.float64, np.float32):
        tr = np.array([[0.0, 40.0], [100.0, 40.0], [102.0, 40.00000005], [300.0, 40.0], [1500.0, 40.0]], dt)
        st = {}
        out = fl.cut_at_junk([tr], wa, rmap, WIDTH / wa, 50.0, stats=st)
        assert st["cut"] == 1 and len(out) == 2
        for q in out:
            assert (np.linalg.norm(np.diff(np.asarray(q, np.float64), axis=0), axis=1) > 0).all()
        for xy, dirs, s, bend in fl.place_segments(out, STEP / wa):
            assert np.isfinite(dirs).all() and np.isfinite(bend).all() and np.allclose(np.hypot(*dirs.T), 1)
    xy, dirs, s, bend = fl.place_segments([np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 0.0], [80.0, 0.0]])], 10.0)[0]
    assert np.isfinite(dirs).all() and np.isfinite(bend).all()          # (a doubled vertex of a trace itself)


def test_a_cut_filament_is_drawn_piece_by_piece(chain):
    """The pieces of a cut filament (one id) are told apart for drawing by the piece the tracer cut each segment into
    (the picks' piece column, not a step): FilamentPick's micrograph (its page draws and redraws by hand piece by
    piece) and the micrograph page's picks (micview: fpiece) carry it, so no line or drawn filament crosses the gap."""
    from celeris import filamentpick as fp
    from celeris import micview
    assert fl.track_pieces([1, 1, 1, 1, 2, 2, 0], [0, 15, 200, 215, 0, 15, 0], 15.0).tolist() == [0, 0, 1, 1, 0, 0, 0]
    assert fl.track_pieces([2, 1, 1, 2], [500, 15, 0, 0], 15.0).tolist() == [1, 0, 0, 0]       # (any row order)
    prj, mc, pj, ex = chain
    assert "piece" in prj.table(pj, "picks").columns           # (the piece of each segment, as the tracer cut it)
    stem = prj.movies()["stem"].iloc[0]
    j = fp.filamentpick_job(prj, None, pj, fp.FilamentPickSettings())
    m = fp.mic(prj, j, stem)
    cross = [t for t in m["traces"] if t["keep0"] and any(abs(q[1] - 1200) < 60 for q in t["xy"])]
    assert len(cross) == 1
    t = cross[0]
    xs = np.array([q[0] for q in t["xy"]])
    pc = np.array(t["piece"])
    assert set(pc.tolist()) == {0, 1} and xs[pc == 0].max() < 2048 < xs[pc == 1].min()     # one piece each side
    p = micview.picks_of(prj, pj, stem)
    fid, piece, xy = np.array(p["fid"]), np.array(p["fpiece"]), np.array(p["xy"])
    k = fid == fid[np.argmin(np.abs(xy[:, 1] - 1200) + np.abs(xy[:, 0] - 1500))]
    assert set(piece[k].tolist()) == {0, 1}


def test_recentring_takes_the_filament_from_the_new_picks(chain):
    """An Extract of the cut picks re-centred on poses of an older extraction whose picks gave each piece its own
    filament number (the same segments): the particles get the filament number and track length of the picks being
    extracted (one filament), not the older extraction's (two, which a half split could put in both halves)."""
    from celeris import pipeline as pl
    prj, mc, pj, ex = chain
    mid = int(prj.movies()["id"].iloc[0])
    z = prj.picks(pj, mid)
    xy = np.asarray(z["xy_a"])
    fid = np.asarray(z["filament_id"]).copy()
    cross = (np.abs(xy[:, 1] - 1200) < 60) & (np.asarray(z["keep"]) > 0)
    f0 = fid[cross][0]
    right = (fid == f0) & (xy[:, 0] > 2048)
    fid[right] = fid.max() + 1                            # the first version: the right piece a filament of its own
    old = prj.new_job("Pick", dict(pj.params), [mc], "per_piece")
    cols = {k: np.asarray(z[k]) for k in z if k not in ("keep", "movie", "uid", "threshold")}
    cols["filament_id"] = fid
    prj.add_picks(old, mid, cols, np.asarray(z["keep"]) > 0, float(pj.params.get("threshold") or 0))
    pl.finish(prj, prj.job(old.id))
    ex0 = pl.extract_job(prj, prj.job(old.id), pl.ExtractSettings(raw_box=96, box_px=48), label="per_piece")
    pl.run(prj, [ex0], log=lambda *a: None)
    t = prj.table(ex0, "particles").read(["uid"])
    n = len(t["uid"])
    qj = prj.new_job("Refine3D", dict(particles=ex0.id), [prj.job(ex0.id)], "poses")
    prj.table(qj, "particles").write(dict(uid=t["uid"], rot=np.zeros(n), tilt=np.full(n, 90.0), psi=np.zeros(n),
                                          shift_x_a=np.zeros(n), shift_y_a=np.zeros(n),
                                          half=np.zeros(n, np.uint8)), t["movie"])
    prj.set_status(qj, "finished", {})
    d0 = prj.particles(prj.job(ex0.id))
    h0 = (np.abs(d0["y_a"] - 1200) < 60).to_numpy()
    assert d0["filament_id"][h0].nunique() == 2          # (the older extraction: one number per piece)
    ex2 = pl.extract_job(prj, pj, pl.ExtractSettings(raw_box=96, box_px=48, recenter=qj.id), label="recentred")
    pl.run(prj, [ex2], log=lambda *a: None)
    d1, d2 = prj.particles(ex).set_index("uid"), prj.particles(prj.job(ex2.id)).set_index("uid")
    h2 = (np.abs(d2["y_a"] - 1200) < 60).to_numpy()
    assert h2.sum() >= 0.9 * h0.sum() and d2["filament_id"][h2].nunique() == 1
    for c in ("filament_id", "track_len_a", "psi_prior_deg"):
        assert np.allclose(d2[c].to_numpy(), d1.loc[d2.index, c].to_numpy())
    # poses of an extraction of the same places without the filament columns: the picks' columns are added
    bare = prj.new_job("Pick", dict(pj.params), [mc], "bare")
    prj.add_picks(bare, mid, {k: v for k, v in cols.items() if k not in ("psi_prior_deg", "filament_id", "track_len_a",
                                                                         "bend_deg", "piece")},
                  np.asarray(z["keep"]) > 0, float(pj.params.get("threshold") or 0))
    pl.finish(prj, prj.job(bare.id))
    exb = pl.extract_job(prj, prj.job(bare.id), pl.ExtractSettings(raw_box=96, box_px=48), label="bare")
    pl.run(prj, [exb], log=lambda *a: None)
    assert "filament_id" not in prj.particles(prj.job(exb.id)).columns
    t = prj.table(exb, "particles").read(["uid"])
    n = len(t["uid"])
    qb = prj.new_job("Refine3D", dict(particles=exb.id), [prj.job(exb.id)], "poses_bare")
    prj.table(qb, "particles").write(dict(uid=t["uid"], rot=np.zeros(n), tilt=np.full(n, 90.0), psi=np.zeros(n),
                                          shift_x_a=np.zeros(n), shift_y_a=np.zeros(n),
                                          half=np.zeros(n, np.uint8)), t["movie"])
    prj.set_status(qb, "finished", {})
    ex3 = pl.extract_job(prj, pj, pl.ExtractSettings(raw_box=96, box_px=48, recenter=qb.id), label="recentred_bare")
    pl.run(prj, [ex3], log=lambda *a: None)
    d3 = prj.particles(prj.job(ex3.id)).set_index("uid")
    assert len(d3) and {"filament_id", "track_len_a", "psi_prior_deg"} <= set(d3.columns)
    for c in ("filament_id", "track_len_a", "psi_prior_deg"):
        assert np.allclose(d3[c].to_numpy(), d1.loc[d3.index, c].to_numpy())


def test_helical_neighbours_and_recall_do_not_bridge_a_gap():
    """Track-length readers take the step from the picking, not from a selection's spacing: helical.neighbour_table
    gives a segment no neighbour across a cut filament's gap (one segment on each side of 500 A included), a segment
    left out by a selection is no gap; filament.recall with the candidates' step does not credit the empty 500 A."""
    from celeris import helical as hx
    fil = np.array([1, 1, 1, 1, 1, 1, 2, 2])
    tr = np.array([0.0, 15.0, 30.0, 530.0, 545.0, 560.0, 0.0, 15.0])
    nb = hx.neighbour_table(fil, tr, 2, 15.0)
    assert nb[2].tolist() == [1, -1, 0, -1] and nb[3].tolist() == [-1, 4, -1, 5]
    assert nb[6].tolist() == [-1, 7, -1, -1]
    assert hx.neighbour_table(np.ones(2), np.array([30.0, 530.0]), 1, 15.0).tolist() == [[-1, -1], [-1, -1]]
    assert hx.neighbour_table(np.ones(2), np.array([30.0, 530.0]), 1).tolist() == [[-1, 1], [0, -1]]   # (no step)
    assert np.array_equal(hx.neighbour_table(np.ones(4), np.array([0.0, 15.0, 45.0, 60.0]), 1, 15.0),   # (one
                          [[-1, 1], [0, 2], [1, 3], [2, -1]])                                         # left out)
    truth = [dict(path_a=np.stack([np.arange(0.0, 600.0, 10.0), np.full(60, 100.0)], 1), psi_deg=np.zeros(60))]
    c = fl.FilamentCandidates(xy_a=np.array([[30.0, 100.0], [545.0, 100.0]]), score=np.ones(2),
                              local_std=np.zeros(2), local_mean=np.zeros(2), psi_prior_deg=np.zeros(2),
                              filament_id=np.ones(2), track_len_a=np.array([0, 515.0]), bend_deg=np.zeros(2),
                              traces=[truth[0]["path_a"]], step_a=15.0)
    assert fl.recall(c, truth, 10.0, 10.0)["recall"] < 0.2           # the empty 500 A not covered


def test_relion_export_of_filament_picks_carries_the_helical_columns(chain):
    """The Pick job's own RELION export (autopick.star): filament segments get the tube id, track length and psi
    prior as ExportPicks writes them (one tube id for the cut filament's pieces)."""
    from celeris import export
    from celeris.star import read_star
    prj, mc, pj, ex = chain
    export.export(prj, pj, "relion")
    stem = prj.movies()["stem"].iloc[0]
    import glob
    import os
    f = glob.glob(os.path.join(pj.path, "Coordinates", "**", stem + "_autopick.star"), recursive=True)[0]
    d = next(iter(read_star(f).values()))
    assert {"rlnHelicalTubeID", "rlnHelicalTrackLengthAngst", "rlnAnglePsiPrior", "rlnAngleTiltPrior"} <= set(d.columns)
    y = d["rlnCoordinateY"].astype(float).to_numpy() * APIX
    assert d["rlnHelicalTubeID"][np.abs(y - 1200) < 60].nunique() == 1
