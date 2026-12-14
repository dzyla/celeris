# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament picking's three modes on simulated micrographs (filament.simulate_filaments: 22 A / 60 deg helices, 100 A
wide, 1.5 um defocus, filaments laid out to cross and to run off the micrograph):

    tracing     the bar tracer follows each filament through crossings (one trace per filament), to its ends and to the
                micrograph's edge; a step edge is not a filament; the threshold keeps whole filaments
    by hand     FilamentPick: drawn filaments (start, end, bend points) -> segments every step with the curve's psi,
                traced filaments deleted / kept / redrawn, confirm -> a picks table Extract reads (filament columns)
    network     FilamentNet trained on the hand-drawn filaments (positive-unlabelled) traces the other micrograph

CPU-capable (CELERIS_DEVICE=cpu: ~2 min).
"""
import math

import numpy as np
import pytest
import torch

from celeris import filament as fl
from celeris import gpu
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.engine import Optics
from celeris.project import Project

OPTICS = Optics(300.0, 2.7, 0.07)
APIX, WIDTH, STEP, DF = 2.0, 100.0, 44.0, 15000.0
SHAPE = (1536, 1536)
EXT = (SHAPE[1] * APIX, SHAPE[0] * APIX)


class _Ctf:
    defocus_u = defocus_v = DF
    angle = 0.0


def _unit(r0=32.0, ext=(14.0, 18.0, 11.0), step=4.0):
    g = np.arange(-20, 20.1, step)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    ok = (X / ext[0]) ** 2 + (Y / ext[1]) ** 2 + (Z / ext[2]) ** 2 <= 1
    return np.stack([X[ok] + r0, Y[ok], Z[ok]], 1)


# two filaments crossing at 60 deg, one bent, one running off the left edge
LAYOUT = [dict(centre_a=(1500, 1500), angle_deg=10, length_a=1800),
          dict(centre_a=(1500, 1500), angle_deg=70, length_a=1600),
          dict(centre_a=(1700, 2600), angle_deg=-25, length_a=1300, curvature_deg_per_100a=2.0),
          dict(centre_a=(250, 600), angle_deg=5, length_a=1400)]


def _mic(seed=5, layout=LAYOUT):
    return fl.simulate_filaments(SHAPE, APIX, 22.0, 60.0, _unit(), sigma_a=4.0, noise=1.0, seed=seed, layout=layout)


def _match(c, truth, tol=12.0):
    """Per true filament: the traces (filament ids) with at least 4 segments on it (a trace crossing it has one or
    two)."""
    from scipy.spatial import cKDTree
    out = []
    for t in truth:
        d, _ = cKDTree(t["path_a"]).query(c.xy_a) if len(c.xy_a) else (np.zeros(0), None)
        ids, n = np.unique(c.filament_id[d <= tol], return_counts=True) if len(c.xy_a) else ([], [])
        out.append({int(i) for i, k in zip(ids, n) if k >= 4})
    return out


def test_half_bars_are_the_same_kernels_at_every_right_angle_and_on_every_device():
    """The half-bar templates (and FilamentNet's half lines) at 90 deg are those at 0 deg turned, at 135 deg those at
    45 deg mirrored: the pixels of the line across the centre, where the coordinate along the bar is zero but for
    rounding, belong to both halves at every such angle. Computed in float32 on the device they fell on either side
    by the rounding (a CPU: half of that line in each half at 90 deg, all of it at 0 deg; a GPU: 7 other pixels than
    the CPU at 45 and 135 deg), and the bar score of one micrograph differed by 3 robust z between CPU and GPU. With
    a GPU: the templates of both devices are equal."""
    import math
    from celeris import filamentnet as fn
    wa, width, length = 9.974025974025974, 100.0, 400.0
    angles = np.arange(36) * 5.0
    size = int(2 * math.ceil(0.6 * length / wa) + 1)
    u, v = fl.kernel_axes(size, wa, angles, torch.device("cpu"))
    c = size // 2
    assert float(u[18, c].abs().max()) == 0.0 and float(v[0, c].abs().max()) == 0.0
    assert float(torch.diagonal(u[27]).abs().max()) == 0.0
    for half in (1, -1):
        t, _ = fl.bar_templates(width, length, wa, angles, size, torch.device("cpu"), half)
        assert torch.allclose(t[18], t[0].T, atol=1e-6)
        assert torch.allclose(t[27], t[9].flip(-1), atol=1e-6)
        assert int((t[18] != 0).sum()) == int((t[0] != 0).sum())
        if torch.cuda.is_available():
            g, _ = fl.bar_templates(width, length, wa, angles, size, torch.device("cuda"), half)
            assert float((g.cpu() - t).abs().max()) < 1e-6
    # FilamentNet's lines: a constant map scores the same at every angle's half line, 0 and 90 deg alike
    P = torch.zeros(64, 64)
    P[32, :] = 1.0
    S0, _ = fn.line_stack(P, 10.0, 100.0, 200.0)
    S1, _ = fn.line_stack(P.T.contiguous(), 10.0, 100.0, 200.0)
    assert torch.allclose(S0[0], S1[18].T, atol=1e-6)


def test_tracer_crossings_ends_edges():
    mic, truth = _mic()
    c = fl.filament_candidates(mic, APIX, WIDTH, STEP, _Ctf(), OPTICS)
    k = fl.select(c)
    kc = c.subset(k)
    r = fl.recall(kc, truth, tol_a=10.0, psi_tol_deg=5.0, extent_a=EXT, edge_a=0.5 * WIDTH)
    print({a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()})
    assert r["precision"] >= 0.9 and r["recall"] >= 0.85 and r["missed"] == 0, r
    assert r["psi_err_median_deg"] <= 2.0
    m = _match(kc, truth)
    assert len(m[0]) == 1 and len(m[1]) == 1 and m[0] != m[1], m      # each crossing filament: one trace through it
    # ends: the segments reach to the filaments' ends and the micrograph's edge (the old tracer stopped 1 - 2.5
    # widths short of both: the score is the bar's smaller half, which leaves a filament half a bar before its end)
    gaps = []
    for t, ids in zip(truth, m):
        p = t["path_a"]
        seg = kc.xy_a[np.isin(kc.filament_id, list(ids))]
        gaps += [float(np.linalg.norm(seg - e, axis=1).min()) for e in (p[0], p[-1])]
    print("end gaps (A)", np.round(gaps))
    assert np.median(gaps) <= 0.7 * WIDTH and max(gaps) <= 2.0 * WIDTH, gaps
    # the score is the filament's (one value per filament), the threshold keeps or drops whole filaments
    for f in np.unique(c.filament_id):
        assert np.ptp(c.score[c.filament_id == f]) == 0
    hi = fl.select(c, float(np.median(c.score[k])) + 1e-6)
    assert set(np.unique(c.filament_id[hi])) < set(np.unique(c.filament_id[k]))


def test_edge_is_not_a_filament():
    """A step in the micrograph's mean (a carbon edge) next to filaments: the bar can fit along its bright side, but
    flank_asymmetry marks it and select() leaves it out; the filaments are kept."""
    mic, truth = _mic(seed=7, layout=LAYOUT[:2])
    yy, xx = torch.meshgrid(torch.arange(SHAPE[0], dtype=torch.float32), torch.arange(SHAPE[1], dtype=torch.float32),
                            indexing="ij")
    sd = float(mic.std())
    step_ = (xx.to(mic.device) * APIX > 2600 + 0.05 * yy.to(mic.device) * APIX).float()
    mic = mic - 1.5 * sd * step_                                    # darker (thicker) beyond a slanted line
    c = fl.filament_candidates(mic, APIX, WIDTH, STEP, _Ctf(), OPTICS)
    k = fl.select(c)
    on_edge = np.abs(c.xy_a[:, 0] - (2600 + 0.05 * c.xy_a[:, 1])) < 0.6 * WIDTH
    print("edge segments", int(on_edge.sum()), "kept", int(on_edge[k].sum()), "edge scores",
          np.unique(np.round(c.edge[on_edge], 2)))
    assert on_edge[k].sum() <= 2
    r = fl.recall(c.subset(k), truth, tol_a=10.0, psi_tol_deg=5.0, extent_a=EXT, edge_a=0.5 * WIDTH)
    assert r["missed"] == 0 and r["recall"] >= 0.85, r


def test_curve_and_segments_along():
    s = fl.segments_along([[100.0, 100.0], [100.0 + 10 * STEP + 5, 100.0]], STEP)
    assert len(s["xy_a"]) == 11 and np.allclose(np.diff(s["xy_a"][:, 0]), STEP, atol=1e-6)
    assert np.allclose(s["xy_a"][:, 1], 100.0) and np.allclose(s["track_len_a"], np.arange(11) * STEP)
    # a filament along +x: psi prior 180 (or 0: the polarity is not known) - the axis direction (-cos, sin) is +-x
    assert np.allclose(np.abs(fl.direction_from_psi(s["psi_prior_deg"])[:, 0]), 1.0, atol=1e-6)
    pts = [[0.0, 0.0], [400.0, 150.0], [800.0, 0.0]]
    c = fl.curve(pts, 2.0)
    assert np.min(np.linalg.norm(c - np.array(pts[1]), axis=1)) < 1.0          # through the bend point
    assert np.allclose(c[0], pts[0]) and np.allclose(c[-1], pts[2])
    s = fl.segments_along(pts, STEP)
    d = np.linalg.norm(np.diff(s["xy_a"], axis=0), axis=1)
    assert np.all(np.abs(d - STEP) < 0.05 * STEP)                              # a step apart along the curve
    a = np.degrees(np.arctan2(*np.diff(s["xy_a"], axis=0)[:, ::-1].T))
    assert a[0] > 15 and a[-1] < -15                                           # psi follows the bend


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("filpick")
    movies = []
    for i in range(2):
        f = tmp / "raw" / f"fil_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(bytes(4096))
        movies.append(str(f))
    prj = Project(str(tmp / "prj"))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, amp_contrast=0.07, patch_ctf="off",
                                                   figures="none"))
    ctf = pp.CTFFit(DF, DF, 0.0, 6.0, 1.0, {})
    truths = {}
    layouts = [LAYOUT, [dict(centre_a=(1400, 1300), angle_deg=-40, length_a=1700),
                        dict(centre_a=(1700, 1800), angle_deg=35, length_a=1500),
                        dict(centre_a=(2200, 600), angle_deg=80, length_a=1000)]]
    for k, mid in enumerate(prj.movies()["id"]):
        mic, truth = _mic(seed=11 + k, layout=layouts[k])
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, mic.cpu().numpy(), APIX, "float32")
        prj.add_micrograph(mc, mid, path, APIX, SHAPE, ctf)
        truths[int(mid)] = truth
    pl.finish(prj, mc)
    return prj, prj.job(mc.id), truths


def _draw(truth, n_pts=3):
    """A hand-drawn filament: n_pts clicks along the true axis (start, bends, end)."""
    p = truth["path_a"]
    i = np.linspace(2, len(p) - 3, n_pts).round().astype(int)
    return [[float(p[j, 0]), float(p[j, 1])] for j in i]


def test_filamentpick_by_hand_and_extract(project):
    from celeris import filamentpick as fp
    prj, mc, truths = project
    j = fp.filamentpick_job(prj, mc, None, fp.FilamentPickSettings(filament_width_a=WIDTH, filament_step_a=STEP))
    assert j.status == "waiting" and j.params["diameter_a"] == WIDTH
    st = fp.state(prj, j)
    assert len(st["mics"]) == 2 and st["traces"] is None
    mids = sorted(truths)
    stems = {r["movie_id"]: r["stem"] for r in st["mics"]}
    m0 = mids[0]
    drawn = [_draw(truths[m0][0], 2), _draw(truths[m0][2], 4)]               # a straight one, a bent one
    out = fp.set_mic(prj, j, stems[m0], dict(fil=drawn, seen=True))
    assert out["filaments"] == 2 and out["segments"] == sum(len(s["xy"]) for s in out["drawn"])
    fp.set_mic(prj, j, stems[mids[1]], dict(reject=True))
    summ = fp.confirm(prj, j)
    assert summ["filaments"] == 2 and summ["rejected_micrographs"] == 1
    z = prj.table(j, "picks").read()
    assert {"psi_prior_deg", "filament_id", "track_len_a", "bend_deg", "manual"} <= set(z)
    assert set(np.unique(z["filament_id"])) == {1, 2} and z["keep"].all() and (z["manual"] == 1).all()
    for f in (1, 2):
        k = z["filament_id"] == f
        assert np.allclose(np.diff(z["track_len_a"][k]), STEP, atol=1e-2)
    # segments on the true axes, with the true direction (psi prior, mod 180)
    from scipy.spatial import cKDTree
    path = np.concatenate([truths[m0][0]["path_a"], truths[m0][2]["path_a"]])
    tpsi = np.concatenate([truths[m0][0]["psi_deg"], truths[m0][2]["psi_deg"]])
    d, i = cKDTree(path).query(np.stack([z["x_a"], z["y_a"]], 1))
    assert np.median(d) < 8.0
    assert np.median(np.abs((z["psi_prior_deg"] - tpsi[i] + 90) % 180 - 90)) < 3.0
    assert fp.reopen(prj, j).status == "waiting"
    fp.confirm(prj, j)
    # Extract reads it like a Pick job's filament segments
    ex = pl.extract_job(prj, prj.job(j.id), pl.ExtractSettings(raw_box=128, box_px=64))
    pl.run(prj, [ex])
    df = prj.particles(ex)
    assert len(df) == len(z["x_a"]) and {"psi_prior_deg", "filament_id", "track_len_a"} <= set(df.columns)
    from celeris.jobs import duplicate_distance
    assert duplicate_distance(prj, ex) == 0.5 * STEP


def test_confirm_waits_for_an_edit_in_progress(project, monkeypatch):
    """An edit that passed its waiting check and is saving when Confirm is pressed: Confirm waits for it, so the
    finished picks hold it; an edit that arrives after the confirmation is refused, not acknowledged and lost. On main
    Confirm took its snapshot without the edit lock and the edit was saved after the picks were written."""
    import threading
    from celeris import filamentpick as fp
    prj, mc, truths = project
    j = fp.filamentpick_job(prj, mc, None, fp.FilamentPickSettings(filament_width_a=WIDTH, filament_step_a=STEP))
    st = fp.state(prj, j)
    stems = {r["movie_id"]: r["stem"] for r in st["mics"]}
    m0 = sorted(truths)[0]
    inside, go = threading.Event(), threading.Event()
    real = fp._save_state

    def slow(job, state):
        inside.set()
        go.wait(10)
        return real(job, state)
    monkeypatch.setattr(fp, "_save_state", slow)
    t = threading.Thread(target=fp.set_mic, args=(prj, j, stems[m0], dict(fil=[_draw(truths[m0][0], 2)])))
    t.start()
    assert inside.wait(10)
    out = {}
    c = threading.Thread(target=lambda: out.update(fp.confirm(prj, j)))
    c.start()
    c.join(0.5)
    go.set()
    t.join(10)
    c.join(30)
    assert out["filaments"] == 1, out
    monkeypatch.setattr(fp, "_save_state", real)
    with pytest.raises(ValueError, match="open it again"):
        fp.set_mic(prj, prj.job(j.id), stems[m0], dict(fil=[]))


def test_a_job_cancelled_during_confirm_is_not_finished(project, monkeypatch):
    """The scheduler cancelled the waiting job while Confirm wrote its picks, and the finalizer then set it finished,
    releasing the jobs queued on it. Finishing is now conditional on the job still being waiting / running."""
    from celeris import filamentpick as fp
    from celeris import scheduler
    prj, mc, truths = project
    j = fp.filamentpick_job(prj, mc, None, fp.FilamentPickSettings(filament_width_a=WIDTH, filament_step_a=STEP))
    real = fp.load_state

    def cancelled_meanwhile(job):
        if prj.job(j.id).status == "waiting":
            scheduler.cancel(prj, j.id)
        return real(job)
    monkeypatch.setattr(fp, "load_state", cancelled_meanwhile)
    with pytest.raises(ValueError, match="cancelled"):
        fp.confirm(prj, j)
    assert prj.job(j.id).status == "cancelled"


def test_filamentpick_from_traces_and_filamentnet(project):
    from celeris import filamentnet as fn
    from celeris import filamentpick as fp
    prj, mc, truths = project
    pj = pl.pick_job(prj, mc, pl.PickSettings(filament_width_a=WIDTH, filament_step_a=STEP, figures="none"))
    pl.run(prj, [pj])
    pj = prj.job(pj.id)
    j = fp.filamentpick_job(prj, None, pj, fp.FilamentPickSettings())
    assert j.params["filament_width_a"] == WIDTH and j.params["filament_step_a"] == STEP
    st = fp.state(prj, j)
    mids = sorted(truths)
    stems = {r["movie_id"]: r["stem"] for r in st["mics"]}
    m = fp.mic(prj, j, stems[mids[0]])
    kept = [t for t in m["traces"] if t["keep0"]]
    assert len(kept) >= 3
    n_in = st["segments"]
    # delete one traced filament, redraw another by hand: the counts follow
    t0, t1 = kept[0], kept[1]
    pts = [t1["xy"][0], t1["xy"][len(t1["xy"]) // 2], t1["xy"][-1]]
    out = fp.set_mic(prj, j, stems[mids[0]], dict(off=[t0["id"], t1["id"]], fil=[pts]))
    assert out["filaments"] == len(kept) - 1
    summ = fp.confirm(prj, j)
    z = prj.table(j, "picks").read()
    k = z["keep"]
    assert summ["drawn_filaments"] == 1 and summ["segments"] == int(k.sum())
    assert not np.isin(z["filament_id"][k & (z["movie"] == mids[0])], [t0["id"], t1["id"]]).any()
    assert int(k.sum()) < n_in + len(fl.segments_along(pts, STEP)["xy_a"])
    # the candidates behind the trusted filaments (this job's removed ones, the traces job's): left out of the loss
    src = fn.source_candidates(prj, prj.job(j.id))
    assert set(src) >= set(mids) and len(src[mids[0]]) > len(fl.job_filaments(prj, prj.job(j.id))[mids[0]])
    # FilamentNet trained on this job's filaments (positive-unlabelled) traces both micrographs
    s = fn.FilamentNetSettings(steps=400, trace_positives=False)
    nj = fn.filamentnet_job(prj, mc, prj.job(j.id), s)
    assert nj.params["filament_width_a"] == WIDTH and nj.params["diameter_a"] == WIDTH
    summ = fn.run_filamentnet(prj, nj)
    assert summ["picks"] > 0
    zz = prj.table(nj, "picks").read()
    assert {"psi_prior_deg", "filament_id", "track_len_a", "seg_score"} <= set(zz)
    for mid in mids:
        q = zz["movie"] == mid
        kk = q & zz["keep"]
        c = fl.FilamentCandidates(np.stack([zz["x_a"][kk], zz["y_a"][kk]], 1), zz["score"][kk], zz["local_std"][kk],
                                  zz["local_mean"][kk], psi_prior_deg=zz["psi_prior_deg"][kk],
                                  filament_id=zz["filament_id"][kk].astype(int), track_len_a=zz["track_len_a"][kk])
        r = fl.recall(c, truths[mid], tol_a=15.0, psi_tol_deg=5.0, extent_a=EXT, edge_a=WIDTH)
        print("filamentnet", mid, {a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()})
        assert r["precision"] >= 0.7 and r["recall"] >= 0.6, r
    # its candidates rethreshold as a Pick job's (whole filaments)
    hi = pl.rethreshold(prj, prj.job(nj.id), 0.99)
    assert prj.table(hi, "picks").read()["keep"].sum() <= zz["keep"].sum()


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_line_stack_crossing():
    """The probability map's line score: at a crossing each filament keeps its own direction (both angles score),
    off the filament nothing does."""
    from celeris import filamentnet as fn
    h = w = 128
    P = torch.zeros(h, w)
    yy, xx = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    P[(yy - 64).abs() < 2] = 1.0
    P[(xx - 64).abs() < 2] = 1.0
    S, ang = fn.line_stack(P, 1.0, 16.0, 32.0)
    s = S[:, 64, 64].numpy()
    assert s[0] > 0.8 and s[18] > 0.8 and s[9] < 0.2                        # 0 and 90 deg, not 45
    assert float(S[:, 30, 30].max()) < 0.2
    tr = fl.trace_stack(S.numpy(), ang, 16.0, 4.0, 0.5, 0.25, (4, 123, 4, 123), None, None, 20.0, 32.0)
    assert len(tr) == 2
    for t in tr:
        L = float(np.sum(np.linalg.norm(np.diff(t, axis=0), axis=1)))
        assert L > 90                                                          # through the crossing, edge to edge
    assert math.isfinite(L)


# X crossing at 30 deg, a T junction (one filament ending on another's side), two filaments side by side a width and
# a quarter apart (axis to axis), a V of two filaments meeting at 35 deg
JUNCTIONS = [dict(centre_a=(900, 900), angle_deg=0, length_a=1300), dict(centre_a=(900, 900), angle_deg=30, length_a=1300),
             dict(centre_a=(2300, 700), angle_deg=0, length_a=1100), dict(centre_a=(2300, 1200), angle_deg=90, length_a=900),
             dict(centre_a=(1200, 2250), angle_deg=-15, length_a=1500), dict(centre_a=(1232, 2371), angle_deg=-15, length_a=1500)]


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_tracer_junctions_and_bundles():
    """Crossings at a shallow angle, a T junction and two filaments side by side: every filament its own trace (the
    tracer's occupancy is per direction, half a width wide: a filament beside a traced one, or crossing it, is free)."""
    mic, truth = _mic(seed=21, layout=JUNCTIONS)
    st = {}
    orig = fl.trace_stack
    try:
        fl.trace_stack = lambda *a, **k: orig(*a, **dict(k, stats=st))
        c = fl.filament_candidates(mic, APIX, WIDTH, STEP, _Ctf(), OPTICS)
    finally:
        fl.trace_stack = orig
    kc = c.subset(fl.select(c))
    r = fl.recall(kc, truth, tol_a=15.0, psi_tol_deg=5.0, extent_a=EXT, edge_a=0.5 * WIDTH)
    print({a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()}, "stops", [s for s, _ in st["stops"]])
    assert r["missed"] == 0 and r["recall"] >= 0.85 and r["precision"] >= 0.9, r
    m = _match(kc, truth)
    for i, ids in enumerate(m):
        assert len(ids) >= 1, (i, m)
    assert not (m[0] & m[1]), m                       # X at 30 deg: two traces
    assert not (m[2] & m[3]), m                       # T: the stem is not the bar's continuation
    assert not (m[4] & m[5]), m                       # side by side: two traces
    assert len(m[0]) == 1 and len(m[1]) == 1, m       # each crossing filament: one trace through the crossing


def test_occupancy_by_direction():
    """A traced filament blocks a second trace at its own direction within half a width, not one crossing it, not one
    beside it a width away."""
    occ = fl.Occupancy(36, (100, 100), 5.0)
    occ.stamp(np.stack([np.linspace(10, 90, 40), np.full(40, 50.0)], 1))        # along x at y = 50
    assert occ.similar((50, 50), 0.0) and occ.similar((50, 53), 10.0)
    assert not occ.similar((50, 50), 60.0)                                     # crossing at 60 deg
    assert not occ.similar((50, 60), 0.0)                                      # a width (10 px) beside it
    assert occ.near_any(np.array([[50.0, 52.0], [50.0, 70.0]])).tolist() == [True, False]


def test_filamentnet_direction_labels():
    """Training labels: a crossing's pixels are positive in both filaments' direction channels, a filament's body
    beside its axis negative, an untrusted filament left out."""
    from celeris import filamentnet as fn
    segs = torch.tensor([[10, 50, 90, 50, 0], [50, 10, 50, 90, 0], [10, 20, 40, 20, 1]], dtype=torch.float32)
    pos, ign, neg = fn.label_maps(segs, (100, 100), 20.0, 12)
    assert pos.shape == (12, 100, 100)
    assert pos[0, 50, 50] and pos[6, 50, 50] and not pos[3, 50, 50]           # 0 and 90 deg at the crossing
    assert pos[0, 50, 20] and not pos[6, 50, 20]
    assert neg[:, 42, 20].all()                                                 # the body beside the axis
    assert not neg[0, 50, 50] and not neg[6, 50, 50] and neg[3, 50, 50]         # the crossing: neither filament's
    assert neg[3, 50, 20] and not neg[0, 50, 20]                                # on an axis: the other directions
    assert ign[:, 20, 25].all() and not neg[:, 20, 25].any()                    # the untrusted filament
    P = torch.zeros(12, 64, 64)
    P[0, 30:35, :] = 1.0                                                        # direction 0 along y = 32
    P[6, :, 30:35] = 1.0
    S, ang = fn.line_stack(P, 1.0, 8.0, 16.0)
    s = S[:, 32, 32].numpy()
    assert s[0] > 0.6 and s[18] > 0.6 and s[9] < 0.1                           # each filament its own angle
    D = fn.direction_maps(P, ang)
    assert float(D[1, 32, 10]) == pytest.approx(2 / 3, abs=1e-5)                # 5 deg: a third of the way to 15


def test_checked_fixture_and_crossing_counts():
    """The hand-checked TMV filaments (coordinates only) read as scripts/filament_eval.py reads them, and its crossing
    finder tells X crossings from T junctions."""
    import json
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import filament_eval as fe
    with open(os.path.join(os.path.dirname(__file__), "data", "tmv_filaments_checked.json"), encoding="utf-8") as f:
        d = json.load(f)
    assert len(d["micrographs"]) == 17
    n = 0
    for key, e in d["micrographs"].items():
        for q in e["sure"] + e["maybe"]:
            q = np.asarray(q, float)
            assert q.shape[1] == 2 and len(q) >= 2 and q.min() >= 0 and q.max() <= 1871, key
        n += len(e["sure"])
    assert n == 58
    lines = [np.array([[0, 0], [1000, 0]], float), np.array([[500, -500], [500, 500]], float),
             np.array([[800, 0], [800, 600]], float)]
    kinds = sorted(k for *_, k in fe.crossings_of(lines, 100.0))
    assert kinds == ["T", "X"]
