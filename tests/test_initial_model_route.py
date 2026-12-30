# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""InitialModel `sym_route` and band "auto" (sgd3d.sym_route_of / run_c1_then_global, jobs_initial.band_of): which route
and band a job gets, a stored band kept, the
refusals, the job's wiring (C1, T / O / I and sym_route direct take run_particles exactly as before; Cn / Dn take
run_c1_then_global), and the route itself with the projection matching stubbed: the C1 stage first, the stated group
imposed in the frame found in its map (also when that frame does not hold, with a warning), the second stage started
from the symmetrised map on the C1 stage's particles. CPU only, no images read; the real route on data is the ab
initio panel (docs/wiki/initialmodel.md).

    CELERIS_DEVICE=cpu pytest -q tests/test_initial_model_route.py
"""
import dataclasses
import math
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs, jobs_initial, sgd3d
from celeris.jobspec import settings_of, version_of

from test_initial_model_band import _project, _Stop


def test_route_of_each_group():
    r = sgd3d.sym_route_of
    assert [r("auto", s) for s in ("C1", "C2", "C8", "D2", "D7", "T", "O", "I", "I1")] == \
        ["direct", "c1_then_global", "c1_then_global", "c1_then_global", "c1_then_global", "direct", "direct", "direct",
         "direct"]
    assert r("auto", "D2", n_models=2) == "direct" and r("auto", "D2", start="classes") == "direct"
    assert r("direct", "D2") == "direct" and r("c1_then_global", "C3") == "c1_then_global"
    for kw, why in ((dict(sym="O"), "Cn / Dn"), (dict(sym="C1"), "Cn / Dn"), (dict(sym="D2", n_models=3), "one model"),
                    (dict(sym="D2", start="classes"), "particle start")):
        with pytest.raises(ValueError, match=why):
            r("c1_then_global", **kw)
    with pytest.raises(ValueError, match="auto, direct or c1_then_global"):
        r("sideways", "D2")


def test_settings_version_and_migrate():
    s = jobs.InitialModelSettings()
    assert version_of(jobs.InitialModelSettings) == 5 and s.band == "auto" and s.sym_route == "auto"
    kept = settings_of(SimpleNamespace(params=dict(settings_version=5, band="standard", sym="D2")), jobs.InitialModelSettings)
    assert kept.sym_route == "auto" and kept.band == "standard"          # (a stored band is kept; no route migration)
    older = settings_of(SimpleNamespace(params=dict(settings_version=4, start="particles")), jobs.InitialModelSettings)
    assert older.band == "standard"                                    # (jobs made before band: the standard band)


def _src(mask_a, apix=1.0, filament=False):
    parts = {"rlnHelicalTubeID": [1]} if filament else {}
    return SimpleNamespace(mask_diameter_a=mask_a, apix=apix, parts=parts)


def test_band_auto():
    S = jobs.InitialModelSettings
    lim = sgd3d.BAND_HIGH_MASK_A
    assert jobs_initial.band_of(S(), _src(103.0))[0] == "high"
    assert jobs_initial.band_of(S(), _src(lim))[0] == "high" and jobs_initial.band_of(S(), _src(lim + 1))[0] == "standard"
    assert jobs_initial.band_of(S(), _src(None))[0] == "standard"                    # (no particle size known: 200 A)
    assert jobs_initial.band_of(S(diameter_a=120.0), _src(300.0))[0] == "high"       # the job's own mask diameter first
    for s, src, why in ((S(n_models=2), _src(100.0), "models"), (S(), _src(100.0, filament=True), "filament"),
                        (S(max_res_a=6.0), _src(100.0), "max_res_a")):
        b, w = jobs_initial.band_of(s, src)
        assert b == "standard" and why in w
    assert jobs_initial.band_of(S(max_res_a=3.5), _src(100.0))[0] == "high"
    assert jobs_initial.band_of(S(band="standard"), _src(100.0)) == ("standard", "set")
    assert jobs_initial.band_of(S(band="high"), _src(300.0)) == ("high", "set")


def test_refusals_at_make():
    for kw, why in ((dict(sym="O", sym_route="c1_then_global"), "Cn / Dn"),
                    (dict(band="wide"), "auto, standard or high")):
        with pytest.raises(ValueError, match=why):
            jobs.initial_model_job(None, None, jobs.InitialModelSettings(**kw))


def _wired(tmp_path, monkeypatch):
    """The job's _initial_model_from_particles with the load and both routes stubbed: returns wire(**settings) -> what
    each route was called with."""
    prj, ex = _project(tmp_path)
    seen = {}

    def ses3d(project, job, src, diameter_a, max_res_a, *a, **k):
        seen["max_res"] = max_res_a
        return SimpleNamespace(), SimpleNamespace(), {}

    def direct(clf, out, prm, rs, **k):
        seen.update(route="direct", prm=prm, rs=rs, kw=k)
        raise _Stop

    def c1g(clf, out, prm, rs, rs_c1=None, **k):
        seen.update(route="c1_then_global", prm=prm, rs=rs, rs_c1=rs_c1, kw=k)
        raise _Stop
    from celeris import jobs_hetero, jobs_initial, jobs_refine3d, jobs_sources
    for _mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(_mod, "session_3d", ses3d)
    for _mod in (jobs, jobs_sources, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(_mod, "duplicate_distance", lambda project, pj: 1.0)
    monkeypatch.setattr(sgd3d, "run_particles", direct)
    monkeypatch.setattr(sgd3d, "run_c1_then_global", c1g)

    def wire(**kw):
        j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(**kw))
        s = settings_of(j, jobs.InitialModelSettings)
        seen.clear()
        with pytest.raises(_Stop):
            jobs._initial_model_from_particles(prj, j, s, lambda *a: None)
        return dict(seen)
    return wire


def test_route_wiring(tmp_path, monkeypatch):
    """C1, T / O / I and sym_route direct: run_particles with the job's group and the RandomStart / AbinitioParams the
    job made before the route existed (band_settings of the band, centring of the group); Cn / Dn: run_c1_then_global
    with the group in prm, its C1 stage's RandomStart centred for C1. The particle size here (12 A, mask 15 A) makes
    band auto high; band standard set by hand gives the standard band's numbers unchanged."""
    wire = _wired(tmp_path, monkeypatch)
    for sym in ("C1", "O"):
        w = wire(sym=sym, band="standard")
        assert w["route"] == "direct" and w["prm"].sym == sym and w["max_res"] == 6.0
        assert w["prm"] == ab.AbinitioParams(sym=sym, n_models=1, seed=0, seeds="independent", max_box=0, solvent_mask="auto")
        rs0 = sgd3d.RandomStart(rounds=80, batch_start=300, batch_end=1000, res_start=0.0, res_end=10.0, shift_a=0.0,
                                n_starts=3, positive=0.1, sym_fallback=True, **sgd3d.centring("mass", sym))
        assert w["rs"] == dataclasses.replace(rs0, shift_a=0.1 * 15.0)    # (the RandomStart made before but for the
        # shift range: auto_shift_a's, a tenth of the mask for an Extract of picks)
    w = wire(sym="D2", band="standard", sym_route="direct")
    assert w["route"] == "direct" and w["prm"].sym == "D2"
    w = wire(sym="D2", band="standard")
    assert w["route"] == "c1_then_global" and w["prm"].sym == "D2" and w["rs_c1"] is not None
    assert w["rs_c1"] == dataclasses.replace(w["rs"], **sgd3d.centring("mass", "C1"))
    w = wire(sym="C4", band="standard", sgd_center="shift")
    assert w["rs_c1"].center_shift and w["rs"].center_shift            # (Cn: shift kept in both)
    w = wire(sym="D2", band="standard", sgd_center="shift")
    assert w["rs_c1"].center_shift and not w["rs"].center_shift        # (Dn: shift only in the C1 stage)
    w = wire(sym="D2")                                                 # band auto: a 15 A mask is small
    assert w["route"] == "c1_then_global" and w["rs"].place_res == pytest.approx(sgd3d.HIGH_RES[1])
    assert w["prm"].global_iters == 0 and w["max_res"] == pytest.approx(sgd3d.HIGH_RES[1] / sgd3d.HIGH_LOAD)
    w = wire(sym="C1", diameter_a=400.0)                               # band auto, a large particle: standard
    assert w["route"] == "direct" and w["max_res"] == 6.0 and w["rs"].fold is None
    assert w["rs"].shift_a == pytest.approx(0.1 * 400.0)               # (an Extract of picks: a tenth of the mask)
    assert wire(sym="C1", sgd_shift_a=7.0)["rs"].shift_a == 7.0
    w = wire(sym="D2")
    assert w["rs"].shift_a == w["rs"].fold.shift_a == pytest.approx(0.1 * 15.0)


def _blob_map(b, centres, sigma=1.6):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for (px, py, pz) in centres:
        v += torch.exp(-((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2) / (2 * sigma ** 2))
    return v


def _d2_map(b=32):
    """A D2 cluster of asymmetric units (each three blobs), RELION's D2 axes (z, x, y) on the box axes."""
    unit = [(6.0, 3.0, 2.0), (8.0, 5.0, 4.0), (5.0, 7.0, 1.0)]
    pts = []
    for (x, y, z) in unit:
        pts += [(x, y, z), (x, -y, -z), (-x, y, -z), (-x, -y, z)]
    return _blob_map(b, pts)


def _route(tmp_path, monkeypatch, c1_map, sym="D2", **kw):
    """run_c1_then_global with run_particles stubbed: the C1 stage writes c1_map and its poses, the second stage
    records what it was given."""
    calls = []

    def stub(clf, outdir, prm, rs, idx=None, dedup=None, log=print, src=None, half_of=None, init=None):
        calls.append(dict(outdir=outdir, sym=prm.sym, idx=idx, init=init, rs=rs))
        if init is None and prm.sym == "C1":
            from celeris.maputil import write_mrc
            os.makedirs(outdir, exist_ok=True)
            write_mrc(os.path.join(outdir, "map.mrc"), c1_map.numpy(), 4.0)
            np.savez(os.path.join(outdir, "poses.npz"), idx=np.arange(3, 50))
            return dict(resolution_a=9.5, particles=47, starts=dict(requested=3, executed=3), seconds_total=10.0)
        return dict(resolution_a=8.0, particles=47, seconds_total=5.0, starts=dict(requested=0))
    monkeypatch.setattr(sgd3d, "run_particles", stub)
    out = str(tmp_path / "job")
    os.makedirs(out, exist_ok=True)
    rs, rs1 = sgd3d.RandomStart(), sgd3d.RandomStart(center_shift=True, center=False)
    summ = sgd3d.run_c1_then_global(SimpleNamespace(), out, ab.AbinitioParams(sym=sym, seed=3), rs, rs1,
                                    log=lambda *a: None, **kw)
    return summ, calls, out


def test_c1_then_global_route(tmp_path, monkeypatch):
    summ, calls, out = _route(tmp_path, monkeypatch, _d2_map())
    assert [c["sym"] for c in calls] == ["C1", "D2"]                 # the C1 stage first, then the group
    assert calls[0]["init"] is None and calls[0]["outdir"] == os.path.join(out, sgd3d.C1_STAGE_DIR)
    assert calls[0]["rs"].center_shift and not calls[1]["rs"].center_shift      # (each stage its own RandomStart)
    assert calls[1]["outdir"] == out and torch.equal(calls[1]["idx"], torch.arange(3, 50))
    init = calls[1]["init"]
    from celeris import voltools
    _, ccs = voltools.symmetrize_map(init, "D2")
    assert min(ccs) > 0.99                                            # the start carries the group
    r = summ["sym_route"]
    assert r["route"] == "c1_then_global" and r["frame_holds"] and "warning" not in r
    assert min(r["symmetrized_cc"]) > 0.9 and r["c1_resolution_a"] == 9.5 and r["c1_starts"]["executed"] == 3
    assert summ["seconds_total"] >= 5.0 and summ["resolution_a"] == 8.0
    d = os.path.join(out, sgd3d.C1_STAGE_DIR)
    assert os.path.exists(os.path.join(d, "symmetrized.mrc")) and not os.path.exists(os.path.join(d, "poses.npz"))
    json.dumps(r)                                                     # (the job's summary holds it)


def test_c1_then_global_keeps_the_group_when_the_frame_is_weak(tmp_path, monkeypatch):
    """A C1 map without the group: the stated group is still imposed (in the best frame found), never dropped, and the
    route warns."""
    c = torch.arange(32, dtype=torch.float32) - 16                # a pear: no 2-fold perpendicular to its long axis
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    pear = 2 * torch.exp(-(x ** 2 + y ** 2 + (z + 6) ** 2) / 32.0) + torch.exp(-((x - 3) ** 2 + y ** 2 + (z - 8) ** 2) / 8.0)
    summ, calls, _ = _route(tmp_path, monkeypatch, pear)
    assert [c["sym"] for c in calls] == ["C1", "D2"]
    r = summ["sym_route"]
    assert not r["frame_holds"] and r["frame_failed"] and "imposed in the best frame" in r["warning"]


def _pear():
    c = torch.arange(32, dtype=torch.float32) - 16
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return 2 * torch.exp(-(x ** 2 + y ** 2 + (z + 6) ** 2) / 32.0) + torch.exp(-((x - 3) ** 2 + y ** 2 + (z - 8) ** 2) / 8.0)


def test_auto_takes_the_direct_route_when_the_frame_is_weak(tmp_path, monkeypatch):
    """sym_route auto (direct_if_weak): a C1 map whose axes do not hold -> the second stage is the direct route (no start
    map: the projection matching from a random start with the group), on the C1 stage's particles, group kept; axes that
    hold -> the search from the symmetrised map as before."""
    summ, calls, _ = _route(tmp_path, monkeypatch, _pear(), direct_if_weak=True)
    assert [c["sym"] for c in calls] == ["C1", "D2"] and calls[1]["init"] is None
    assert torch.equal(calls[1]["idx"], torch.arange(3, 50))
    r = summ["sym_route"]
    assert r["route"] == "direct" and r["c1_stage"] and not r["frame_holds"] and "direct route" in r["warning"]
    summ, calls, _ = _route(tmp_path / "b", monkeypatch, _d2_map(), direct_if_weak=True)
    assert calls[1]["init"] is not None and summ["sym_route"]["route"] == "c1_then_global"


def test_shift_range_from_what_centred_the_particles(monkeypatch):
    """sgd_shift_a 0 (jobs_initial.auto_shift_a), from the images' origin: a 2D classification of the same boxes in the
    lineage (Class2D, Select, ParticleSets, nested) -> its offsets' 90th percentile x 1.25 (at least a tenth of the mask);
    images cut at picked or aligned centres (an Extract of picks, a re-centring Extract, Polish, a CtfRefine of them) ->
    a tenth; imported images without alignment offsets (ImportParticles image_offsets False: centred at their
    coordinates) -> a tenth; imported images with offsets or not recorded, and joins holding any (ParticleSets) -> a
    quarter. The shift grid
    holds at least one step either side, and a capped grid's coarser step is what a search refining it starts from."""
    import pandas as pd
    from celeris import jobs_sources
    off = np.linspace(0, 20, 101)                                    # 90th percentile 18 A
    tab = dict(uid=np.arange(101), cls=np.zeros(101, np.int16), psi=np.zeros(101), shift_x_a=off, shift_y_a=np.zeros(101))
    J = {}

    def job(i, type, inputs=(), **params):
        J[i] = SimpleNamespace(id=i, type=type, name=f"{i:03d}_{type.lower()}", params=params, inputs=list(inputs))
        return J[i]
    raw, rec, imp_ex = job(1, "Extract"), job(2, "Extract", recenter=9), job(3, "Extract", imported=True)
    c2d = job(4, "Class2D", particles=1)
    sel = job(5, "Select", source=4)
    sel2 = job(6, "Select", source=5)
    ps_imp = job(7, "ParticleSets", particles=[3])
    ctf_raw, ctf_rec = job(8, "CtfRefine", particles=1), job(10, "CtfRefine", particles=2)
    pol = job(11, "Polish", particles=1)
    join_mixed = job(12, "Extract", inputs=(99, 1, 3), imported=True, joined=20)      # (a ParticleSets join: picks + import)
    join_picks = job(13, "Extract", inputs=(99, 1, 2), imported=True, joined=21)      # (picks + re-centred picks)
    imp_picks = job(14, "Extract", imported=True, image_offsets=False)                # (an import without offsets)
    imp_off = job(15, "Extract", imported=True, image_offsets=True)                   # (an import with 2D / 3D offsets)
    join_imp_picks = job(16, "Extract", inputs=(99, 1, 14), imported=True, joined=22)  # (picks + imported picks)
    imp_bare = job(17, "Extract", imported=True, image_offsets=False, stand_in_positions=True)   # (a plain stack, or a
    stack = {1: raw, 2: rec, 3: imp_ex, 4: raw, 5: raw, 6: raw, 7: imp_ex, 8: ctf_raw, 10: ctf_rec, 11: pol, 12: join_mixed, 13: join_picks,
             14: imp_picks, 15: imp_off, 16: join_imp_picks, 17: imp_bare}     # .star of image names: no coordinates)
    lineage_c2d = {4: c2d, 5: c2d, 6: c2d}
    prj = SimpleNamespace(job=lambda j: J[j] if isinstance(j, int) else j,
                          ancestor=lambda c, types: lineage_c2d.get(c.id),
                          aligned_particles=lambda c: raw,
                          table=lambda j, name: SimpleNamespace(read=lambda cols: tab))
    monkeypatch.setattr(jobs_sources, "_stack_of", lambda project, j: stack[(j.id if hasattr(j, "id") else j)])
    src = SimpleNamespace(parts=pd.DataFrame(dict(celUid=np.arange(101))))
    f = lambda c, d=100.0: jobs_initial.auto_shift_a(prj, c, src, d)[0]
    assert f(c2d) == pytest.approx(1.25 * 18.0) and f(sel) == f(sel2) == pytest.approx(22.5)   # (nested Selects too)
    assert f(c2d, 400.0) == pytest.approx(40.0)                      # (at least a tenth of the mask)
    for c in (raw, rec, pol, ctf_rec, ctf_raw, join_picks, imp_picks, join_imp_picks):  # (a picker or an alignment
        assert f(c) == pytest.approx(10.0), c.name                                      # centred these images)
    for c in (imp_ex, ps_imp, join_mixed, imp_off, imp_bare):        # (centring not known)
        assert f(c) == pytest.approx(25.0), c.name
    # classes centred off their particles (median offset above 0.15 x the mask, the particles mostly on one side of the
    # class image: between touching neighbours) are left out of the percentile when they hold more than a tenth of the
    # particles and the other particles sit as a picker centres them (90th percentile within a tenth of the mask)
    cen = np.linspace(0, 10, 101)                                    # (90th percentile 9 A)
    near = np.full(40, 40.0) + np.linspace(-3, 3, 40)               # (a class 40 A off: 28 % of the particles)
    tab.update(uid=np.arange(141), cls=np.r_[np.zeros(101), np.full(40, 7)].astype(np.int16), psi=np.zeros(141),
               shift_x_a=np.r_[cen, near], shift_y_a=np.zeros(141))
    src.parts = pd.DataFrame(dict(celUid=np.arange(141)))
    every = lambda: 1.25 * np.percentile(tab["shift_x_a"], 90)
    r, why = jobs_initial.auto_shift_a(prj, c2d, src, 100.0)
    assert r == pytest.approx(11.25) and "1 class centred off" in why            # (with it: 51 A)
    assert f(c2d, 300.0) == pytest.approx(every())                   # (a 45 A limit keeps it)
    tab["shift_x_a"][:101] = off                                     # (the other particles off-centre too: 90th
    r, why = jobs_initial.auto_shift_a(prj, c2d, src, 100.0)         # percentile 18 A - every offset kept)
    assert r == pytest.approx(every()) and "centred off" not in why
    tab["shift_x_a"][:101] = np.r_[np.zeros(90), np.full(11, 10.0)]     # (their percentile exactly a tenth: still
    assert f(c2d) == pytest.approx(12.5)                                # centred as a picker centres them)
    tab["shift_x_a"][:101] = cen
    tab["psi"][101:] = np.linspace(0, 360, 40, endpoint=False)       # (the same offsets at every in-plane angle: the
    assert f(c2d) == pytest.approx(every())                          # box centres around the class - kept)
    tab["psi"][:] = 0
    keep = np.r_[np.arange(101), 101 + np.arange(0, 40, 5)]          # (a selection, uids not contiguous: 8 of 109
    src.parts = pd.DataFrame(dict(celUid=keep))                      # particles off, no more than the 10 % the
    r, why = jobs_initial.auto_shift_a(prj, c2d, src, 100.0)         # percentile leaves out - kept)
    assert r == pytest.approx(1.25 * np.percentile(tab["shift_x_a"][keep], 90)) and "centred off" not in why
    keep = np.r_[np.arange(90), 101 + np.arange(10)]                 # (exactly a tenth off: kept)
    src.parts = pd.DataFrame(dict(celUid=keep))
    r, why = jobs_initial.auto_shift_a(prj, c2d, src, 100.0)
    assert r == pytest.approx(1.25 * np.percentile(tab["shift_x_a"][keep], 90)) and "centred off" not in why
    tab["cls"][121:] = 8                                             # (two small classes, 6 + 6 of 113: together
    tab["shift_y_a"][0] = np.nan                                     # past the tenth - both out; an offset not
    keep = np.r_[np.arange(101), 101 + np.arange(6), 121 + np.arange(6)]           # recorded counts for nothing)
    src.parts = pd.DataFrame(dict(celUid=keep))
    r, why = jobs_initial.auto_shift_a(prj, c2d, src, 100.0)
    assert r == pytest.approx(1.25 * np.percentile(cen[1:], 90)) and "2 classes centred off" in why
    assert "12 of 112 particles" in why
    tab.update(uid=np.arange(141), cls=np.full(141, 7, np.int16), psi=np.zeros(141), shift_x_a=np.full(141, 40.0),
               shift_y_a=np.zeros(141))                              # (every class off: nothing shows how the picker
    src.parts = pd.DataFrame(dict(celUid=np.arange(141)))           # centred them - every offset kept)
    r, why = jobs_initial.auto_shift_a(prj, c2d, src, 100.0)
    assert r == pytest.approx(50.0) and "centred off" not in why
    z5, z8 = np.zeros(5), np.zeros(8)
    away, n = jobs_initial.off_centre_classes(np.array([1.0, 2.0, 30.0, 31.0, 3.0]), z5, z5, np.array([0, 0, 5, 5, 0]),
                                              15.0)
    assert away.tolist() == [False, False, True, True, False] and n == 1
    away, n = jobs_initial.off_centre_classes(np.array([1.0, 2.0, 30.0, -31.0, 3.0]), z5, z5, np.array([0, 0, 5, 5, 0]),
                                              15.0)                  # (box centres either side of the class centre)
    assert not away.any() and n == 0
    away, n = jobs_initial.off_centre_classes(np.array([1.0, 2.0, 30.0, 0.0, 3.0]), np.array([0, 0, 0, 31.0, 0]),
                                              np.array([0, 0, 0, 90.0, 0]), np.array([0, 0, 5, 5, 0]), 15.0)
    assert away.tolist() == [False, False, True, True, False]        # (an offset turned with its particle's psi: the
                                                                     # same place of the class frame)
    away, n = jobs_initial.off_centre_classes(np.array([30.0, 30.0]), np.zeros(2), np.array([0.0, 10.0]), np.zeros(2),
                                              15.0)                  # (psi in degrees: 10 degrees apart, one side)
    assert away.all() and n == 1
    away, n = jobs_initial.off_centre_classes(np.array([10.0, 14, 17, 30, 10, 12, 17, 30]), z8, z8,  # (an even class:
                                              np.array([3, 3, 3, 3, 1, 1, 1, 1]), 15.0)         # the mean of its middle two)
    assert away.tolist() == [True] * 4 + [False] * 4 and n == 1
    g = sgd3d.shift_grid(11.0, 12.0)
    assert len(g) == 5 and float(g.norm(dim=1).max()) == pytest.approx(12.0)
    assert len(sgd3d.shift_grid(24.0, 12.0)) == 13                    # (as before once the range holds a step)
    st = sgd3d.shift_step(41.0, 1.75, 450)                           # (the cap: 41 A at 1.75 A held ~1,700 offsets)
    assert st == pytest.approx(41.0 * math.sqrt(math.pi / 450)) and len(sgd3d.shift_grid(41.0, 1.75, 450)) <= 460
    assert sgd3d.shift_step(18.8, 2.6, 450) == 2.6                   # (no cap where the grid is small)


def test_import_records_whether_images_carry_offsets():
    """importparticles.offset_columns: RELION rlnOriginX(Angst) / cryoSPARC alignments2D or 3D shift -> True (the images
    may sit off the box centre); coordinates and CTF only -> False (centred at their coordinates)."""
    import pandas as pd
    from celeris import importparticles as ip
    rel = lambda cols: SimpleNamespace(parts=pd.DataFrame({c: [0.0] for c in cols}))            # noqa: E731
    assert not ip.offset_columns(rel(["rlnCoordinateX", "rlnCoordinateY", "rlnDefocusU", "rlnAutopickFigureOfMerit"]))
    assert ip.offset_columns(rel(["rlnCoordinateX", "rlnOriginXAngst", "rlnOriginYAngst"]))
    assert ip.offset_columns(rel(["rlnCoordinateX", "rlnOriginX", "rlnOriginY", "rlnAngleRot"]))
    cs = lambda names: SimpleNamespace(cs=np.zeros(2, dtype=[(n, "f4") for n in names]))         # noqa: E731
    assert not ip.offset_columns(cs(["uid", "location/center_x_frac", "pick_stats/ncc_score"]))
    assert ip.offset_columns(cs(["uid", "alignments2D/shift"])) and ip.offset_columns(cs(["uid", "alignments3D/shift"]))


def test_band_auto_follows_an_explicit_last_resolution():
    """band auto with sgd_res_end_a set finer than the standard band (3 A) and max_res_a 3.4 A: the high band would grow
    the map to 3 A with particles loaded only to 3.4 A (refused at run): auto takes the standard band and says why."""
    b, why = jobs_initial.band_of(jobs.InitialModelSettings(sgd_res_end_a=3.0, max_res_a=3.4), _src(100.0))
    assert b == "standard" and "max_res_a" in why
    assert jobs_initial.band_of(jobs.InitialModelSettings(sgd_res_end_a=3.0, max_res_a=3.0), _src(100.0))[0] == "high"


def _shell(b=32, r=10.0):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return torch.exp(-((torch.sqrt(x ** 2 + y ** 2 + z ** 2) - r) ** 2) / 4.0)


@pytest.mark.parametrize("sym", ["C4", "D2"])
def test_featureless_shell_does_not_pass_the_route_gate(tmp_path, monkeypatch, sym):
    """A featureless shell correlates ~1.000 with itself at every angle: symalign.holds' relative margin let it pass
    (control 0.9997). The route's gate (sgd3d.route_frame_holds) asks for a margin over the controls: with sym_route
    auto the direct route makes the map and the job warns; the stated group is imposed either way."""
    summ, calls, _ = _route(tmp_path, monkeypatch, _shell(), sym=sym, direct_if_weak=True)
    r = summ["sym_route"]
    assert not r["frame_holds"] and r["route"] == "direct" and r["warning"]
    assert [c["sym"] for c in calls] == ["C1", sym]


def test_off_centre_map_is_centred_before_the_frame(tmp_path, monkeypatch):
    """A D2 C1 map 4 voxels off its symmetry centre: centred first (symalign.symmetry_centre), its axes then hold and
    the shift is recorded."""
    v = torch.roll(_d2_map(), shifts=(4, -3, 2), dims=(0, 1, 2))
    summ, calls, _ = _route(tmp_path, monkeypatch, v, direct_if_weak=True)
    r = summ["sym_route"]
    assert r["frame_holds"] and r["route"] == "c1_then_global" and r["symmetry_centre_a"] is not None
    from celeris import voltools
    assert min(voltools.symmetrize_map(calls[1]["init"], "D2")[1]) > 0.99


def test_band_warning():
    """band standard set on a particle band auto makes high: a warning (the map may be wrong); band high, set or auto:
    a note that it can take hours; band standard on a large particle: nothing."""
    from celeris.notes import NOTE
    w = jobs_initial.band_warning("standard", "standard", 120.0, 30000)
    assert w and not w.startswith(NOTE) and "wrong" in w
    for setting in ("auto", "high"):
        n = jobs_initial.band_warning(setting, "high", 120.0, 30000)
        assert n.startswith(NOTE) and "hours" in n and "30,000" in n
    assert jobs_initial.band_warning("standard", "standard", 250.0, 30000) is None
    assert jobs_initial.band_warning("auto", "standard", 250.0, 30000) is None
