# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Science regression tests, each against the case that showed the problem (CPU, seconds).

    pytest -q tests/test_science_fixes.py
"""
import math
import os

import numpy as np
import torch

from celeris import abinitio as ab
from celeris.maputil import kgrid3, resolution_from_fsc


# -------------------------------------------------------------- the sphere FSC without a solvent mask
def _blob_particle(n, apix, radius_a, n_blobs, blob_a, seed):
    """Gaussian blobs inside a sphere of radius_a about voxel n // 2 (the outermost blobs' tails cross it)."""
    rng = np.random.default_rng(seed)
    r = (np.arange(n) - n // 2) * apix
    z, y, x = np.meshgrid(r, r, r, indexing="ij")
    v = np.zeros((n, n, n))
    for _ in range(n_blobs):
        while True:
            c = rng.uniform(-radius_a, radius_a, 3)
            if np.linalg.norm(c) <= radius_a:
                break
        v += rng.uniform(0.5, 1.5) * np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * blob_a ** 2))
    return torch.as_tensor(v / v.std(), dtype=torch.float32)


def _band_limit(v, k):
    return torch.fft.irfftn(torch.fft.rfftn(v) * (kgrid3(v.shape[0], "cpu") <= k), s=v.shape)


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D (as tests/test_fsc_leakage.py)."""

    def __init__(self, x, ctf_p, optics, apix, diameter_a):
        from types import SimpleNamespace
        b = x.shape[-1]
        self.dev, self.bmax, self.box_a = torch.device("cpu"), b, b * apix
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=diameter_a, image_mask_a=0.0)
        self.radius_a = diameter_a / 2
        self.X = torch.fft.rfft2(x, norm="forward")

    def _fetch(self, idx, dev, b):
        return self.X[torch.as_tensor(idx)].to(dev)

    _fetch_align = _fetch


def test_sphere_fsc_corrected_when_the_edge_cuts_density():
    """A particle whose density reaches diameter_a / 2, signal hard band-limited at 8 A, independent noise:
    the soft-sphere curves (jobs.sphere_fsc, fscset 'spherical') must not read finer than the band; uncorrected they
    did (5.2 / 5.7 A)."""
    from celeris import fscset
    from celeris.jobs import sphere_fsc
    n, apix, band_a = 96, 1.5, 8.0
    box_a = n * apix
    s = _band_limit(_blob_particle(n, apix, 40.0, 120, 2.0, 5), box_a / band_a)
    s = s / s.std()
    g = torch.Generator().manual_seed(11)
    h1, h2 = (s + torch.randn(s.shape, generator=g) for _ in range(2))
    sph = ab.sphere_mask(n, 40.0 / apix, 3.0, "cpu")
    raw = resolution_from_fsc(ab.fsc_maps(h1 * sph, h2 * sph), box_a)
    assert raw < band_a - 1.0, raw                            # the case: the uncorrected sphere reads too fine
    got = resolution_from_fsc(sphere_fsc(h1, h2, 80.0, apix), box_a)
    assert got >= band_a - 0.5, (got, raw)
    cur = fscset.fsc_set(h1, h2, ab.sphere_mask(n, 45.0 / apix, 4.0, "cpu"), apix, 80.0)
    sp = resolution_from_fsc(np.nan_to_num(cur["spherical"], nan=0.0), box_a)
    assert sp >= band_a - 0.5, sp


def _no_mask_case(seed=3):
    from celeris.engine import Optics, ctf_2d, freqs
    b, apix, n = 48, 2.5, 400
    box_a = b * apix
    k_sig = 9                                                 # signal to 13.3 A, nothing finer
    s = _band_limit(_blob_particle(b, apix, 30.0, 80, 2.5, seed), k_sig)
    V = ab.Volume(b, "cpu")
    V.set_real(s)
    g = torch.Generator().manual_seed(5)
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360 - 180,
                           torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360 - 180).float()
    fy, fx = freqs(b, "cpu")
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = 15000.0
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    x = torch.fft.irfft2(V.project(A) * ctf_2d(ctf_p, optics, fy, fx, box_a), s=(b, b), norm="forward")
    x = x / x.std() + 0.7 * torch.randn(x.shape, generator=torch.Generator().manual_seed(6))
    # trilinear insertion spreads the last signal shell into the next one: no reported resolution finer than that
    return _Loaded(x, ctf_p, optics, apix, diameter_a=60.0), A, s, box_a / (k_sig + 1)


def test_refine_without_solvent_mask_reports_corrected_sphere_fsc():
    """refine_particles with no solvent mask (Refine3D mask none) reports the sphere FSC corrected by phase
    randomisation: not finer than the data's band limit."""
    clf, A, s, band_a = _no_mask_case()
    n = len(A)
    *_, vols = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [s], n_iter=1, res_start=15.0,
                                   step_start=2.0, step_min=2.0, max_angle=2.0, max_shift=1.0, solvent_mask=None,
                                   log=lambda *a: None)
    rep = ab.refine_particles.last_res_reported[0]
    assert rep >= band_a - 0.01, (rep, band_a)
    sph = ab.sphere_mask(48, 30.0 / 2.5, 3.0, "cpu")           # what it reported before: the uncorrected sphere
    raw = resolution_from_fsc(ab.fsc_maps(vols[0][0].real() * sph, vols[0][1].real() * sph), 120.0)
    assert raw < band_a - 2.0, raw                            # (8.6 A for 12 A data)


# ------------------------------------------------------------------------------------- MRC axis order
def _chiral(n=32, seed=4):
    rng = np.random.default_rng(seed)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    v = np.zeros((n, n, n), np.float32)
    for _ in range(25):
        c = rng.uniform(-9, 9, 3) + np.array([3.0, -2.0, 1.0])
        v += np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / 4.0).astype(np.float32)
    return v                                                   # (z, y, x)


def _write_321(path, v, apix=2.0):
    """An EMDB-style file: columns z, rows y, sections x (MAPC 3, MAPR 2, MAPS 1) - the stored array is (x, y, z)."""
    import mrcfile
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.ascontiguousarray(v.transpose(2, 1, 0)))
        f.voxel_size = apix
        f.header.mapc, f.header.mapr, f.header.maps = 3, 2, 1


def _cc(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def test_read_mrc_honours_the_axis_order(tmp_path):
    """maputil.read_mrc returns (z, y, x) for any MAPC / MAPR / MAPS (the job of a linked non-xyz map, read by every
    map reader after it); the viewer's preview and the map views too."""
    from celeris import gallery
    from celeris.maputil import mrc_axes_of, read_mrc, zyx_shape
    v = _chiral()
    p = str(tmp_path / "emd_321.map")
    _write_321(p, v)
    assert mrc_axes_of(p) == (3, 2, 1)
    w, ap = read_mrc(p)
    assert w.shape == v.shape and ap == 2.0 and _cc(w, v) > 0.999
    assert zyx_shape((10, 20, 30), (3, 2, 1)) == (30, 20, 10) and zyx_shape((10, 20, 30), (1, 2, 3)) == (10, 20, 30)
    gallery.map_views(p, px=64)                               # reads through read_mrc


def test_importmap_writes_xyz(tmp_path):
    """ImportMap writes a non-xyz map (and its halves and mask) in x y z order, never links it as it is."""
    import mrcfile
    import celeris as cel
    v = _chiral()
    rng = np.random.default_rng(1)
    paths = {}
    for k, arr in (("map", v), ("half1", v + 0.1 * rng.standard_normal(v.shape).astype(np.float32)),
                   ("half2", v + 0.1 * rng.standard_normal(v.shape).astype(np.float32)),
                   ("mask", (v > 0.2 * v.max()).astype(np.float32))):
        paths[k] = str(tmp_path / f"{k}_321.map")
        _write_321(paths[k], arr)
    prj = cel.open(str(tmp_path / "prj"), create=True)
    j = prj.import_map(path=paths["map"], half1=paths["half1"], half2=paths["half2"], mask=paths["mask"], link=True,
                       inline=True, log=False)
    m = j.map()
    m = np.asarray(m[0] if isinstance(m, tuple) else m, np.float32)
    assert _cc(m, v) > 0.999
    for name in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc"):
        f = next(os.path.join(dp, x) for dp, _, fs in os.walk(str(tmp_path / "prj" / "jobs")) for x in fs
                 if x.endswith("_" + name))
        assert not os.path.islink(f), name
        with mrcfile.open(f, permissive=True) as h:
            assert (int(h.header.mapc), int(h.header.mapr), int(h.header.maps)) == (1, 2, 3), name
            ref = v if name == "map.mrc" else None
            if ref is not None:
                assert _cc(np.asarray(h.data, np.float32), ref) > 0.999


# -------------------------------------------------------------- near-duplicate picks across half sets
def test_near_duplicates_by_micrograph_and_group():
    from celeris.jobs import near_duplicates
    cen = np.array([[0, 0], [5, 0], [100, 0], [0, 0], [104, 0]], np.float64)
    mov = np.array([0, 0, 0, 1, 0])
    assert near_duplicates(cen, mov, 10.0).tolist() == [True, True, True, False, True]
    # only pairs in different groups (half sets)
    assert near_duplicates(cen, mov, 10.0, group=np.array([0, 0, 0, 1, 1])).tolist() == [False, False, True, False, True]


def _dup_set(tmp_path, share):
    """Imported particles (12 per micrograph, 70 A apart) where a share of them is a second pick of its neighbour,
    3 A away; neighbours alternate half sets."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_validation import _imported
    from celeris.jobs import particle_source

    def edit(b):
        p = b["particles"]
        k = np.flatnonzero(np.arange(len(p)) % 2 == 1)[: int(round(share * len(p)))]
        p.loc[k, "rlnCoordinateX"] = p["rlnCoordinateX"].to_numpy()[k - 1] + 3.0
        p.loc[k, "rlnCoordinateY"] = p["rlnCoordinateY"].to_numpy()[k - 1]
    prj, imp, ex = _imported(tmp_path, f"dup{int(share * 100)}", edit)
    src = particle_source(prj, ex)
    half = (np.arange(src.N) % 2).astype(np.int64)
    return prj, ex, src, half


def test_split_leaks_count_near_duplicates_across_halves(tmp_path):
    from celeris import validation as vl
    prj, ex, src, half = _dup_set(tmp_path, 0.25)
    leaks = vl.near_duplicate_leaks(prj, ex, src, np.arange(src.N), half)
    assert leaks["near_particles"] == src.N and leaks["near_duplicates"] >= 0.4 * src.N
    rec = vl.decide(dict(job="009_x", fresh=True, resolution_a=5.0, leaks=leaks))
    assert rec["status"] == "compromised"
    assert "near_duplicates_in_both_halves" in {r["code"] for r in rec["reasons"]}
    clean = vl.decide(dict(job="009_x", fresh=True, resolution_a=5.0, leaks=dict(near_duplicates=0, near_particles=src.N)))
    assert clean["status"] == "verified"
    small = vl.decide(dict(job="009_x", fresh=True, resolution_a=5.0, leaks=dict(near_duplicates=1, near_particles=200)))
    assert small["status"] == "verified"            # 0.5 %: a note, not compromised


def test_near_duplicates_counted_at_the_aligned_centres_too(tmp_path):
    """Picks far apart whose final shifts put them on one spot are one particle in both half sets: the record counts
    them by the poses job's own aligned centres (pick + shift), not by the picks alone. A Live refinement of a 50 A
    particle had no picks within 25 A across halves but 9.6 % of its particles with a twin of the other half within
    5 A of their aligned centres."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_validation import _imported
    from celeris import validation as vl
    from celeris.jobs import particle_source

    def onto_neighbour(b):
        p = b["particles"]
        k = np.flatnonzero((np.arange(len(p)) % 2 == 1) & (p["rlnRandomSubset"].to_numpy() == 2))
        k = k[p["rlnMicrographName"].to_numpy()[k] == p["rlnMicrographName"].to_numpy()[k - 1]]
        # RELION origin = -shift: aligned centre = pick - origin = the previous (other half's) pick
        mic_apix = 1.0 if "rlnMicrographPixelSize" not in b.get("optics", {}) else \
            float(b["optics"]["rlnMicrographPixelSize"].iloc[0])
        dx = (p["rlnCoordinateX"].to_numpy()[k] - p["rlnCoordinateX"].to_numpy()[k - 1]) * mic_apix
        dy = (p["rlnCoordinateY"].to_numpy()[k] - p["rlnCoordinateY"].to_numpy()[k - 1]) * mic_apix
        p.loc[k, "rlnOriginXAngst"] = dx
        p.loc[k, "rlnOriginYAngst"] = dy
    prj, imp, ex = _imported(tmp_path, "aligned_dup", onto_neighbour)
    src = particle_source(prj, ex)
    half = prj.table(imp, "particles").read(["uid", "half"])
    order = np.argsort(half["uid"])
    uid = src.parts["celUid"].to_numpy(np.int64)
    h = np.asarray(half["half"], np.int64)[order[np.searchsorted(half["uid"], uid, sorter=order)]]
    picked = vl.near_duplicate_leaks(prj, ex, src, np.arange(src.N), h)
    assert picked["near_duplicates"] == 0                       # the picks alone: nothing close
    leaks = vl.near_duplicate_leaks(prj, ex, src, np.arange(src.N), h, job=imp)
    assert leaks["near_duplicates"] >= 0.5 * src.N and leaks["near_aligned"] == leaks["near_duplicates"]
    rec = vl.decide(dict(job="009_x", fresh=True, resolution_a=5.0, leaks=leaks))
    assert rec["status"] == "compromised"
    r = [x for x in rec["reasons"] if x["code"] == "near_duplicates_in_both_halves"][0]
    assert "after alignment" in r["text"]
    ev = vl.evidence(prj, imp, resolution_a=5.0, box_a=100.0, pj=ex, src=src, img=np.arange(src.N), half=h)
    assert ev["leaks"]["near_duplicates"] == leaks["near_duplicates"]     # the record of a job reads its own poses


def test_refine3d_from_a_map_alone_drops_duplicates_before_the_split(tmp_path, monkeypatch):
    """run_refine3d with no poses: the duplicate picks are gone before session_3d (and the split) sees the source."""
    from celeris import jobs as jb
    prj, ex, src0, _ = _dup_set(tmp_path, 0.25)
    seen = {}

    class Stop(Exception):
        pass

    def fake_session(project, job, src, *a, **k):
        seen["N"] = src.N
        raise Stop
    from celeris import jobs_initial, jobs_hetero  # (split: patched where used)
    for _mod in (jb, jobs_initial, jobs_hetero):
        monkeypatch.setattr(_mod, "session_3d", fake_session)
    job = prj.new_job("Refine3D", dict(particles=ex.id, diameter_a=40.0), [ex], "probe")
    try:
        jb.run_refine3d(prj, job, log=lambda *a, **k: None)
    except Exception:       # Stop, or @logged's wrapping of it
        pass
    assert seen.get("N") == src0.N - int(round(0.25 * src0.N))


# ------------------------------------------------------------------------ work / free test of a model
def _small_model(n_res=40, seed=0, box=40, apix=1.0):
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from celeris import modelval as mv
    rng = np.random.default_rng(seed)
    pts = [np.zeros(3)]
    while len(pts) < n_res * 5:
        d = rng.normal(size=3)
        p = pts[-1] + 1.5 * d / np.linalg.norm(d)
        if np.linalg.norm(p) < 12 and all(np.linalg.norm(p - q) > 1.3 for q in pts[-40:]):
            pts.append(p)
    xyz = np.array(pts) + box * apix / 2
    n = len(xyz)
    el = np.array(["N", "C", "C", "O", "C"] * n_res)[:n]
    names = np.array(["N", "CA", "C", "O", "CB"] * n_res)[:n]
    res = np.repeat(np.arange(1, n_res + 1), 5)[:n]
    return mv.Model(xyz=xyz, element=el, b=np.full(n, 20.0, np.float32), occ=np.ones(n, np.float32), name=names,
                    resname=np.array(["ALA"] * n), chain=np.array(["A"] * n), resseq=res.astype(str),
                    het=np.zeros(n, bool))


def test_work_free_graded_only_for_a_half_refined_model():
    from celeris import modelval as mv
    from celeris import modelrefine
    import inspect
    m = _small_model()
    mm = mv.model_map(m, 40, 1.0, dev=torch.device("cpu")).numpy()
    g = np.random.default_rng(0)
    h1, h2 = (mm + 0.3 * mm.std() * g.standard_normal(mm.shape).astype(np.float32) for _ in range(2))
    full = 0.5 * (h1 + h2)
    s0 = mv.validate(full, m, 1.0, h1, h2, work_half=0, q=False, log=lambda *a: None)
    assert s0["summary"]["work_free_test"] == "not tested" and "work_minus_free_mean" not in s0["summary"]
    assert "half1_masked" in s0["curves"] and "work_masked" not in s0["curves"]
    s1 = mv.validate(full, m, 1.0, h1, h2, work_half=2, q=False, log=lambda *a: None)["summary"]
    assert s1["work_free_test"] == "tested" and s1["work_half"] == 2 and "work_minus_free_mean" in s1
    assert mv.ModelValidateSettings().work_half == 0 and "s.use_half or 1" not in inspect.getsource(modelrefine)


def test_the_work_free_warning_scales_with_the_resolution():
    """The work - free warning's limit grows with the band's resolution d (0.06 up to 3 A, x (d / 3 A)^3
    beyond): restrained refinements at 3.4 - 5 A whose gap a fixed 0.05 flagged pass (flat B, largest of the
    calibration's cases: 0.063 at a 3.44 A band, 0.149 at 5.03 A; the job's default 0.065 at 3.13 A), a refinement with
    the geometry nearly off and the B values free is flagged (0.113 at 3.44 A), and validate writes the limit with the
    gap."""
    from celeris import modelval as mv
    assert mv.work_free_limit(2.5) == mv.work_free_limit(3.0) == mv.WORK_FREE_LIMIT == 0.06
    assert abs(mv.work_free_limit(4.5) - 0.06 * 1.5 ** 3) < 1e-12 and mv.work_free_limit(None) == 0.06

    def warned(gap, d, with_limit=True):
        summ = dict(work_minus_free_mean=gap, work_free_band_a=d)
        if with_limit:
            summ["work_minus_free_limit"] = round(mv.work_free_limit(d), 4)
        return any(w.startswith("FSC_work above FSC_free") for w in mv.warnings_for(summ))
    for gap, d in ((0.0634, 3.44), (0.1493, 5.03), (0.1250, 4.91), (0.0652, 3.13), (0.0452, 2.70)):
        assert not warned(gap, d) and not warned(gap, d, with_limit=False), (gap, d)
    assert warned(0.1133, 3.44) and warned(0.07, 2.8) and warned(0.25, 4.5)
    # a stored limit is the one used (as the report pages read it), at the limit itself no warning, and a report
    # without a band warns against the 3 A limit without failing
    flag = lambda summ: any(w.startswith("FSC_work above FSC_free") for w in mv.warnings_for(summ))
    assert flag(dict(work_minus_free_mean=0.08, work_free_band_a=4.0, work_minus_free_limit=0.05))
    assert not flag(dict(work_minus_free_mean=0.08, work_free_band_a=4.0, work_minus_free_limit=0.08))
    assert flag(dict(work_minus_free_mean=0.08)) and flag(dict(work_minus_free_mean=0.08, work_free_band_a=None))
    m = _small_model()
    mm = mv.model_map(m, 40, 1.0, dev=torch.device("cpu")).numpy()
    g = np.random.default_rng(1)
    h1, h2 = (mm + 0.3 * mm.std() * g.standard_normal(mm.shape).astype(np.float32) for _ in range(2))
    s = mv.validate(0.5 * (h1 + h2), m, 1.0, h1, h2, work_half=1, q=False, log=lambda *a: None)["summary"]
    assert s["work_minus_free_limit"] == round(mv.work_free_limit(s["work_free_band_a"]), 4)


def test_work_free_band_ends_at_the_corrected_half_map_resolution():
    # the uncorrected masked FSC of a tight model mask stays high to Nyquist; work - free is averaged only to the
    # half maps' corrected resolution (else shells without signal shrink it, by an amount set by box and pixel size)
    from celeris import modelval as mv
    m = _small_model()
    mm = mv.model_map(m, 40, 1.0, dev=torch.device("cpu")).numpy()
    g = np.random.default_rng(1)
    h1, h2 = (mm + 0.3 * mm.std() * g.standard_normal(mm.shape).astype(np.float32) for _ in range(2))
    s = mv.validate(0.5 * (h1 + h2), m, 1.0, h1, h2, work_half=1, q=False, log=lambda *a: None)["summary"]
    # the band's last shell is the corrected curve's 0.143 shell itself (not one lost to rounding), capped at Nyquist
    k = min(int(round(40.0 / s["half_maps_corrected_0.143_a"])), 20)
    assert s["work_free_band_a"] == round(40.0 / k, 2)
    for k_shell in range(10, 21):                    # 40 / 14 = 2.857 -> 2.86 must still give shell 14, not 13
        r = round(40.0 / k_shell, 2)
        assert int(round(40.0 / r)) == k_shell


def test_side_chains_on_one_half_do_not_log_no_half_maps():
    import inspect
    from celeris import modelrefine, sidechains
    assert "in_sample" in inspect.signature(sidechains.build_side_chains).parameters
    src = inspect.getsource(modelrefine.side_chain_stage)
    assert "in_sample=" in src
    from celeris import modelfinalize
    assert modelfinalize._one_half(0) == "" and "half map 2" in modelfinalize._one_half(2)
    assert inspect.getsource(modelfinalize.finalize).count("in_sample=_one_half(use_half)") == 2


# ------------------------------------------------------------------------------------------ ADP start
def test_adp_starts_at_its_initial_b():
    from celeris import modelrefine as mr
    assert abs(float(mr.adp_bound(torch.zeros(1))[0]) - mr.B_INIT) < 1e-3
    b = mr.adp_bound(torch.tensor([-20.0, 20.0]))
    assert mr.B_MIN - 1e-3 <= float(b[0]) < mr.B_MIN + 1 and mr.B_MAX - 1 < float(b[1]) <= mr.B_MAX + 1e-3


# ------------------------------------------------------------------------------- B on the map's scale
def test_refine_adp_returns_the_maps_b():
    """A map whose atoms have B 40 (made by refine_adp's own splat, its b_add taken off): refine_adp writes ~40, not
    40 - b_add."""
    from types import SimpleNamespace
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    apix, n, B = 1.5, 40, 40.0
    m = _small_model(box=n, apix=apix)
    el = np.asarray(m.element).astype(str)
    a, bb = mv._coeffs(el)
    x = torch.as_tensor(m.xyz, dtype=torch.float32)
    v = mr._splat(x, torch.full((len(m),), B - 10 * apix ** 2), torch.as_tensor(a, dtype=torch.float32),
                  torch.as_tensor(bb, dtype=torch.float32), (n, n, n), apix, torch.zeros(3))
    T = SimpleNamespace(el=el, atom_res=np.arange(len(m)) // 5)
    Bfit = mr.refine_adp(T, m.xyz, v.numpy(), apix, (0.0, 0.0, 0.0), torch.device("cpu"), res=4.0, log=lambda *a: None)
    assert abs(float(np.median(Bfit)) - B) < 4.0, np.median(Bfit)


def test_refine_adp_per_atom_follows_atoms_within_a_residue():
    """Atoms of one residue with B 30 and 90 (alternating): one B per residue gives each atom the residue's B; with
    `atom` the two groups are apart again (ratio of their medians well above 1) while the residue mean stays."""
    from types import SimpleNamespace
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    apix, n = 1.5, 40
    m = _small_model(box=n, apix=apix)
    el = np.asarray(m.element).astype(str)
    a, bb = mv._coeffs(el)
    Bt = np.where(np.arange(len(m)) % 2 == 0, 30.0, 90.0) - 10 * apix ** 2
    x = torch.as_tensor(m.xyz, dtype=torch.float32)
    v = mr._splat(x, torch.as_tensor(Bt, dtype=torch.float32), torch.as_tensor(a, dtype=torch.float32),
                  torch.as_tensor(bb, dtype=torch.float32), (n, n, n), apix, torch.zeros(3))
    T = SimpleNamespace(el=el, atom_res=np.arange(len(m)) // 5)
    kw = dict(res=3.0, log=lambda *a: None)
    B0 = mr.refine_adp(T, m.xyz, v.numpy(), apix, (0.0, 0.0, 0.0), torch.device("cpu"), atom=0.0, **kw)
    B1 = mr.refine_adp(T, m.xyz, v.numpy(), apix, (0.0, 0.0, 0.0), torch.device("cpu"), atom=10.0, **kw)
    lo, hi = np.arange(len(m)) % 2 == 0, np.arange(len(m)) % 2 == 1
    assert len({round(float(b), 3) for b in B0[:5]}) == 1                       # residue-wise: one value per residue
    assert np.median(B1[hi]) / np.median(B1[lo]) > 1.3 > np.median(B0[hi]) / np.median(B0[lo]) + 0.2


# ------------------------------------------------------------------------- Q-scores without hydrogens
def test_qscores_leave_hydrogens_out():
    """Riding H next to every heavy atom: the heavy atoms' Q is what it is without them, the H are NaN (MapQ)."""
    from celeris import modelval as mv
    m = _small_model()
    rng = np.random.default_rng(2)
    d = rng.normal(size=(len(m), 3))
    hx = m.xyz + d / np.linalg.norm(d, axis=1, keepdims=True)
    mh = mv.Model(xyz=np.concatenate([m.xyz, hx]), element=np.concatenate([m.element, np.array(["H"] * len(m))]),
                  b=np.concatenate([m.b, m.b]), occ=np.concatenate([m.occ, m.occ]),
                  name=np.concatenate([m.name, np.array(["H"] * len(m))]), resname=np.concatenate([m.resname] * 2),
                  chain=np.concatenate([m.chain] * 2), resseq=np.concatenate([m.resseq] * 2),
                  het=np.zeros(2 * len(m), bool))
    v = mv.model_map(m, 40, 1.0, dev=torch.device("cpu"))
    q_h = mv.q_scores(v, mh, 1.0)
    q0 = mv.q_scores(v, m, 1.0)
    assert np.isnan(q_h[len(m):]).all()
    np.testing.assert_allclose(q_h[:len(m)], q0, atol=1e-6, equal_nan=True)


# ----------------------------------------------------------------------------------------- expected Q
def test_expected_q_is_mapqs_sigma_04_peak():
    from celeris import modelval as mv
    for res, q in ((2.0, 0.730), (2.5, 0.618), (3.0, 0.521), (3.5, 0.439), (4.0, 0.370)):   # MapQ ExpectedQScore s0.4
        assert abs(mv.expected_q(res) - q) <= 0.0015, (res, mv.expected_q(res))


# ----------------------------------------------------------------------------------- unknown elements
def test_unknown_elements_warn():
    import warnings
    from celeris import modelval as mv
    assert mv.unknown_elements(["C", "N", "d", "Zn", "SR", "Au"]) == ["AU", "SR"]
    mv._WARNED.discard("SR")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mv._coeffs(np.array(["C", "SR"]))
    assert any("SR" in str(x.message) for x in w)
    m = _small_model()
    m.element = np.asarray(m.element, "<U2")
    m.element[:3] = "BA"
    v = mv.model_map(m, 40, 1.0, dev=torch.device("cpu")).numpy()
    s = mv.validate(v, m, 1.0, q=False, log=lambda *a: None)["summary"]
    assert s["unknown_elements"] == ["BA"] and any("BA" in x for x in mv.warnings_for(s))


# --------------------------------------------------------------------------- dose weights and voltage
def test_critical_exposure_scales_with_voltage():
    from celeris.preprocess import dose_weights, exposure_voltage_factor
    from celeris.tomo_extract import dose_weight
    from celeris.tomo_reconstruct import critical_exposure
    assert exposure_voltage_factor(300) == 1.0
    for kv, f in ((200, 0.802), (120, 0.571), (100, 0.498)):
        assert abs(exposure_voltage_factor(kv) - f) < 0.001
    k = torch.tensor([0.25, 0.1], dtype=torch.float64)
    ne300 = critical_exposure(k, 300.0)
    assert torch.allclose(critical_exposure(k, 120.0) / ne300, torch.full_like(k, exposure_voltage_factor(120)))
    d = torch.tensor([10.0], dtype=torch.float64)
    ratio = torch.log(dose_weight(k, d, 120.0)) / torch.log(dose_weight(k, d, 300.0))
    assert torch.allclose(ratio, torch.full_like(ratio, 1 / exposure_voltage_factor(120)))
    w300 = dose_weights(10, 3.0, k.float(), kv=300.0)
    w = dose_weights(10, 3.0, k.float(), kv=120.0)
    assert (w[-1] < w300[-1]).all()             # later frames weigh less at 120 kV (more damage per e/A^2)


# ------------------------------------------------------------------------------------------ odd boxes
def test_crop_half_odd_and_odd_box_extraction():
    from celeris.preprocess import crop_half
    from celeris.tomo_extract import ExtractGeometry, extract_tilt
    x = torch.randn(66, 66)
    ft = torch.fft.rfft2(x, norm="forward")
    out = crop_half(ft, 33, 33)
    rows = np.round(np.fft.fftfreq(33) * 33).astype(int) % 66
    assert out.shape == (33, 17) and torch.equal(out, ft[rows][:, :17])
    assert torch.equal(crop_half(ft, 32, 32), torch.cat([ft[:16, :17], ft[-16:, :17]]))      # even: as before
    yy, xx = np.mgrid[0:200, 0:200]
    for box, crop in ((33, 33), (33, 25)):
        g = ExtractGeometry(bin=2.0, box=box, crop=crop, invert=False, premultiply=False, circle_crop=False)
        x0, y0 = 100.3, 97.8
        img = torch.tensor(np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 4.0 ** 2)), dtype=torch.float32)
        o = extract_tilt(img, np.array([[x0, y0]]), 1.0, g, chunk=4)[0].numpy().clip(0, None)
        cy, cx = np.mgrid[0:crop, 0:crop]
        assert abs((o * cx).sum() / o.sum() - crop // 2) < 0.02 and abs((o * cy).sum() / o.sum() - crop // 2) < 0.02


# ---------------------------------------------------------------------------------- MapScore controls
def test_mapscore_controls_keep_the_power():
    """The phase-randomised control has the image's power exactly (Hermitian phases); uniform phases on the half
    spectrum (before) lost part of the kx = 0 / Nyquist columns' power in irfft2."""
    from celeris.mapscore import random_phases
    b = 32
    g = torch.Generator().manual_seed(0)
    F = torch.fft.rfft2(torch.randn((20, b, b), generator=g), norm="forward")
    p0 = torch.fft.irfft2(F, s=(b, b), norm="forward").pow(2).sum()
    rnd = random_phases(F, b, torch.Generator().manual_seed(1))
    p1 = torch.fft.irfft2(rnd, s=(b, b), norm="forward").pow(2).sum()
    assert abs(float(p1 / p0) - 1) < 1e-4
    old = F.abs() * torch.exp(2j * math.pi * torch.rand(F.shape, generator=torch.Generator().manual_seed(1)))
    p_old = torch.fft.irfft2(old, s=(b, b), norm="forward").pow(2).sum()
    assert float(p_old / p0) < 1 - 1 / (4 * b)          # the old draw lost ~1 / b of the power


# -------------------------------------------------------------------------------- Modes3D half solves
def test_modes_half_solves_start_apart(monkeypatch):
    from celeris import modes as md
    seen = []

    def fake_solve(clf, idx, A, t, **kw):
        seen.append((kw["seed"], len(idx)))
        return dict(basis=torch.zeros(1))
    monkeypatch.setattr(md, "solve", fake_solve)
    h = np.arange(10) % 2
    md.half_solves(None, torch.zeros(10, 3, 3), torch.zeros(10, 2), h, None, dict(seed=7, n_comp=2))
    assert seen == [(8, 5), (9, 5)]


# ------------------------------------------------------------------------------ tomography tilt prior
def test_tomo_tilt_prior_on_the_scores_scale():
    """refine()'s score is half the log-likelihood; with the prior halved too, the MAP of a Gaussian data term of
    spread s_d and a prior sigma_t moves s_d^2 / (s_d^2 + sigma_t^2) of the way, as with the exact likelihood."""
    from celeris.tomo_refine import tilt_log_prior
    s_d, s_t, d0 = 10.0, 10.0, 8.0
    x = np.linspace(-20, 20, 40001)
    score = 0.5 * (-0.5 * ((x - d0) / s_d) ** 2)               # half log-likelihood, data at d0, prior at 0
    post = score + tilt_log_prior(x, s_t)
    moved = 1 - x[post.argmax()] / d0
    assert abs(moved - s_d ** 2 / (s_d ** 2 + s_t ** 2)) < 1e-3, moved


# --------------------------------------------------------------------------- 3D posterior temperature
def test_posterior_scale_default_and_ab_switch(monkeypatch):
    """The 3D posteriors stay as tuned (half log-likelihood, T = 2) unless CELERIS_LL_FULL asks for the full one."""
    import inspect
    monkeypatch.delenv("CELERIS_LL_FULL", raising=False)
    assert ab.posterior_scale() == 1.0
    monkeypatch.setenv("CELERIS_LL_FULL", "1")
    assert ab.posterior_scale() == 2.0
    monkeypatch.setenv("CELERIS_LL_FULL", "0")
    assert ab.posterior_scale() == 1.0
    assert "(the true posterior)" not in inspect.getsource(ab.refine_particles)


# ------------------------------------------------------------------------- HeteroRefine half-set check band
def test_hetero_repro_band_stays_inside_the_classes_resolution():
    """HeteroRefine's half-set check compares class differences from the resolution the halves shared (lo) to the
    classes' resolution. Classes at 20-28 A with the default 20 A start were compared over 20-12 A, beyond what they
    hold: r -0.02, 'not reproduced, try fewer classes' for a real / junk / noise mixture the decoys had separated
    (4000 / 4000 real in class 1, 1988 / 2000 noise and 1689 / 2000 of another object in the decoys)."""
    from celeris.jobs import repro_band_hi
    assert repro_band_hi(20.0, 4.0, [19.69, 28.44, 21.33], decoys={2, 3}) == 20.0     # not measured
    assert repro_band_hi(20.0, 4.0, [19.69, 28.44, 21.33]) == 20.0
    assert repro_band_hi(20.0, 1.0, [6.0, 30.0, 30.0], decoys={2, 3}) == 6.0        # decoys do not set the band
    assert repro_band_hi(20.0, 1.0, [6.0, 7.0]) == 6.5
    assert repro_band_hi(20.0, 1.0, [15.0, 15.0]) == 12.0                           # at most 0.6 lo (as before)
    assert repro_band_hi(20.0, 1.0, [3.0, 3.0]) == 3.0
    assert repro_band_hi(20.0, 7.0, [3.0, 3.0]) == 20.0                             # 2.5 px past 0.85 lo: none
    assert repro_band_hi(20.0, 1.0, [float("nan"), float("nan")]) == 12.0


def test_refine_adp_regularisation_options_run_and_bound_the_spread():
    """Neighbour pull, group B and the largest factor leave the residue means and narrow the atoms' spread: with
    dev_fold 1.5 no atom's B is more than 1.5 times its residue's (the bound is on the deviation in log B)."""
    from types import SimpleNamespace
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    apix, n = 1.5, 40
    m = _small_model(box=n, apix=apix)
    el = np.asarray(m.element).astype(str)
    a, bb = mv._coeffs(el)
    Bt = np.where(np.arange(len(m)) % 2 == 0, 30.0, 90.0) - 10 * apix ** 2
    x = torch.as_tensor(m.xyz, dtype=torch.float32)
    v = mr._splat(x, torch.as_tensor(Bt, dtype=torch.float32), torch.as_tensor(a, dtype=torch.float32),
                  torch.as_tensor(bb, dtype=torch.float32), (n, n, n), apix, torch.zeros(3))
    T = SimpleNamespace(el=el, atom_res=np.arange(len(m)) // 5)
    kw = dict(res=3.0, log=lambda *a: None, atom=10.0)
    run = lambda **o: mr.refine_adp(T, m.xyz, v.numpy(), apix, (0.0, 0.0, 0.0), torch.device("cpu"), opts=o, **kw)
    free = run()
    for o in (dict(neighbour=30.0), dict(group=3, group_pen=10.0), dict(slope=2.0)):
        assert np.isfinite(run(**o)).all()
    capped = run(dev_fold=1.5)
    rep = mr.adp_report(T, capped)
    assert rep["atom_dev_p95"] <= np.log(1.5) + 0.02, rep
    assert mr.adp_report(T, free)["atom_dev_p95"] > rep["atom_dev_p95"]
    i, j, w = mr.adp_pairs(SimpleNamespace(names=np.array(["N", "CA", "CB", "CG"] * 10), atom_res=np.arange(40) // 4), m.xyz[:40])
    assert len(i) == len(j) == len(w) and (w > 0).all()


def test_a_b_bound_under_the_usual_start_is_fitted_and_one_under_the_lower_bound_refused():
    """b_max at or under refine_adp's start of 60 A^2 (b_max 50 on a fine map) stopped the job after the coordinates were
    refined: adp_bound's logistic has no centre there (math domain error at 50, division by zero at 60). The start is
    then the middle of the range and every B stays inside it; a bound at or under the lower one (5) is refused at make."""
    import pytest
    import torch
    from celeris import modelrefine as mr
    for b_max in (20.0, 50.0, 60.0):
        b = mr.adp_bound(torch.tensor([0.0, -30.0, 30.0]), b_max=b_max)
        assert abs(float(b[0]) - 0.5 * (mr.B_MIN + b_max)) < 1e-3
        assert mr.B_MIN <= float(b[1]) < float(b[0]) < float(b[2]) <= b_max
    assert abs(float(mr.adp_bound(torch.zeros(1), b_max=61.0)[0]) - mr.B_INIT) < 1e-3      # (above the start: as before)
    assert abs(float(mr.adp_bound(torch.zeros(1), b_max=999.0)[0]) - mr.B_INIT) < 1e-3
    S = mr.RefineModelSettings
    for bad in (5.0, 0.0, -10.0):
        with pytest.raises(ValueError, match="b_max"):
            mr.refine_model_job(None, None, S(model="m.pdb", b_max=bad))
    mr.check_adp(S(b_max=50.0))


def test_adp_shell_weights_and_the_b_fit_with_them():
    """adp_shells: whiten makes every shell of the observed map inside the band count alike (rms 1 per shell), fsc
    equals whiten for a model that is the map and weighs a shell 0 where the model disagrees; the B fit with either
    weighting still writes the map's B (40 here), flat is the job's default and a value no job runs with is refused at
    make."""
    import pytest
    from types import SimpleNamespace
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    apix, n, B = 1.5, 40, 40.0
    m = _small_model(box=n, apix=apix)
    el = np.asarray(m.element).astype(str)
    a, bb = mv._coeffs(el)
    x = torch.as_tensor(m.xyz, dtype=torch.float32)
    v = mr._splat(x, torch.full((len(m),), B - 10 * apix ** 2), torch.as_tensor(a, dtype=torch.float32),
                  torch.as_tensor(bb, dtype=torch.float32), (n, n, n), apix, torch.zeros(3))
    obs, band = mr.adp_observed(v, apix, 4.0)
    same = mr.adp_shell_weights(obs, band, apix, "flat")
    assert same[0] is obs and same[1] is band
    w_obs, w_band = mr.adp_shell_weights(obs, band, apix, "whiten")
    k = torch.sqrt(sum(f ** 2 for f in torch.meshgrid(torch.fft.fftfreq(n, apix), torch.fft.fftfreq(n, apix),
                                                        torch.fft.rfftfreq(n, apix), indexing="ij")))
    sh = torch.round(k * n * apix).long()
    f = torch.fft.rfftn(w_obs)
    inb = band > 0
    for s in range(2, int(sh[inb].max()) - 1):
        sel = inb & (sh == s)
        assert abs(float((f[sel].abs() ** 2).mean().sqrt()) - 1.0) < 0.05, s       # flat inside the band
    assert float(w_band[~inb].abs().max()) == 0.0                                    # nothing past the resolution
    f_obs, f_band = mr.adp_shell_weights(obs, band, apix, "fsc", model=obs)
    assert torch.allclose(f_band, w_band, rtol=1e-3, atol=1e-6)
    gen = torch.Generator().manual_seed(0)                                           # partial agreement: the weight is
    noisy = obs + 0.5 * float(obs.std()) * torch.randn(obs.shape, generator=gen)      # whiten x sqrt(FSC) shell by shell
    g_band = mr.adp_shell_weights(obs, band, apix, "fsc", model=noisy)[1]
    F, G = torch.fft.rfftn(obs), torch.fft.rfftn(noisy)
    apart = 0
    for s in range(2, int(sh[inb].max()) - 1):
        sel = inb & (sh == s)
        fsc = float((F[sel] * G[sel].conj()).real.sum() / torch.sqrt((F[sel].abs() ** 2).sum() * (G[sel].abs() ** 2).sum()))
        ratio = float((g_band[sel] / w_band[sel]).mean())
        assert abs(ratio - max(fsc, 0.0) ** 0.5) < 0.01, (s, ratio, fsc)
        apart += abs(max(fsc, 0.0) ** 0.5 - fsc) > 0.05
    assert apart >= 2                                                                  # (sqrt(FSC), not FSC)
    bad = torch.fft.irfftn(-torch.fft.rfftn(obs), s=obs.shape)                        # anti-correlated in every shell
    assert float(mr.adp_shell_weights(obs, band, apix, "fsc", model=bad)[1].abs().max()) == 0.0
    with pytest.raises(ValueError, match="adp_shells"):
        mr.adp_shell_weights(obs, band, apix, "sharp")
    T = SimpleNamespace(el=el, atom_res=np.arange(len(m)) // 5)
    for how in ("whiten", "fsc"):
        Bfit = mr.refine_adp(T, m.xyz, v.numpy(), apix, (0.0, 0.0, 0.0), torch.device("cpu"), res=4.0,
                             log=lambda *a: None, opts=dict(shells=how))
        assert abs(float(np.median(Bfit)) - B) < 4.0, (how, np.median(Bfit))
    S = mr.RefineModelSettings
    assert S().adp_shells == "flat" and mr.adp_opts_of(S())["shells"] == "flat"        # the job's default
    assert mr.adp_opts_of(S(adp_shells="fsc"))["shells"] == "fsc"
    with pytest.raises(ValueError, match="adp_shells"):
        mr.check_adp(S(adp_shells="sharp"))


def test_b_regularisation_settings_that_would_do_nothing_are_refused_at_make():
    """adp_dev_fold of 1 or less was silently no limit, and the per-atom options did nothing with adp_atom 0: refused when the
    job is made; the defaults and sensible values pass that check."""
    import pytest
    from celeris import modelrefine as mr
    S = mr.RefineModelSettings
    for bad in (dict(adp_dev_fold=1.0), dict(adp_dev_fold=0.5), dict(adp_neighbour=-1.0), dict(adp_group=-2),
                dict(adp_atom=0.0, adp_neighbour=10.0), dict(adp_atom=0.0, adp_neighbour=30.0), dict(adp_atom=0.0, adp_dev_fold=1.5),
                dict(adp_atom=0.0, adp_slope=1.0)):
        with pytest.raises(ValueError, match="adp_"):
            mr.check_adp(S(**bad))
        with pytest.raises(ValueError, match="adp_"):
            mr.refine_model_job(None, None, S(model="m.pdb", **bad))
    for ok in (dict(), dict(adp_dev_fold=1.5), dict(adp_neighbour=30.0, adp_group=3, adp_slope=-1.0), dict(adp_atom=0.0, adp_group=3),
               dict(adp_atom=0.0), dict(adp_atom=0.0, adp_neighbour=0.0)):
        mr.check_adp(S(**ok))


def test_an_edit_in_place_refuses_b_options_the_job_would_not_use():
    # scheduler._settings_checks (Change settings of a queued job, no make): check_adp as at make
    import pytest
    from celeris.modelrefine import RefineModelSettings as S
    from celeris.scheduler import _settings_checks
    with pytest.raises(ValueError):
        _settings_checks(None, None, "RefineModel", S(adp_atom=0.0, adp_neighbour=10.0))
    _settings_checks(None, None, "RefineModel", S(adp_atom=0.0))


def test_the_b_fit_defaults_are_flat_shells_without_the_neighbour_pull():
    """RefineModel's B fit defaults to flat shells and no neighbour pull (34 row-67 refinements: CC_mask full
    0.859 vs 0.832 with fsc + neighbour 30, work - free 0.037 vs 0.066): the job's B fit gets them, as do refine_model's
    other callers (no settings), and one B per residue (adp_atom 0) is not refused with the defaults left as they are."""
    import inspect
    from celeris import modelrefine as mr
    S = mr.RefineModelSettings
    assert S().adp_neighbour == 0.0 and mr.adp_opts_of(S())["neighbour"] == 0.0
    assert S().adp_shells == "flat" and mr.adp_opts_of(S())["shells"] == "flat"
    assert mr.adp_opts_of(S(adp_neighbour=30.0))["neighbour"] == 30.0
    assert inspect.signature(mr.refine_adp).parameters["opts"].default is None     # (refine_adp / refine_model alone:
    assert inspect.signature(mr.refine_model).parameters["adp_opts"].default is None  # no pull, flat shells)
    mr.check_adp(S(adp_atom=0.0))
