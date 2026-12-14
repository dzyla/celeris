# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament picking in tomograms (TomoPick mode "filament", tomo_filament.py) and the psi prior of TomoRefine3D:
filaments of known paths in simulated tomograms (tests/filament_sim.py: missing wedge, CTF, noise at 8 x the
filaments' image sd) traced within 1.5 voxels, a crossing kept as two filaments, nothing kept in noise with a vesicle
and blobs, segment poses along the filaments, one half set per group of touching filaments, the job end to end.
CPU-capable (CELERIS_DEVICE=cpu)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from filament_sim import TILTS, match, simulate_images, simulate_tomogram  # noqa: E402

from celeris import tomo_filament as tf  # noqa: E402
from celeris import tomo_pick as tk  # noqa: E402
from celeris.tomo_pick import Tomogram  # noqa: E402

APIX = 10.0
WIDTH = 60.0

def whole_or_cut(subset, obj, summ):
    """Every object in one half set - unless the job cut one because whole objects could not balance its halves
    (summary objects_cut_for_halves): then the halves are within 2 : 1 and an object lies in both."""
    subset, obj = np.asarray(subset), np.asarray(obj)
    split = sum(len(np.unique(subset[obj == k])) > 1 for k in np.unique(obj))
    cuts = summ.get("objects_cut_for_halves") or []
    if not cuts:
        return split == 0
    n = [int((subset == h).sum()) for h in (1, 2)]
    return split >= 1 and min(n) >= 0.5 * max(n) - 1



def _trace(tomo, **kw):
    T = Tomogram(torch.as_tensor(tomo), (APIX,) * 3)
    fil = tf.trace_filaments(T, WIDTH, dev="cpu", **kw)
    th = tf.auto_threshold(fil.stats["null_scores"], fil.stats["null_volume_share"])
    cols, th, info = tf.filament_picks("TS", T, fil, 0.5 * WIDTH, threshold=th)
    k = np.asarray(cols["keep"], bool)
    xyz = T.to_voxel(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][k])[:, ::-1]
    return cols, k, xyz, info


@pytest.fixture(scope="module")
def phantom():
    tomo, paths, _ = simulate_tomogram(noise=8.0, seed=2)
    return tomo, paths


def test_traces_the_phantom_filaments(phantom):
    tomo, paths = phantom
    cols, k, xyz, info = _trace(tomo)
    fid, half = np.asarray(cols["sphere"])[k], np.asarray(cols["subset"])[k]
    recall, precision, per = match(xyz, fid, paths, 1.5)
    assert recall > 0.9 and precision > 0.9, (recall, precision, per)
    assert all(p is not None and p[2] > 0.8 for p in per), per
    # the crossing pair (paths 2 and 3, 60 deg apart in one plane): two filaments, not one bending at the crossing
    assert per[2][0] != per[3][0], per
    assert per[2][1] > 0.8 and per[3][1] > 0.8, per
    # every filament in one half set; the crossing (touching) pair in the same one; both halves used
    for f in np.unique(fid):
        assert len(np.unique(half[fid == f])) == 1
    assert half[fid == per[2][0]][0] == half[fid == per[3][0]][0]
    assert set(np.unique(half)) == {1, 2}
    # the segments' poses: the map's z axis (Ms Mp e_z) along the filament, priors tilt 90 / psi 0
    assert np.allclose(np.asarray(cols["tilt_prior"]), 90) and np.allclose(np.asarray(cols["psi_prior"]), 0)
    Ms = tk.matrices(np.c_[cols["sub_rot"], cols["sub_tilt"], cols["sub_psi"]][k])
    Mp = tk.matrices(np.c_[cols["rot"], cols["tilt"], cols["psi"]][k])
    axis = (Ms @ Mp)[:, :, 2]
    for f in np.unique(fid):
        q = xyz[fid == f]
        if len(q) < 3:
            continue
        d = np.gradient(q, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        assert np.median(np.abs(np.einsum("ij,ij->i", d, axis[fid == f]))) > 0.95


def test_nothing_in_noise_with_a_vesicle_and_blobs():
    tomo, _, _ = simulate_tomogram(noise=8.0, seed=1, decoys=True, filaments=False)
    cols, k, xyz, info = _trace(tomo)
    assert info["picks"] == 0 and info["filaments_kept"] == 0, info


def test_bundles_mode_still_traces_the_phantom(phantom):
    tomo, paths = phantom
    cols, k, xyz, info = _trace(tomo, bundles=True)
    recall, precision, per = match(xyz, np.asarray(cols["sphere"])[k], paths, 1.5)
    assert recall > 0.85 and precision > 0.85, (recall, precision, per)


def test_wedge_cover_of_the_cross_section():
    B = tf.default_beams(60.0, 3.0)
    d = lambda deg: np.array([[np.sin(np.radians(deg)), np.cos(np.radians(deg)), 0.0]])     # deg from the y axis
    assert abs(tf.wedge_cover_deg(d(0), B)[0] - 120) < 1      # along the tilt axis: the tilt range
    assert tf.wedge_cover_deg(d(90), B)[0] < 1                # perpendicular to it in the plane: no height measured
    assert 55 < tf.wedge_cover_deg(d(70), B)[0] < 65          # 20 deg from the perpendicular
    assert tf.wedge_cover_deg(d(70), B)[0] > tf.MIN_COVER_DEG > tf.wedge_cover_deg(d(80), B)[0]


def test_axis_poses_put_the_map_axis_on_the_direction():
    rng = np.random.default_rng(3)
    D = rng.normal(size=(50, 3))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    D[0] = [0, 0, 1]
    sub = tf.axis_poses(D, rng)
    M = tk.matrices(sub) @ tk.matrices(np.tile([0.0, 90.0, 0.0], (len(D), 1)))[0]
    assert np.allclose(M[:, :, 2], D, atol=1e-4)
    # the angle about the axis is random (the helical phase is not known)
    assert np.std(np.degrees(np.arctan2(M[1:, 1, 0], M[1:, 0, 0]))) > 30


def test_halves_keep_touching_filaments_together():
    # filaments 0 and 1 cross; 2, 3 are apart; 4 touches 3 at its end
    X = np.r_[np.c_[np.arange(10) * 30.0, np.zeros(10), np.zeros(10)],
              np.c_[np.full(10, 150.0), np.arange(-5, 5) * 30.0, np.zeros(10)],
              np.c_[np.arange(10) * 30.0, np.full(10, 1000.0), np.zeros(10)],
              np.c_[np.arange(10) * 30.0, np.full(10, 2000.0), np.zeros(10)],
              np.c_[np.full(5, 290.0 + 20), 2000.0 + np.arange(5) * 30.0, np.zeros(5)]]
    fid = np.repeat([0, 1, 2, 3, 4], [10, 10, 10, 10, 5])
    h = tf.filament_halves(X, fid, 60.0)
    for f in range(5):
        assert len(np.unique(h[fid == f])) == 1
    assert h[0] == h[10] and h[30] == h[40]
    assert abs(int(np.sum(h == 1)) - int(np.sum(h == 2))) <= 10


def test_psi_prior_scale_flip_and_angle():
    from celeris.abinitio import matrix_to_euler
    from celeris.tomo_refine import _psi_deg, psi_log_prior
    # half the log-likelihood with the prior halved too: the MAP moves s_d^2 / (s_d^2 + s_p^2) of the way to the prior
    s_d, s_p, d0 = 10.0, 5.0, 12.0
    x = np.linspace(-40, 40, 80001)
    post = 0.5 * (-0.5 * ((x - d0) / s_d) ** 2) + psi_log_prior(torch.as_tensor(x), s_p).numpy()
    moved = 1 - x[post.argmax()] / d0
    assert abs(moved - s_d ** 2 / (s_d ** 2 + s_p ** 2)) < 1e-3, moved
    # psi + 180 is the other polarity: as near the prior as psi with flip, far without
    v = psi_log_prior(torch.tensor([0.0, 180.0, 175.0, -178.0]), 10.0)
    assert torch.allclose(v, torch.tensor([0.0, 0.0, -0.0625, -0.01]), atol=1e-6)
    v1 = psi_log_prior(torch.tensor([180.0, 350.0]), 10.0, flip=False)
    assert torch.allclose(v1, torch.tensor([-81.0, -0.25]), atol=1e-4)
    # _psi_deg reads RELION's psi off a pose matrix (as abinitio.matrix_to_euler)
    ang = np.array([[10.0, 90.0, 33.0], [200.0, 70.0, -120.0], [0.0, 120.0, 170.0]])
    M = torch.as_tensor(tk.matrices(ang), dtype=torch.float64)
    assert torch.allclose(_psi_deg(M), matrix_to_euler(M)[2].double(), atol=1e-3)
    assert torch.allclose(_psi_deg(M), torch.as_tensor(ang[:, 2]), atol=1e-3)


def test_rot_prior_scale_and_wrap():
    from celeris.tomo_refine import rot_log_prior
    # the same scale as the tilt / psi priors: the MAP moves s_d^2 / (s_d^2 + s_p^2) of the way to the prior
    s_d, s_p, d0 = 10.0, 5.0, 12.0
    x = np.linspace(-40, 40, 80001)
    post = 0.5 * (-0.5 * ((x - d0) / s_d) ** 2) + rot_log_prior(torch.as_tensor(x), s_p).numpy()
    assert abs((1 - x[post.argmax()] / d0) - s_d ** 2 / (s_d ** 2 + s_p ** 2)) < 1e-3
    # the documented scale: half of the Gaussian log prior -drot^2 / (2 sigma^2) (refine()'s score is half the
    # log-likelihood); wrapped: 350 deg is 10 deg away, 180 is the farthest
    dr = torch.tensor([0.0, 3.0, -7.0, 20.0])
    assert torch.allclose(rot_log_prior(dr, 4.0), 0.5 * (-dr ** 2 / (2 * 4.0 ** 2)))
    v = rot_log_prior(torch.tensor([0.0, 350.0, -355.0, 180.0]), 10.0)
    assert torch.allclose(v, torch.tensor([0.0, -0.25, -0.0625, -81.0]), atol=1e-4)


def _rotx(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def test_rot_change_is_the_turn_about_the_axis_at_any_pose():
    """rot_change: the turn about the map's z axis in the move from the start pose. Away from tilt 0 / 180 it is the
    change of Euler rot; at tilt 0 / 180 (template picks: Mp = I), where Euler rot is undefined, it still reads a spin as
    its angle and an axis tilt without spin as no turn; an axis turned over counts as 180."""
    from celeris import abinitio as ab
    from celeris.tomo_refine import global_rotations, rot_change, rot_log_prior
    rz = lambda a: ab.rotz(torch.tensor([float(a)]))[0].double().numpy()       # noqa: E731
    ang = np.array([[10.0, 90.0, 33.0], [-150.0, 70.0, -120.0], [100.0, 120.0, 170.0], [0.0, 0.0, 0.0],
                    [40.0, 0.0, -25.0], [-60.0, 180.0, 15.0]])
    M0 = tk.matrices(ang)
    for d in (7.5, -7.5, 30.0, -170.0):
        M = M0 @ rz(d)
        got = rot_change(torch.as_tensor(M0), torch.as_tensor(M)).numpy()
        assert np.allclose(got, -d, atol=1e-6), (d, got)                       # rot changes by -d (RELION's sign)
        e = tk.euler(M)[:3, 0] - ang[:3, 0]                                   # Euler rot agrees where it is defined
        assert np.allclose(np.remainder(e + 180, 360) - 180, got[:3], atol=1e-3)
    # the global search's candidates Rz(phi) Ry(theta) Rz(-phi) Rz(omega): the turn is omega whatever the axis tilt -
    # at tilt 0 too, where Euler rot read every spin as 0 and every tilt direction as its own azimuth
    G = global_rotations(10.0, 30.0, 360.0).double()
    spin = np.tile(np.arange(36) * 10.0, len(G) // 36)
    for m0 in M0[[0, 3, 5]]:
        r = rot_change(torch.as_tensor(m0)[None], torch.as_tensor(m0)[None] @ G).numpy()
        assert np.allclose(np.remainder(r + spin + 180, 360) - 180, 0, atol=1e-4)
    I = torch.eye(3, dtype=torch.float64)[None]
    assert float(rot_log_prior(rot_change(I, torch.as_tensor(rz(20.0))[None]), 5.0)) == pytest.approx(-4.0)
    # an axis turned past 90 deg has no turn about it to hold: the farthest, 180
    assert float(rot_change(torch.as_tensor(M0[:1]), torch.as_tensor(M0[:1] @ _rotx(120.0)))) == 180.0
    assert abs(float(rot_change(torch.as_tensor(M0[:1]), torch.as_tensor(M0[:1] @ _rotx(60.0))))) < 1e-6


@pytest.mark.parametrize("sym", ["C1", "C2", "C6", "D3"])
def test_rot_prior_is_symmetric_in_the_global_search_spin_range(sym):
    """The global search samples spins over [0, 360 / n) only (spin_range): a small turn of -d about the axis appears
    as +(360 / n - d). With the symmetry's copies the prior reads both as d - the same price either way (C6 sigma 5:
    7.5 deg cost 0.56 one way and 27.6 the other as 360-periodic rot; C2 297.6); Dn's 2-fold copies too."""
    from celeris import abinitio as ab
    from celeris.tomo_refine import global_rotations, rot_change, rot_log_prior, spin_range
    ops = ab.symmetry_ops(sym).double()
    rz = lambda a: ab.rotz(torch.tensor([float(a)]))[0].double()               # noqa: E731
    M0 = torch.as_tensor(tk.matrices(np.array([[25.0, 60.0, -40.0], [0.0, 0.0, 0.0]])))
    span = spin_range(sym)
    for dlt in (2.5, 7.5):
        plus = rot_log_prior(rot_change(M0, M0 @ rz(dlt), ops), 5.0)
        minus = rot_log_prior(rot_change(M0, M0 @ rz(span - dlt), ops), 5.0)       # the -d move as sampled
        assert torch.allclose(plus, minus, atol=1e-4) and torch.allclose(plus, torch.tensor(-0.25 * (dlt / 5) ** 2,
                                                                                           dtype=plus.dtype), atol=1e-4)
    # every candidate of the search: its turn modulo the spin range, never more than half of it
    G = global_rotations(7.5, 20.0, span).double()
    r = rot_change(M0[:1], M0[:1] @ G, ops)
    assert float(r.abs().max()) <= 0.5 * span + 1e-4
    if sym[0] == "D":                     # the 2-fold copy: an axis turned over by the D 2-fold is no move
        F = ops[len(ops) // 2]
        assert abs(float(rot_change(M0, M0 @ F @ rz(3.0), ops)[0])) == pytest.approx(3.0, abs=1e-4)


def test_filament_job_end_to_end(tmp_path):
    """TomoImport -> TomoReconstruct -> TomoPick filament: picks along the filaments, whole filaments by threshold
    (rethreshold too), one half per filament, rlnHelicalTubeID in the RELION picks, the series line in the run log."""
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.star import read_star
    from test_tomo_pick_extract import _run_log, write_relion_series
    shape = (48, 160, 160)
    ims, A, shifts, paths, _ = simulate_images(shape, APIX, WIDTH, noise=8.0, seed=2)
    star = write_relion_series(str(tmp_path / "rel"), "TS_f", ims, TILTS, shifts, 25000.0, APIX,
                               (shape[2], shape[1], shape[0]))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id),
                          dict(apix=APIX, thickness_a=shape[0] * APIX, halves=False,
                               size_a=(shape[2] * APIX, shape[1] * APIX)))
    reg["TomoReconstruct"].run(P, j2)
    with pytest.raises(ValueError, match="filament_width_a"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament"))
    j3 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament", filament_width_a=WIDTH))
    s3 = reg["TomoPick"].run(P, j3)
    pk = tk.load_picks(P, j3)[0]
    X = np.c_[pk["x_a"], pk["y_a"], pk["z_a"]] / APIX + np.array([shape[2], shape[1], shape[0]]) // 2
    fid = np.asarray(pk["sphere"])
    recall, precision, per = match(X, fid, paths, 2.0)
    assert recall > 0.85 and precision > 0.85, (recall, precision, per)
    assert s3["filaments"] == len(np.unique(fid)) >= 5 and s3["picks"] == len(fid)
    assert whole_or_cut(pk["subset"], fid, s3)
    assert "TS_f: " in _run_log(P, j3) and "filaments traced" in _run_log(P, j3)
    df = read_star(os.path.join(P.job(j3.id).path, "relion", "particles.star"))["particles"]
    assert "rlnHelicalTubeID" in df and "rlnTomoManifoldIndex" not in df
    assert sorted(set(df["rlnHelicalTubeID"].astype(int))) == sorted(set(fid + 1))
    # a higher threshold keeps or drops whole filaments
    allp = tk.load_picks(P, j3, keep_only=False)[0]
    sc = np.unique(np.asarray(allp["score"])[np.asarray(allp["keep"], bool)])
    j3b = tk.rethreshold(P, j3, float(np.median(sc)) + 1e-3)
    pb = tk.load_picks(P, j3b)[0]
    assert 0 < len(pb["x_a"]) < len(fid)
    kept_f = np.unique(np.asarray(pb["sphere"]))
    assert P.summary_of(j3b)["filaments"] == len(kept_f)
    assert all(np.sum(np.asarray(pb["sphere"]) == f) == np.sum(fid == f) for f in kept_f)


def _trace_keep(tomo, **kw):
    """_trace without the phase-randomised null (fast): Field's own statistics, kept at the fixed KEEP_Z."""
    T = Tomogram(torch.as_tensor(tomo), (APIX,) * 3)
    fil = tf.trace_filaments(T, WIDTH, dev="cpu", null=False, **kw)
    cols, th, info = tf.filament_picks("TS", T, fil, 0.5 * WIDTH, threshold=tf.KEEP_Z)
    k = np.asarray(cols["keep"], bool)
    xyz = T.to_voxel(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][k])[:, ::-1]
    return cols, k, xyz, fil


def _along(c, deg, half):
    """A straight path in the specimen plane (xy) through c (voxels x, y, z), deg from the tilt axis (y)."""
    import filament_sim as fs
    a = np.radians(deg)
    d = np.array([np.sin(a), np.cos(a), 0.0])
    return fs.line(np.asarray(c, float) - half * d, np.asarray(c, float) + half * d)


@pytest.mark.parametrize("seed", [1, 2])
def test_sheet_test_in_the_plane_keeps_stacked_tubes(seed):
    """Two tubes lying in the specimen plane one above the other (1.9 widths apart in z), beside a lone tube: the
    missing wedge smears each tube along z into its neighbour, and the sheet test moving out of the plane reads the
    stack as a sheet and drops both (recall ~0.33: the lone tube only, seeds 1 and 2); tested within the specimen plane,
    or not at all, all three are kept (~0.99). CPU, ~15 s a seed."""
    import filament_sim as fs
    shape = (64, 112, 112)
    nz, ny, nx = shape
    w = WIDTH / APIX
    paths = [_along((40, ny / 2, nz / 2 + (k - 0.5) * 1.9 * w), 15, 0.40 * ny) for k in range(2)]
    paths += [_along((80, ny / 2, nz / 2), -20, 0.40 * ny)]
    tomo, _, _ = fs.simulate_tomogram(shape, APIX, WIDTH, paths=paths, noise=6.0, seed=seed)
    rec = {}
    for sheet in ("full", "plane", "off"):
        cols, k, xyz, fil = _trace_keep(tomo, sheet=sheet)
        rec[sheet] = match(xyz, np.asarray(cols["sphere"])[k], paths, 1.5)[:2]
    assert rec["full"][0] < 0.6, rec
    assert rec["plane"][0] > 0.9 and rec["off"][0] > 0.9, rec
    assert rec["plane"][1] > 0.9 and rec["off"][1] > 0.9, rec
    with pytest.raises(ValueError):
        _trace_keep(tomo, sheet="sideways")


def test_sheet_test_in_the_plane_drops_a_flat_membrane(monkeypatch):
    """A flat membrane in the specimen plane (a disc 4 voxels thick, radius 22) and a vesicle beside one tube, under
    sheet "plane": the tube is traced, no pick lies on the flat membrane (nor on the vesicle here; a vesicle's sides
    stand across the plane and can pass the plane test on other data)."""
    import filament_sim as fs
    shape = (48, 112, 112)
    nz, ny, nx = shape
    paths = [_along((84.0, ny / 2, 30.0), -15, 0.38 * ny)]
    disc_c, ves_c, ves_r, R = np.array([34.0, 80.0, 16.0]), np.array([32.0, 30.0, 24.0]), 16.0, 22.0

    def decoys(sh, *a, **kw):
        zz, yy, xx = np.ogrid[:nz, :ny, :nx]
        rr = np.sqrt((xx - disc_c[0]) ** 2 + (yy - disc_c[1]) ** 2)
        disc = np.exp(-0.5 * ((zz - disc_c[2]) / (4 / 2.355)) ** 2) * np.clip((R - rr) / 2 + 0.5, 0, 1)
        dv = np.sqrt((xx - ves_c[0]) ** 2 + (yy - ves_c[1]) ** 2 + (zz - ves_c[2]) ** 2)
        return np.maximum(disc, np.exp(-0.5 * ((dv - ves_r) / (4 / 2.355)) ** 2)).astype(np.float32)
    monkeypatch.setattr(fs, "membranes", decoys)
    monkeypatch.setattr(fs, "blobs", lambda shape, *a, **kw: np.zeros(shape, np.float32))
    tomo, _, _ = fs.simulate_tomogram(shape, APIX, WIDTH, paths=paths, noise=4.0, seed=1, decoys=True)
    cols, k, xyz, fil = _trace_keep(tomo, sheet="plane")
    on_disc = (np.hypot(xyz[:, 0] - disc_c[0], xyz[:, 1] - disc_c[1]) < R + 3) & (np.abs(xyz[:, 2] - disc_c[2]) < 6)
    rec, prec, _ = match(xyz, np.asarray(cols["sphere"])[k], paths, 1.5)
    assert int(on_disc.sum()) == 0, int(on_disc.sum())
    assert rec > 0.8 and prec > 0.9, (rec, prec)


def test_sheet_test_settings_reach_the_tracer(monkeypatch):
    """TomoPick's filament_sheet_test / filament_seed_z are passed to trace_filaments (auto / 0: the old defaults)."""
    seen = {}

    def fake(*a, **kw):
        seen.update(kw)
        raise RuntimeError("stop")
    monkeypatch.setattr(tf, "trace_filaments", fake)
    T = Tomogram(torch.zeros(8, 8, 8), (APIX,) * 3)
    for sheet, z, want in (("auto", 0.0, (None, None)), ("off", 2.5, ("off", 2.5))):
        s = tk.TomoPickSettings(mode="filament", filament_width_a=WIDTH, filament_sheet_test=sheet, filament_seed_z=z)
        with pytest.raises(RuntimeError):
            tk._filament_series("TS", T, s, 0, 0, None, None)
        assert (seen["sheet"], seen["z_seed"]) == want, seen


def test_auto_is_the_old_behaviour(monkeypatch):
    """auto / 0 resolve to the rules before the settings existed: with filament_bundles the sheet test in the plane and
    seeds from z 3, else the full test and seeds from z 5; trace_filaments hands trace_field those values. Given
    values are used as they are; seeds below LOW_Z and unknown tests are refused, by TomoPick too."""
    assert tf.sheet_test_for(None, True) == tf.sheet_test_for("auto", True) == "plane"
    assert tf.sheet_test_for(None, False) == tf.sheet_test_for("", False) == "full"
    assert tf.sheet_test_for("off", True) == "off" and tf.sheet_test_for("full", True) == "full"
    assert (tf.seed_z_for(None, True), tf.seed_z_for(0.0, True)) == (tf.BUNDLE_SEED_Z, tf.BUNDLE_SEED_Z) == (3.0, 3.0)
    assert (tf.seed_z_for(None, False), tf.seed_z_for(0, False)) == (tf.SEED_Z, tf.SEED_Z) == (5.0, 5.0)
    assert tf.seed_z_for(2.5, False) == 2.5
    for bad in (-1.0, 1.0):
        with pytest.raises(ValueError, match="seed z"):
            tf.seed_z_for(bad, False)
    with pytest.raises(ValueError, match="sheet test"):
        tf.sheet_test_for("sideways", False)
    seen = []

    def fake(F, max_bend, min_len, z_seed, **kw):
        seen.append((z_seed, tf.sheet_test_for(kw.get("sheet"), kw.get("bundles"))))
        raise RuntimeError("stop")
    monkeypatch.setattr(tf, "trace_field", fake)
    T = Tomogram(torch.as_tensor(np.random.default_rng(0).normal(size=(24, 40, 40)).astype(np.float32)), (APIX,) * 3)
    for bundles in (True, False):
        with pytest.raises(RuntimeError):
            tf.trace_filaments(T, WIDTH, dev="cpu", bundles=bundles, null=False)
    assert seen == [(3.0, "plane"), (5.0, "full")], seen
    for kw, msg in ((dict(filament_seed_z=1.0), "filament_seed_z"), (dict(filament_seed_z=-2.0), "filament_seed_z"),
                    (dict(filament_sheet_test="sideways"), "filament_sheet_test")):
        s = tk.TomoPickSettings(mode="filament", filament_width_a=WIDTH, **kw)
        with pytest.raises(ValueError, match=msg):                   # (refused before the project is read)
            tk.tomo_pick_job(type("P", (), {"job": lambda self, i: None})(), 1, s)


def test_halves_balance_over_the_series_of_a_job():
    """One object per tomogram (one membrane, one bundle of touching filaments, one sphere drawn by hand): balanced
    series by series, the largest object of every series went to half 1 - every particle of the job in half 1 and none
    in half 2. With the job's sizes so far (start) the series alternate; without it a call is as before."""
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    X = [rng.uniform(-500, 500, (n, 3)) for n in (40, 35, 50, 45)]
    alone = [tf.filament_halves(x, np.zeros(len(x), np.int64), 10.0) for x in X]
    assert all(set(h.tolist()) == {1} for h in alone)                    # (each call alone: half 1, as before)
    tot = [0.0, 0.0]
    job = [tf.filament_halves(x, np.zeros(len(x), np.int64), 10.0, start=tot) for x in X]
    n1, n2 = (sum(int((h == k).sum()) for h in job) for k in (1, 2))
    assert all(len(set(h.tolist())) == 1 for h in job)                   # every object whole
    assert tot == [float(n1), float(n2)] and min(n1, n2) >= 0.6 * max(n1, n2)
    # the membrane mode of TomoPick, tomogram by tomogram of one job
    s = SimpleNamespace(min_distance_a=0.0, spacing_a=60.0)
    tot, halves = [0.0, 0.0], []
    for i, x in enumerate(X):
        smp = dict(X=x, normals=np.tile([0.0, 0.0, 1.0], (len(x), 1)), label=np.ones(len(x), np.int32),
                   side=np.zeros(len(x), np.int8), labels=[1], open=[], counts={1: len(x)})
        cols, _ = tk._membrane_series(f"TS_{i}", lambda r, smp=smp: smp, s, np.random.default_rng(i), None,
                                      half_start=tot)
        halves.append(np.asarray(cols["subset"]))
    n1, n2 = (sum(int((h == k).sum()) for h in halves) for k in (1, 2))
    assert min(n1, n2) >= 0.6 * max(n1, n2)


def test_one_object_that_whole_objects_cannot_balance_is_cut():
    """A job whose picks are one filament (or one membrane): by object it lies in one half set and the other is empty.
    The job cuts it in two across its long axis - two contiguous parts, level halves; a job whose whole objects
    balance is left as it is; with a second, small object only as much moves as levels the halves."""
    t = np.linspace(0, 1, 120)
    line = np.c_[4000 * t - 2000, 300 * np.sin(3 * t), 50 * t]                    # a bent filament, 120 segments
    half = tf.filament_halves(line, np.zeros(120, np.int64), 60.0)
    assert set(half.tolist()) == {1}
    keep = np.ones(120, bool)
    cuts = tf.cut_for_balance([(line, np.zeros(120, np.int64), half, keep)], 60.0)
    assert len(cuts) == 1 and cuts[0]["moved"] == 60 and (half == 1).sum() == (half == 2).sum() == 60
    assert len(np.flatnonzero(np.diff(half))) == 1                               # one cut: both parts contiguous
    # picks under the threshold do not count: the kept ones are levelled
    half2 = np.ones(120, np.int8)
    keep2 = np.arange(120) < 80
    tf.cut_for_balance([(line, np.zeros(120, np.int64), half2, keep2)], 60.0)
    assert (half2[keep2] == 1).sum() == (half2[keep2] == 2).sum() == 40 and len(np.flatnonzero(np.diff(half2))) == 1
    # two series: a large object and a small one in the other half - the large one gives up what levels them
    small = line[:30] + [0, 2000, 0]
    hs = [np.ones(120, np.int8), np.full(30, 2, np.int8)]
    cuts = tf.cut_for_balance([(line, np.zeros(120, np.int64), hs[0], keep),
                               (small, np.ones(30, np.int64), hs[1], np.ones(30, bool))], 60.0)
    n1, n2 = (sum(int((h == k).sum()) for h in hs) for k in (1, 2))
    assert len(cuts) == 1 and cuts[0]["moved"] == 45 and (n1, n2) == (75, 75) and set(hs[1].tolist()) == {2}
    # balanced by whole objects (2 : 1 at worst): nothing is cut
    hb = [np.ones(60, np.int8), np.full(40, 2, np.int8)]
    assert tf.cut_for_balance([(line[:60], np.zeros(60, np.int64), hb[0], np.ones(60, bool)),
                               (small[:30].repeat(2, 0)[:40], np.ones(40, np.int64), hb[1], np.ones(40, bool))],
                              60.0) == []
    assert set(hb[0].tolist()) == {1} and set(hb[1].tolist()) == {2}
    # the job: tables of two tomograms, one membrane each of very different size
    tabs = {0: dict(x_a=line[:, 0], y_a=line[:, 1], z_a=line[:, 2], sphere=np.ones(120, np.int32),
                    subset=np.ones(120, np.int8), keep=keep),
            1: dict(x_a=small[:10, 0], y_a=small[:10, 1], z_a=small[:10, 2], sphere=np.ones(10, np.int32),
                    subset=np.full(10, 2, np.int8), keep=np.ones(10, bool))}
    said = []
    cuts = tf.balance_tables(tabs, 60.0, names={0: "TS_a", 1: "TS_b"}, log=said.append)
    assert cuts[0]["series"] == "TS_a" and (tabs[0]["subset"] == 2).sum() == 55 and "TS_a" in said[0]
