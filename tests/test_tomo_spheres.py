# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tomo_spheres: sphere fit along visible rays and shell completeness (TomoPick sphere_refine), on synthetic shells."""
import math

import numpy as np
import torch

from celeris import tomo_pick as tk
from celeris import tomo_spheres as tsp

A = 10.0                                   # voxel (Å)


def beams(max_tilt=60.0, step=3.0):
    t = np.radians(np.arange(-max_tilt, max_tilt + 1e-6, step))
    return np.c_[np.sin(t), np.zeros_like(t), np.cos(t)]


def shells(shape, spheres, width=120.0, noise=0.3, seed=0, arc=None):
    """A tomogram (dark shells of Gaussian profile, FWHM width) with white noise; arc: keep only the part of the
    first shell whose outward normal has x > arc (a partial shell)."""
    nz, ny, nx = shape
    z, y, x = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    X = np.stack([(x - nx // 2) * A, (y - ny // 2) * A, (z - nz // 2) * A], -1)
    v = np.zeros(shape)
    s = width / 2.355
    for i, (c, r) in enumerate(spheres):
        d = X - np.asarray(c)
        rr = np.linalg.norm(d, axis=-1)
        band = np.exp(-0.5 * ((rr - r) / s) ** 2)
        if i == 0 and arc is not None:
            band *= (d[..., 0] / np.maximum(rr, 1e-6)) > arc
        v -= band
    v += noise * np.random.default_rng(seed).standard_normal(shape)
    return tk.Tomogram(torch.as_tensor(v, dtype=torch.float32), (A, A, A), 0.0)


def test_visible_follows_the_wedge():
    d = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [math.cos(math.radians(50)), 0, math.sin(math.radians(50))],
                  [0, math.cos(math.radians(50)), math.sin(math.radians(50))]])
    v = tsp.visible(d, beams())
    # x and y normals are seen; z (the beam at 0 deg) is not; 50 deg up in xz is inside the +-60 deg tilt range;
    # 50 deg up in yz (across the tilt axis' plane) is in the missing wedge
    assert v.tolist() == [True, True, False, True, False]
    assert tsp.visible(d, None).all()


def test_fit_recovers_centre_and_radius_from_a_poor_start():
    c0, r0 = np.array([20.0, -30.0, 15.0]), 330.0
    tomo = shells((96, 112, 112), [(c0, r0)])
    rays = tsp.Rays(tsp.prepared(tomo, 120.0), tomo, tsp.directions(), tsp.visible(tsp.directions(), beams()))
    c, r = tsp.fit(rays, c0 + np.array([45.0, -35.0, 60.0]), r0 + 50.0, 120.0)
    assert np.linalg.norm(c - c0) < 10.0, (c, c0)
    assert abs(r - r0) < 10.0, r
    comp, n = tsp.completeness(rays, c, r, 120.0)
    assert comp > 0.9 and n > 300


def test_partial_shell_scores_low_and_duplicates_merge():
    full_c, full_r = np.array([-250.0, 0.0, 0.0]), 300.0
    arc_c, arc_r = np.array([330.0, 20.0, 0.0]), 300.0
    tomo = shells((96, 112, 128), [(arc_c, arc_r), (full_c, full_r)], arc=0.5)
    cand = np.array([full_c + [20, 0, 0], full_c + [-15, 10, 20], arc_c])
    out = tsp.refine(tomo, beams(), cand, np.array([320.0, 290.0, 300.0]), 120.0, True, 250.0, 450.0)
    # the two candidates of the full shell are one sphere; the arc (a third of a shell) is far less complete
    near_full = [i for i in range(len(out["score"])) if np.linalg.norm(
        np.r_[out["x_a"][i], out["y_a"][i], out["z_a"][i]] - full_c) < 100]
    assert len(near_full) == 1
    i = near_full[0]
    assert out["score"][i] > 0.9
    others = [k for k in range(len(out["score"])) if k != i]
    assert all(out["score"][k] < 0.5 for k in others)
    assert list(out["score"]) == sorted(out["score"], reverse=True)


def test_sphere_cut_by_the_edge_keeps_its_inside_rays():
    c0, r0 = np.array([0.0, 0.0, 0.0]), 320.0
    tomo = shells((64, 112, 112), [(c0, r0)])          # 640 Å thick: the shell's top and bottom are outside
    rays = tsp.Rays(tsp.prepared(tomo, 120.0), tomo, tsp.directions(), tsp.visible(tsp.directions(), beams()))
    c, r = tsp.fit(rays, c0 + np.array([30.0, 30.0, 0.0]), r0 - 30, 120.0)
    assert np.linalg.norm(c[:2] - c0[:2]) < 10.0 and abs(r - r0) < 12.0
    assert tsp.completeness(rays, c, r, 120.0)[0] > 0.8


def test_bright_shells_with_invert_off():
    c0, r0 = np.array([0.0, 10.0, -10.0]), 300.0
    tomo = shells((96, 96, 96), [(c0, r0)])
    tomo.data = -tomo.data
    out = tsp.refine(tomo, beams(), c0[None] + [30.0, 0, 0], np.array([330.0]), 120.0, False, 250.0, 400.0)
    assert len(out["score"]) == 1 and out["score"][0] > 0.9
    assert np.linalg.norm(np.r_[out["x_a"][0], out["y_a"][0], out["z_a"][0]] - c0) < 10.0


def test_job_keeps_fitted_spheres_and_rethresholds(tmp_path):
    """TomoPick spheres with sphere_refine on a reconstruction of simulated tilt series (two hollow shells): both
    spheres fitted near the truth, kept by completeness; a threshold on completeness keeps the less complete fits too
    and lays particles on them, undo gives the automatic picks back."""
    import pandas as pd
    from celeris import pickthreshold as pth
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.star import read_star, write_star
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import project_volume
    from test_tomo_pick_extract import APIX, PSI, ball, write_relion_series

    tilts = np.arange(-60, 61, 3.0)
    shape = (40, 72, 72)
    truth = [np.array([22.0, 24.0, 20.0]), np.array([50.0, 46.0, 19.0])]     # voxels (x, y, z)
    vol = np.zeros(shape, np.float32)
    for c in truth:
        ball(vol, c, 12.0, 1.0)
        ball(vol, c, 8.0, -1.0)                       # a shell: radius 80-120 Å
    rng = np.random.default_rng(0)
    A_ = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), PSI))
    shifts = rng.normal(0, 5, (len(tilts), 2))
    ims = -project_volume(vol, APIX, A_, shifts, (88, 88))
    ims += rng.normal(0, 0.3 * ims.std(), ims.shape).astype(np.float32)
    p = write_relion_series(str(tmp_path / "rel" / "TS_s"), "TS_s", ims, tilts, shifts, 25000.0, APIX, (72, 72, 40))
    star = str(tmp_path / "rel" / "tilt_series.star")
    write_star(star, {"global": pd.concat([read_star(p)["global"]], ignore_index=True)})
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=400.0, halves=False,
                                                                         size_a=(720.0, 720.0)))
    reg["TomoReconstruct"].run(P, j2)
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                         dict(mode="spheres", radius_min_a=70.0, radius_max_a=140.0, shell_width_a=40.0, ctf=False,
                              spacing_a=25.0, sphere_refine=True))
    reg["TomoPick"].run(P, j)
    sp = tk.load_spheres(P, j)[0]
    k = np.asarray(sp["keep"], bool)
    C = np.c_[sp["x_a"], sp["y_a"], sp["z_a"]][k]
    assert k.sum() == 2, sp
    want = np.array([[(c[0] - 36) * APIX, (c[1] - 36) * APIX, (c[2] - 20) * APIX] for c in truth])
    for w in want:                                   # (the tomogram's centre at n // 2; its z offset is 0 here)
        assert np.linalg.norm(C - w, axis=1).min() < 20.0, (C, want)
    assert np.all(np.abs(np.asarray(sp["radius_a"])[k] - 100.0) < 15.0)
    p0 = tk.load_picks(P, j)
    low = float(np.min(sp["score"]))                 # every fitted sphere kept: more particles
    pth.set_threshold(P, j.id, low)
    assert int(tk.load_spheres(P, j)[0]["keep"].sum()) == len(k)
    assert len(tk.load_picks(P, j)[0]["x_a"]) >= len(p0[0]["x_a"])
    pth.undo(P, j.id)
    assert np.allclose(tk.load_picks(P, j)[0]["x_a"], p0[0]["x_a"])
    # a new job at a threshold above every completeness: no sphere kept and no particle left on any
    nj = tk.rethreshold(P, j.id, 1.01)
    assert int(tk.load_spheres(P, nj)[0]["keep"].sum()) == 0
    assert len(tk.load_picks(P, nj).get(0, {"x_a": []})["x_a"]) == 0
    assert P.summary_of(P.job(nj.id))["spheres"] == 0
    # the threshold cleared: the completeness rule (not median + k x spread of completeness)
    row = {}
    s = tk.settings_of(P.job(j.id), tk.TomoPickSettings)
    assert tk._auto_of(s, row, np.array([0.2, 0.3, 0.9, 1.0])) == s.sphere_completeness
