# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-tilt image warp (tomo_warp, TomoPolish max_grid) and re-extraction at corrected per-(particle, tilt) positions
(TomoExtract: the tilt series' warp, a refinement's per-image shifts), on simulated tilt series (CPU-capable)."""

import os

import mrcfile
import numpy as np

import test_tomo_refine as tr
from celeris import tomo_trajectory as tt
from celeris import tomo_warp as tw
from celeris import tomojobs
from celeris.tomo_extract import TomoParticles
from celeris.tomo_io import TiltSeriesSet


def test_spline_weights():
    u = np.linspace(0, 1, 13)
    for n in (1, 2, 3):
        W = tw.spline_weights(u, n)
        assert np.allclose(W.sum(1), 1)                              # constants
        if n > 1:
            assert np.allclose(W @ np.linspace(0, 1, n), u)          # linear functions
            assert np.allclose(tw.spline_weights(np.linspace(0, 1, n), n), np.eye(n))     # through the nodes
    shape = (100, 200)
    f2 = (2, np.array([[1.0, 0.0], [3.0, 0.0], [1.0, 2.0], [3.0, 2.0]]))
    nodes = tw.node_px(shape, 3)
    f3 = tw.compose(f2, None, shape)
    g = tw.compose(f2, (3, np.zeros((9, 2))), shape)
    assert g[0] == 3 and np.allclose(tw.evaluate(g, nodes, shape), tw.evaluate(f2, nodes, shape))
    xy = np.random.default_rng(0).uniform(0, 99, (20, 2))
    assert np.allclose(tw.evaluate(g, xy, shape), tw.evaluate(f3, xy, shape))
    c, r = tw.split_mean(g)
    assert np.allclose(c, [2.0, 1.0]) and np.allclose(r[1].mean(0), 0)


def _field(g_a, w):
    """A linear warp over a w-pixel image: g_a Å at the edges, opposite in x and y, zero mean."""
    return lambda x, y: (g_a * (2 * x / (w - 1) - 1), -g_a * (2 * y / (w - 1) - 1))


def test_warp_fit_and_reextract(tmp_path, monkeypatch):
    """Tilts warped by a linear field (+-7 Å at the image edges, zero mean: one shift per tilt cannot fit it):
    TomoPolish with max_grid 3 finds the field at the particles (held-out particles choose grid >= 2 there, mostly 1
    elsewhere); TomoExtract cuts at the warped positions (ptilts shift columns = the field) and the map improves more
    than with one shift per tilt. A refinement's per-image shifts (ishifts/) move the cut positions as well."""
    monkeypatch.setattr(tr, "APIX", 4.0)
    size, spacing = 400, 44
    im = size + 32
    warped = [3, 11, 19, 26]
    true = {t: _field(7.0 if i % 2 else -7.0, im) for i, t in enumerate(warped)}
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=4, noise=0.5, spacing=spacing, size=size, warp=true)
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(max_res_a=8.5, min_particles=10, max_grid=3,
                                                                     motion=False))
    s5 = reg["TomoPolish"].run(P, j5)
    t5 = TiltSeriesSet.load(P, j5.id)
    ang = np.asarray(t5.tilts["tilt_deg"])
    row = np.array([int(np.argmin(np.abs(ang - a))) for a in tr.TILTS])
    grid = np.asarray(t5.tilts["polish_grid"])[row]
    assert (grid[warped] >= 2).all(), (grid, s5)
    good = np.setdiff1d(np.arange(len(tr.TILTS)), warped)
    assert (grid[good] == 1).mean() >= 0.7, grid
    # a tomogram from the polished tilt series (TomoReconstruct takes every job holding a tilt series): its shifts and
    # warp are the ones back-projected, and the job says so
    jr = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j5.id), dict(apix=20.0, thickness_a=800.0, halves=False))
    sr = reg["TomoReconstruct"].run(P, jr, log=lambda m: None)
    nw = int((np.asarray(t5.tilts["warp_n"])[np.asarray(t5.tilts["enabled"], bool)] > 0).sum())
    assert sr["tomograms"] == 1 and sr["tilt_corrections"]["type"] == "TomoPolish"
    assert nw >= len(warped) and any(f"image warp on {nw} tilts" in a for a in sr["tilt_corrections"]["applied"])
    tr_set = TiltSeriesSet.load(P, jr.id)
    assert np.allclose(tr_set.column("x_shift_a"), t5.column("x_shift_a")) and \
        np.array_equal(tr_set.column("warp_n"), t5.column("warp_n"))
    # re-extract with the warped tilt series: the cut positions moved by the true field
    sett = dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0, layout="series", dtype="float32")
    j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j5.id), sett)
    reg["TomoExtract"].run(P, j6)
    tp6 = TomoParticles.load(P, j6.id)
    tu = np.asarray(tp6.ts_set.tilts["tilt_uid"])
    errs = []
    for t in warped:
        k = tp6.tilts["tilt_uid"] == tu[row[t]]
        xy = np.c_[tp6.tilts["x_px"][k], tp6.tilts["y_px"][k]] - np.c_[tp6.tilts["shift_dx_a"][k],
                                                                         tp6.tilts["shift_dy_a"][k]] / 4.0
        d = np.stack(true[t](xy[:, 0], xy[:, 1]), 1)
        errs.append(np.hypot(*(np.c_[tp6.tilts["shift_dx_a"][k], tp6.tilts["shift_dy_a"][k]] - d).T))
    errs = np.concatenate(errs)
    assert np.median(errs) < 1.5, np.percentile(errs, [50, 90])
    # its RELION trajectories put every image where it was cut: RELION's tomograms.star holds only the warp's mean, so
    # the field is in relion/motion.star (without it RELION cuts at the unwarped positions)
    from celeris.export import export                    # (a series job: its RELION 5 files through the export)
    export(P, P.job(j6.id), "relion")
    m = tt.read_trajectory_set(os.path.join(P.job(j6.id).path, "relion", "motion.star"))
    num = {int(u): int(v) for u, v in zip(tp6.particles["uid"], tp6.particles["number"])}
    got = []
    for u, r, ts in zip(tp6.tilts["uid"], tp6.tilts["row"], tp6.tilts["ts"]):
        A = tp6.ts_set.geometry(int(ts))[1][int(r)]
        got.append((A @ m[f"{tp6.ts_set.series[int(ts)]['name']}/{num[int(u)]}"][int(r)])[:2])
    cut = np.c_[tp6.tilts["shift_dx_a"], tp6.tilts["shift_dy_a"]]
    assert np.abs(cut).max() > 3.0 and np.abs(np.array(got) - cut).max() < 1e-3
    j7 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j6.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j7)
    # one shift per tilt instead
    j8 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(max_res_a=8.5, min_particles=10))
    reg["TomoPolish"].run(P, j8)
    j9 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j8.id), sett)
    reg["TomoExtract"].run(P, j9)
    j10 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j9.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j10)
    cc = {}                                     # the unfiltered half maps' average (the FSC weighting of map_nomask
    for j in (j4, j7, j10):                     # smooths a worse map more and hides the difference)
        h = 0
        for f in ("half1_unfil.mrc", "half2_unfil.mrc"):
            with mrcfile.open(P.job(j.id).find(f)) as m:
                h = h + np.array(m.data)
        cc[j.id] = tr.map_cc(h, vmap, 9.0, 30.0)
    assert cc[j7.id] > cc[j10.id] and cc[j7.id] > cc[j4.id], cc
    # a refinement's per-image shifts: the extraction cuts each tilt image there
    tp3 = TomoParticles.load(P, j3.id)
    rng = np.random.default_rng(1)
    dsh = rng.normal(0, 3.0, (len(tp3.tilts["uid"]), 2))
    P.table(P.job(j4.id), "ishifts").write(dict(uid=np.asarray(tp3.tilts["uid"], np.int64),
                                                tilt_uid=np.asarray(tp3.tilts["tilt_uid"], np.int64),
                                                dx_a=dsh[:, 0].astype(np.float32), dy_a=dsh[:, 1].astype(np.float32)),
                                           np.asarray(tp3.tilts["ts"], np.int32))
    j11 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id), sett)
    reg["TomoExtract"].run(P, j11)
    tp11 = TomoParticles.load(P, j11.id)
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(tp3.tilts["uid"], tp3.tilts["tilt_uid"]))}
    k = np.array([key[(int(a), int(b))] for a, b in zip(tp11.tilts["uid"], tp11.tilts["tilt_uid"])])
    moved = np.c_[tp11.tilts["x_px"], tp11.tilts["y_px"]] - np.c_[tp3.tilts["x_px"], tp3.tilts["y_px"]][k]
    assert np.abs(moved - dsh[k] / 4.0).max() < 1e-3


def test_ctf_cartesian_matches_ctf_2d():
    import torch
    from celeris.engine import Optics, ctf_2d, freqs
    from celeris.tomo_ctfrefine import ctf_cartesian
    b, box_a = 32, 128.0
    fy, fx = freqs(b, "cpu")
    band = torch.ones((b, b // 2 + 1), dtype=torch.bool)
    p = torch.tensor([[15000.0, 14000.0, 30.0, 0.0, 0.0, 0.9], [20000.0, 20000.0, 0.0, 0.0, 0.0, 1.0]])
    o = Optics(300.0, 2.7, 0.1)
    ref = ctf_2d(p, o, fy, fx, box_a)[:, band]
    kx = fx[None, :].expand(b, b // 2 + 1)[band] / box_a
    ky = fy[:, None].expand(b, b // 2 + 1)[band] / box_a
    assert torch.allclose(ctf_cartesian(p, torch.zeros(3), o, kx, ky), ref, atol=1e-5)
    # (dz, dA1, dA2) = (100, A cos 2t, A sin 2t) on a stigmatic CTF = U, V = z + 100 +- A at angle t
    q = torch.tensor([[20000.0 + 100 + 300, 20000.0 + 100 - 300, 25.0, 0.0, 0.0, 1.0]])
    d = torch.tensor([100.0, 300 * np.cos(np.radians(50)), 300 * np.sin(np.radians(50))])
    assert torch.allclose(ctf_cartesian(p[1:], d, o, kx, ky), ctf_2d(q, o, fy, fx, box_a)[:, band], atol=1e-4)


def test_per_tilt_astigmatism_and_bfactor(tmp_path, monkeypatch):
    """Tilts whose images have another astigmatism (+-700 Å at 75 deg, the star +-150 Å at 30 deg) move toward it with
    astigmatism on (the others mostly unchanged); tilts with an extra B-factor of 300 Å^2 get the largest B (the free
    per-tilt model: the default "dose" one ties B to the dose)."""
    monkeypatch.setattr(tr, "APIX", 4.0)
    D = tr.DEFOCUS
    astig = [5, 15, 25]
    bfac = [9, 21]
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=5, noise=0.5, spacing=44, size=400,
                                           image_ctf={t: (D + 700, D - 700, 75.0) for t in astig},
                                           image_bfactor={t: 300.0 for t in bfac})
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=30.0, max_res_a=8.5, min_particles=10,
                                                                      defocus_step_a=100.0, astigmatism=True,
                                                                      dose_bfactor=True, dose_bfactor_model="tilt"))
    s5 = reg["TomoCtfRefine"].run(P, j5)
    t5 = TiltSeriesSet.load(P, j5.id)
    ang = np.asarray(t5.tilts["tilt_deg"])
    row = np.array([int(np.argmin(np.abs(ang - a))) for a in tr.TILTS])
    u, v = np.asarray(t5.tilts["defocus_u"])[row], np.asarray(t5.tilts["defocus_v"])[row]
    th = np.asarray(t5.tilts["defocus_angle"])[row]
    a = 0.5 * (u - v)
    # the references are reconstructed from these images (premultiplied with the star's CTF): with 64 particles each
    # tilt image is a sizable part of its own reference, which pulls the fit back toward the star (with the true map
    # as reference the likelihood peaks at the true astigmatism); a part of the way, in the right direction
    def cart(m, deg):
        return m[:, None] * np.c_[np.cos(np.radians(2 * deg)), np.sin(np.radians(2 * deg))]
    star_a = cart(np.full(len(astig), 150.0), np.full(len(astig), 30.0))
    true = cart(np.full(len(astig), 700.0), np.full(len(astig), 75.0)) - star_a
    got = cart(a[astig], th[astig]) - star_a
    along = (got * true).sum(1) / np.linalg.norm(true, axis=1)
    assert (along > 0.2 * np.linalg.norm(true, axis=1)).all(), (a[astig], th[astig], s5)
    dth = (th[astig] - 75 + 90) % 180 - 90
    assert np.abs(dth).max() < 10, th[astig]
    others = np.setdiff1d(np.arange(len(tr.TILTS)), astig)
    assert np.median(np.abs(a[others] - 150)) < 100, a[others]
    B = np.asarray(t5.tilts["ctf_bfactor"])[row]
    assert set(np.argsort(B)[-2:]) == set(bfac), B


def _terms(Y, xy, shape, d_true, seed=0, noise=0.0):
    """TiltTerms of particles whose images sit d_true (n, 2) Å from where the model puts them: G = |m|^2 e^{2 pi i k.d}
    (+ noise), on a band of 2000 frequencies to 1 / 6 Å."""
    import torch
    rng = np.random.default_rng(seed)
    k = rng.uniform(-1 / 6, 1 / 6, (2000, 2))
    k = k[np.hypot(*k.T) > 1 / 40]
    m2 = rng.uniform(0.5, 1.5, (len(Y), len(k)))
    ph = 2 * np.pi * (d_true @ k.T)
    G = m2 * np.exp(1j * ph) + noise * (rng.normal(size=m2.shape) + 1j * rng.normal(size=m2.shape))
    t = lambda a: torch.as_tensor(np.asarray(a))
    return tw.TiltTerms(t(G.astype(np.complex64)), t(m2.sum(1).astype(np.float32)), t(k[:, 0].astype(np.float32)),
                        t(k[:, 1].astype(np.float32)), xy, shape, Y=Y)


def test_tilt_rotation_fit():
    """A tilt turned by (0.15, -0.25, 0.05) deg about x / y / z moves particles 1000 Å deep by up to ~4 Å, which no field
    over the image can fit: fit_field(rotate=True) finds the rotation about x / y within 0.03 deg (about z the 2 x 2
    field can turn the image too) and the held-out particles keep it; with no rotation the held-out test leaves w at zero (or near it). zyx_angles inverts tilt_matrices, and
    rotation_matrix(w) @ A moves the particles as the Jacobian says."""
    from celeris.tomo_io import tilt_matrices
    rng = np.random.default_rng(2)
    n, shape, apix = 400, (1000, 1400), 5.0
    xy = np.c_[rng.uniform(0, shape[1], n), rng.uniform(0, shape[0], n)]
    Y = np.c_[(xy[:, 0] - shape[1] // 2) * apix, (xy[:, 1] - shape[0] // 2) * apix, rng.uniform(-1000, 1000, n)]
    w_true = np.radians([0.15, -0.25, 0.05])
    d = tw.rotation_jacobian(Y) @ w_true + np.array([1.5, -0.8])
    tt = _terms(Y, xy, shape, d, noise=20.0)
    ho = tw.holdout_split(np.arange(n) % 2)
    res = tw.fit_field(tt, ho, max_grid=2, rotate=True)
    # x / y: by depth; z (a turn in the image plane) the 2 x 2 field shares, so only the sum is pinned
    assert res["rot_gain"] > 0 and np.abs(np.degrees(res["w"] - w_true))[:2].max() < 0.03, (np.degrees(res["w"]), res)
    got = tw.displacements(tt, res["n"], res["V"], w=res["w"])
    assert np.sqrt(((got - d) ** 2).sum(1).mean()) < 0.3
    tt0 = _terms(Y, xy, shape, np.tile([1.5, -0.8], (n, 1)), noise=20.0, seed=1)
    res0 = tw.fit_field(tt0, ho, max_grid=2, rotate=True)
    assert np.abs(np.degrees(res0["w"])).max() < 0.02, res0
    # the angles and the rotation's first order
    A = tilt_matrices(np.array([0.3]), np.array([-42.0]), np.array([85.1]))[0]
    assert np.allclose(tw.zyx_angles(A), (0.3, -42.0, 85.1))
    X = rng.uniform(-2000, 2000, (5, 3))
    Ys = X @ A.T
    w = np.radians([0.2, -0.1, 0.3])
    moved = (X @ (tw.rotation_matrix(w) @ A).T)[:, :2] - Ys[:, :2]
    assert np.allclose(moved, tw.rotation_jacobian(Ys) @ w, atol=0.05 * np.abs(moved).max())


def test_polish_tilt_rotation_runs(tmp_path, monkeypatch):
    """TomoPolish tilt_rotation on a simulated series with exact angles: the job writes the per-tilt rotations and the
    turned angles (|w| small: nothing to find), and TomoExtract cuts from its tilt series."""
    monkeypatch.setattr(tr, "APIX", 4.0)
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=4, noise=0.5, spacing=44, size=400)
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(max_res_a=8.5, min_particles=10,
                                                                     tilt_rotation=True))
    s5 = reg["TomoPolish"].run(P, j5)
    assert "tilt_rotation" in s5 and s5["tilt_rotation"]["tilts_tested"] > 0, s5
    t5 = TiltSeriesSet.load(P, j5.id)
    t4 = TiltSeriesSet.load(P, j4.id)
    w = np.c_[[np.asarray(t5.tilts[k]) for k in ("polish_wx_deg", "polish_wy_deg", "polish_wz_deg")]].T
    assert np.abs(w).max() < 0.5, w
    dy = np.asarray(t5.tilts["y_tilt"]) - np.asarray(t4.tilts["y_tilt"])
    assert np.abs(dy).max() < 0.5
    j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j5.id),
                          dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0, layout="series", dtype="float32"))
    reg["TomoExtract"].run(P, j6)
    assert P.summary_of(j6.id)["particles"] == n
