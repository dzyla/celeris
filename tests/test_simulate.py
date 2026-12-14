# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Simulate particles (simulate.py): the drawn parameters, the noise level, the job end to end with its import, the
RELION round trip through the export, and a refinement against the known map that recovers the true poses.

    - random poses are uniform over the rotations (cos tilt uniform), the defocus is per micrograph within the range,
      the coordinates of one micrograph are distinct;
    - the images' noise has unit variance in the background ring and the signal's variance inside the circle is snr
      (measured from the images, white noise and with ice-like noise);
    - the job: stacks, particles.star (read by sources), truth.csv, the figure, its ImportParticles job (Import /
      MotionCtf / Extract, the true poses as its particle table);
    - the RELION export of the imported set: rlnAngleRot / Tilt / Psi = the truth, rlnOriginX / YAngst = -shift,
      defocus as simulated, the images read back = the simulated stack;
    - Refine3D from the known map (no poses) on 2,000 particles at SNR 0.3: the poses recovered (median error a few
      degrees, shifts within a pixel). Needs a GPU (or CELERIS_DEVICE=cpu, slower).

    pytest -q tests/test_simulate.py
"""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu, jobs
from celeris import simulate as sm
from celeris.maputil import write_mrc
from celeris.project import Project

B, APIX = 48, 3.0
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


def _object(b, n=14, seed=7):
    """Blobs of different sizes and weights, no symmetry."""
    r_ = np.random.default_rng(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for _ in range(n):
        p, s, a = r_.uniform(-11, 11, 3), r_.uniform(1.5, 3.0), r_.uniform(0.6, 1.2)
        v += a * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v


@pytest.fixture(scope="module")
def prj(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim")
    p = Project(str(d / "prj"))
    v = _object(B).numpy()
    write_mrc(str(d / "map.mrc"), v, APIX)
    im = jobs.new_job(p, "ImportMap", {}, dict(path=str(d / "map.mrc"), sym="C1"))
    jobs.registry()["ImportMap"].run(p, im, log=Q)
    return p, im, v, d


def test_drawn_parameters():
    s = sm.SimulateSettings(n_particles=20000, per_micrograph=50, defocus_min_um=1.0, defocus_max_um=2.0,
                            astigmatism_a=300.0, shift_a=3.0, scale_sd=0.2, seed=3)
    p = sm.draw(s, 20000, 64, 1.5)
    a = p["angles"]
    assert abs(np.cos(np.radians(a[:, 1])).mean()) < 0.02                       # cos tilt uniform
    assert abs(np.cos(np.radians(a[:, 1])).var() - 1 / 3) < 0.01
    assert -180 <= a[:, 0].min() and a[:, 0].max() <= 180
    d = 0.5 * (p["defocus_u"] + p["defocus_v"])
    assert d.min() >= 1e4 and d.max() <= 2e4
    assert np.allclose(p["defocus_u"] - p["defocus_v"], 300.0)
    mic = p["micrograph"]
    assert mic.max() == 399 and (np.bincount(mic) == 50).all()
    for m in (0, 17):                                                          # one defocus per micrograph
        assert np.ptp(d[mic == m]) == 0 and len(np.unique(p["coordinates"][mic == m], axis=0)) == 50
    assert abs(p["shift_a"].std() - 3.0) < 0.1
    assert abs(np.log(p["scale"]).std() - 0.2) < 0.01
    assert np.array_equal(sm.draw(s, 20000, 64, 1.5)["angles"], a)              # the seed makes the same set
    listed = np.array([[0.0, 90.0, 0.0], [10.0, 20.0, 30.0]])
    q = sm.draw(s, 5, 64, 1.5, listed)
    assert np.array_equal(q["angles"][[0, 2, 4]], np.repeat(listed[:1], 3, 0))


@pytest.mark.parametrize("ice", [0.0, 0.5])
def test_noise_level_and_snr(ice):
    v = _object(B).to("cpu")
    s = sm.SimulateSettings(snr=0.5, ice_share=ice, shift_a=0.0, particle_a=0.75 * B * APIX, seed=1)
    p = sm.draw(s, 600, B, APIX)
    sim = sm.Simulator(v, APIX, s, "cpu")
    sim.set_noise(p)
    y = sim.images(p, np.arange(600))
    x, _ = sim.clean(p, np.arange(600))
    noise = y - x / sim.sigma
    assert abs(float(noise[:, sim.ring].var()) - 1) < 0.03                      # noise sd 1 (the ring's mean taken off)
    snr = float((x / sim.sigma)[:, sim.inside].var(1).mean())
    assert snr == pytest.approx(0.5, rel=0.1)
    # measured from the images alone: variance inside the circle minus the noise's
    assert float(y[:, sim.inside].var(1).mean()) - 1 == pytest.approx(0.5, rel=0.15)


def test_noise_does_not_depend_on_the_batches():
    """A particle's noise comes from a generator of its micrograph and chunk: the same images in one batch or several."""
    v = _object(B)
    s = sm.SimulateSettings(snr=0.5, ice_share=0.3, per_micrograph=300, seed=5)
    p = sm.draw(s, 700, B, APIX)
    sim = sm.Simulator(v, APIX, s, "cpu")
    sim.set_noise(p)
    whole = sim.images(p, np.arange(700))
    parts = torch.cat([sim.images(p, np.arange(a, min(700, a + 97))) for a in range(0, 700, 97)])
    assert torch.allclose(whole, parts, atol=1e-5)
    assert 32 <= sm.batch_size(B, "cpu") <= 8192


def test_settings_checked(prj):
    p, im, _, _ = prj
    for bad in (dict(snr=0), dict(ice_share=0.95), dict(box_px=63), dict(defocus_min_um=2.0, defocus_max_um=1.0),
                dict(defocus_min_um=0.5, defocus_spread_a=1300.0),
                dict(poses="grid"), dict(poses="list", angles="")):
        with pytest.raises(ValueError):
            sm.simulate_job(p, im.id, sm.SimulateSettings(**bad))


@pytest.fixture(scope="module")
def made(prj):
    p, im, v, d = prj
    j = jobs.new_job(p, "SimulateParticles", {"map": im.id},
                     dict(n_particles=300, per_micrograph=40, snr=0.2, shift_a=2.0, ice_share=0.3, seed=4))
    summ = jobs.registry()["SimulateParticles"].run(p, j, log=Q)
    return p, p.job(j.id), summ


def test_job_end_to_end(made):
    import pandas as pd
    from celeris.sources import open_source
    p, j, summ = made
    assert summ["particles"] == 300 and summ["micrographs"] == 8 and summ["box"] == B
    for f in ("particles.star", "truth.csv", "particles.png"):
        assert j.find(f), f
    src = open_source(j.find("particles.star"))
    assert src.N == 300 and src.box == B and src.apix == pytest.approx(APIX)
    truth = pd.read_csv(j.find("truth.csv"))
    imgs = src.read_all()
    assert imgs.shape == (300, B, B) and np.isfinite(imgs).all()
    assert np.allclose(src.ctf[:, 0], truth["defocus_u"], atol=0.01)
    # the import: an ImportParticles job (input: the simulation) with the true poses
    imp = p.job(summ["import_job"])
    assert imp.type == "ImportParticles" and j.id in imp.inputs and imp.status == "finished"
    ex = p.job(p.summary_of(imp)["particles_job"])
    assert ex.type == "Extract" and p.summary_of(ex)["particles"] == 300
    t = p.table(imp, "particles").read()
    assert len(t["uid"]) == 300
    assert np.allclose(np.sort(t["tilt"]), np.sort(truth["tilt"].to_numpy()), atol=1e-3)
    assert np.allclose(np.sort(t["shift_x_a"]), np.sort(truth["shift_x_a"].to_numpy()), atol=1e-3)


def test_relion_round_trip(made, tmp_path):
    import pandas as pd
    from celeris import export
    from celeris.sources import open_source
    from celeris.star import read_star
    p, j, summ = made
    imp = p.job(summ["import_job"])
    path = export.export(p, imp, "relion", precision="float32")
    blocks = read_star(path)
    df = blocks["particles"]
    truth = pd.read_csv(j.find("truth.csv"))
    sim = read_star(j.find("particles.star"))["particles"]
    # the exported rows matched to the simulated ones by micrograph name stem + coordinate
    k_sim = {(str(m).rsplit("/", 1)[-1].split(".")[0], round(float(x)), round(float(y))): i
             for i, (m, x, y) in enumerate(zip(sim["rlnMicrographName"], sim["rlnCoordinateX"], sim["rlnCoordinateY"]))}
    rows = np.array([k_sim[(str(m).rsplit("/", 1)[-1].split(".")[0], round(float(x)), round(float(y)))]
                     for m, x, y in zip(df["rlnMicrographName"], df["rlnCoordinateX"], df["rlnCoordinateY"])])
    assert len(np.unique(rows)) == 300
    tr = truth.iloc[rows]
    A_exp = ab.euler_to_matrix(*(torch.as_tensor(df[c].to_numpy(np.float64)) for c in
                                 ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi")))
    A_true = ab.euler_to_matrix(*(torch.as_tensor(tr[c].to_numpy(np.float64)) for c in ("rot", "tilt", "psi")))
    assert float((A_exp - A_true).abs().max()) < 1e-3
    assert np.allclose(df["rlnOriginXAngst"].to_numpy(np.float64), -tr["shift_x_a"].to_numpy(), atol=1e-3)
    assert np.allclose(df["rlnOriginYAngst"].to_numpy(np.float64), -tr["shift_y_a"].to_numpy(), atol=1e-3)
    assert np.allclose(df["rlnDefocusU"].to_numpy(np.float64), tr["defocus_u"].to_numpy(), atol=0.05)
    # the images: the exported stack = the simulated one, white protein both
    a = open_source(path).read_all()
    b = open_source(j.find("particles.star")).read_all()[rows]
    assert np.abs(a - b).max() < 1e-4 * np.abs(b).max()


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_refine_recovers_poses(prj):
    import pandas as pd
    p, im, v, d = prj
    j = jobs.new_job(p, "SimulateParticles", {"map": im.id},
                     dict(n_particles=2000, per_micrograph=100, snr=0.3, shift_a=2.0, bfactor=20.0, seed=11))
    summ = jobs.registry()["SimulateParticles"].run(p, j, log=Q)
    j = p.job(j.id)
    ex = p.job(p.summary_of(p.job(summ["import_job"]))["particles_job"])
    r = jobs.refine3d_job(p, ex, None, None, jobs.Refine3DSettings(sym="C1", n_iter=4, diameter_a=0.8 * B * APIX,
                                                                  max_res_a=6.5, reference_map=str(d / "map.mrc")),
                          label="truth_check")
    rs = jobs.run_refine3d(p, r, log=Q)
    assert rs["particles"] > 0.9 * 2000
    t = p.table(p.job(r.id), "particles").read()
    # the refinement's particles back to the simulated rows: Extract uid -> its row in the imported star
    imp = p.job(summ["import_job"])
    ti = p.table(imp, "particles").read()
    truth = pd.read_csv(j.find("truth.csv"))
    from scipy.spatial import cKDTree
    dist, row = cKDTree(truth[["rot", "tilt", "psi"]].to_numpy()).query(np.stack([ti[c] for c in ("rot", "tilt", "psi")], 1))
    assert dist.max() < 0.01
    row_of_uid = dict(zip(np.asarray(ti["uid"]).tolist(), row.tolist()))
    rows = np.array([row_of_uid[int(u)] for u in t["uid"]])
    tr = truth.iloc[rows]
    A_est = ab.euler_to_matrix(*(torch.as_tensor(np.asarray(t[c], np.float64)) for c in ("rot", "tilt", "psi")))
    A_true = ab.euler_to_matrix(*(torch.as_tensor(tr[c].to_numpy(np.float64)) for c in ("rot", "tilt", "psi")))
    G = A_est.transpose(1, 2) @ A_true
    err = np.degrees(np.arccos(np.clip((G.diagonal(dim1=-2, dim2=-1).sum(-1).numpy() - 1) / 2, -1, 1)))
    u, _, vt = np.linalg.svd(G.mean(0).numpy())                                # the common rotation of the errors
    common = np.degrees(np.arccos(np.clip((np.trace(u @ vt) - 1) / 2, -1, 1)))
    dx = np.asarray(t["shift_x_a"]) - tr["shift_x_a"].to_numpy()
    dy = np.asarray(t["shift_y_a"]) - tr["shift_y_a"].to_numpy()
    print(f"[sim] pose error median {np.median(err):.2f} deg, 90 % {np.percentile(err, 90):.2f} deg, common rotation "
          f"{common:.2f} deg; shift error median {np.median(np.hypot(dx, dy)):.2f} A, bias {dx.mean():.2f} / "
          f"{dy.mean():.2f} A")
    # (the blob map holds little beyond ~10 A: the poses are as precise as that allows; RTX PRO 6000, 2,000 particles:
    # median 4.7 deg, common rotation 0.06 deg, shifts 0.97 A median, bias 0.00 / -0.01 A)
    assert np.median(err) < 6.0 and np.mean(err < 15) > 0.95
    assert common < 0.5                                                        # no rotation between truth and result
    assert np.median(np.hypot(dx, dy)) < 0.5 * APIX and abs(dx.mean()) < 0.2 and abs(dy.mean()) < 0.2
