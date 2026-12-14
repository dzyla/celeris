# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes3D on subtomogram particles (tomo_modes.py; CPU-capable): simulated tilt series of a particle whose domain
moves (or is present in part), through TomoImport -> TomoPick (RELION star, true poses) -> TomoExtract (premultiplied
stacks) -> TomoReconstructParticle (the poses) -> Modes3D on the tilt stacks:

- motion: the domain translated by u x MOVE, u uniform in [-1, 1] (pairs of particles share a u: simulate.which); the
  first mode's coordinate follows u and reproduces between the half sets;
- no heterogeneity (every particle the same map): no mode reproduces;
- the outputs other jobs read: the particle table by uid (tilt series as movie), ModeMaps bins reconstructed from the
  tilt stacks, the artefact check's tomography covariates, the volume explorer's lasso -> a Select that
  TomoReconstructParticle takes with exactly those particles; single-particle jobs refuse the tilt-stack Modes3D.

Numbers (all tilts vs the lowest tilt alone, eval script): scripts/tomo_modes_eval.py.
"""
import numpy as np
import pytest

import test_tomo_refine as tr
from celeris import jobs

DOMAIN = ((9.0, 0.0, 0.0, 1.9, 1.6), (8.0, 3.0, 3.0, 1.6, 1.2))     # (x, y, z, sd, amplitude) px of the box
MOVE = np.array([0.0, 3.0, 0.0])                                      # px at u = 1 (18 A at 6 A/px)


def domain_maps(u: np.ndarray, kind: str = "motion", box: int = tr.BOX) -> list:
    """One map per u: the particle (tr.particle) with a domain of two blobs moved by u x MOVE (motion) or present at
    (u + 1) / 2 of its density (occupancy)."""
    base = tr.particle(box)
    z, y, x = np.mgrid[:box, :box, :box].astype(np.float32) - box // 2
    out = []
    for v in u:
        m = base.copy()
        for cx, cy, cz, s, a in DOMAIN:
            d = MOVE * v if kind == "motion" else np.zeros(3)
            amp = a if kind == "motion" else a * (v + 1) / 2
            m += amp * np.exp(-0.5 * ((x - cx - d[0]) ** 2 + (y - cy - d[1]) ** 2 + (z - cz - d[2]) ** 2) / s ** 2)
        out.append(m.astype(np.float32))
    return out


def tomo_project(tmp_path, kind: str = "motion", seed: int = 1, noise: float = 1.0, size: int = 256,
                 spacing: int = 20):
    """A project with a TomoReconstructParticle job at the true poses of simulated particles; returns (project,
    the job, each particle's u by uid). kind: motion / occupancy / none."""
    from celeris import tomojobs
    rng = np.random.default_rng(seed + 7919)       # (not simulate's seed: its depths would come from the same stream)
    n_max = len(range(spacing, size - 20, spacing)) ** 2
    L = (n_max + 1) // 2
    u = rng.uniform(-1, 1, L) if kind != "none" else np.zeros(L)
    maps = domain_maps(u, kind if kind != "none" else "motion")
    star, X, sub, part, _ = tr.simulate(tmp_path, seed=seed, noise=noise, spacing=spacing, size=size, maps=maps)
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    t = P.table(j3, "particles").read(["uid", "x_a", "y_a", "z_a"])
    # each extracted particle's star row by its position
    d = ((np.c_[t["x_a"], t["y_a"], t["z_a"]][:, None, :] - X[None]) ** 2).sum(-1)
    row = d.argmin(1)
    assert np.sqrt(d.min(1)).max() < 1.0
    truth = dict(zip(np.asarray(t["uid"], np.int64).tolist(), u[tr.simulate.which[row]].tolist()))
    return P, j4, truth


def run_modes(P, j4, **kw):
    s = dict(n_modes=2, filter_res_a=18.0, n_iter=12, diameter_a=150.0)
    s.update(kw)
    v = jobs.new_job(P, "Modes3D", dict(particles=j4.id), s)
    summ = jobs.registry()["Modes3D"].run(P, v)
    return P.job(v.id), summ


def mode_r(P, v, truth) -> float:
    t = P.table(v, "particles").read()
    u = np.array([truth[int(x)] for x in t["uid"]])
    return float(abs(np.corrcoef(t["mode_1"], u)[0, 1]))


@pytest.fixture(scope="module")
def motion(tmp_path_factory):
    return tomo_project(tmp_path_factory.mktemp("motion"), "motion")


def test_motion_mode_follows_the_domain(motion):
    P, j4, truth = motion
    v, s = run_modes(P, j4)
    assert P.job(v.id).params["particles"] == j4.id and P.job(v.id).params["poses"] == j4.id
    r = mode_r(P, v, truth)
    cc = s["modes"][0]["half_cc"]
    assert r > 0.8 and cc > 0.5, (r, s["modes"])
    assert s["tomo"]["images_per_particle"] > 20 and s["particles"] == len(truth)
    for f in ("mean.mrc", "mode_01.mrc", "mask.mrc", "what_moves.png", "latent.png"):
        assert v.find(f), f
    t = P.table(v, "particles").read()
    assert {"mode_1", "mode_1_sd", "mode_1_half", "scale", "half", "n_images"} <= set(t)
    # the artefact check: tomography covariates, the motion clear of them
    chk = s["artefact_check"]
    rows = {r_["name"]: r_ for r_ in chk["rows"]}
    assert rows["mode 1"]["level"] != "artefact", chk
    from celeris import modecheck
    g = modecheck.gather(P, v)
    assert {"tilt_series", "defocus", "depth", "wedge", "n_images"} & set(g["covariates"]), g["skipped"]
    assert "wedge" in g["covariates"] and "defocus" in g["covariates"], g["skipped"]


def test_lasso_select_and_bins(motion):
    from celeris import latent
    from celeris import tomojobs
    P, j4, truth = motion
    v = [j for j in P.jobs().itertuples() if j.type == "Modes3D"]
    v = P.job(int(v[0].id)) if v else run_modes(P, j4)[0]
    pts = latent.points(P, v)
    # the explorer's Colour menu: the particles' tomography values
    cols = {c["key"] for c in latent.value_columns(P, v)}
    assert {"defocus", "depth", "tilt"} <= cols, cols      # (one tilt series here: no tilt_series)
    assert np.isfinite(latent.values(P, v, "depth")).all()
    rows = np.flatnonzero(pts["mode_1"] > np.median(pts["mode_1"]))
    out = latent.select(P, v, rows=rows)
    sel = P.job(out["job"])
    want = np.sort(pts["uid"][rows])
    assert np.array_equal(np.sort(P.selected_uids(sel)), want)
    j5 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=sel.id), dict(sym="C1", diameter_a=150.0))
    s5 = tomojobs.tomo_registry()["TomoReconstructParticle"].run(P, j5)
    assert s5["particles"] == len(want), s5
    # the explorer's "Select + reconstruct": the reconstruction queued is a subtomogram one
    out2 = latent.select(P, v, rows=rows[: len(rows) // 2], reconstruct=True)
    rj = P.job(out2["reconstruct"])
    assert rj.type == "TomoReconstructParticle" and rj.params["stacks"] == P.job(out2["job"]).id
    # the landscape: refused while it would reconstruct from images it cannot read here
    from celeris import statepath
    with pytest.raises(ValueError, match="reconstruct off"):
        statepath.state_pathway_job(P, v.id)
    # ... and runs on the stored coordinates without it (half sets from the Modes3D job's own table)
    sp = statepath.state_pathway_job(P, v.id, s=statepath.StatePathwaySettings(reconstruct=False, bootstrap=4))
    ssp = jobs.registry()["StatePathway"].run(P, sp)
    assert ssp["states"] >= 1 and ssp["particles"] == len(truth), ssp
    # ModeMaps bins along mode 1: maps from the tilt stacks, classes Select takes
    m = jobs.new_job(P, "ModeMaps", dict(modes3d=v.id), dict(kind="bins", n_bins=2))
    sm = jobs.registry()["ModeMaps"].run(P, m)
    assert sm["classes"] == 2 and all(r_["particles"] > 0 for r_ in sm["class_table"]), sm
    assert P.job(m.id).find("class01_map.mrc") and P.job(m.id).find("class02_half1_unfil.mrc")
    t = P.table(m, "particles").read(["uid", "cls"])
    s2 = jobs.select_classes(P, m.id, [2])
    assert np.array_equal(np.sort(P.selected_uids(s2)), np.sort(t["uid"][t["cls"] == 1]))
    j6 = jobs.new_job(P, "TomoRefine3D", dict(stacks=s2.id), dict(sym="C1"))
    assert P.job(j6.id).params["stacks"] == s2.id
    # single-particle jobs do not take tilt-stack particles
    with pytest.raises(ValueError, match="tomograph|tilt|subtomogram"):
        jobs.new_job(P, "Refine3D", dict(particles=f"{m.id}:1"), dict(symmetry="C1"))


def test_no_heterogeneity(tmp_path):
    P, j4, _ = tomo_project(tmp_path, "none", seed=2)
    v, s = run_modes(P, j4)
    assert max(m["half_cc"] for m in s["modes"]) < 0.5, s["modes"]
