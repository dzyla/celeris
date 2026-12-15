# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes3D on subtomogram particles is not available in this version: a simulated tilt-series project (TomoImport ->
TomoPick -> TomoExtract -> TomoReconstructParticle) and a Modes3D on its tilt stacks, which is refused.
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


@pytest.fixture(scope="module")
def motion(tmp_path_factory):
    return tomo_project(tmp_path_factory.mktemp("motion"), "motion")


def test_modes3d_on_subtomogram_particles_is_refused(motion):
    """Refused at the input (jobinputs: tilt stacks are not single-particle images), and by make called directly."""
    from celeris.modes import Modes3DSettings, modes3d_job
    P, j4, _ = motion
    with pytest.raises(ValueError, match="holds subtomogram particles"):
        jobs.new_job(P, "Modes3D", dict(particles=j4.id), dict(n_modes=2, filter_res_a=18.0, diameter_a=150.0))
    with pytest.raises(ValueError, match="not available in this version"):
        modes3d_job(P, j4.id, j4.id, None, Modes3DSettings(n_modes=2, filter_res_a=18.0, diameter_a=150.0))
