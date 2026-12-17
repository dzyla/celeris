# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes3D and TomoClass3D on subtomogram particles (tilt stacks) by the covariance of the grouped residuals
(covmodes.Groups, tomo_modes.solve_tilts): simulated tilt-series projects (TomoImport -> TomoPick -> TomoExtract ->
TomoReconstructParticle at the true poses, 121 particles x 31 tilts, box 28 at 6 A) whose particles carry a domain that
moves, or is present in part, by a uniform parameter u per particle.

Checks: the grouping's concatenation is undone exactly, and one image per group gives the ungrouped solve; a moving
domain is recovered (|r(z_1, u)| > 0.9, reproducible between the half sets) with the files and columns the explorer,
ModeMaps and the artefact check read; the same particles as single tilt images recover it worse; an occupancy is
recovered; particles without heterogeneity give no reproducible mode; TomoClass3D's variability start separates two
states.

    CELERIS_DEVICE=cpu pytest -q tests/test_tomo_modes.py
"""
import numpy as np
import pytest
import torch

import test_tomo_refine as tr
from celeris import jobs

DOMAIN = ((9.0, 0.0, 0.0, 1.9, 1.6), (8.0, 3.0, 3.0, 1.6, 1.2))     # (x, y, z, sd, amplitude) px of the box
MOVE = np.array([0.0, 3.0, 0.0])                                      # px at u = 1 (18 A at 6 A/px)
SETTINGS = dict(n_modes=2, filter_res_a=18.0, diameter_a=150.0)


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


def run_modes(P, j4, truth, **extra):
    """A Modes3D job on the tilt stacks of j4: (summary, |r(z_k, u)| per mode, the job, its particle table)."""
    j = jobs.new_job(P, "Modes3D", dict(particles=j4.id), dict(SETTINGS, **extra))
    s = jobs.registry()["Modes3D"].run(P, j)
    t = P.table(P.job(j.id), "particles").read()
    u = np.array([truth[int(x)] for x in t["uid"]])
    r = [abs(float(np.corrcoef(t[f"mode_{k}"], u)[0, 1])) if u.std() > 0 else 0.0 for k in (1, 2)]
    return s, r, P.job(j.id), t


@pytest.fixture(scope="module")
def motion(tmp_path_factory):
    return tomo_project(tmp_path_factory.mktemp("motion"), "motion")


def test_groups_concatenate_and_split():
    from celeris.covmodes import Groups
    gid = np.array([0, 0, 0, 1, 2, 2, 5, 5, 5, 5])
    g = Groups(gid)
    assert g.n == 4 and list(g.T) == [3, 1, 2, 4] and g.tmax == 4
    lay = g.layout(slice(1, 4), 3, "cpu")                  # groups 1, 2, 5: rows 3 .. 9
    assert g.rows(slice(1, 4)) == slice(3, 10)
    x = torch.randn(7, 2, 3)
    c = lay.cat(x)
    assert c.shape == (3, 2, 12)
    assert torch.equal(c[1, :, :6], torch.cat([x[1], x[2]], -1))     # group 2: its two images side by side
    assert float(c[1, :, 6:].abs().sum()) == 0                       # padding
    assert torch.equal(lay.split(c), x)
    assert torch.equal(g.rows([0, 3]), torch.tensor([0, 1, 2, 6, 7, 8, 9]))
    with pytest.raises(ValueError, match="contiguous"):
        Groups(np.array([0, 1, 0]))


def test_one_image_per_group_is_the_ungrouped_solve():
    """Groups of one image each: the same fit as without groups (the grouped path's bookkeeping only)."""
    import test_covmodes as tc
    from celeris import covmodes as cm
    n = 400
    u = torch.rand(n, generator=torch.Generator().manual_seed(1)) * 2 - 1
    clf, A, t = tc._simulate(u, noise=2.0)
    kw = dict(n_comp=2, filter_res_a=24.0, n_iter=3, log=lambda *a: None, holdout=0.0)
    r0 = cm.solve(clf, torch.arange(n), A, t, **kw)
    r1 = cm.solve(clf, torch.arange(n), A, t, groups=np.arange(n), **kw)
    for k in ("basis", "z", "z_var", "scale"):
        assert torch.allclose(r0[k], r1[k], rtol=1e-3, atol=1e-4), (k, float((r0[k] - r1[k]).abs().max()))


def test_grouped_observation_counts_leave_mps_before_double(motion, monkeypatch):
    """Run the tilt-stack start on MPS, or emulate its lack of float64 on the shell counters."""
    from celeris import gpu, tomo_modes, tomo_refine as tf
    P, j4, _ = motion
    dev = gpu.default()
    S = tf.TomoSet.load(P, j4, dev)
    if not gpu.is_mps(dev):
        class MetalCounts(torch.Tensor):
            def double(self):
                raise TypeError("MPS does not support float64")

            def cpu(self):
                return super().cpu().as_subclass(torch.Tensor)

        zeros = torch.zeros

        def allocate(*args, **kw):
            x = zeros(*args, **kw)
            return x.as_subclass(MetalCounts) if x.ndim == 1 and x.dtype == torch.int64 and "device" in kw else x

        monkeypatch.setattr(torch, "zeros", allocate)
        monkeypatch.setattr(gpu, "wide", lambda dev: torch.float32)
    r = tomo_modes.solve_tilts(S, np.arange(12), 12, 150.0, dev=dev, n_comp=1, filter_res_a=42.0, n_iter=0)
    assert r["z"].shape == (12, 1) and torch.isfinite(r["z"]).all()
    assert torch.isfinite(r["sigma2"]).all() and r["sigma2"].max() > 0


def test_unobserved_images_change_nothing():
    """An image whose coefficients the images hook marks as not observed (valid False) is padding: one such image added
    to every particle leaves the noise, the coordinates and their posterior variances as they were (it once halved
    the noise per shell: zeroed coefficients were counted as observations). Particles with nothing observed get no
    say in the scales and the mean; a shell no image observes leaves the fit finite; a valid mask without groups is
    refused."""
    import test_covmodes as tc
    from celeris import covmodes as cm
    from celeris.engine import ctf_2d, freqs
    n = 300
    u = torch.rand(n, generator=torch.Generator().manual_seed(2)) * 2 - 1
    clf, A, t = tc._simulate(u, noise=2.0)

    def hook(j, dev, b):
        j = torch.as_tensor(j).long()
        real = j < n
        jr = torch.where(real, j, torch.zeros_like(j))
        fy, fx = freqs(b, dev)
        x = clf._fetch(jr, dev, b) * real[:, None, None].to(dev)
        c = ctf_2d(clf.ctf_p[jr].to(dev), clf.optics, fy, fx, clf.box_a) * real[:, None, None].to(dev)
        return x, c, real[:, None, None].expand(-1, b, b // 2 + 1).to(dev)
    kw = dict(n_comp=2, filter_res_a=24.0, n_iter=2, log=lambda *a: None, holdout=0.0, images=hook)
    r0 = cm.solve(clf, torch.arange(n), A, t, groups=np.arange(n), **kw)
    idx = torch.stack([torch.arange(n), torch.arange(n) + n], 1).reshape(-1)
    two = torch.arange(n).repeat_interleave(2)
    r1 = cm.solve(clf, idx, A[two], t[two], groups=two.numpy(), **kw)
    for k in ("sigma2", "z_var", "z", "scale"):
        assert torch.allclose(r0[k], r1[k], rtol=2e-3, atol=2e-4), (k, float((r0[k] - r1[k]).abs().max()))
    # particles with no observed image at all: no information, scale 1, and the others' scales and mean as before
    idx2 = torch.cat([torch.arange(n), torch.arange(40) + n])
    r2 = cm.solve(clf, idx2, torch.cat([A, A[:40]]), torch.cat([t, t[:40]]), groups=np.arange(n + 40), **kw)
    assert torch.allclose(r2["scale"][:n], r0["scale"], rtol=2e-3) and torch.all(r2["scale"][n:] == 1)
    assert abs(float(r2["mean"].norm() / r0["mean"].norm()) - 1) < 2e-3
    assert torch.allclose(r2["z_var"][n:], torch.ones(40, 2), atol=1e-5)          # (the prior: nothing measured)

    def hole(j, dev, b):                       # shell 6 observed by no image
        x, c, ok = hook(j, dev, b)
        fy, fx = freqs(b, dev)
        six = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)) == 6
        return x * ~six, c * ~six, ok & ~six
    r3 = cm.solve(clf, torch.arange(n), A, t, groups=np.arange(n), **dict(kw, images=hole, offset_steps=3))
    for k in ("basis", "z", "z_var", "sigma2"):
        assert bool(torch.isfinite(r3[k]).all()), k
    assert float(r3["sigma2"][6]) == 0.0
    with pytest.raises(ValueError, match="needs groups"):
        cm.solve(clf, torch.arange(n), A, t, **kw)


def test_modes3d_finds_a_moving_domain(motion):
    """Every tilt image of a particle shares its coordinate: the moving domain is mode 1 (|r| > 0.9), it reproduces
    between the half sets, and the job writes what ModeMaps, the explorer and the artefact check read."""
    P, j4, truth = motion
    s, r, v, t = run_modes(P, j4, truth)
    assert r[0] > 0.9, (r, s["modes"])
    assert s["modes"][0]["half_cc"] >= 0.5 and s["modes"][0]["status"] == "reproducible", s["modes"]
    assert v.params["poses"] == j4.id and s["tomo"]["images_per_particle"] > 20
    for f in ("mean.mrc", "mask.mrc", "mode_01.mrc", "mode_02.mrc", "variance.png", "latent.png"):
        assert v.find(f), f
    for c in ("uid", "mode_1", "mode_1_sd", "mode_1_half", "mode_1_half_sd", "half", "scale", "n_images"):
        assert c in t, c
    assert len(t["uid"]) == len(truth) and s.get("artefact_check")
    # ModeMaps bins along mode 1: reconstructed from the tilt stacks (tomo_mode_maps)
    jm = jobs.new_job(P, "ModeMaps", dict(modes3d=v.id), dict(kind="bins", n_bins=2))
    sm = jobs.registry()["ModeMaps"].run(P, jm)
    assert sm["classes"] == 2 and sum(r_["particles"] for r_ in sm["class_table"]) == len(truth)


def test_single_tilt_images_recover_less(motion):
    """tilt_images 1 (each particle's image nearest 0 deg alone): the same particles recover the motion worse."""
    P, j4, truth = motion
    s1, r1, _, t1 = run_modes(P, j4, truth, tilt_images=1, half_check=False)
    assert set(np.asarray(t1["n_images"]).tolist()) == {1}
    assert s1["envelope_a"] == SETTINGS["diameter_a"]
    s, r, _, _ = run_modes(P, j4, truth, half_check=False)
    assert r[0] > max(r1) + 0.05, (r, r1)          # (noise 1: 0.986 against 0.870)


def test_modes3d_finds_an_occupancy(tmp_path):
    P, j4, truth = tomo_project(tmp_path, "occupancy", seed=2)
    s, r, _, _ = run_modes(P, j4, truth)
    assert r[0] > 0.9 and s["modes"][0]["half_cc"] >= 0.5, (r, s["modes"])


def test_no_heterogeneity_no_reproducible_mode(tmp_path):
    """Every particle the same: no mode reproduces between the half sets, and no mode's coordinates sit away from 0
    (the mean offset is fitted: covmodes offset_steps)."""
    P, j4, truth = tomo_project(tmp_path, "none", seed=3)
    s, _, _, t = run_modes(P, j4, truth)
    cc = [m["half_cc"] for m in s["modes"]]
    assert max(cc) < 0.5 and s["reproducible"] == 0, cc
    for k in (1, 2):
        z = np.asarray(t[f"mode_{k}"])
        assert abs(z.mean()) < 0.5 * z.std(), (k, z.mean(), z.std())


def test_modes3d_input_rules(motion):
    """A tilt-stack job given to modes3d_job directly: the poses are its own, tilt_images kept; another job's poses
    are refused (a class chosen of them would be read from the particles' job)."""
    from celeris.modes import Modes3DSettings, modes3d_job
    P, j4, _ = motion
    j = modes3d_job(P, j4.id, None, None, Modes3DSettings(n_modes=2, filter_res_a=18.0, tilt_images=3))
    assert P.job(j.id).params["poses"] == j4.id and P.job(j.id).params["tilt_images"] == 3
    other = P.new_job("TomoRefine3D", {}, [], "other")         # poses of another job: refused, not replaced
    with pytest.raises(ValueError, match="keeps the poses of the job behind them"):
        modes3d_job(P, j4.id, other.id, None, Modes3DSettings(n_modes=2, filter_res_a=18.0))
    spa = P.new_job("Extract", {}, [], "spa")
    from celeris.modes import modes3d
    with pytest.raises(ValueError, match="holds the poses of subtomogram particles"):
        modes3d_job(P, spa.id, j4.id, None, Modes3DSettings(n_modes=2, filter_res_a=18.0))
    # A stored job with these inputs must still be refused when restarted.
    js = P.new_job("Modes3D", dict(particles=spa.id, poses=j4.id), [spa, j4], "old")
    with pytest.raises(ValueError, match="holds the poses of subtomogram particles"):
        modes3d(P, P.job(js.id), Modes3DSettings(n_modes=2, filter_res_a=18.0))


def test_class3d_variability_start_refuses_too_coarse_resolution(motion):
    from celeris import tomo_class3d, tomo_refine as tf
    P, j4, _ = motion
    S = tf.TomoSet.load(P, j4, dev="cpu")
    assert S.box_for(0.8 * 110.0) == 4
    with pytest.raises(ValueError, match="finer resolution"):
        tomo_class3d.classify(S, 2, 1, 110.0, init="variability", dev="cpu")


def test_class3d_variability_start_separates_two_states(tmp_path):
    """TomoClass3D init variability: half the particles carry an extra domain; the start from the particles'
    coordinates on the main direction of variability (all tilt images of a particle grouped) gives the two states
    (> 90 % right) and they come back from each half set alone."""
    from celeris import tomojobs
    from celeris import tomo_refine as tf
    a = tr.particle()
    z, y, x = np.mgrid[:tr.BOX, :tr.BOX, :tr.BOX].astype(np.float32) - tr.BOX // 2
    b_ = a + 1.5 * np.exp(-0.5 * ((x - 8) ** 2 + (y - 2) ** 2 + (z + 3) ** 2) / 2.0 ** 2)
    star, X, sub, part, _ = tr.simulate(tmp_path, seed=5, noise=1.0, spacing=20, size=256, maps=[a, b_])
    which = tr.simulate.which
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    with pytest.raises(ValueError, match="init"):
        tomojobs.new_job(P, "TomoClass3D", dict(stacks=j4.id), dict(n_classes=2, init="pca"))
    j5 = tomojobs.new_job(P, "TomoClass3D", dict(stacks=j4.id), dict(n_classes=2, n_iter=12, res_a=15.0,
                                                                       diameter_a=150.0, mask="none", seed=5,
                                                                       init="variability"))
    s5 = reg["TomoClass3D"].run(P, j5)
    q = tf.read_poses(P, j5.id)
    S = tf.TomoSet.load(P, j3.id, images=False)
    cls = np.asarray(q["cls"])
    row = S.index[np.argsort(S.uid)][np.searchsorted(np.sort(S.uid), q["uid"])]
    t = which[row]
    acc = max(np.mean(cls == t), np.mean(cls != t))
    assert acc > 0.9, (acc, s5["class_table"])
    assert s5["init"] == "variability" and s5["variability_start"]["components"] == 1
    assert s5["reproducibility"]["reproduced"] == 2, s5["reproducibility"]


def test_class3d_random_default_preserves_stored_starts(tmp_path):
    """Jobs without init use random classes. An explicitly saved start survives a default change."""
    from celeris.jobspec import settings_as_stored
    from celeris.project import Project
    from celeris.tomo_class3d import TomoClass3DSettings
    P = Project(str(tmp_path / "p"))
    old = P.new_job("TomoClass3D", dict(n_classes=2), [], "old")
    assert settings_as_stored(old, TomoClass3DSettings).init == "random"
    for start in ("variability", "random"):
        saved = P.new_job("TomoClass3D", dict(init=start), [], start)
        assert settings_as_stored(saved, TomoClass3DSettings).init == start
    assert TomoClass3DSettings().init == "random"
