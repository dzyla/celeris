# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Polish on several devices (scheduler.SHARED_GPU; polish._Worker per device, multigpu.map_devices for both passes), on
the CPU with CELERIS_FAKE_DEVICES=2 standing in for two GPUs: the same frame weights and the same polished particles
(images, centres, tracks) as on one device, every movie done once, the particles written by the calling thread only.
Synthetic project: MRC movies of a small blob map's projections drifting over the frames (stored motion: no motion
correction), the refinement's particles and half maps stood in by monkeypatching polish._particles / _half_maps.
CPU, ~1 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_polish_multigpu.py
"""
import json
import threading

import numpy as np
import pytest
import torch

from celeris import gpu, scheduler
from celeris import polish as po
from celeris.jobspec import params_of
from celeris.project import Project

APIX, BOX, NY, N_FR, N_MOV, PER_MOV = 2.0, 48, 256, 6, 4, 6
cpu_only = pytest.mark.skipif(gpu.available(), reason="the fake devices stand in on the CPU (CELERIS_DEVICE=cpu)")


def _volume():
    """A blob map (BOX^3, centre BOX/2) of a few Gaussians of different sizes: projections with high-resolution detail."""
    rng = np.random.default_rng(1)
    g = np.arange(BOX) - BOX // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    v = np.zeros((BOX,) * 3, np.float32)
    for c, s in zip(rng.uniform(-9, 9, (8, 3)), rng.uniform(1.2, 3.0, 8)):
        v += np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    return torch.as_tensor(v)


def _half_maps(project, rj, bi, apix, max_res, dev, cls=0, pad=2, scale_box=None):
    """The blob map as both half maps, on the working grid bi (Fourier-cropped when the cuts are: box_px)."""
    from celeris.abinitio import Volume
    from celeris.jobs import map_to_box
    v = _volume() if bi == BOX else map_to_box(_volume(), APIX, bi, BOX * APIX / bi)
    out = []
    for _ in (0, 1):
        vol = Volume(bi, dev, pad=pad)
        vol.set_real(v)
        out.append(po._BandVolume(vol, bi, scale_box))
    return out


def _poses(n, seed=2):
    from celeris.abinitio import euler_to_matrix
    rng = np.random.default_rng(seed)
    rot, tilt, psi = rng.uniform(-180, 180, n), np.degrees(np.arccos(rng.uniform(-1, 1, n))), rng.uniform(-180, 180, n)
    return rot, tilt, psi, euler_to_matrix(torch.as_tensor(rot), torch.as_tensor(tilt), torch.as_tensor(psi)).float()


def _project(root, gpus):
    """A project with N_MOV movies (MRC, uint8 counts), a MotionCtf job with their stored (whole-frame) motion, a finished
    stand-in refinement and a Polish job on it; returns (project, Polish job, the particles polish._particles gives)."""
    import mrcfile
    from celeris.engine import Optics
    rng = np.random.default_rng(0)
    n = N_MOV * PER_MOV
    rot, tilt, psi, A = _poses(n)
    vols = _half_maps(None, None, BOX, APIX, 6.0, "cpu")
    proj = torch.fft.irfft2(vols[0].project(A), s=(BOX, BOX), norm="forward").numpy()     # centre at BOX // 2
    proj /= proj.std((1, 2), keepdims=True)
    h = BOX // 2
    centre = rng.uniform(BOX * APIX, (NY - BOX) * APIX, (n, 2))
    drift = rng.normal(0, 1.5, (n, 2))                                     # each particle's own drift over the movie (A)
    shifts = np.stack([np.linspace(0, 6, N_FR), np.linspace(0, -4, N_FR)], 1)    # stored whole-frame motion (A)
    movie = np.repeat(np.arange(N_MOV), PER_MOV)
    paths = []
    for m in range(N_MOV):
        fr = np.full((N_FR, NY, NY), 20.0)
        for i in range(N_FR):
            t = i / (N_FR - 1) - 0.5
            for k in np.flatnonzero(movie == m):
                x, y = np.round((centre[k] - shifts[i] + drift[k] * t) / APIX).astype(int)
                fr[i, y - h:y + h, x - h:x + h] -= 4.0 * proj[k]           # dark protein
        f = str(root / f"mov{m}.mrc")
        root.mkdir(parents=True, exist_ok=True)
        with mrcfile.new(f, overwrite=True) as mf:
            mf.set_data(rng.poisson(fr.clip(0.5)).astype(np.uint8))
        paths.append(f)
    prj = Project(str(root / "prj"))
    imp = prj.import_movies(paths)
    ids = prj.movies(imp)["id"].astype(int).tolist()
    mc = prj.new_job("MotionCtf", dict(apix=APIX, dose_total=40.0, bin=1.0, patches=0), [imp])
    for mid in ids:
        with open(mc.per_movie("Stats", prj.movie(mid), ".json"), "w", encoding="utf-8") as f:
            json.dump(dict(shifts=shifts.tolist(), local=None), f)
    rj = prj.new_job("Refine3D", {}, [])
    prj.set_status(rj, "finished", dict(resolution_a=6.0))
    s = po.PolishSettings(stats_movies=3, min_resolution_a=0, batch=4, gpus=gpus)
    pj = prj.new_job("Polish", dict(params_of(s), refine=rj.id, micrographs=mc.id, particles=rj.id, box=BOX,
                                    out_apix=APIX, box_a_used=BOX * APIX, particle_a=60.0, dark=True), [rj])
    P = dict(particles_job="stand-in", uid=np.arange(1000, 1000 + n, dtype=np.int64),
             movie=np.asarray(ids, np.int64)[movie], centre=centre, pick=centre.copy(), A=A, half=np.arange(n) % 2,
             ctf=torch.zeros((n, 6)), optics=Optics(300.0, 2.7, 0.1, no_ctf=True), per_particle_ctf=False,
             optics_fit=None, pose=(rot, tilt, psi), xy_ex=centre.copy())
    return prj, pj, P


def _polish(tmp_path, monkeypatch, gpus, **settings):
    prj, pj, P = _project(tmp_path / gpus, gpus)
    if settings:
        prj.update_params(pj, **settings)
    monkeypatch.setattr(po, "_particles", lambda project, job, log=None: {k: (v.clone() if torch.is_tensor(v) else v)
                                                                          for k, v in P.items()})
    monkeypatch.setattr(po, "_half_maps", _half_maps)
    monkeypatch.setattr(po, "tracks_figure", lambda *a, **k: None)
    summ = po.run_polish(prj, pj, log=lambda *a: None)
    t = prj.table(prj.job(pj.id), "particles").read()
    o = np.argsort(t["uid"])
    cols = {k: np.asarray(t[k])[o] for k in ("uid", "movie", "x_a", "y_a", "track_rms_a", "track_mean_a", "track_c0x",
                                              "track_c1y", "track_c2x")}
    parts = prj.particles(prj.job(pj.id))
    from celeris import particlestore                   # stacks in the project's format (.mrcs, .npy, .i8z)
    im = particlestore.read_rows(parts["stack"].to_numpy(), parts["slice"].to_numpy(), where=prj.abs)
    imgs = {int(u): im[i] for i, u in enumerate(parts["uid"])}
    fw = np.load(prj.job(pj.id).out("frame_weights.npz"))
    return summ, cols, np.stack([imgs[u] for u in cols["uid"]]), fw


@cpu_only
@pytest.mark.parametrize("settings", [{}, dict(warp=True, warp_max_grid=2, warp_knots=2), dict(motion="bayesian"),
                                      dict(warp=True, warp_max_grid=2, warp_knots=2, joint_rounds=2)],
                         ids=["tracks", "warp", "bayesian", "warp_joint"])
def test_two_devices_polish_as_one(tmp_path, monkeypatch, settings):
    """(On the CPU the two runs agree to the last bit, as does one device with the code before the change.)"""
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "2")
    s1, c1, im1, fw1 = _polish(tmp_path, monkeypatch, "auto", **settings)
    assert "gpus" not in s1 and s1["particles"] == N_MOV * PER_MOV
    workers, writers = set(), set()
    real_second, real_add = po._Worker.second, Project.add_particles

    def second(self, *a, **k):
        workers.add(threading.current_thread().name)
        return real_second(self, *a, **k)

    def add(self, *a, **k):
        writers.add(threading.current_thread().name)
        return real_add(self, *a, **k)
    monkeypatch.setattr(po._Worker, "second", second)
    monkeypatch.setattr(Project, "add_particles", add)
    s2, c2, im2, fw2 = _polish(tmp_path, monkeypatch, "all", **settings)
    assert s2["gpus"] == 2 and sum(s2["movies_per_gpu"]) == N_MOV
    assert len(workers) == 2 and all(w.startswith("gpu-worker") for w in workers), workers
    assert writers == {threading.current_thread().name}                 # one writer: the calling thread
    # the same frame model (pass 1: per-movie sums added in the movies' order) ...
    for k in ("weights", "B", "scale", "a_raw", "sigma2"):
        assert np.allclose(fw1[k], fw2[k], rtol=1e-6, atol=1e-12), k
    # ... and the same particles (pass 2)
    assert np.array_equal(c1["uid"], c2["uid"]) and np.array_equal(c1["movie"], c2["movie"])
    for k in c1:
        assert np.allclose(c1[k], c2[k], rtol=1e-5, atol=1e-5), (k, np.abs(c1[k] - c2[k]).max())
    assert np.abs(im1 - im2).max() < 1e-3 * np.abs(im1).max()          # float16 stacks
    assert np.isfinite(im1).all() and np.isfinite(c1["track_rms_a"]).all()
    # the tracks found the particles' own drift (sd 1.5 A per axis over the movie: rms about the mean ~0.6 A)
    assert 0.3 < np.median(c1["track_rms_a"]) < 1.2
    if settings.get("warp"):
        assert s1["warp"]["grids"] == s2["warp"]["grids"]
    if settings.get("joint_rounds"):                   # the joint fit's poses written with the particles
        assert s1["warp"]["grids"] == s2["warp"]["grids"]
    if settings.get("motion") == "bayesian":           # (the search on the first device; trajectories per worker)
        assert s1["bayes"]["hyper"] == s2["bayes"]["hyper"] and s1["bayes"]["fitted"]


def test_polish_is_a_shared_gpu_job():
    from celeris.project import Job
    j = Job(id=1, type="Polish", name="001", label="", params=dict(gpus="any:2"), inputs=[], status="queued", root="")
    assert scheduler.job_count(j) == 2
    j.params["gpus"] = "auto"
    assert scheduler.job_count(j) == 1
    assert "gpus" in po.PolishSettings.__dataclass_fields__


@cpu_only
def test_polish_writes_the_compact_formats(tmp_path, monkeypatch):
    """Polish's particle_format (particlestore.py): int8 / int8-zstd stacks of the polished particles, read back through
    particlestore as every reader does; the same particles as the float16 MRC run, the images within the int8 rounding
    (step <= the image's noise / 16, widened only for an image whose range exceeds +-127 steps) and int8-zstd identical to
    int8 (lossless over the same codes)."""
    from celeris.particlestore import is_compact, open_stack
    out = {}
    for fmt in ("mrcs", "int8", "int8-zstd"):
        prj, pj, P = _project(tmp_path / fmt, "auto")
        prj.update_params(pj, particle_format=fmt)
        monkeypatch.setattr(po, "_particles", lambda project, job, log=None, P=P: {
            k: (v.clone() if torch.is_tensor(v) else v) for k, v in P.items()})
        monkeypatch.setattr(po, "_half_maps", _half_maps)
        monkeypatch.setattr(po, "tracks_figure", lambda *a, **k: None)
        po.run_polish(prj, pj, log=lambda *a: None)
        parts = prj.particles(prj.job(pj.id)).sort_values("uid")
        assert all(is_compact(prj.abs(s)) == (fmt != "mrcs") for s in parts["stack"])
        imgs = []
        for r in parts.itertuples():
            with open_stack(prj.abs(r.stack)) as m:
                imgs.append(np.asarray(m.read(np.array([int(r.slice)])), np.float32)[0])
        out[fmt] = (parts["uid"].to_numpy(), np.stack(imgs))
    u0, ref = out["mrcs"]
    for fmt in ("int8", "int8-zstd"):
        u, im = out[fmt]
        assert np.array_equal(u, u0)
        err = (im - ref).std((1, 2)) / ref.std((1, 2))
        assert np.isfinite(im).all() and err.max() < 0.05, (fmt, err.max())
    assert np.array_equal(out["int8"][1], out["int8-zstd"][1])


def test_cached_batches_are_cut_to_the_receiving_workers_batch():
    """Pass 1 keeps a movie's batches as cut on its device; pass 2 may give the movie to another device whose plan
    allows fewer particles per batch (plans are per device), and batches() uploaded each cached batch whole. Cached
    batches are cut to the receiving worker's batch now, in order."""
    from types import SimpleNamespace
    from celeris import polish
    stub = SimpleNamespace(dev="cpu", batch=2, reference=lambda j, other=False, ctf=True: torch.as_tensor(j))
    Xh = torch.view_as_real(torch.randn(6, 3, 4, 3, dtype=torch.complex64)).half()
    got = list(polish._Worker.batches(stub, None, None, cached=[(np.arange(6), Xh), (np.arange(6, 7), Xh[:1])]))
    assert [len(j) for j, _, _ in got] == [2, 2, 2, 1]
    assert np.array_equal(np.concatenate([j for j, _, _ in got]), np.arange(7))
    assert torch.equal(torch.cat([X for _, X, _ in got[:3]]), torch.view_as_complex(Xh.float()))
