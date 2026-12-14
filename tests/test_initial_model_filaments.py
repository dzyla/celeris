# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""InitialModel on filament segments splits its half sets by filament, and a Refine3D from it keeps that split: no
filament (and no particle) in both halves anywhere along InitialModel -> Refine3D, and the validation record of
neither says compromised. An InitialModel that split segments at random would put 298 TMV filaments in both halves,
and every refinement from its halves would inherit the leak.

A simulated stack (the object of test_abinitio_particles at random orientations, CTF, noise) is stored as filament
segments: runs of 12 neighbouring picks share a filament (rlnHelicalTubeID), so a random split would cut most of them.

    pytest -q tests/test_initial_model_filaments.py        (CPU: CELERIS_DEVICE=cpu, ~6 min)
"""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu, jobs
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE, DIAM, PER = 64, 4.0, 960, 1.2, 180.0, 12
DEFOCUS = (12000.0, 16000.0, 20000.0, 24000.0)


def _object(b, n=14, seed=7):
    r_ = np.random.default_rng(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for _ in range(n):
        p, s, a = r_.uniform(-13, 13, 3), r_.uniform(1.8, 3.5), r_.uniform(0.6, 1.2)
        v += a * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("filim")
    g = torch.Generator().manual_seed(5)
    V = ab.Volume(BOX, dev)
    V.set_real(_object(BOX).to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 2 * 0.05 * DIAM
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = 150.0, 1
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    c = ctf_2d(ctf_p.to(dev), Optics(300.0, 2.7, 0.1), fy, fx, BOX * APIX)
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None].to(dev) + fy[None, :, None] * t[:, 1, None, None].to(dev)))
    x = torch.fft.irfft2(V.project(A.to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu()
    x = (x / float(x.std()) + NOISE * torch.randn(x.shape, generator=g)).numpy()
    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (8192, 8192),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=140.0),
                     [mc], "seg")
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        fil = k // PER                                          # 12 segments 30 A apart along each filament,
        xy = np.stack([200.0 + 30.0 * (k % PER) * 4, 200.0 + 400.0 * fil], 1)   # filaments 400 A apart
        prj.add_particles(ex, mid, xy, x[sel], APIX,
                          columns=dict(score=np.ones(len(sel)), psi_prior_deg=np.zeros(len(sel)),
                                       filament_id=fil + 1, track_len_a=(k % PER) * 120.0))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    return dict(prj=prj, ex=ex)


def _filaments_split(prj, job, ex):
    """(filaments with segments in both halves, uids in both halves, filaments) of a job's particle table."""
    t = prj.table(job, "particles").read()
    parts = prj.particles(ex)
    key = dict(zip(np.asarray(parts["uid"], np.int64), zip(parts["movie_id"], parts["filament_id"])))
    fil = {}
    for u, h in zip(np.asarray(t["uid"], np.int64), np.asarray(t["half"], np.int64)):
        fil.setdefault(key[int(u)], set()).add(int(h))
    uh = {}
    for u, h in zip(np.asarray(t["uid"], np.int64), np.asarray(t["half"], np.int64)):
        uh.setdefault(int(u), set()).add(int(h))
    return sum(len(v) > 1 for v in fil.values()), sum(len(v) > 1 for v in uh.values()), len(fil)


def test_initial_model_and_refine3d_keep_filaments_in_one_half(sim):
    prj, ex = sim["prj"], sim["ex"]
    s = jobs.InitialModelSettings(diameter_a=DIAM, max_res_a=8.0, seed=0)
    j = jobs.initial_model_job(prj, ex, s)
    jobs.run_initial_model(prj, j, log=lambda *a: None)
    j = prj.job(j.id)
    split_f, split_u, n_fil = _filaments_split(prj, j, ex)
    assert n_fil >= 40 and split_f == 0 and split_u == 0, (split_f, split_u, n_fil)
    rec = prj.summary_of(j)["validation"]
    codes = {r["code"] for r in rec["reasons"]}
    assert rec["status"] != "compromised" and "filament_in_both_halves" not in codes, rec
    # the refinement keeps InitialModel's split (each half from its own half map) and is not compromised either
    r = jobs.refine3d_job(prj, ex, j, j, jobs.Refine3DSettings(sym="C1", n_iter=2, diameter_a=DIAM, max_res_a=8.0),
                          label="after")
    jobs.run_refine3d(prj, r, log=lambda *a: None)
    r = prj.job(r.id)
    split_f, split_u, _ = _filaments_split(prj, r, ex)
    assert split_f == 0 and split_u == 0
    rs = prj.summary_of(r)
    rec = rs["validation"]
    assert rec["status"] != "compromised" and rec["split"] == "kept", rec
    assert "filament_in_both_halves" not in {x["code"] for x in rec["reasons"]}
    assert rec["parent"]["halves_reused"] and rec["parent"]["status"] != "compromised"   # own half maps, clean parent
