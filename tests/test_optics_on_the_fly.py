# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's optics applied as the images are read (optics_images="on_the_fly") against the corrected-stack path, on
simulated particles with known beam tilt / trefoil, anisotropic magnification and even aberrations (a spherical
aberration error and tetrafoil) - needs a GPU (or CELERIS_DEVICE=cpu, slowly).

  - both paths fit the same optics; the on-the-fly job writes no stacks, the stack job one per micrograph;
  - the particles a job loads from the on-the-fly job (engine loader: images corrected as they are read) are the
    stack job's images, with the same CTF parameters (defocus taken to the corrected frame either way);
  - the even aberrations reach the CTF of the jobs downstream only on the fly (Optics.even_u4, engine.ctf_2d), and a
    reconstruction at the true poses is better for it in the high-resolution shells;
  - a second on-the-fly CtfRefine on top composes with the first (polish.pending_optics) and finds little left; so
    does the second pass's route (a Reconstruct of the first's particles at the refinement's poses as the reference);
  - pending_optics / chain_even / optics_chain through CtfRefine (either kind) and Polish jobs (Polish models frames
    with every corrected CtfRefine up its chain, of either kind, and its sums carry them).

    pytest -q tests/test_optics_on_the_fly.py
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import optics as op
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

sys.path.insert(0, os.path.dirname(__file__))
from test_wpb_optics import _mag  # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX, N = 96, 1.2, 2400
OPTICS = Optics(300.0, 2.7, 0.1)
# small defoci: the delocalised signal stays in the box (the image correction resamples the box: what leaves it is lost
# on real data; a periodic simulation would wrap it round, and a fit on the corrected images would see a distortion)
DEFOCUS = (1500.0, 2000.0, 2500.0, 3000.0)


def _atoms(n=400, seed=3):
    """A map with high-resolution detail: small Gaussians (sigma 0.8 px) in a sphere of radius 20 px."""
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 20
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 0.8 ** 2))
    return v
# 4 micrographs: below optics.MIN_CLUSTERS (10) the default optics_apply "heldout" refuses its clustered test
# and applies nothing; the optics here are applied by the in-sample gain rule
RULE = dict(optics_apply="threshold")
RES = 3.0                                           # the "refinement's" resolution: the fits' band reaches it


def _truth():
    s_max = 1 / RES
    lam, cs = OPTICS.wavelength, OPTICS.cs_mm * 1e7
    coma = 2 * math.pi * cs * lam ** 2 * s_max ** 3
    odd = [0.0, 0.0, coma * 0.5e-3, coma * -0.3e-3, 0.3, -0.2]
    even = [0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.5, 0.0]
    return op.OpticsFit(mag=_mag(0.004, 30).tolist(), odd=[odd], even=even, s_max=s_max)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("otf")
    g = torch.Generator().manual_seed(4)
    vol = _atoms(400).to(dev)
    V = ab.Volume(B, dev)
    V.set_real(vol)
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 2 * APIX
    mic = torch.arange(N) % len(DEFOCUS)
    ctfp = torch.zeros(N, 6)
    ctfp[:, 0], ctfp[:, 1], ctfp[:, 2] = torch.tensor(DEFOCUS)[mic] + 150, torch.tensor(DEFOCUS)[mic] - 150, 30.0
    ctfp[:, 5] = 1.0
    truth = _truth()
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    s = torch.sqrt(kx ** 2 + ky ** 2) / box_a
    u, th = s / truth.s_max, torch.atan2(ky, kx)
    odd = torch.exp(1j * truth.odd_phase(u, th, 0, applied=True))
    even = truth.even_phase(u, th, physical=True)
    imgs = []
    for i in range(0, N, 256):
        j = min(i + 256, N)
        V.mag = torch.tensor(truth.mag, device=dev)
        P = V.project(A[i:j].to(dev)).reshape(j - i, -1)
        V.mag = None
        chi, env = op.ctf_phase(ctfp[i:j].to(dev), OPTICS, kx, ky, box_a)
        tt = t[i:j].to(dev)
        e = torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None]))
        X = (P * env * torch.sin(chi + even) * odd * e).reshape(j - i, B, -1)
        imgs.append(torch.fft.irfft2(X, s=(B, B), norm="forward").cpu())
    x = torch.cat(imgs)
    x = x / float(x.std())
    x = (x + 1.0 * torch.randn(x.shape, generator=g)).numpy()

    prj = Project(str(tmp / "prj"))
    # MRC stacks: test_loaded_particles_equal_the_corrected_stacks compares the loader's correction with the one the
    # stack job writes to its stacks; a new project's int8-zstd stacks quantise those written images (step
    # = background noise / 16: a relative difference ~1e-4, particlestore's own measured error), not the correction
    from celeris.particlestore import set_project_format
    set_project_format(prj, "mrcs")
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
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i] + 150, DEFOCUS[i] - 150, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=B, out_apix=APIX, box_a_used=box_a, particle_a=60.0,
                                     dark=False), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=B))
    # a "refinement" at the true poses whose half maps are the particle itself
    half = (torch.randperm(N, generator=g) % 2).numpy()
    rj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(rj, "particles").write(dict(uid=uid, rot=rr, tilt=tt_, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    r = torch.arange(B, dtype=torch.float32) - B // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - 24) / 4).clamp(0, 1)))
    for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                  ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), v.cpu(), APIX)
    prj.set_status(rj, "finished", dict(resolution_a=RES, fsc_solvent=[1.0] * (B // 2 + 1), box=B, apix=APIX))
    return dict(prj=prj, ex=ex, rj=rj, truth=truth, vol=vol.cpu(), uid=uid)


def _ctf_refine(prj, rj, **kw):
    from celeris import ctfrefine as cr
    j = cr.ctf_refine_job(prj, rj, cr.CtfRefineSettings(**RULE, fit_spherical=True, fit_astig4=True, fit_tetrafoil=True, range_a=300.0, optics_particles=N, **kw),
                          label=f"agent_{kw.get('optics_images', 'stacks')}")
    cr.run_ctf_refine(prj, j, log=lambda *a: None)
    return prj.job(j.id)


@pytest.fixture(scope="module")
def two(sim):
    prj, rj = sim["prj"], sim["rj"]
    st = _ctf_refine(prj, rj, optics_images="stacks")
    fly = _ctf_refine(prj, rj, optics_images="on_the_fly")
    return st, fly


def _stacks_of(prj, j):
    with prj._db() as c:
        return sorted(r[0] for r in c.execute("SELECT stack_path FROM chunks WHERE job_id=?", (j.id,)))


def test_same_fit_no_copy(sim, two):
    prj, ex = sim["prj"], sim["ex"]
    st, fly = two
    o_st, o_fly = prj.summary_of(st)["optics"], prj.summary_of(fly)["optics"]
    assert o_st["corrected"] and o_st["images"] == "stacks" and not o_st["even_applied"]
    assert o_fly["corrected"] and o_fly["images"] == "on_the_fly" and o_fly["even_applied"]
    truth = sim["truth"]
    for o in (o_st, o_fly):
        aniso = lambda M: np.asarray(M) / math.sqrt(abs(np.linalg.det(M)))     # (the overall scale trades with defocus)
        assert np.allclose(aniso(o["mag"]), aniso(truth.mag), atol=5e-4), o["mag"]
        assert abs(o["even"][3] - truth.even[3]) < 0.2 and abs(o["even"][6] - truth.even[6]) < 0.2, o["even"]
    assert np.allclose(o_st["mag"], o_fly["mag"], atol=1e-4)
    assert _stacks_of(prj, fly) == _stacks_of(prj, ex)                       # no copy: the extraction's stacks
    assert _stacks_of(prj, st) != _stacks_of(prj, ex)
    # the true per-particle defocus is the micrograph's: without the even phase in its CTF the stack job's defocus
    # takes up part of the spherical aberration error
    d_st = np.median(prj.table(st, "particles").read()["ctf_delta_a"])
    d_fly = np.median(prj.table(fly, "particles").read()["ctf_delta_a"])
    assert abs(d_fly) < 30 and abs(d_st) > 2 * abs(d_fly) + 20, (d_st, d_fly)


def test_loaded_particles_equal_the_corrected_stacks(sim, two):
    from celeris.export import job_source
    from celeris.engine import Classifier2D, Params
    prj = sim["prj"]
    st, fly = two
    s_st, s_fly = job_source(st.path), job_source(fly.path)
    assert getattr(s_st, "optics_fix", None) is None and s_fly.optics_fix is not None
    assert not s_st.optics.even_u4 and len(s_fly.optics.even_u4) == 5
    assert not s_st.optics.ctf_mag and np.allclose(np.reshape(s_fly.optics.ctf_mag, (2, 2)),
                                                   np.linalg.inv(s_fly.optics_fix.mag))
    o_ = np.argsort(s_st.parts["celUid"].to_numpy())
    o2 = np.argsort(s_fly.parts["celUid"].to_numpy())
    # the defocus in the corrected frame either way: the same astigmatism (the mean defocus refined apart: the even
    # phase, see above)
    ast = lambda c: c[:, 0] - c[:, 1]
    assert np.allclose(ast(s_st.ctf[o_]), ast(s_fly.ctf[o2]), atol=3.0)
    assert np.allclose(s_st.ctf[o_, 2], s_fly.ctf[o2, 2], atol=0.05)
    data = []
    for src in (s_st, s_fly):
        clf = Classifier2D(src, Params(max_res_a=2 * APIX, diameter_a=60.0), devices=(gpu.default(),),
                           log=lambda *a: None)
        clf._wait_loaded(clf.N)
        d = clf.data
        data.append((torch.view_as_complex(d.float()) if clf.half else d).cpu())
    a, b = data[0][torch.as_tensor(o_)], data[1][torch.as_tensor(o2)]
    rel = float((a - b).abs().pow(2).sum() / a.abs().pow(2).sum())
    assert rel < 1e-6, rel


def test_even_aberrations_improve_the_reconstruction(sim, two):
    """Reconstruct at the true poses from each CtfRefine: the map against the truth beyond 5 A is better on the fly
    (its CTF carries the spherical aberration error and tetrafoil)."""
    from celeris import jobs
    from celeris.abinitio import fsc_maps
    from celeris.maputil import read_mrc
    prj, rj = sim["prj"], sim["rj"]
    out, band = {}, {}
    for j in two:
        r = jobs.new_job(prj, "Reconstruct", {"particles": j.id, "poses": rj.id},
                         dict(mask="none", sharpen=False, diameter_a=60.0), label=f"agent_rec_{j.id}")
        jobs.registry()["Reconstruct"].run(prj, r)
        m, _ = read_mrc(prj.job(r.id).find("map_nomask.mrc"))
        f = fsc_maps(torch.as_tensor(m), sim["vol"]).numpy()
        k5, k35, k3 = (int(round(B * APIX / r)) for r in (5.0, 3.5, RES))
        out[j.id], band[j.id] = float(np.mean(f[k5:k3 + 1])), float(np.mean(f[k35:k3 + 1]))
    st, fly = two
    print(f"\n[on the fly] map vs truth, mean FSC 5-3 A: stacks {out[st.id]:.4f}, on the fly {out[fly.id]:.4f}; "
          f"3.5-3 A: {band[st.id]:.4f}, {band[fly.id]:.4f}")
    assert out[fly.id] > out[st.id] and band[fly.id] > band[st.id] + 0.002, (out, band)


def test_second_ctfrefine_composes(sim, two):
    """A CtfRefine on top of each kind (fitted on its corrected images): little magnification left on the fly - its
    CTF's k^4 terms are the detector's (Optics.ctf_mag) - while a corrected-stack chain finds a residual anisotropy
    (its CTF's spherical aberration term stays at the corrected frequency: the second fit makes up for it). The
    particles the on-the-fly one hands on carry both corrections composed."""
    from celeris import polish as po
    from celeris import ctfrefine as cr
    from celeris.export import job_source
    prj = sim["prj"]
    res = {}
    for base in two:
        kind = prj.summary_of(base)["optics"]["images"]
        j2 = cr.ctf_refine_job(prj, sim["rj"], cr.CtfRefineSettings(**RULE, fit_spherical=True, fit_astig4=True, fit_tetrafoil=True, range_a=300.0, optics_particles=N,
                                                                     optics_images=kind, optics_min_gain_pct=0.0),
                               label="agent_second_" + kind)
        prj.update_params(j2, particles=base.id)        # (refined against the same "refinement")
        cr.run_ctf_refine(prj, j2, log=lambda *a: None)
        res[kind] = (prj.job(j2.id), np.asarray(prj.summary_of(j2)["optics"]["mag"]))
    _, fly = two
    j2, M2 = res["on_the_fly"]
    aniso = lambda M: float(np.abs(np.asarray(M) / math.sqrt(abs(np.linalg.det(M))) - np.eye(2)).max())
    print(f"\n[on the fly] second CtfRefine: residual anisotropy {aniso(M2):.5f} on the fly, "
          f"{aniso(res['stacks'][1]):.5f} on corrected stacks")
    assert aniso(M2) < 5e-4 and aniso(M2) < aniso(res["stacks"][1]), (M2, res["stacks"][1])
    assert [c.name for c, _ in po.pending_optics(prj, j2)] == [fly.name, j2.name]
    src = job_source(j2.path)
    assert np.allclose(src.optics_fix.mag, M2 @ np.asarray(prj.summary_of(fly)["optics"]["mag"]), atol=1e-6)
    ev = po.chain_even(prj, j2)                                               # the whole even phase: the last fit's
    assert ev is not None and abs(ev[0][0] - sim["truth"].even[3] * (ev[1] / sim["truth"].s_max) ** 4) < 0.25, ev


class _J:
    def __init__(self, id, type, params, optics=None):
        self.id, self.type, self.params, self.name, self.optics = id, type, params, f"{id:03d}_{type}", optics


class _P:
    def __init__(self, jobs):
        self.jobs = {j.id: j for j in jobs}

    def job(self, ref):
        return self.jobs[int(ref)]

    def summary_of(self, j):
        return {"optics": j.optics} if j.optics is not None else {}


def test_ctfrefine_directly_on_a_ctfrefine(sim, two):
    """A CtfRefine as the input: its corrected images at the refinement behind it (the same as naming the refinement
    and pointing particles at it, test_second_ctfrefine_composes); every aberration in the report, even with fit_even
    off, then measured and not applied; little beam tilt left."""
    from celeris import ctfrefine as cr
    prj = sim["prj"]
    _, fly = two
    j = cr.ctf_refine_job(prj, fly, cr.CtfRefineSettings(**RULE, range_a=300.0, optics_particles=N), label="agent_direct")
    assert (j.params["refine"], j.params["particles"], j.params["input_job"]) == (sim["rj"].id, fly.id, fly.id)
    cr.run_ctf_refine(prj, j, log=lambda *a: None)
    o = prj.summary_of(j)["optics"]
    r = o["aberrations"]
    assert not r["applied"]["even"] and r["spherical"]["cs_error_mm"] is not None and r["tetrafoil"]["rad"] is not None
    assert max(abs(r["groups"][0]["tilt_x_mrad"]), abs(r["groups"][0]["tilt_y_mrad"])) < 0.1
    assert prj.job(j.id).find("aberrations.png") and prj.job(j.id).find("aberrations.plot.json")


def test_second_pass_on_a_reconstruct_of_the_first(sim, two):
    """The second pass for odd aberrations (opt-in, docs/wiki/ctfrefine.md): a Reconstruct of a CtfRefine's particles
    at the refinement's poses (their images corrected as they are read), then a CtfRefine of that Reconstruct - its
    half maps are the reference, its particles the first CtfRefine's: the second fit is on top of the first, and the
    particles it hands on carry both corrections composed."""
    from celeris import ctfrefine as cr
    from celeris import jobs
    from celeris import polish as po
    from celeris.export import job_source
    prj, rj = sim["prj"], sim["rj"]
    _, fly = two
    r = jobs.new_job(prj, "Reconstruct", {"particles": fly.id, "poses": rj.id},
                     dict(mask="auto", sharpen=False, diameter_a=60.0), label="agent_rec_pass1")
    jobs.registry()["Reconstruct"].run(prj, r)
    j2 = cr.ctf_refine_job(prj, prj.job(r.id), cr.CtfRefineSettings(**RULE, range_a=300.0, optics_particles=N,
                                                                     optics_min_gain_pct=0.0), label="agent_pass2")
    assert j2.params["refine"] == r.id and j2.params["particles"] == fly.id
    cr.run_ctf_refine(prj, j2, log=lambda *a: None)
    o2 = prj.summary_of(j2)["optics"]
    assert [c.name for c, _ in po.pending_optics(prj, j2)] == [fly.name, prj.job(j2.id).name]
    M = np.asarray(o2["mag"]) @ np.asarray(prj.summary_of(fly)["optics"]["mag"])
    assert np.allclose(job_source(prj.job(j2.id).path).optics_fix.mag, M, atol=1e-6)
    # (the first pass's reference was the true map here: little beam tilt is left for the second)
    assert max(abs(o2["aberrations"]["groups"][0]["tilt_x_mrad"]), abs(o2["aberrations"]["groups"][0]["tilt_y_mrad"])) < 0.15


def test_chains_of_either_kind():
    from celeris import polish as po
    f = _truth()
    fly = dict(f.to_json(), corrected=True, images="on_the_fly", even_applied=True)
    stk = dict(f.to_json(), corrected=True, images="stacks", even_applied=False)
    old = dict(f.to_json(), corrected=True)                                   # made before the setting existed
    off = dict(f.to_json(), corrected=False, images="none", even_applied=False)
    jobs = [_J(1, "Extract", {}), _J(2, "CtfRefine", {"particles": 1}, fly), _J(3, "CtfRefine", {"particles": 2}, off),
            _J(4, "CtfRefine", {"particles": 3}, fly), _J(5, "Polish", {"particles": 4}),
            _J(6, "CtfRefine", {"particles": 5}, stk), _J(7, "CtfRefine", {"particles": 6}, fly),
            _J(8, "CtfRefine", {"particles": 1}, old), _J(9, "CtfRefine", {"particles": 8}, fly)]
    p = _P(jobs)
    pend = lambda j: [c.name for c, _ in po.pending_optics(p, p.job(j))]
    chain = lambda j: [c.name for c, _ in po.optics_chain(p, p.job(j))]
    assert pend(1) == [] and pend(2) == ["002_CtfRefine"] and pend(3) == ["002_CtfRefine"]
    assert pend(4) == ["002_CtfRefine", "004_CtfRefine"]
    assert pend(5) == [] and pend(6) == []                       # Polish sums / corrected stacks carry what is above
    assert pend(7) == ["007_CtfRefine"]
    assert pend(8) == [] and pend(9) == ["009_CtfRefine"]       # an older corrected CtfRefine wrote its stacks
    assert chain(5) == ["002_CtfRefine", "004_CtfRefine"]        # Polish models frames with either kind
    assert chain(7) == ["002_CtfRefine", "004_CtfRefine", "006_CtfRefine", "007_CtfRefine"]
    assert po.chain_even(p, p.job(1)) is None and po.chain_even(p, p.job(8)) is None
    assert po.chain_even(p, p.job(3)) is not None and po.chain_even(p, p.job(6)) is not None    # through Polish



@pytest.mark.parametrize("kind", ["on_the_fly", "stacks"])
def test_reset_measures_the_whole_aberration_again(sim, two, kind):
    """A CtfRefine with reset_tilt / reset_mag on either kind of first job (fit_tilt and fit_mag off): its images are
    read without the first job's beam tilt and magnification (on the fly: those terms masked; on corrected stacks:
    taken out again, polish._undo), so its measured beam tilt and anisotropy are the truth's again (a second round
    without the reset finds ~0), and the jobs downstream get neither."""
    from celeris import ctfrefine as cr
    from celeris import polish as po
    prj = sim["prj"]
    base = dict(zip(("stacks", "on_the_fly"), two))[kind]
    j = cr.ctf_refine_job(prj, sim["rj"], cr.CtfRefineSettings(**RULE, range_a=300.0, optics_particles=N, fit_tilt=False,
                                                                fit_mag=False, reset_tilt=True, reset_mag=True,
                                                                optics_images="on_the_fly"),
                          label="agent_reset_" + kind)
    prj.update_params(j, particles=base.id)
    cr.run_ctf_refine(prj, j, log=lambda *a: None)
    o = prj.summary_of(j)["optics"]
    assert o["reset"] == ["mag", "tilt"] and o["fitted"] == ["trefoil"], o
    r = o["aberrations"]
    tilt = (r["groups"][0]["tilt_x_mrad"], r["groups"][0]["tilt_y_mrad"])
    print(f"\n[reset on {kind}] measured beam tilt {tilt[0]:+.3f}, {tilt[1]:+.3f} mrad (truth +0.500, -0.300), "
          f"anisotropy {r['magnification']['anisotropy_pct']:.3f} %")
    assert abs(tilt[0] - 0.5) < 0.1 and abs(tilt[1] + 0.3) < 0.1, tilt
    first = prj.summary_of(base)["optics"]["anisotropy_pct"]
    assert abs(r["magnification"]["anisotropy_pct"] - first) < 0.1, (r["magnification"], first)
    po_ = po.particle_optics(prj, prj.job(j.id), sim["uid"])
    net = po_["fit"]
    if kind == "stacks":                             # the stacks carry the first job's correction: with the reader's
        f0 = op.OpticsFit(**{k: v for k, v in prj.summary_of(base)["optics"].items()  # (undo) it nets to none
                             if k in op.OpticsFit.__dataclass_fields__})
        z = np.zeros(len(sim["uid"]), np.int64)
        net = op.compose([f0] + ([net] if net is not None else []), [z, z])[0]
    if net is not None:                              # what the jobs downstream get: no tilt, no magnification
        assert np.allclose(net.mag, np.eye(2), atol=1e-5), net.mag
        sm = net.s_max
        lam, cs = OPTICS.wavelength, OPTICS.cs_mm * 1e7
        coma = 2 * math.pi * cs * lam ** 2 * sm ** 3
        assert max(abs(v) for v in net.odd[0][2:4]) < 0.02 * coma, net.odd
