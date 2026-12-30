# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's local CTF terms (ctflocal.py: settings astigmatism, phase_shift, bfactor) on simulated particles whose
true CTF differs from the one they are read with by a known astigmatism change, phase shift, B-factor and scale per
micrograph (and, in one set, a per-particle astigmatism about the micrograph's):

  - planted per-micrograph terms pass their held-out tests and are recovered into the defocus / phase_shift /
    ctf_bfactor / ctf_scale columns;
  - without planted terms nothing passes and the columns stay as they were;
  - a real per-particle astigmatism passes the pixel-halves test and the per-particle values come closer to the truth
    than the micrograph's; without one, per particle keeps the micrograph's values;
  - the columns reach the CTF the next job reads (export.job_source), the RELION / cryoSPARC exports and an
    ImportParticles of those files.

    pytest -q tests/test_ctf_local.py
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris import optics as op
from celeris.engine import TWO_PI, Optics

sys.path.insert(0, os.path.dirname(__file__))

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX = 160, 1.2           # (a box that holds the CTF-delocalised signal: 48 A particle, 4,000 - 8,000 A, 3 A)
OPTICS = Optics(300.0, 2.7, 0.1)
N_MIC, PER = 30, 64             # (the held-out z is over micrographs: 12 left real terms near the threshold)
N = N_MIC * PER
RES = 3.0
ASTIG_SD = 150.0            # planted change of the astigmatism vector per micrograph (A, each component)
SPREAD_A = 60.0             # the per-particle defocus about the micrograph's (searched by CtfRefine)


def _atoms(n=400, seed=3):
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 20
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 0.8 ** 2))
    return v


def _images(V, A, t, ctfp, dev):
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    out = []
    for i in range(0, len(A), 256):
        j = min(i + 256, len(A))
        chi, env = op.ctf_phase(ctfp[i:j].to(dev), OPTICS, kx, ky, box_a)
        X = env * torch.sin(chi) * V.project(A[i:j].to(dev)).reshape(j - i, -1)
        tt = t[i:j].to(dev)
        out.append(X * torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None])))
    return torch.cat(out)


def _uv(du, dv, ang):
    """Astigmatism vector ((U - V) / 2 cos 2a, (U - V) / 2 sin 2a)."""
    h, a = 0.5 * (np.asarray(du) - np.asarray(dv)), np.radians(ang)
    return np.stack([h * np.cos(2 * a), h * np.sin(2 * a)], -1)


def _simulate(tmp, planted: bool, particle_astig: float = 0.0, seed: int = 4, spread: float = SPREAD_A,
              noise: float = 1.0):
    """A project: an Extract job of N particles on N_MIC micrographs read with the CTF (U, V, angle) = (D + 200,
    D - 200, 30), and a Refine3D with the true poses and the map as both half maps. planted: the images' true CTF has
    per micrograph an astigmatism change, phase shift, B-factor and scale; particle_astig: each particle's own
    astigmatism change about that (sd, A); spread: the per-particle defocus about the micrograph's (sd, A); noise:
    the image noise sd in units of the signal's."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    vol = _atoms(400).to(dev)
    V = ab.Volume(B, dev)
    V.set_real(vol)
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 2 * APIX
    mic = np.arange(N) % N_MIC
    D = rng.uniform(4000, 8000, N_MIC)
    off = rng.normal(0, spread, N) if spread else np.zeros(N)
    given = np.zeros((N, 6))
    given[:, 0], given[:, 1], given[:, 2], given[:, 5] = D[mic] + 200, D[mic] - 200, 30.0, 1.0
    truth = dict(astig=np.zeros((N_MIC, 2)), phase=np.zeros(N_MIC), bfac=np.zeros(N_MIC), scale=np.ones(N_MIC),
                 p_astig=np.zeros((N, 2)))
    if planted:
        truth.update(astig=rng.normal(0, ASTIG_SD, (N_MIC, 2)), phase=rng.uniform(0.15, 0.5, N_MIC),
                     bfac=rng.uniform(0, 60, N_MIC), scale=rng.uniform(0.75, 1.25, N_MIC))
    if particle_astig:
        truth["p_astig"] = rng.normal(0, particle_astig, (N, 2))
    v0 = _uv(given[:, 0], given[:, 1], given[:, 2]) + truth["astig"][mic] + truth["p_astig"]
    m0 = 0.5 * (given[:, 0] + given[:, 1]) + off
    h = np.hypot(v0[:, 0], v0[:, 1])
    ctf_true = given.copy()
    ctf_true[:, 0], ctf_true[:, 1] = m0 + h, m0 - h
    ctf_true[:, 2] = np.degrees(0.5 * np.arctan2(v0[:, 1], v0[:, 0]))
    ctf_true[:, 3] = np.degrees(truth["phase"][mic])
    ctf_true[:, 4] = truth["bfac"][mic]
    ctf_true[:, 5] = truth["scale"][mic]
    X = _images(V, A, t, torch.as_tensor(ctf_true, dtype=torch.float32), dev).reshape(N, B, -1)
    x = torch.fft.irfft2(X, s=(B, B), norm="forward").cpu()
    x = x / float(x.std())
    x = (x + noise * torch.randn(x.shape, generator=g)).numpy()
    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(N_MIC):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none", kv=300.0,
                                                   cs_mm=2.7))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(D[i] + 200, D[i] - 200, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=B, out_apix=APIX, box_a_used=B * APIX, particle_a=60.0,
                                     dark=False), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=B))
    half = (torch.randperm(N, generator=g) % 2).numpy()
    rj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(rj, "particles").write(dict(uid=uid, rot=rr, tilt=tt_, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic + mids[0])
    r = torch.arange(B, dtype=torch.float32) - B // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - 24) / 4).clamp(0, 1)))
    for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                  ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), v.cpu(), APIX)
    prj.set_status(rj, "finished", dict(resolution_a=RES, fsc_solvent=[1.0] * (B // 2 + 1), box=B, apix=APIX))
    return dict(prj=prj, ex=ex, rj=rj, uid=uid, mic=mic, given=given, truth=truth, ctf_true=ctf_true)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    return _simulate(tmp_path_factory.mktemp("local_planted"), True)


@pytest.fixture(scope="module")
def null(tmp_path_factory):
    return _simulate(tmp_path_factory.mktemp("local_null"), False)


def _run(sim, label, **kw):
    from celeris import ctfrefine as cr
    prj = sim["prj"]
    s = cr.CtfRefineSettings(range_a=400.0, step_a=10.0, fit_tilt=False, fit_trefoil=False, fit_mag=False,
                             ewald_check=False, **kw)
    j = cr.ctf_refine_job(prj, sim["rj"], s, label=label)
    cr.run_ctf_refine(prj, j, log=lambda *a: None)
    tab = prj.table(prj.job(j.id), "particles").read()
    o = np.argsort(tab["uid"])
    k = o[np.searchsorted(np.asarray(tab["uid"])[o], sim["uid"])]
    return prj.job(j.id), prj.summary_of(j), {c: np.asarray(v)[k] for c, v in tab.items()}


def _astig_error(sim, t):
    """rms error (A) of the written astigmatism vector against the truth, and of the input's."""
    tru = _uv(sim["ctf_true"][:, 0], sim["ctf_true"][:, 1], sim["ctf_true"][:, 2])
    got = _uv(t["defocus_u"], t["defocus_v"], t["defocus_angle"])
    inp = _uv(sim["given"][:, 0], sim["given"][:, 1], sim["given"][:, 2])
    return float(np.sqrt(np.mean((got - tru) ** 2))), float(np.sqrt(np.mean((inp - tru) ** 2)))


def test_micrograph_terms_recovered(planted):
    j, s, t = _run(planted, "agent_local_all", astigmatism="micrograph", phase_shift="micrograph",
                   bfactor="micrograph")
    rep = s["ctf_local"]
    fam = rep["families"]
    e_ast, e_in = _astig_error(planted, t)
    mic, tr = planted["mic"], planted["truth"]
    ph_err = np.degrees(np.sqrt(np.mean((np.radians(t["phase_shift"]) - tr["phase"][mic]) ** 2)))
    bt = tr["bfac"] - np.median(tr["bfac"])
    b_err = float(np.sqrt(np.mean((t["ctf_bfactor"] - bt[mic]) ** 2)))
    st = tr["scale"] / np.median(tr["scale"])
    s_err = float(np.sqrt(np.mean((t["ctf_scale"] / st[mic] - 1) ** 2)))
    print(f"\n[local] z astigmatism {fam['astigmatism']['z']}, phase {fam['phase_shift']['z']}, B "
          f"{fam['bfactor']['z']}, scale {rep['scale']['z']}; astigmatism rms error {e_in:.0f} -> {e_ast:.0f} A, "
          f"phase {ph_err:.2f} deg, B {b_err:.1f} A^2, scale {s_err * 100:.1f} %")
    assert all(fam[f]["applied"] and fam[f]["z"] >= 3 for f in fam) and rep["scale"]["applied"]
    assert e_ast < 0.25 * e_in, (e_ast, e_in)
    assert ph_err < 2.0 and b_err < 8.0 and s_err < 0.06
    assert s["ctf_local_applied"] and os.path.exists(j.find("ctf_local.png"))
    # the CTF the next job reads: the written columns
    from celeris.jobs import particle_source
    src = particle_source(planted["prj"], j)
    su = src.parts["celUid"].to_numpy(np.int64)
    o = np.argsort(planted["uid"])
    k = o[np.searchsorted(planted["uid"][o], su)]
    assert np.allclose(src.ctf[:, 3], t["phase_shift"][k], atol=1e-3)
    assert np.allclose(src.ctf[:, 4], t["ctf_bfactor"][k], atol=1e-3)
    assert np.allclose(src.ctf[:, 5], t["ctf_scale"][k], atol=1e-5)
    planted["job"] = j


def test_nothing_planted_nothing_applied(null):
    j, s, t = _run(null, "agent_local_null", astigmatism="particle", phase_shift="micrograph", bfactor="micrograph")
    rep = s["ctf_local"]
    print(f"\n[local] null: z " + ", ".join(f"{f} {r['z']}" for f, r in rep["families"].items())
          + f", scale {rep['scale']['z']}")
    assert not any(r["applied"] for r in rep["families"].values())
    assert rep["applied_terms"] == [] and "phase_shift" not in t and "ctf_bfactor" not in t
    # (the scale may be real here: the loader normalises each image on its background ring, which holds more of the
    # delocalised signal at a larger defocus - a few % lower at 8,000 than at 4,000 A)
    assert "ctf_scale" not in t or np.abs(t["ctf_scale"] - 1).max() < 0.06
    tru = _uv(null["given"][:, 0], null["given"][:, 1], null["given"][:, 2])
    assert np.allclose(_uv(t["defocus_u"], t["defocus_v"], t["defocus_angle"]), tru, atol=0.5)


def test_particle_astigmatism(tmp_path_factory):
    sim = _simulate(tmp_path_factory.mktemp("local_particle"), True, particle_astig=120.0, seed=7)
    _, s_m, t_m = _run(sim, "agent_local_mic", astigmatism="micrograph")
    _, s_p, t_p = _run(sim, "agent_local_part", astigmatism="particle")
    e_m, e_in = _astig_error(sim, t_m)
    e_p, _ = _astig_error(sim, t_p)
    pr = s_p["ctf_local"]["families"]["astigmatism"]["particle"]
    print(f"\n[local] per-particle astigmatism: rms error input {e_in:.0f}, per micrograph {e_m:.0f}, per particle "
          f"{e_p:.0f} A; pixel-halves z {pr['z']}, spread {s_p['ctf_local'].get('particle_spread')}")
    assert pr["applied"] and e_p < e_m < e_in


def test_columns_carried_and_exported(planted, tmp_path):
    """The planted job's columns: RELION star (rlnPhaseShift / rlnCtfBfactor / rlnCtfScalefactor) and cryoSPARC .cs
    (ctf/phase_shift_rad, ctf/bfactor, ctf/scale) read back by the sources, then imported by ImportParticles as
    columns its own particles carry."""
    from celeris import export as ex_
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.project import Project
    from celeris.sources import CryosparcSource
    from celeris.star import read_star
    j = planted.get("job")
    if j is None:
        pytest.skip("test_micrograph_terms_recovered did not run")
    prj = planted["prj"]
    want = prj.particles(j).set_index("uid")
    star = ex_.export(prj, j, "relion")
    b = read_star(star)["particles"]
    for col, name in (("rlnPhaseShift", "phase_shift"), ("rlnCtfBfactor", "ctf_bfactor"),
                      ("rlnCtfScalefactor", "ctf_scale")):
        assert np.allclose(np.sort(b[col].to_numpy(float)), np.sort(want[name].to_numpy()), atol=1e-3), col
    cs_path = ex_.export(prj, j, "cryosparc")
    cs = np.load(cs_path)
    src = CryosparcSource(cs_path)
    assert np.allclose(src.ctf[:, 4], cs["ctf/bfactor"]) and np.allclose(src.ctf[:, 5], cs["ctf/scale"])
    assert np.allclose(np.sort(cs["ctf/bfactor"]), np.sort(want["ctf_bfactor"].to_numpy()), atol=1e-3)
    assert np.allclose(np.sort(cs["ctf/scale"]), np.sort(want["ctf_scale"].to_numpy()), atol=1e-5)
    prj2 = Project(str(tmp_path / "prj2"))
    ij = import_job(prj2, ImportParticlesSettings(path=star, particle_a=50, sym="C1"))
    run_import(prj2, ij, log=lambda *a: None)
    p2 = prj2.particles(prj2.job(prj2.job(ij.id).params["particles"]))
    for name in ("phase_shift", "ctf_bfactor", "ctf_scale"):
        assert np.allclose(np.sort(p2[name].to_numpy()), np.sort(want[name].to_numpy()), atol=1e-3), name


def test_no_particle_spread_keeps_the_micrographs(planted):
    """Per particle on a set whose astigmatism changes per micrograph only: the pixel-halves test does not pass and
    every particle keeps its micrograph's value."""
    _, s, t = _run(planted, "agent_local_part_null", astigmatism="particle")
    fam = s["ctf_local"]["families"]["astigmatism"]
    print(f"\n[local] per particle without a spread: micrograph z {fam['z']}, pixel-halves z {fam['particle']['z']}")
    assert fam["applied"] and not fam["particle"]["applied"]
    v = _uv(t["defocus_u"], t["defocus_v"], t["defocus_angle"])
    for m in range(N_MIC):
        k = planted["mic"] == m
        assert np.allclose(v[k], v[k][0], atol=0.5)


def _verdict_run(tmp_path_factory, name, spread):
    """CtfRefine defaults (shrink on) on particles with a per-particle defocus spread (sd, A; 0 = none) about the
    micrograph's, noise 10 x the signal: the judge's numbers, the raw offsets' true error and the written defocus's."""
    from celeris import ctflandscape as cl
    sim = _simulate(tmp_path_factory.mktemp(name), False, seed=1, spread=spread, noise=10.0)
    j, s, t = _run(sim, name)
    d = cl.load(j)
    true_m = 0.5 * (sim["ctf_true"][:, 0] + sim["ctf_true"][:, 1])
    mic = 0.5 * (sim["given"][:, 0] + sim["given"][:, 1])
    o = np.argsort(d["uid"])
    raw = mic + d["delta"][o[np.searchsorted(d["uid"][o], sim["uid"])]]
    got = 0.5 * (t["defocus_u"] + t["defocus_v"])
    rms = lambda v: float(np.sqrt(np.mean((v - true_m) ** 2)))           # noqa: E731
    lj = cl.judge(d)
    print(f"\n[ctf] spread {spread:g} A: split_r {lj['split_r']}, tau {lj.get('tau_a')}, noise {lj.get('noise_median_a')} "
          f"A; rms vs truth raw {rms(raw):.1f}, written {rms(got):.1f}, micrograph {rms(mic):.1f} A")
    return lj, rms(raw), rms(got), rms(mic)


def test_defocus_verdict_without_a_particle_spread(tmp_path_factory):
    """No per-particle defocus at all: the two band halves' offsets do not agree (split_r ~0, verdict "noise"), the
    calibrated noise is the offsets' true error, and the written defocus stays near the micrographs' values. With
    random pixel halves the halves share the image window's correlated noise: split_r 0.69,
    "measured", noise 15 A against a true 36 A, written defocus 30 A rms off where the micrographs' were exact."""
    lj, raw, got, _ = _verdict_run(tmp_path_factory, "agent_nospread", 0.0)
    assert abs(lj["split_r"]) < 0.1 and "noise" in lj["verdict"], lj
    assert 0.7 * raw < lj["noise_median_a"] < 1.4 * raw, (lj, raw)
    assert got < 0.4 * raw


def test_defocus_verdict_with_a_particle_spread(tmp_path_factory):
    """A real 60 A per-particle spread at the same noise: the halves agree and the written defocus is closer to the
    truth than the micrographs' values."""
    lj, raw, got, mic = _verdict_run(tmp_path_factory, "agent_spread", 60.0)
    assert lj["split_r"] > 0.2 and "measured" in lj["verdict"], lj
    assert got < 0.85 * mic



def _fit_everything(sim, label):
    from celeris import ctfrefine as cr
    from celeris import jobpresets as jp
    pre = next(p for p in jp.BUILTIN if p["type"] == "CtfRefine" and p["name"] == "Fit every measured term")
    prj = sim["prj"]
    s = cr.CtfRefineSettings(**{**pre["values"], "range_a": 400.0, "step_a": 10.0})
    j = cr.ctf_refine_job(prj, sim["rj"], s, label=label)
    cr.run_ctf_refine(prj, j, log=lambda *a: None)
    sm = prj.summary_of(j)
    tab = prj.table(prj.job(j.id), "particles").read()
    o = np.argsort(tab["uid"])
    k = o[np.searchsorted(np.asarray(tab["uid"])[o], sim["uid"])]
    t = {c: np.asarray(v)[k] for c, v in tab.items()}
    fam = sm["ctf_local"]["families"]
    print(f"\n[fit everything {label}] families {({f: (round(v['z'], 1), v['applied']) for f, v in fam.items()})}, "
          f"optics held-out z {sm.get('optics_heldout_z')}, corrected {sm['optics']['corrected']}, even applied "
          f"{sm['optics'].get('even_applied')}, why {sm['optics'].get('apply_why')}")
    assert prj.job(j.id).status == "finished" and sm["optics"]["apply_rule"] == "heldout"
    return sm, t, fam


def test_fit_everything_preset(planted):
    """The built-in CtfRefine preset 'Fit every measured term' (was 'Fit everything') runs as one job: the planted
    micrograph astigmatism and B-factor are found and applied (the B-factor fit is a default); the
    per-particle astigmatism and the phase shift are not in it."""
    sm, t, fam = _fit_everything(planted, "agent_fit_everything")
    e_ast, e_in = _astig_error(planted, t)
    assert fam["astigmatism"]["applied"] and fam["bfactor"]["applied"] and "phase_shift" not in fam
    assert e_ast < 0.25 * e_in, (e_ast, e_in)


def test_fit_everything_preset_nothing_planted(null):
    """... and on particles with nothing to find, every fit stays reported only."""
    sm, t, fam = _fit_everything(null, "agent_fit_everything_null")
    assert not any(v["applied"] for v in fam.values())
    assert not sm["optics"]["corrected"] and not sm["optics"].get("even_applied")
