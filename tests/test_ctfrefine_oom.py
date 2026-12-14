# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's batches when the GPU runs short: an out-of-memory error inside a batch halves the batch and runs the same
rows again (optics.batched), in the optics fit (optics.Particles: noise weights, scores, odd / even / magnification
stages, the held-out test) and in CtfRefine's own loops (noise spectrum, defocus search, local CTF terms). Every
result is a sum or a per-particle value, so a run that had to halve its batches gives what a run that never did gives,
to float rounding. An out-of-memory error is forced (monkeypatch) for any projection of more than LIMIT particles.

A box-570 Ewald-sphere CtfRefine beside 10 GB of spectra and 1.5x-padded half maps on a 24 GB card failed in fit_even
with 256 particles a batch; the batches are now sized from engine.gpu_free (optics.batch_rows) and this back-off is the
safety net when that estimate is short.

    CELERIS_DEVICE=cpu pytest -q tests/test_ctfrefine_oom.py
"""
import math
import os

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import optics as op
from celeris.engine import TWO_PI, Optics

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX, N = 48, 1.2, 480
OPTICS = Optics(80.0, 0.01, 0.1)
DEFOCUS = (1500.0, 2000.0, 2500.0, 3000.0)
RES = 3.0
LIMIT = 10                          # projections of more particles than this "run out of memory"


def _atoms(n=150, seed=3):
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 10
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 0.8 ** 2))
    return v


def _poses(n, g):
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360,
                           torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360)
    return A, (torch.rand(n, 2, generator=g) - 0.5) * 2 * APIX


def _images(V, A, t, ctfp, sign, dev, odd=None):
    """Clean spectra (n, B, B//2+1) on the Ewald sphere (sign; 0: flat)."""
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    zeta = OPTICS.wavelength * (fy[:, None] ** 2 + fx[None, :] ** 2) / (2.0 * box_a)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    out = []
    for i in range(0, len(A), 128):
        j = min(i + 128, len(A))
        AA = A[i:j].to(dev)
        chi, env = op.ctf_phase(ctfp[i:j].to(dev), OPTICS, kx, ky, box_a)
        pp = V.project(AA, kz=sign * zeta).reshape(j - i, -1)
        pm = V.project(AA, kz=-sign * zeta).reshape(j - i, -1)
        X = env * (torch.sin(chi) * 0.5 * (pp + pm) - 1j * torch.cos(chi) * 0.5 * (pp - pm))
        tt = t[i:j].to(dev)
        X = X * torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None]))
        out.append(X if odd is None else X * odd)
    return torch.cat(out).reshape(len(A), B, B // 2 + 1)


def _force_oom(monkeypatch, cls, attr):
    """cls.attr(self, A, ...) raises gpu.OutOfMemoryError for more than LIMIT orientations; returns the call log."""
    orig = getattr(cls, attr)
    seen = []

    def project(self, A, *a, **k):
        seen.append(len(A))
        if len(A) > LIMIT:
            raise gpu.OutOfMemoryError("forced by the test")
        return orig(self, A, *a, **k)
    monkeypatch.setattr(cls, attr, project)
    return seen


def test_batched_halves_and_runs_the_same_rows_again():
    vals = torch.arange(1000, dtype=torch.float64)
    tot, lines = [], []

    def work(i, j):
        if j - i > 37:
            raise gpu.OutOfMemoryError("forced")
        return float(vals[i:j].sum())
    rows = op.batched(1000, 256, work, tot.append, log=lines.append, what=" (test)")
    assert rows == 32 and sum(tot) == float(vals.sum())
    assert len(lines) == 3 and "out of GPU memory at 256 particles a batch (test): 128" in lines[0]
    with pytest.raises(gpu.OutOfMemoryError):           # one row that does not fit: the error itself
        op.batched(10, 4, lambda i, j: (_ for _ in ()).throw(gpu.OutOfMemoryError("x")))


def test_batch_rows_bounds():
    assert op.batch_rows(torch.device("cpu"), 1e12, 256) == 256       # off the GPU: the batch given
    assert op.row_bytes(570, 112_000, True, "mag") > op.row_bytes(570, 112_000, False, "score")


@pytest.fixture(scope="module")
def parts():
    dev = gpu.default()
    g = torch.Generator().manual_seed(2)
    n = 300
    V = ab.Volume(B, dev)
    V.set_real(_atoms().to(dev))
    A, t = _poses(n, g)
    df = torch.tensor(DEFOCUS)[torch.arange(n) % len(DEFOCUS)]
    ctfp = torch.stack([df + 100, df - 100, torch.full((n,), 30.0), torch.zeros(n), torch.zeros(n), torch.ones(n)], 1)
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= box_a / 20) & (kr <= box_a / RES)
    clean = _images(V, A, t, ctfp, 1.0, dev)
    sig = float(clean.abs().pow(2).mean().sqrt())
    data = clean + 0.5 * sig * torch.complex(torch.randn(clean.shape, generator=g),
                                             torch.randn(clean.shape, generator=g)).to(dev)

    def make(batch):
        return op.Particles(lambda r: data[r.to(dev)], A, t, torch.arange(n) % 2, ctfp,
                            torch.arange(n) % 2, [V, V], band, box_a, OPTICS, batch=batch, ewald=1.0)
    return make


def _fit(d):
    lines = []
    fit = op.refine_optics(d, ("odd", "even", "mag", "odd"), log=lines.append)
    held = op.heldout_gain(d, ("odd", "mag"), log=lambda *a: None)
    return fit, held, lines


def test_optics_fit_backs_off_to_the_same_result(parts, monkeypatch):
    ref, held0, _ = _fit(parts(64))
    seen = _force_oom(monkeypatch, ab.Volume, "project")
    d = parts(64)
    fit, held, lines = _fit(d)
    assert max(seen) > LIMIT and any("out of GPU memory" in ln for ln in lines)
    assert all(k <= 2 * LIMIT for k in d._rows.values()) and set(d._rows) >= {"score", "odd", "even", "mag"}
    for a, b in ((ref.odd, fit.odd), (ref.even, fit.even), (ref.mag, fit.mag)):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-3, atol=1e-5)
    for k in ref.score:
        assert fit.score[k] == pytest.approx(ref.score[k], rel=1e-5)
    assert held["gain_pct"] == pytest.approx(held0["gain_pct"], rel=1e-3, abs=1e-5)


# ------------------------------------------------------------------------------------- CtfRefine end to end
@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("ctfoom")
    g = torch.Generator().manual_seed(4)
    vol = _atoms().to(dev)
    V = ab.Volume(B, dev)
    V.set_real(vol)
    A, t = _poses(N, g)
    mic = torch.arange(N) % len(DEFOCUS)
    off = torch.randn(N, generator=g) * 120.0
    ctfp = torch.zeros(N, 6)
    base = torch.tensor(DEFOCUS)[mic]
    ctfp[:, 0], ctfp[:, 1], ctfp[:, 2] = base + 150 + off, base - 150 + off, 30.0
    ctfp[:, 5] = 1.0
    x = torch.fft.irfft2(_images(V, A, t, ctfp, 1.0, dev), s=(B, B), norm="forward").cpu()
    x = x / float(x.std())
    x = (x + 1.0 * torch.randn(x.shape, generator=g)).numpy()
    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none", kv=80.0,
                                                   cs_mm=0.01))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i] + 150, DEFOCUS[i] - 150, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=B, out_apix=APIX, box_a_used=B * APIX, particle_a=30.0,
                                     dark=False), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 20), 300.0 + 200.0 * (k // 20)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=B))
    half = (torch.randperm(N, generator=g) % 2).numpy()
    rj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1", ewald="+1"), [ex], "truth")
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(rj, "particles").write(dict(uid=uid, rot=rr, tilt=tt_, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    r = torch.arange(B, dtype=torch.float32) - B // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - 14) / 4).clamp(0, 1)))
    for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                  ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), v.cpu(), APIX)
    prj.set_status(rj, "finished", dict(resolution_a=RES, fsc_solvent=[1.0] * (B // 2 + 1), box=B, apix=APIX))
    return dict(prj=prj, rj=rj, uid=uid)


def _run(sim, label):
    from celeris import ctfrefine as cr
    prj = sim["prj"]
    j = cr.ctf_refine_job(prj, sim["rj"], cr.CtfRefineSettings(
        range_a=500.0, step_a=10.0, batch=64, ewald="+1", ewald_check=False, fit_tilt=True, fit_trefoil=False,
        fit_mag=True, fit_spherical=False, fit_astig4=False, fit_tetrafoil=False, astigmatism="micrograph",
        optics_particles=N), label=label)
    lines = []
    cr.run_ctf_refine(prj, j, log=lines.append)
    tab = prj.table(prj.job(j.id), "particles").read()
    o = np.argsort(tab["uid"])
    k = o[np.searchsorted(np.asarray(tab["uid"])[o], sim["uid"])]
    cols = {c: np.asarray(tab[c], np.float64)[k] for c in ("ctf_delta_a", "defocus_u", "defocus_v")}
    return prj.summary_of(j), cols, lines


def test_ctfrefine_backs_off_to_the_same_result(sim, monkeypatch):
    from celeris import polish
    s0, c0, _ = _run(sim, "agent_plain")
    seen = _force_oom(monkeypatch, polish._BandVolume, "project")
    s1, c1, lines = _run(sim, "agent_forced")
    assert max(seen) > LIMIT
    for what in ("noise spectrum", "defocus search", "local CTF terms", "stage of the optics fit"):
        assert any("out of GPU memory" in ln and what in ln for ln in lines), what
    for c in c0:
        np.testing.assert_allclose(c1[c], c0[c], rtol=1e-4, atol=0.05, err_msg=c)
    o0, o1 = s0.get("optics") or {}, s1.get("optics") or {}
    assert "odd" in o0 and "mag" in o0 and "beam_tilt_mrad" in o0
    for k in ("odd", "mag", "beam_tilt_mrad", "anisotropy_pct"):
        np.testing.assert_allclose(np.asarray(o1[k], float), np.asarray(o0[k], float), rtol=1e-3, atol=1e-5, err_msg=k)
    assert s1["cc_gain_mean"] == pytest.approx(s0["cc_gain_mean"], rel=1e-4, abs=1e-7)


def test_backproject_steps_from_little_free_memory(monkeypatch):
    """reconstruct.backproject takes fewer images a step when the GPU is nearly full (abinitio._free read without
    releasing the cache): the accumulators are the same sums."""
    from types import SimpleNamespace
    from celeris.reconstruct import backproject
    b, n = 24, 100
    g = torch.Generator().manual_seed(5)
    X = torch.complex(torch.randn(n, b, b // 2 + 1, generator=g), torch.randn(n, b, b // 2 + 1, generator=g))
    A, t = _poses(n, g)
    cp = torch.stack([torch.full((n,), 1500.0), torch.full((n,), 1400.0), torch.full((n,), 20.0), torch.zeros(n),
                      torch.zeros(n), torch.ones(n)], 1)
    clf = SimpleNamespace(dev=gpu.default(), box_a=b * APIX, bmax=b, ctf_p=cp, optics=OPTICS,
                          _fetch=lambda idx, dv, bb: X[idx].to(dv), p=SimpleNamespace(diameter_a=20.0))
    half, idx = torch.arange(n) % 2, torch.arange(n)
    ref = [v.acc.clone() for v in backproject(clf, idx, A, t, half, b=b, pad=2)]
    asked = []

    def little(dev, release=True):
        asked.append(release)
        return 1.0
    monkeypatch.setattr(ab, "_free", little)
    got = [v.acc.clone() for v in backproject(clf, idx, A, t, half, b=b, pad=2)]
    assert asked and not any(asked)                     # read without releasing the cache
    for r, g_ in zip(ref, got):
        torch.testing.assert_close(g_, r, rtol=1e-5, atol=1e-5 * float(r.abs().max()))


def test_write_corrected_backs_off_to_the_same_images(sim, monkeypatch):
    """CtfRefine's corrected stacks (optics_images stacks): the batches of _write_corrected halved on an out-of-memory
    error write the same images."""
    from celeris import ctfrefine as cr
    from celeris import particlestore
    prj, rj = sim["prj"], sim["rj"]
    ex = prj.job(int(rj.params["particles"]))
    tab = prj.table(ex, "particles").read()
    fit = op.OpticsFit(mag=[[1.003, 0.001], [-0.0005, 0.998]], odd=[[0.0, 0.0, 0.5, -0.3, 0.2, 0.1]],
                       even=[0.0] * 8, s_max=1 / RES)
    group = np.zeros(len(tab["uid"]), np.int64)
    real_write = particlestore.write_stack

    def run(label):
        written = {}

        def rec(path, imgs, *a, **k):
            written[os.path.basename(path)] = np.array(imgs, np.float32, copy=True)
            return real_write(path, imgs, *a, **k)
        monkeypatch.setattr(particlestore, "write_stack", rec)
        j = prj.new_job("CtfRefine", dict(ex.params, particles=ex.id, refine=rj.id), [rj], label)
        lines = []
        sl = cr._write_corrected(prj, j, ex, tab, fit, group, lines.append, batch=64)
        return written, sl, lines
    ref, sl0, _ = run("agent_wc_plain")
    seen = []
    orig = op.correct_images

    def limited(img, *a, **k):
        seen.append(len(img))
        if len(img) > LIMIT:
            raise gpu.OutOfMemoryError("forced by the test")
        return orig(img, *a, **k)
    monkeypatch.setattr(op, "correct_images", limited)
    got, sl1, lines = run("agent_wc_forced")
    assert max(seen) > LIMIT and any("out of GPU memory" in ln and "corrected images" in ln for ln in lines)
    assert (sl0 == sl1).all() and sorted(ref) == sorted(got) and ref
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-5, atol=1e-5 * float(np.abs(ref[k]).max()), err_msg=k)
