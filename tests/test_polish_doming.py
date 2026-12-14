# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Polish's per-frame defocus (framedefocus.py, Polish defocus_frames), on synthetic particles whose frames carry a known
defocus change over the movie (runs on the CPU): the curves equal the likelihood they tabulate; a known dome (the
micrograph moving along the beam and tilting over the movie) comes back within a stated error, per half set; without a
dome no surface is kept and every offset is zero; a particle's own change is found when it is there; the frame
correction is 1 where the frame's defocus is the particle's.

    CELERIS_DEVICE=cpu pytest -q tests/test_polish_doming.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import framedefocus as fd
from celeris import gpu
from celeris.engine import Optics, ctf_2d, freqs

BOX, APIX, RES = 64, 1.0, 3.0
BOX_A = BOX * APIX
SHAPE = (4000, 4000)
OPT = Optics(300.0, 2.7, 0.1)


def _grid(dev, box_a=BOX_A, res=RES):
    fy, fx = freqs(BOX, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None] ** 2)
    band = (kr >= 1) & (kr <= box_a / res)
    herm = torch.where(fx[None, :].expand_as(kr) > 0, 2.0, 1.0)
    return fy, fx, band, herm


def dome(xy, n, centre=120.0, tilt=(60.0, -40.0), bow=0.0):
    """dz (N, n) Å: the micrograph's centre moving `centre` Å from the first frame to the last (+ = more underfocus),
    the plane tilting by `tilt` Å across a half width (u, v), and a bow (u^2 + v^2) growing alike; time-centred."""
    L = max(SHAPE) / 2
    u, v = (xy[:, 0] - SHAPE[1] / 2) / L, (xy[:, 1] - SHAPE[0] / 2) / L
    t = np.arange(n) / (n - 1)
    amp = centre + tilt[0] * u + tilt[1] * v + bow * (u * u + v * v)
    dz = amp[:, None] * t[None]
    return dz - dz.mean(1, keepdims=True)


def no_dome(xy, n, **k):
    return np.zeros((len(xy), n))


def _data(dz_of, N=300, n=10, noise=6.0, seed=0, own=None, box_a=BOX_A, res=RES, **kw):
    """Frame spectra X_bn = C(defocus_b + dz_bn) Pr_b + noise (white within the band), Pr random, defocus 0.8 - 1.4 um,
    positions uniform; returns the curves, the true dz (N, n) and what the correction needs."""
    dev = torch.device(gpu.default())
    g = torch.Generator(device="cpu").manual_seed(seed)
    rng = np.random.default_rng(seed)
    fy, fx, band, herm = _grid(dev, box_a, res)
    xy = rng.uniform(0, SHAPE[0], (N, 2))
    half = np.arange(N) % 2
    dz = dz_of(xy, n, **kw)
    if own is not None:                                     # each particle's own drift too (Å first to last frame)
        t = np.arange(n) / (n - 1)
        e = rng.normal(0, own, N)[:, None] * t[None]
        dz = dz + e - e.mean(1, keepdims=True)
    rows = torch.zeros((N, 6))
    df = torch.as_tensor(rng.uniform(8000, 14000, N), dtype=torch.float32)
    rows[:, 0], rows[:, 1], rows[:, 2] = df + 150, df - 150, torch.as_tensor(rng.uniform(0, 180, N), dtype=torch.float32)
    rows[:, 5] = 1.0
    Pr = (torch.randn((N, BOX, BOX // 2 + 1), generator=g) + 1j * torch.randn((N, BOX, BOX // 2 + 1), generator=g))
    Pr = Pr.to(dev) * band
    rn = rows[:, None].repeat(1, n, 1)
    rn[..., 0] += torch.as_tensor(dz, dtype=torch.float32)
    rn[..., 1] += torch.as_tensor(dz, dtype=torch.float32)
    C = ctf_2d(rn.reshape(-1, 6).to(dev), OPT, fy, fx, box_a).reshape(N, n, BOX, BOX // 2 + 1)
    X = C * Pr[:, None] + noise * (torch.randn(C.shape, generator=g) + 1j * torch.randn(C.shape, generator=g)).to(dev) * band
    a = torch.ones((n, BOX, BOX // 2 + 1), device=dev)
    wl = (a / (2 * noise * noise)) * herm[None]                      # a / sigma2 x hw (sigma2 of each part: 1/2 of |n|^2)
    d = np.zeros((N, n, 2), np.float32)
    batches = [(np.arange(i, min(N, i + 32)), X[i:i + 32], Pr[i:i + 32]) for i in range(0, N, 32)]
    cfn = lambda p, ky, kx: ctf_2d(p, OPT, ky * box_a, kx * box_a, box_a)          # noqa: E731
    cv = fd.build_curves(batches, d, lambda j: rows[j], cfn, wl, a, band, BOX, box_a, res, xy, SHAPE, half, 400.0,
                         OPT.wavelength, lo_res_a=6.0, dev=dev)
    return cv, dz, dict(X=X, Pr=Pr, rows=rows, wl=wl, a=a, band=band, fy=fy, fx=fx, box_a=box_a, res=res)


@pytest.mark.parametrize("apix,res", [(APIX, RES), (0.75, 2.0), (0.6, 1.5)], ids=["3A", "2A", "1.5A"])
def test_curves_are_the_likelihood(apix, res):
    """Cubic reads of the curves against the likelihood computed directly at random offsets: within 0.5 % of the curves'
    range (grid step 1/16 of the CTF's period at the band's edge, at most 25 Å: the step is coarsest at the highest
    resolution, 25 Å at 2 Å and 300 kV)."""
    cv, _, x = _data(no_dome, N=12, n=4, noise=2.0, box_a=BOX * apix, res=res)
    dev = cv.cross.device
    rng = np.random.default_rng(3)
    z = torch.as_tensor(rng.uniform(-350, 350, (12, 4)), dtype=torch.float32, device=dev)
    rn = x["rows"][:, None].repeat(1, 4, 1).to(dev)
    rn[..., 0] += z
    rn[..., 1] += z
    C = ctf_2d(rn.reshape(-1, 6), OPT, x["fy"], x["fx"], x["box_a"]).reshape(12, 4, BOX, BOX // 2 + 1)
    cross = ((x["X"] * x["Pr"].conj()[:, None]).real * C * x["wl"][None] * x["band"]).sum((2, 3))
    power = ((x["Pr"].abs() ** 2)[:, None] * C * C * x["wl"][None] * x["a"][None] * x["band"]).sum((2, 3))
    exact = 1.3 * cross - 0.5 * 1.3 ** 2 * power
    got = cv.ll(z, 1.3)
    spread = float((1.3 * cv.cross - 0.5 * 1.3 ** 2 * cv.power).amax(2).mean()
                   - (1.3 * cv.cross - 0.5 * 1.3 ** 2 * cv.power).amin(2).mean())
    assert float((exact - got).abs().max()) < 0.005 * spread, (float((exact - got).abs().max()), spread)


def test_known_dome_recovered_per_half():
    """300 particles, 10 frames, a dome of 120 Å over the movie at the centre, tilting by 60 / 40 Å across a half
    width: each half set's surface back within 12 Å rms of the truth (true rms ~45 Å), the change at the centre within
    15 Å; a surface of degree >= 1 kept."""
    cv, dz, _ = _data(dome, N=300, n=10, noise=6.0)
    res, got = fd.fit_domes(cv, per_half=True, seed=0, mode="plane", degree=2, knots=3, sigma_a=200.0)
    for h, r in res.items():
        assert r["degree"] >= 1, r["gains"]
        k = np.flatnonzero(cv.half == h)
        err = np.sqrt(((got[k] - dz[k]) ** 2).mean())
        assert err < 12.0, (h, err, np.sqrt((dz[k] ** 2).mean()), r["gains"])
    rows = fd.micrograph_numbers(res, got, cv.xy, SHAPE, cv.n)
    for e in rows.values():
        assert abs(e["centre_change_a"] - 120.0) < 15.0, e
    assert np.sqrt((dz ** 2).mean()) > 30


def test_no_dome_stays_zero():
    """Frames all at the particle's defocus: no surface and no particle term is kept; every offset is 0."""
    for seed in (0, 1, 2):
        cv, _, _ = _data(no_dome, N=300, n=10, noise=6.0, seed=seed)
        res, got = fd.fit_domes(cv, per_half=True, seed=seed, mode="particle", degree=2, knots=3)
        assert not np.any(got), ({h: r["gains"] for h, r in res.items()}, np.abs(got).max())
        assert all(r["theta"] is None and not r["particle"] for r in res.values()), \
            {h: (r["gains"], r["particle_gain"]) for h, r in res.items()}


def test_dome_gains_beat_noise():
    """A real dome's left-out gain is far above what pure noise frames give (thousands of nats vs a few)."""
    cv, _, _ = _data(dome, N=300, n=10, noise=6.0, seed=4)
    real, _ = fd.fit_domes(cv, per_half=True, seed=4)
    cv0, _, _ = _data(no_dome, N=300, n=10, noise=6.0, seed=4)
    null, _ = fd.fit_domes(cv0, per_half=True, seed=4)
    g_real = sum(r["heldout_gain"] for r in real.values())
    g_null = sum(r["heldout_gain"] for r in null.values())
    assert g_real > 100 and g_null < 0.05 * g_real, (g_real, g_null)


def test_half_dome_ignores_the_other_half():
    """Per half: half 0's surface is the same to the last bit whatever half 1's frames hold."""
    cv, _, _ = _data(dome, N=200, n=8, noise=6.0, seed=5)
    r0 = fd.fit_domes(cv, per_half=True, seed=0)[0][0]
    other = torch.as_tensor(cv.half == 1, device=cv.cross.device)
    c2 = cv.cross.clone()
    c2[other] = torch.flip(c2[other], (2,)) * 0.3
    cv2 = fd.DefocusCurves(c2, cv.power, cv.g, cv.xy, cv.shape, cv.half, cv.cross_lo, cv.power_lo)
    q0 = fd.fit_domes(cv2, per_half=True, seed=0)[0][0]
    assert r0["degree"] == q0["degree"] and r0["T"] == q0["T"]
    assert np.array_equal(r0["theta"], q0["theta"])


def test_particle_terms_found_when_there():
    """Each particle's own change (sd 150 Å first to last frame) on top of no dome: the particle term is kept (left-out
    frames gain) and lowers the error against the truth below half of the truth's rms."""
    cv, dz, _ = _data(no_dome, N=200, n=12, noise=3.0, seed=6, own=150.0)
    res, got = fd.fit_domes(cv, per_half=True, seed=0, mode="particle", sigma_particle_a=100.0)
    assert all(r["particle"] for r in res.values()), {h: r["particle_gain"] for h, r in res.items()}
    assert np.sqrt(((got - dz) ** 2).mean()) < 0.5 * np.sqrt((dz ** 2).mean())


def test_time_centring():
    """Every value the surface and the particle term make has weighted mean 0 over the frames."""
    w = np.random.default_rng(0).uniform(0.5, 1.5, 9)
    w /= w.sum()
    for T in (2, 3, 4):
        assert np.allclose(w @ fd.time_basis(9, T, w), 0, atol=1e-12)
    assert np.allclose(w @ fd.particle_basis(9, w), 0, atol=1e-12)


def test_correction():
    """r = 1 where every frame has the particle's CTF; a frame of the opposite sign is turned; the corrected frames'
    signal is the particle's CTF where the frames' C^2 is not small against beta."""
    C = torch.linspace(-1, 1, 101)[None]                        # (B 1, k)
    rho = torch.full((4, 101), 0.25)
    r = fd.correction(C, C[:, None].repeat(1, 4, 1), rho)
    assert float((r - 1).abs().max()) < 1e-6
    Cn = torch.stack([C[0], -C[0], C[0], C[0]])[None]
    r = fd.correction(C, Cn, rho)
    assert float(r[0, 1][C[0].abs() > 0.8].max()) < -0.85          # (-0.64 + 0.05) / (0.64 + 0.05)
    sig = (rho[None] * r * Cn).sum(1)                       # (frames of equal information)
    big = (Cn * Cn).mean(1)[0] > 0.3
    assert torch.allclose(sig[0][big], C[0][big], atol=0.15 * float(C.abs().max()))


# ------------------------------------------------------------------------------------------------ run_polish end to end
NY, N_FR, N_MOV, PER_MOV, DF0 = 512, 8, 3, 40, 1500.0


def _volume(box):
    """A blob map (box^3) of Gaussians 1.2 - 2.5 px wide: projections with detail to ~3 Å at 1 Å/px."""
    rng = np.random.default_rng(1)
    g = np.arange(box) - box // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    v = np.zeros((box,) * 3, np.float32)
    for c, s in zip(rng.uniform(-14, 14, (24, 3)), rng.uniform(1.2, 2.5, 24)):
        v += np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    return torch.as_tensor(v)


def _half_maps(project, rj, bi, apix, max_res, dev, cls=0, pad=2, scale_box=None):
    from celeris import polish as po
    from celeris.abinitio import Volume
    out = []
    for _ in (0, 1):
        vol = Volume(bi, dev, pad=pad)
        vol.set_real(_volume(bi))
        out.append(po._BandVolume(vol, bi, scale_box))
    return out


def _project(root, dome_a):
    """Movies whose particles' frames carry their CTF at defocus + dz(x, y, frame): a dome of dome_a Å at the centre from
    the first frame to the last, tilting by 0.5 dome_a across a half width (0: none); returns (project, Polish job,
    particles, true dz (N, n))."""
    import json
    import mrcfile
    from celeris import polish as po
    from celeris.abinitio import euler_to_matrix
    from celeris.jobspec import params_of
    from celeris.project import Project
    rng = np.random.default_rng(0)
    n = N_MOV * PER_MOV
    rot, tilt, psi = rng.uniform(-180, 180, n), np.degrees(np.arccos(rng.uniform(-1, 1, n))), rng.uniform(-180, 180, n)
    A = euler_to_matrix(torch.as_tensor(rot), torch.as_tensor(tilt), torch.as_tensor(psi)).float()
    vols = _half_maps(None, None, BOX, APIX, RES, "cpu")
    P0 = vols[0].project(A)                                                    # (n, BOX, BOX // 2 + 1), centre BOX // 2
    fy, fx = freqs(BOX, "cpu")
    ctf = torch.zeros((n, 6))
    df = rng.uniform(DF0 - 300, DF0 + 300, n)
    ctf[:, 0], ctf[:, 1] = torch.as_tensor(df + 40, dtype=torch.float32), torch.as_tensor(df - 40, dtype=torch.float32)
    ctf[:, 2], ctf[:, 5] = 30.0, 1.0
    h = BOX // 2
    centre = rng.uniform(BOX * APIX, (NY - BOX) * APIX, (n, 2))
    shape = (NY, NY)
    L = NY / 2
    u, v = (centre[:, 0] / APIX - NY / 2) / L, (centre[:, 1] / APIX - NY / 2) / L
    t = np.arange(N_FR) / (N_FR - 1)
    dz = (dome_a * (1 + 0.5 * u - 0.3 * v))[:, None] * t[None]
    dz = dz - dz.mean(1, keepdims=True)
    drift = rng.normal(0, 0.5, (n, 2))
    shifts = np.stack([np.linspace(0, 6, N_FR), np.linspace(0, -4, N_FR)], 1)
    movie = np.repeat(np.arange(N_MOV), PER_MOV)
    rn = ctf[:, None].repeat(1, N_FR, 1)
    rn[..., 0] += torch.as_tensor(dz, dtype=torch.float32)
    rn[..., 1] += torch.as_tensor(dz, dtype=torch.float32)
    C = ctf_2d(rn.reshape(-1, 6), OPT, fy, fx, BOX_A).reshape(n, N_FR, BOX, BOX // 2 + 1)
    img = torch.fft.irfft2(P0[:, None] * C, s=(BOX, BOX), norm="forward").numpy()
    img /= img[:, :, :, :].std((1, 2, 3), keepdims=True)
    paths = []
    root.mkdir(parents=True, exist_ok=True)
    for m in range(N_MOV):
        fr = np.full((N_FR, NY, NY), 20.0)
        for i in range(N_FR):
            ti = i / (N_FR - 1) - 0.5
            for k in np.flatnonzero(movie == m):
                x, y = np.round((centre[k] - shifts[i] + drift[k] * ti) / APIX).astype(int)
                fr[i, y - h:y + h, x - h:x + h] -= 3.0 * img[k, i]
        f = str(root / f"mov{m}.mrc")
        with mrcfile.new(f, overwrite=True) as mf:
            mf.set_data(np.random.default_rng(10 + m).poisson(fr.clip(0.5)).astype(np.uint8))
        paths.append(f)
    prj = Project(str(root / "prj"))
    imp = prj.import_movies(paths)
    ids = prj.movies(imp)["id"].astype(int).tolist()
    mc = prj.new_job("MotionCtf", dict(apix=APIX, dose_total=40.0, bin=1.0, patches=0), [imp])
    for mid in ids:
        with open(mc.per_movie("Stats", prj.movie(mid), ".json"), "w", encoding="utf-8") as f:
            json.dump(dict(shifts=shifts.tolist(), local=None), f)
    rj = prj.new_job("Refine3D", {}, [])
    prj.set_status(rj, "finished", dict(resolution_a=RES))
    s = po.PolishSettings(stats_movies=3, min_resolution_a=0, batch=8, warp=True, warp_max_grid=2, warp_knots=2)
    pj = prj.new_job("Polish", dict(params_of(s), refine=rj.id, micrographs=mc.id, particles=rj.id, box=BOX,
                                    out_apix=APIX, box_a_used=BOX_A, particle_a=40.0, dark=True), [rj])
    P = dict(particles_job="stand-in", uid=np.arange(1000, 1000 + n, dtype=np.int64),
             movie=np.asarray(ids, np.int64)[movie], centre=centre, pick=centre.copy(), A=A, half=np.arange(n) % 2,
             ctf=ctf, optics=OPT, per_particle_ctf=False, optics_fit=None, pose=(rot, tilt, psi), xy_ex=centre.copy())
    return prj, pj, P, dz


def _run(tmp_path, monkeypatch, name, dome_a, **settings):
    from celeris import polish as po
    prj, pj, P, dz = _project(tmp_path / name, dome_a)
    prj.update_params(pj, **settings)
    monkeypatch.setattr(po, "_particles", lambda project, job, log=None: {k: (v.clone() if torch.is_tensor(v) else v)
                                                                          for k, v in P.items()})
    monkeypatch.setattr(po, "_half_maps", _half_maps)
    monkeypatch.setattr(po, "tracks_figure", lambda *a, **k: None)
    summ = po.run_polish(prj, pj, log=lambda *a: None)
    t = prj.table(prj.job(pj.id), "particles").read()
    o = np.argsort(t["uid"])
    cols = {k: np.asarray(t[k])[o] for k in t if k in ("uid", "defocus_change_a", "defocus_frames_rms_a",
                                                                "track_rms_a", "x_a", "y_a")}
    parts = prj.particles(prj.job(pj.id))
    from celeris import particlestore
    im = particlestore.read_rows(parts["stack"].to_numpy(), parts["slice"].to_numpy(), where=prj.abs)
    imgs = {int(u): im[i] for i, u in enumerate(parts["uid"])}
    return summ, cols, np.stack([imgs[u] for u in cols["uid"]]), dz


@pytest.mark.skipif(gpu.available(), reason="CPU test (CELERIS_DEVICE=cpu): bit-for-bit comparison of two runs")
def test_run_polish_without_dome_equals_off(tmp_path, monkeypatch):
    """Frames at the particles' own defocus: defocus_frames plane keeps no surface on any micrograph, every particle's
    change is 0 and the polished particles are those of defocus_frames off, bit for bit (warp and one joint round)."""
    k = dict(joint_rounds=1)
    s0, c0, im0, _ = _run(tmp_path, monkeypatch, "off", 0.0, **k)
    s1, c1, im1, _ = _run(tmp_path, monkeypatch, "on", 0.0, defocus_frames="plane", **k)
    df = s1["defocus_frames"]
    assert df["models"] == {"none": 2 * N_MOV}, df
    assert np.all(c1["defocus_change_a"] == 0) and "defocus_change_a" not in c0
    assert np.array_equal(im0, im1)
    for key in ("x_a", "y_a", "track_rms_a"):
        assert np.array_equal(c0[key], c1[key]), key


def test_run_polish_on_a_coarse_refinement(tmp_path, monkeypatch):
    """No resolution limit by default: a refinement at 35 Å (no shell between 1/30 Å and max_res for the frame-weight
    fit) still polishes, the fit taking the lowest shells up to max_res."""
    summ, cols, im, _ = _run(tmp_path, monkeypatch, "coarse", 0.0, max_res_a=35.0, warp=False)
    assert len(cols["uid"]) > 0 and np.isfinite(im).all()
    assert np.isfinite(cols["track_rms_a"]).all()


def test_run_polish_recovers_a_dome(tmp_path, monkeypatch):
    """A dome of 300 Å at the centre (first to last frame), tilting across the micrograph: per half set a surface is kept
    on every micrograph, the particles' change over the movie comes back within 40 Å rms (true rms ~ 320 Å) and the
    change at the centre within 40 Å."""
    s1, c1, _, dz = _run(tmp_path, monkeypatch, "dome", 300.0, defocus_frames="plane")
    df = s1["defocus_frames"]
    assert df["with_surface"] == 2 * N_MOV, df
    true = dz[:, -1] - dz[:, 0]
    err = np.sqrt(((c1["defocus_change_a"] - true) ** 2).mean())
    assert err < 40.0, (err, np.sqrt((true ** 2).mean()), df)           # (22 Å as written)
    assert abs(df["centre_change_a"]["median"] - 300.0) < 40.0, df      # (285 Å)


def test_settings_version_and_check():
    """Version-1 Polish settings read as defocus_frames off; the option needs the warp and a known mode."""
    from celeris.polish import PolishSettings, _check_defocus_frames
    old = PolishSettings.migrate({"warp": True}, 1)
    assert old.get("defocus_frames", "off") == "off"
    s = PolishSettings(defocus_frames="plane")
    with pytest.raises(ValueError):
        _check_defocus_frames(s)                       # warp off, motion tracks
    s = PolishSettings(defocus_frames="plane", warp=True)
    _check_defocus_frames(s)
    with pytest.raises(ValueError):
        _check_defocus_frames(PolishSettings(defocus_frames="dome", warp=True))


def test_correction_sharpens_the_sum():
    """Spectra with a dome of 300 Å over the movie (tilting across the micrograph): the frames summed after the fitted
    correction correlate better with the particle's own signal C(defocus) Pr than the plain sum, in the top band
    (3.5 - 3 Å) and below it, and about as well as with the true offsets (6 - 4 Å: 0.475 plain, 0.514 fitted, 0.515 true;
    3.5 - 3 Å: 0.419, 0.509, 0.509)."""
    from celeris.framedefocus import correction
    cv, dz, x = _data(dome, N=300, n=10, noise=4.0, seed=5, centre=300.0, tilt=(150.0, -100.0))
    _, got = fd.fit_domes(cv, per_half=True, seed=5, mode="plane", degree=2, knots=3)
    dev = x["X"].device
    rows = x["rows"].to(dev)
    C0 = ctf_2d(rows, OPT, x["fy"], x["fx"], BOX_A)
    truth = C0 * x["Pr"]
    rho = torch.full((10, BOX, BOX // 2 + 1), 0.1, device=dev)
    kr = torch.sqrt(x["fy"][:, None] ** 2 + x["fx"][None] ** 2) / BOX_A

    def summed(z):
        rn = rows[:, None].repeat(1, 10, 1)
        zz = torch.as_tensor(z, dtype=torch.float32, device=dev)
        rn[..., 0] += zz
        rn[..., 1] += zz
        Cn = ctf_2d(rn.reshape(-1, 6), OPT, x["fy"], x["fx"], BOX_A).reshape(300, 10, BOX, BOX // 2 + 1)
        return (x["X"] * correction(C0, Cn, rho)).sum(1)

    def cc(S, lo, hi):
        m = (kr >= 1 / lo) & (kr <= 1 / hi) & x["band"]
        return float((S * truth.conj()).real[:, m].sum() / torch.sqrt((S.abs() ** 2)[:, m].sum()
                                                                      * (truth.abs() ** 2)[:, m].sum()))
    plain, fit, true = x["X"].sum(1), summed(got), summed(dz)
    for lo, hi in ((6.0, 4.0), (3.5, 3.0)):
        c0, c1, c2 = cc(plain, lo, hi), cc(fit, lo, hi), cc(true, lo, hi)
        assert c1 > c0 + 0.01 and c2 >= c1 - 0.01, (lo, hi, c0, c1, c2)
    assert float((summed(np.zeros_like(dz)) - plain).abs().max()) < 1e-4 * float(plain.abs().max())   # (r = 1)


@pytest.mark.skipif(gpu.available(), reason="the fake devices stand in on the CPU (CELERIS_DEVICE=cpu)")
def test_run_polish_dome_on_two_devices(tmp_path, monkeypatch):
    """defocus_frames plane with the movies shared by two devices (CELERIS_FAKE_DEVICES=2): the same surfaces, changes
    and polished particles as on one device."""
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "2")
    s1, c1, im1, _ = _run(tmp_path, monkeypatch, "one", 300.0, defocus_frames="plane", gpus="auto")
    s2, c2, im2, _ = _run(tmp_path, monkeypatch, "two", 300.0, defocus_frames="plane", gpus="all")
    assert s2.get("gpus") == 2 and "gpus" not in s1
    assert s1["defocus_frames"]["models"] == s2["defocus_frames"]["models"], (s1["defocus_frames"], s2["defocus_frames"])
    assert np.allclose(c1["defocus_change_a"], c2["defocus_change_a"], atol=1e-3)
    assert np.abs(im1 - im2).max() < 1e-3 * np.abs(im1).max()
