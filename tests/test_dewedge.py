# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Missing-wedge correction (dewedge.py, TomoDewedge; CPU, ~2 min): the measured mask from the tilts' beam directions is
the analytic wedge; a turned cube's spectrum lies in the turned mask; the wedge update keeps the measured components;
on a phantom with a known truth, a +-60 deg wedge and independent noise in two halves, the network fills the wedge
(correlation with the truth inside the missing cone well above the raw tomogram's ~0) and denoises the measured region;
the job runs end to end on a small project whose half tomograms come from the even / odd tilts (TomoReconstruct
half_split tilts), the tomogram page finds its filled tomograms, MembraneSegment takes it, and no particle or picking
job does.

    CELERIS_DEVICE=cpu pytest -q tests/test_dewedge.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import denoise as dn
from celeris import dewedge as dw

CPU = torch.device("cpu")
TILTS = np.arange(-60, 61, 3.0)


def _normals(tilts=TILTS):
    th = np.radians(tilts)
    return np.c_[np.sin(th), np.zeros_like(th), np.cos(th)]


def test_measured_mask_is_the_wedge_about_y():
    shape = (32, 32, 32)
    M = dw.measured_mask(shape, _normals()).numpy()
    kz, ky, kx = np.meshgrid(np.fft.fftfreq(32), np.fft.fftfreq(32), np.fft.rfftfreq(32), indexing="ij")
    ang = np.degrees(np.arctan2(np.abs(kz), np.abs(kx)))            # the direction's angle from x in the xz plane
    r = np.sqrt(kx ** 2 + kz ** 2)
    clear = (np.abs(ang - 60) > 4) & (r > 0.1)
    want = ang <= 60
    assert (M[clear] == want[clear]).mean() > 0.995
    assert M[0, 0, 0] and M[0, 5, 0]                                 # k = 0 and the tilt axis (ky) are measured
    assert 0.25 < 1 - M[r > 0.1].mean() < 0.4                         # 1/3 of the xz plane's directions are missing


@pytest.mark.parametrize("p", [24, 56])
def test_turned_cube_spectrum_lies_in_the_turned_mask_and_identity_is_the_crop(p):
    """p 56: ceil(p sqrt 3) + 2 is odd - the block is cut one voxel larger so that the unturned cube lands on whole
    voxels (an odd block sampled an even cube half-way between voxels: a 2 x 2 x 2 average, a low-pass)."""
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    L = dw.cut_size(p)
    assert (L - p) % 2 == 0 and L >= p * dw.TURN_MARGIN
    n = torch.as_tensor(_normals(), dtype=torch.float32)
    M = dw.measured_mask((L,) * 3, _normals())
    big = torch.fft.irfftn(torch.fft.rfftn(torch.randn(L, L, L)) * M, s=(L,) * 3)
    big = torch.fft.irfftn(torch.fft.rfftn(big) * torch.exp(-((dw._kvec((L,) * 3, CPU) ** 2).sum(-1)) * 40), s=(L,) * 3)
    R = torch.as_tensor(dw.random_rotations(3, rng))
    out = dw.turn_cubes(big[None, None].expand(3, 1, L, L, L).contiguous(), R, p)
    kv = dw._kvec((p,) * 3, CPU)
    MR = dw.turned_masks(kv, n, R, 0.5 / p)
    M0 = dw.measured_mask((p,) * 3, _normals())
    for b in range(3):
        P = torch.fft.rfftn(out[b, 0] - out[b, 0].mean()).abs() ** 2
        inside = float(P[~MR[b]].sum() / P.sum())                    # (the cube's edges and interpolation spread a little)
        assert inside < 0.1 and float(P[~M0].sum() / P.sum()) > 2 * inside      # and the unturned mask does not fit
    raw = torch.randn(L, L, L)                                       # white: a 2 x 2 x 2 average would show
    eye = dw.turn_cubes(raw[None, None], torch.eye(3)[None], p)[0, 0]
    o = (L - p) // 2
    assert torch.allclose(eye, raw[o:o + p, o:o + p, o:o + p], atol=1e-4)


def test_reconstructed_asymmetric_x_tilted_wedge_is_the_mask():
    """The beam directions A[:, 2, :] describe a real reconstruction's wedge, not only the symmetric +-60 about y:
    tilts -30 .. +60, x tilt 12 deg, tilt axis 85 / 20 deg - the power outside the mask is small with the right
    frame and large when it is mirrored."""
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import TiltFilter, project_volume, reconstruct
    rng = np.random.default_rng(0)
    shape = (32, 64, 64)
    vol = rng.normal(size=shape).astype(np.float32)
    tilts = np.arange(-30, 61, 3.0)
    k = torch.sqrt((dw._kvec(shape, CPU) ** 2).sum(-1))
    band = (k > 0.08) & (k < 0.35)
    for xt, psi in ((12.0, 85.0), (12.0, 20.0)):
        A = tilt_matrices(np.full(len(tilts), xt), tilts, np.full(len(tilts), psi))
        ims = project_volume(vol, 10.0, A, np.zeros((len(tilts), 2)), (96, 96))
        rec = reconstruct(list(ims), 10.0, A, np.zeros((len(tilts), 2)), shape, 10.0, filt=TiltFilter(), device="cpu")
        P = torch.fft.rfftn(torch.from_numpy(rec)).abs() ** 2

        def outside(n):
            M = dw.measured_mask(shape, n)
            return float(P[band & ~M].mean() / P[band & M].mean())
        n = A[:, 2, :]
        assert outside(n) < 0.06
        assert outside(n * [-1, 1, 1]) > 0.2 and outside(n * [1, 1, -1]) > 0.2


def test_wedge_update_keeps_the_measured_components():
    shape = (16, 20, 24)
    M = dw.measured_mask(shape, _normals())
    raw, pred = torch.randn(shape), torch.randn(shape)
    f = torch.fft.rfftn(dw.fill_wedge(raw, pred, M))
    assert torch.allclose(f[M], torch.fft.rfftn(raw)[M], atol=1e-3)
    assert torch.allclose(f[~M], torch.fft.rfftn(pred)[~M], atol=1e-3)


def _phantom(shape, rng, n=70):
    z, y, x = np.meshgrid(*[np.arange(s, dtype=np.float32) for s in shape], indexing="ij")
    v = np.zeros(shape, np.float32)
    for _ in range(n):
        c = [rng.uniform(4, s - 4) for s in shape]
        r = rng.uniform(2.5, 5.0)
        d = np.sqrt((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2)
        v += 1.0 / (1 + np.exp(np.clip((d - r) / 0.7, -30, 30)))
    return torch.from_numpy(v)


@pytest.fixture(scope="module")
def phantom_runs():
    """The phantom (known truth, +-60 deg wedge, independent noise in two halves) and two networks trained on it the
    same way, without and with wedge updates."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    shape = (40, 192, 96)
    truth = _phantom(shape, rng, 120)
    M = dw.measured_mask(shape, _normals())
    wedge = lambda v: torch.fft.irfftn(torch.fft.rfftn(v) * M, s=shape)
    h0, h1 = wedge(truth + 0.5 * torch.randn(shape)), wedge(truth + 0.5 * torch.randn(shape))
    e, o, st = dn.normalise_pair(h0, h1)
    runs = {}
    for nu in (0, 3):
        vols = dw.Volumes([(e, o)], [_normals()], CPU, 24, 0.8, 0, True, log=lambda *a: None)
        torch.manual_seed(0)
        net = dn.UNet(3, 8, 2)
        hist = dw.train(net, vols, [M], CPU, 4, 0, steps=STEPS, n_updates=nu, seed=0, log=lambda *a: None)
        runs[nu] = (net, vols, hist)
    return dict(shape=shape, truth=truth, M=M, e=e, o=o, st=st, runs=runs)


STEPS = 300


def _written(net, e, o):
    """What the job writes: each raw half through the network, the two averaged."""
    return 0.5 * (dn.apply_net(net, e, CPU) + dn.apply_net(net, o, CPU))


def _wedge_cc(ph, d):
    t = (ph["truth"] - ph["truth"].mean()) / ph["st"]["sigma_half"]
    k = torch.sqrt((dw._kvec(ph["shape"], CPU) ** 2).sum(-1))
    T, D = (torch.fft.rfftn(a - a.mean()) for a in (t, d))
    out = []
    for lo, hi in ((0.02, 0.1), (0.1, 0.2)):
        m = (k >= lo) & (k < hi) & ~ph["M"]
        out.append(float((D * T.conj()).real[m].sum() / torch.sqrt((D.abs() ** 2)[m].sum() * (T.abs() ** 2)[m].sum())))
    return out


def test_dewedge_fills_the_wedge_of_a_phantom(phantom_runs):
    ph = phantom_runs
    net, vols, hist = ph["runs"][3]
    assert vols.train and vols.val_select and vols.val_report and not vols.internal
    assert all(abs(int(a[2]) - int(b[2])) >= vols.L for _, a in vols.val_select for _, b in vols.val_report)
    assert not vols.shared_cubes                                     # (selection and report blocks share no voxel)
    assert hist["finite"] and len(hist["updates"]) == 3
    e, o, M, shape = ph["e"], ph["o"], ph["M"], ph["shape"]
    d = _written(net, e, o)
    t = (ph["truth"] - ph["truth"].mean()) / ph["st"]["sigma_half"]
    raw = 0.5 * (e + o)
    k = torch.sqrt((dw._kvec(shape, CPU) ** 2).sum(-1))
    T, D, R = (torch.fft.rfftn(a - a.mean()) for a in (t, d, raw))

    def cc(A, m):
        return float((A * T.conj()).real[m].sum() / torch.sqrt((A.abs() ** 2)[m].sum() * (T.abs() ** 2)[m].sum()))
    low, mid = (k >= 0.02) & (k < 0.1), (k >= 0.1) & (k < 0.2)
    assert float((R.abs() ** 2)[low & ~M].mean() / (R.abs() ** 2)[low & M].mean()) < 1e-6    # nothing in the raw wedge
    assert cc(D, low & ~M) > 0.4 and cc(D, mid & ~M) > 0.3          # the network filled it, close to the truth
    assert cc(D, mid & M) > cc(R, mid & M) + 0.03                   # and denoised the measured region
    assert float(((d - t) ** 2).mean()) < 0.9 * float(((raw - t) ** 2).mean())
    held = dw.heldout_scores(net, vols, CPU, 1.0)
    assert held["low"]["wedge"] > 0.1 and not held["internal"]      # held-out cubes: the filled wedge agrees with data
    iso = dw.isotropy(raw, d, _normals(), 1.0, band_a=(50.0, 4.0))
    assert iso["power_ratio_dewedged"] > 0.02 > 100 * iso["power_ratio_raw"]


def test_wedge_updates_do_not_accumulate_and_do_not_hurt_the_output(phantom_runs):
    """The update fills the inputs' wedge from the raw half (the input the training gives at R = I): repeated with a
    fixed network it gives the same input every time (it once fed the previous fill back through the residual network:
    wedge power 0.09 -> 4.6 x the truth's over 9 updates). And the output the job writes, from the raw halves, is no
    worse with updates than without."""
    ph = phantom_runs
    net, vols, _ = ph["runs"][0]
    power = []
    for _ in range(3):
        dw.update_wedges(net, vols, [ph["M"]], CPU)
        F_ = torch.fft.rfftn(vols.inp[0][0].float())
        power.append(float((F_.abs() ** 2)[~ph["M"]].sum()))
    assert power[0] > 0 and abs(power[2] / power[0] - 1) < 1e-3
    without = _wedge_cc(ph, _written(ph["runs"][0][0], ph["e"], ph["o"]))
    with_ = _wedge_cc(ph, _written(ph["runs"][3][0], ph["e"], ph["o"]))
    assert all(b >= a - 0.05 for a, b in zip(without, with_)), (without, with_)


def test_masks_take_the_input_half_and_the_target_half():
    """Each item's M comes from its input half's tilts, M_R from the other half's (limited to the shared band)."""
    th = np.radians(np.arange(-40, 41, 4.0))
    narrow = np.c_[np.sin(th), np.zeros_like(th), np.cos(th)]
    shape = (32, 160, 48)
    vols = dw.Volumes([(torch.randn(shape), torch.randn(shape))], [(narrow, _normals())], CPU, 16, 0.8, 0, True,
                      log=lambda *a: None, kcut=[0.3])
    task = dw.Task(16, CPU)
    eye = torch.eye(3).expand(2, 3, 3)
    M, MR = task.masks(vols, [0, 0], [0, 1], eye)
    Mn, Mw = dw.measured_mask((16,) * 3, narrow, tol=0.5 / 16), dw.measured_mask((16,) * 3, _normals(), tol=0.5 / 16)
    band = task.k <= 0.3
    assert torch.equal(M[0, 0], Mn) and torch.equal(MR[0, 0], Mw & band)       # input half 1, target half 2
    assert torch.equal(M[1, 0], Mw) and torch.equal(MR[1, 0], Mn & band)       # swapped
    assert not torch.equal(Mn, Mw)


def test_reuse_and_band_helpers():
    th50 = np.radians(np.arange(-50, 51, 3.0))
    n50 = np.c_[np.sin(th50), np.zeros_like(th50), np.cos(th50)]
    assert dw.same_wedge(_normals(), _normals()) and not dw.same_wedge(_normals(), n50)
    assert dw.same_wedge(None, n50)                                  # (a network saved before the directions were kept)
    rng = np.random.default_rng(3)
    shape = (32, 64, 64)
    s = torch.from_numpy(rng.normal(size=shape).astype(np.float32))
    k = torch.sqrt((dw._kvec(shape, CPU) ** 2).sum(-1))
    lowpass = lambda v, c: torch.fft.irfftn(torch.fft.rfftn(v) * (k <= c), s=shape)
    e = lowpass(s, 0.15) + lowpass(torch.randn(shape), 0.5) * 0.3   # halves share only below 0.15 cycles / voxel
    o = lowpass(s, 0.15) + lowpass(torch.randn(shape), 0.5) * 0.3
    kc = dw.shared_band(e, o, _normals())
    assert kc is not None and 0.12 <= kc <= 0.17
    j = dw.band_join(e, o, kc)
    J = torch.fft.rfftn(j)
    assert torch.allclose(J[k <= kc], torch.fft.rfftn(e)[k <= kc], atol=1e-2)
    assert torch.allclose(J[k > kc], torch.fft.rfftn(o)[k > kc], atol=1e-2)


def test_time_budget_holds_and_spreads_the_updates():
    """With a time budget the run ends on time and the wedge updates fall at spread-out points of the training time
    (a step count re-estimated from a changing pace once put several updates in a row)."""
    shape = (32, 160, 48)
    e, o = torch.randn(shape), torch.randn(shape)
    M = dw.measured_mask(shape, _normals())
    vols = dw.Volumes([(e, o)], [_normals()], CPU, 16, 0.8, 0, True, log=lambda *a: None)
    hist = dw.train(dn.UNet(3, 4, 1), vols, [M], CPU, 2, 6.0, n_updates=3, log=lambda *a: None)
    assert hist["seconds"] < 6.0 + 4.0
    st = [u["step"] for u in hist["updates"]]
    assert 1 <= len(st) <= 3 and all(b - a > 1 for a, b in zip(st, st[1:]))


# ------------------------------------------------------------------------------------- the job on a small project
@pytest.fixture(scope="module")
def dw_project(tmp_path_factory):
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import project_volume
    from test_tomo_pick_extract import APIX, PSI, write_relion_series
    tmp = tmp_path_factory.mktemp("dewedge")
    rng = np.random.default_rng(2)
    tilts = np.arange(-60, 61, 3.0)
    A = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), PSI))
    vol = _phantom((32, 80, 96), rng, 50).numpy() * 4.0
    ims = project_volume(vol, APIX, A, np.zeros((len(tilts), 2)), (112, 128))
    ims += rng.normal(0, 2.0, ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp / "rel"), "TS_d", ims, tilts, np.zeros((len(tilts), 2)), 25000.0, APIX,
                               (96, 80, 32))
    P = Project(str(tmp / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=320.0,
                                                                         size_a=(960.0, 800.0), half_split="tilts"))
    reg["TomoReconstruct"].run(P, j2)
    return P, P.job(j2.id), reg


def test_tilt_halves_and_the_job(dw_project, monkeypatch):
    from celeris import jobs, tomojobs, tomoview
    from celeris.tomo_io import TiltSeriesSet
    P, j2, reg = dw_project
    t = TiltSeriesSet.load(P, j2).series[0]["tomogram"]
    assert t["half1"] and t["half2"]                                   # halves from the even / odd tilts
    src = dw.Tomograms(P, j2)
    n1, n2 = src.half_normals("TS_d")                                  # each half its own tilts: the second lacks both extremes
    assert len(n1) == 21 and len(n2) == 20 and len(src.normals("TS_d")) == 41
    kc_real = dw.shared_band(*dn.normalise_pair(src.read("TS_d", 1, 10.0)[0], src.read("TS_d", 2, 10.0)[0])[:2],
                             src.half_normals("TS_d"))
    assert kc_real is None or 0 < kc_real < 0.5
    monkeypatch.setattr(dw, "shared_band", lambda *a, **k: 0.2)    # (this small tomogram's halves agree almost to
    j3 = tomojobs.new_job(P, "TomoDewedge", dict(tomograms=j2.id),  # Nyquist: a band is set to test its use)
                          dict(steps=40, patch_px=16, batch=2, width=4, levels=1, n_updates=1, hold_out=False))
    out = reg["TomoDewedge"].run(P, j3)
    j3 = P.job(j3.id)
    assert j3.status == "finished" and out["dewedged"] == 1
    assert os.path.exists(dw.out_path(j3, "TS_d")) and os.path.exists(os.path.join(j3.path, dw.NET_FILE))
    assert out["heldout"]["internal"] and "TS_d" in out["isotropy"] and out["training"]["steps"] == 40
    assert out["kcut_a"]["TS_d"] and any("even / odd tilts" in w for w in out.get("warnings", []))
    # above the band the halves share, the written tomogram is the raw one (no untrained network output)
    (e, a1), (o, _) = src.read("TS_d", 1, a_w := out["apix"]), src.read("TS_d", 2, out["apix"])
    e, o, _ = dn.normalise_pair(e, o, max_side=256)
    import mrcfile
    with mrcfile.open(dw.out_path(j3, "TS_d"), permissive=True) as m:
        wr = torch.from_numpy(np.asarray(m.data, np.float32))
    kc = a1 / out["kcut_a"]["TS_d"]
    k = torch.sqrt((dw._kvec(tuple(wr.shape), CPU) ** 2).sum(-1))
    W, R = torch.fft.rfftn(wr - wr.mean()), torch.fft.rfftn(0.5 * (e + o))
    hi = k > kc * 1.05
    assert float((W * R.conj()).real[hi].sum() / torch.sqrt((W.abs() ** 2)[hi].sum() * (R.abs() ** 2)[hi].sum())) > 0.99
    assert a_w
    assert os.path.exists(j3.find("dewedge_TS_d.png")) and os.path.exists(j3.find("dewedge_training.png"))
    assert dw.latest_for(P, j2).id == j3.id
    tomos = tomoview.tomograms(P, j3)
    assert tomos["TS_d"]["dewedged"] == dw.out_path(j3, "TS_d")
    assert tomoview.tomo_info(P, j3, 0)["dewedged"] is True
    # resumed / run again: its network and tomograms kept, nothing trained
    monkeypatch.setattr(dw, "train", lambda *a, **k: (_ for _ in ()).throw(AssertionError("trained")))
    mt = os.path.getmtime(dw.out_path(j3, "TS_d"))
    assert reg["TomoDewedge"].run(P, j3)["dewedged"] == 1
    assert os.path.getmtime(dw.out_path(j3, "TS_d")) == mt
    # a second job with its network: nothing trained
    j4 = tomojobs.new_job(P, "TomoDewedge", dict(tomograms=j2.id), dict(network=j3.id))
    assert reg["TomoDewedge"].run(P, j4)["model"].startswith("from ")
    # MembraneSegment takes it (and says its wedge membranes are predicted); no particle / picking job does
    jm = tomojobs.new_job(P, "MembraneSegment", dict(tomograms=j3.id), dict(min_area_nm2=100.0))
    sm = reg["MembraneSegment"].run(P, jm)
    assert sm["wedge_filled"] and "prediction" in sm["wedge_note"]
    with pytest.raises(ValueError):                                    # a network from another job: apply all
        tomojobs.new_job(P, "TomoDewedge", dict(tomograms=j2.id), dict(network=j3.id, apply="training"))
    for typ, ins in (("TomoPick", dict(tomograms=j3.id)), ("TomoExtract", dict(picks=j3.id))):
        with pytest.raises(ValueError):
            tomojobs.new_job(P, typ, ins, {})
    from celeris.jobinputs import holds
    assert not holds(P, j3, jobs.registry())
    with pytest.raises(ValueError):
        tomojobs.new_job(P, "TomoDewedge", dict(tomograms=j3.id), {})
    from celeris import scheduler
    assert "TomoDewedge" in scheduler.RESUMABLE and "TomoDewedge" in scheduler.ONE_GPU
