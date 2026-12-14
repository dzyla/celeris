# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Gains by step (gainattr.py): a chain of refinements taken apart at fixed poses.

The bookkeeping on its own (chains, states, jackknife, verdicts, the sentence), then a simulated data set whose errors are
known: images made with a per-particle defocus (micrograph value + a spread the micrographs' CTF does not have) at known
poses; a CtfRefine job that carries the true defocus, refinements at the true poses or at poses moved by a few degrees.
Each gain must land on the step that fixed it: the CTF step gains where only the defocus was wrong, the realignment where
only the poses were, both where both were, and a step that changes almost nothing (defocus moved by ~30 A, poses not
moved) is within noise. A Polish job whose half-2 images are noise leaves the half-1 maps exactly as they were (no image
crosses into the other half), and particles whose half set differs between two states' poses are left out of every
state. Measured: CTF +0.132 +- 0.012, realignment +0.110 +- 0.013 (both errors, 4.55-3.64 A); CTF alone +0.230 +- 0.009.
Needs a GPU or CELERIS_DEVICE=cpu, ~30 s on a CPU.

    pytest -q tests/test_gainattr.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gainattr as ga
from celeris import gpu
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log

BOX, APIX, N = 64, 1.5, 4000
DEFOCUS = tuple(12000.0 + 2000.0 * i for i in range(8))        # 8 micrographs: 8 jackknife groups
SPREAD_A = 700.0                                                # per-particle defocus the micrographs' CTF does not have
POSE_ERR_DEG = 3.0                                              # the poses of a "bad" refinement
JITTER_A = 30.0                                                 # a CtfRefine that changes the right defocus by this
NOISE = 12.0
B_TRUE = 80.0
C0_A = 1.0                                                      # track means an older Polish put into its centres


# ------------------------------------------------------------------------------------------------ the numbers alone
def _state(top, loo, draws=None, mm=None):
    return dict(value=dict(top=top), loo=dict(top=list(loo)), draws=dict(top=list(draws or [])))


def test_jackknife_and_verdicts():
    assert math.isnan(ga.jackknife_se([1.0]))
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert ga.jackknife_se(v) == pytest.approx(math.sqrt(3 / 4 * ((v - v.mean()) ** 2).sum()))
    a = _state(0.40, [0.39, 0.40, 0.41, 0.40])
    b = _state(0.45, [0.44, 0.45, 0.46, 0.45])                  # the same spread, shifted: paired, the noise cancels
    g = ga.step_gain(a, b, "top")
    assert g["gain"] == pytest.approx(0.05) and g["se"] == pytest.approx(0.0, abs=1e-12)
    assert g["verdict"] == "within noise"                       # (no measured noise: never called a gain)
    b2 = _state(0.401, [0.40, 0.392, 0.418, 0.398])
    assert ga.step_gain(a, b2, "top")["verdict"] == "within noise"
    b3 = _state(0.46, [0.455, 0.465, 0.462, 0.458])
    g3 = ga.step_gain(a, b3, "top")
    assert g3["verdict"] == "gain" and g3["z"] > 2
    res = dict(value=dict(res_a=3.0), loo=dict(res_a=[3.0, 3.01, 2.99, 3.0]), draws=dict(res_a=[]))
    res2 = dict(value=dict(res_a=2.8), loo=dict(res_a=[2.8, 2.82, 2.79, 2.81]), draws=dict(res_a=[]))
    assert ga.step_gain(res, res2, "res_a")["verdict"] == "finer"


def test_every_curve_is_the_same_measurement():
    """The job's curves (states, left-out groups, phase-randomisation draws) are compared and averaged, so they must be
    one quantity. abinitio.corrected_masked_fsc's default returns the unmasked FSC instead when the corrected curve
    dips right past the randomisation shell (FSC bridge rule 2), and that decision moves with the draw's seed: for the
    same half maps, mask and shell some seeds came back masked and others unmasked, and the mean over the draws mixed
    them. state_fsc never falls back."""
    import warnings
    n = 96
    g = torch.Generator().manual_seed(1)
    ax = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(ax, ax, ax, indexing="ij")
    vol = torch.zeros(n, n, n)
    for _ in range(400):                                # density all over the box: the mask below cuts through it
        c = (torch.rand(3, generator=g) - 0.5) * 60
        vol += torch.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * 1.2 ** 2))
    r = torch.sqrt(z ** 2 + y ** 2 + x ** 2.0)
    mask = 0.5 * (1 + torch.cos(math.pi * ((r - 12.0) / 4.0).clamp(0, 1)))
    g2 = torch.Generator().manual_seed(102)
    h1, h2 = vol + torch.randn(n, n, n, generator=g2), vol + torch.randn(n, n, n, generator=g2)
    seeds = (0, 1000, 2000, 3000, 4000, 5000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k_r = int(ab.corrected_masked_fsc(h1, h2, mask, parts=True)[4])
        default = [ab.corrected_masked_fsc(h1, h2, mask, seed=sd, k_r=k_r) for sd in seeds]
        ours = [ga.state_fsc(h1, h2, mask, k_r, sd) for sd in seeds]
    kinds = [(ab.fsc_info_of(f) or {}).get("source") == "unmasked" for f in default]
    if len(set(kinds)) < 2:
        pytest.skip("these half maps do not sit at the fallback's margin on this device")
    # the mean FSC over shells 6 - 14 (past the shells the mask correction cannot measure here, FSC_random >= 0.66),
    # as the job's band means: 0.14 unmasked, 0.38 masked for these maps
    band_default = np.stack([f.nan_to_num(0).numpy() for f in default])[:, 6:15].mean(1)
    band_ours = np.stack(ours)[:, 6:15].mean(1)
    assert np.ptp(band_default) > 0.15                  # (two curves, by the seed: what the job averaged before)
    assert np.ptp(band_ours) < 0.06, band_ours          # one curve, the draws' noise only


def test_steps_add_up_and_the_sentence():
    st = [dict(step=None)] + [dict(step=dict(kind=k, label=lab, jobs=[lab])) for k, lab in
                              (("CtfRefine", "CTF refinement (013)"), ("Polish", "polishing (015)"), ("realign", "realignment (016)"))]
    vals = [0.40, 0.43, 0.431, 0.46]
    rng = np.random.default_rng(0)
    common = rng.normal(0, 0.01, 8)                              # what the groups share in every state
    metrics = [_state(v, v + common + rng.normal(0, 0.0005, 8)) for v in vals]
    att = ga.attribution(metrics, st, dict(start=_state(0.41, []), final=_state(0.475, [])))
    assert [round(s["top"]["gain"], 4) for s in att["steps"]] == [0.03, 0.001, 0.029]
    assert sum(s["top"]["gain"] for s in att["steps"]) == pytest.approx(att["total"]["top"]["gain"])
    assert [s["top"]["verdict"] for s in att["steps"]] == ["gain", "within noise", "gain"]
    ch = att["chain"]["top"]
    assert ch["gain"] == pytest.approx(0.065) and ch["residual"] == pytest.approx(0.065 - 0.06)
    w = ga.sentence(att, (3.55, 2.84))["half_maps"]
    assert w.startswith("CTF refinement (013) gained +0.030") and "3.55-2.84 Å" in w
    assert "polishing (015) +0.001" in w and "(within noise)" in w and "realignment (016) +0.029" in w
    assert "Together +0.060" in w and "own half maps gained +0.065" in w


# ------------------------------------------------------------------------------------------------ a simulated chain
def _white_object(b, radius, seed=3):
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return torch.randn(b, b, b, generator=g) * (torch.sqrt(x * x + y * y + z * z) < radius).float()


def _moved(A, deg, seed):
    """Rotations moved by a random rotation of about deg degrees each."""
    g = torch.Generator().manual_seed(seed)
    n = len(A)
    axis = torch.randn(n, 3, generator=g)
    axis = axis / axis.norm(dim=1, keepdim=True)
    ang = torch.deg2rad(torch.tensor(deg)) * (1 + 0.3 * torch.randn(n, generator=g))
    K = torch.zeros(n, 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = axis[:, 2], -axis[:, 1], axis[:, 0]
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return (torch.eye(3)[None] + s * K + (1 - c) * (K @ K)) @ A


def _refine_job(prj, label, params, inputs, uid, movie, A, t, half):
    j = prj.new_job("Refine3D", dict(dict(sym="C1"), **params), inputs, label)
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(j, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                         shift_y_a=t[:, 1].numpy(), half=np.asarray(half, np.uint8),
                                         fit=np.ones(len(uid), np.float32), used=np.ones(len(uid), bool)), movie)
    prj.set_status(j, "finished", dict(resolution_a=5.0, sym="C1"))
    return prj.job(j.id)


def _ctf_job(prj, ex, refine, label, du):
    """A CtfRefine job as an on-the-fly one writes it: the extraction's table with per-particle defocus, its stacks."""
    import time
    keep = {k: ex.params[k] for k in ("micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark")}
    j = prj.new_job("CtfRefine", dict(particles=ex.id, refine=refine.id, **keep), [ex, refine], label)
    tab = prj.table(ex, "particles").read()
    cols = {k: v for k, v in tab.items() if k != "movie"}
    cols.update(defocus_u=du(tab["uid"]), defocus_v=du(tab["uid"]), defocus_angle=np.zeros(len(tab["uid"]), np.float32))
    prj.table(j, "particles").write(cols, tab["movie"])
    with prj._db() as c:
        c.execute("INSERT OR REPLACE INTO chunks SELECT ?, movie_id, table_path, stack_path, n, box, apix, ? FROM "
                  "chunks WHERE job_id=?", (j.id, time.time(), ex.id))
    prj.consolidate(j)
    prj.set_status(j, "finished", dict(particles=len(tab["uid"])))
    return prj.job(j.id)


def _simulate(tmp):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    g = torch.Generator().manual_seed(5)
    truth = _white_object(BOX, 22)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 4.0
    mic = torch.arange(N) % len(DEFOCUS)
    dz = SPREAD_A * torch.randn(N, generator=g)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic] + dz         # the images' true defocus
    ctf_p[:, 5] = 1
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    ph = TWO_PI / box_a
    kr2 = fy[:, None] ** 2 + fx[None, :] ** 2
    env = torch.exp(-B_TRUE * kr2 / box_a ** 2 / 4)
    op = Optics(300.0, 2.7, 0.1)
    xs, xc = [], []
    for i in range(0, N, 256):
        i2 = i + 256
        c = ctf_2d(ctf_p[i:i2].to(dev), op, fy, fx, box_a)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[i:i2, 0, None, None].to(dev) + fy[None, :, None] * t[i:i2, 1, None, None].to(dev)))
        P_ = V.project(A[i:i2].to(dev)) * c * env
        xs.append(torch.fft.irfft2(P_ * e, s=(BOX, BOX), norm="forward").cpu())
        xc.append(torch.fft.irfft2(P_, s=(BOX, BOX), norm="forward").cpu())    # the particle at the box centre
    x = torch.cat(xs)
    sc = float(x.std())
    noise = torch.randn(x.shape, generator=g)
    x = (x / sc + NOISE * noise).numpy()
    x_centred = (torch.cat(xc) / sc + NOISE * noise).numpy()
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
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (12000, 12000),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=box_a, particle_a=70.0, dark=True),
                     [mc], "sim")
    uid = np.zeros(N, np.int64)
    xy = np.zeros((N, 2))
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy[sel] = np.stack([300.0 + 150.0 * (k % 70), 300.0 + 150.0 * (k // 70)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy[sel], x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    movie = mic.numpy() + mids[0]
    half = (torch.randperm(N, generator=g) % 2).numpy().astype(np.uint8)
    true_df = dict(zip(uid.tolist(), ctf_p[:, 0].numpy().tolist()))

    def du(u):
        return np.array([true_df[int(v)] for v in np.asarray(u)], np.float32)

    A_bad = _moved(A, POSE_ERR_DEG, 11)
    R = {}
    # chain "both": bad poses and the micrographs' defocus -> CtfRefine (true defocus) -> refinement at the true poses
    R["bad"] = _refine_job(prj, "bad", dict(particles=ex.id), [ex], uid, movie, A_bad, t, half)
    c_bad = _ctf_job(prj, ex, R["bad"], "ctf_on_bad", du)
    R["both"] = _refine_job(prj, "both", dict(particles=c_bad.id, poses=R["bad"].id), [c_bad, R["bad"]], uid, movie, A, t, half)
    # chain "defocus": true poses throughout; only the CtfRefine changes something
    R["good"] = _refine_job(prj, "good", dict(particles=ex.id), [ex], uid, movie, A, t, half)
    c_good = _ctf_job(prj, ex, R["good"], "ctf_on_good", du)
    R["defocus"] = _refine_job(prj, "defocus", dict(particles=c_good.id, poses=R["good"].id), [c_good, R["good"]], uid, movie, A, t, half)
    # chain "poses": the true defocus throughout (a CtfRefine that changes nothing), bad poses -> true poses
    R["badc"] = _refine_job(prj, "badc", dict(particles=c_good.id, poses=R["good"].id), [c_good, R["good"]], uid, movie, A_bad, t, half)
    jitter = dict(zip(uid.tolist(), np.random.default_rng(4).normal(0, JITTER_A, N).tolist()))

    def du_jitter(u):                                       # a CtfRefine that moved the right defocus by a little
        return du(u) + np.array([jitter[int(v)] for v in np.asarray(u)], np.float32)
    c_noop = _ctf_job(prj, c_good, R["badc"], "ctf_noop", du_jitter)
    R["poses"] = _refine_job(prj, "poses", dict(particles=c_noop.id, poses=R["badc"].id), [c_noop, R["badc"]], uid, movie, A, t, half)
    # halves apart: a "Polish" whose half-2 images are noise; its refinement has 30 particles in the other half
    keep = {k: ex.params[k] for k in ("micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark")}
    pol = prj.new_job("Polish", dict(particles=ex.id, refine=R["good"].id, centres="refined", **keep), [ex, R["good"]],
                      "half2_noise")                    # (centres as recorded: its images are the extraction's)
    x2 = x.copy()
    h2 = half == 1
    x2[h2] = NOISE * np.random.default_rng(9).standard_normal(x2[h2].shape).astype(np.float32)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        prj.add_particles(pol, mid, xy[sel], x2[sel], APIX, columns=dict(score=np.ones(len(sel))), uid=uid[sel])
    prj.consolidate(pol)
    prj.set_status(pol, "finished", dict(particles=N))
    pol = prj.job(pol.id)
    flip = half.copy()
    flip[:30] = 1 - flip[:30]
    R["flip"] = _refine_job(prj, "flip", dict(particles=pol.id, poses=R["good"].id), [pol, R["good"]], uid, movie, A, t, flip)
    # a Polish as made by an earlier version: the particle at the box centre (the refined centre its frames were cut at),
    # the recorded centre that + a track mean c0; its refinement finds the particles at shift 0 from those centres
    old = prj.new_job("Polish", dict(particles=ex.id, refine=R["good"].id, **keep), [ex, R["good"]], "old_centres")
    c0 = np.random.default_rng(13).normal(0, C0_A, (N, 2))
    rec = xy + t.numpy() + c0
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        prj.add_particles(old, mid, rec[sel], x_centred[sel], APIX, columns=dict(score=np.ones(len(sel))), uid=uid[sel])
    prj.consolidate(old)
    prj.set_status(old, "finished", dict(particles=N))
    old = prj.job(old.id)
    R["old"] = _refine_job(prj, "old", dict(particles=old.id, poses=R["good"].id), [old, R["good"]], uid, movie, A,
                           torch.zeros(N, 2), half)
    return dict(prj=prj, ex=ex, R=R, uid=uid, half=half, flipped=uid[:30], c_noop=c_noop, old=old, c0=c0)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    if not gpu.count():
        pytest.skip("needs a GPU (or CELERIS_DEVICE=cpu)")
    return _simulate(tmp_path_factory.mktemp("gains"))


def _run(sim, final, start=None, **settings):
    from celeris import jobs
    prj = sim["prj"]
    s = ga.AttributeGainsSettings(**dict(dict(mask="none", max_res_a=3.0, draws=2, pad=2), **settings))
    j = jobs.registry()["AttributeGains"].make(prj, sim["R"][final].id, None if start is None else sim["R"][start].id, None, s)
    jobs.registry()["AttributeGains"].run(prj, j, log=Q)
    return prj.job(j.id), prj.summary_of(prj.job(j.id))


def test_chain_and_states(sim):
    prj, R = sim["prj"], sim["R"]
    ch = ga.find_chain(prj, R["both"])
    assert [(p.name, [c.type for c in cs], r.name) for p, cs, r in ch] == [(R["bad"].name, ["CtfRefine"], R["both"].name)]
    st = ga.chain_states(prj, ch, "corrections_first")
    assert [(s["images"].type, s["poses"].name) for s in st] == [("Extract", R["bad"].name), ("CtfRefine", R["bad"].name),
                                                                 ("CtfRefine", R["both"].name)]
    assert [s["step"]["kind"] for s in st[1:]] == ["CtfRefine", "realign"]
    # without a start the chain begins before the first correction; "poses" needs its start named
    assert ga.find_chain(prj, R["poses"])[0][0].id == R["good"].id
    ch2 = ga.find_chain(prj, R["poses"], R["badc"])
    assert [r.name for _p, _c, r in ch2] == [R["poses"].name]
    with pytest.raises(ValueError, match="not behind"):
        ga.find_chain(prj, R["poses"], R["bad"])


def test_each_gain_on_its_step(sim):
    """Both errors: CTF and realignment both gain beyond noise; defocus error only: CTF gains, realignment within
    noise; pose error only: realignment gains, a CtfRefine that moved the right defocus by ~30 A within noise."""
    _, s = _run(sim, "both")
    k = {x["kind"]: x["top"] for x in s["steps"]}
    assert k["CtfRefine"]["verdict"] == "gain" and k["realign"]["verdict"] == "gain", s["steps"]
    assert s["total"]["top"]["gain"] == pytest.approx(sum(x["top"]["gain"] for x in s["steps"]), abs=1e-4)
    assert s["groups"] == 8 and s["groups_by"] == "micrograph" and s["particles"] == N
    assert s["sentence"].startswith("CTF refinement") and "realignment" in s["sentence"]

    _, s = _run(sim, "defocus")
    k = {x["kind"]: x["top"] for x in s["steps"]}
    assert k["CtfRefine"]["verdict"] == "gain" and k["CtfRefine"]["z"] > 3, s["steps"]
    assert k["realign"]["verdict"] == "within noise" and abs(k["realign"]["gain"]) < 1e-6

    _, s = _run(sim, "poses", start="badc")
    k = {x["kind"]: x["top"] for x in s["steps"]}
    assert k["realign"]["verdict"] == "gain" and k["realign"]["z"] > 3, s["steps"]
    assert k["CtfRefine"]["verdict"] == "within noise" and k["CtfRefine"]["gain"] != 0


def test_halves_stay_apart(sim):
    """A correction that changed only half-2 images leaves every half-1 map as it was; particles in another half set in
    one state's poses are left out of all states."""
    import mrcfile
    j, s = _run(sim, "flip", save_maps=True, draws=1)
    assert s["particles_left_out"]["half_changed"] == 30 and s["particles"] == N - 30
    d = sim["prj"].root + f"/data/{j.id:03d}/states"

    def read(n):
        with mrcfile.open(f"{d}/{n}.mrc", permissive=True) as f:
            return np.array(f.data, np.float32)
    a1, b1 = read("state0_half1"), read("state1_half1")
    a2, b2 = read("state0_half2"), read("state1_half2")
    assert np.abs(a1 - b1).max() <= 1e-5 * np.abs(a1).max()
    assert np.abs(a2 - b2).max() > 0.1 * np.abs(a2).max()
    assert s["steps"][0]["kind"] == "Polish" and s["steps"][0]["top"]["verdict"] == "loss"


def test_older_polish_centres(sim):
    """A Polish made by an earlier version recorded the refined centre + the track mean while its images hold the particle at
    the refined centre: at the poses of the refinement it polished against (found on other images) its particles are
    taken at the refined centres (starting shift 0 here), at its own refinement's poses as recorded; the polishing step
    of particles that were already centred is then within noise, not a loss."""
    from celeris import jobs
    prj, R, old, uid = sim["prj"], sim["R"], sim["old"], sim["uid"]
    off = jobs.polish_track_offsets(prj, old, uid, None, sim["ex"])
    assert off is not None and np.allclose(off, sim["c0"], atol=2e-3)
    assert jobs.polish_track_offsets(prj, old, uid, None, old) is None             # poses found on its own images
    _src, _p, t0, *_ = jobs._posed_particles(prj, R["old"], old, R["good"], log=Q)
    assert np.abs(t0).max() < 1e-3                                              # at the refined centres
    _src, _p, t1, *_ = jobs._posed_particles(prj, R["old"], old, R["old"], log=Q)
    assert np.abs(t1).max() < 1e-3                                              # its own poses: as recorded, shift 0
    _, s = _run(sim, "old")
    k = {x["kind"]: x["top"] for x in s["steps"]}
    assert k["Polish"]["verdict"] == "within noise", s["steps"]
    assert abs(k["realign"]["gain"]) < 1e-6
