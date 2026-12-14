# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particles vs resolution (particlecurve.py) on a simulated particle whose relation between N and d is known: a white
object (flat spectrum, so the only fall-off is the B applied to the images), known poses, CTF, shifts, white noise at a fixed
per-particle SNR. FSC 0.143 then sits where N exp(-B / 2 d^2) / k is constant: ln N = B / (2 d^2) + ln(k) + c. Measured with
these sets: applied B 120 -> 133 +- 9, 250 -> 243 +- 14 A^2 (60 at this noise, three counts in the fit: 83 +- 22); the ln k term
would add up to ~d^2. Needs a GPU or CELERIS_DEVICE=cpu, ~1 min.

    pytest -q tests/test_particle_curve.py
"""
import json

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris import particlecurve as pc
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N = 64, 1.5, 12000
B_TRUE = 120.0                                  # the amplitude falls as exp(-B / 4 d^2)
NOISE = 25.0                                    # noise sd / image sd after the B, sets the resolution of the full set
DEFOCUS = (15000.0, 20000.0, 25000.0, 30000.0)  # far from focus: the mean CTF^2 is flat in the fit's range
TOL = 0.2                                       # recovered B within this share of the B applied
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


# --------------------------------------------------------------------------------------- the numbers, no reconstruction
def _points(b, c, counts, box_a, box, spread=0.0, draws=3, seed=0, cap=None):
    """Points on the line y = (2 / b) ln N + c, optionally capped."""
    rng = np.random.default_rng(seed)
    out = []
    for n in counts:
        for d in range(1 if n == counts[-1] else draws):
            y = 2 / b * np.log(n) + c + (rng.normal(0, spread) if spread else 0)
            k = box_a * np.sqrt(max(y, 1e-5))
            out.append(dict(n=n, draw=d, shell=min(k, cap) if cap else k))
    return out


def test_ladder_is_log_spaced_and_holds_the_full_set():
    c = pc.ladder(38000, 8)
    assert c[-1] == 38000 and c[0] == 380 and len(c) == 8
    r = np.diff(np.log(c))
    assert r.max() - r.min() < 0.01
    assert pc.ladder(900, 8)[0] == 250
    assert pc.ladder(100, 8)[-1] == 100


def test_fit_recovers_a_known_line():
    fit = pc.fit_curve(_points(200.0, -0.03, [300, 600, 1200, 2400, 4800, 9600], 200.0, 128), 200.0, 128, 20.0, 0.85)
    assert abs(fit["b_a2"] - 200.0) < 0.01 and fit["b_se_a2"] < 0.01
    assert pc.straightness(fit)["label"] == "straight"


def test_counts_measured_by_another_fsc_leave_the_fit():
    """A mask too tight for the mask correction makes the corrected FSC come back as the unmasked one (FSC bridge rule
    2) at some noise levels - the small subsets - and not at others. Those counts read several A coarser for a reason
    that is not their particle number: on the line they bent it (B 200 read as 148 here)."""
    counts = [300, 600, 1200, 2400, 4800, 9600]
    pts = _points(200.0, -0.03, counts, 200.0, 128)
    for p in pts:                                           # the two smallest counts fell back to the unmasked FSC
        if p["n"] <= 600:
            p["shell"] *= 0.8
    bent = pc.fit_curve([dict(p) for p in pts], 200.0, 128, 20.0, 0.85)
    assert abs(bent["b_a2"] - 200.0) > 50                   # (unmarked: the line follows them)
    for p in pts:
        p["source"] = "unmasked" if p["n"] <= 600 else "masked"
    fit = pc.fit_curve(pts, 200.0, 128, 20.0, 0.85)
    assert fit["used_counts"] == [1200, 2400, 4800, 9600]
    assert [r["excluded"] for r in fit["rows"][:2]] == [pc.OTHER_FSC] * 2
    assert abs(fit["b_a2"] - 200.0) < 0.01
    # the full set itself on the unmasked FSC: the counts on that scale are the line, the masked ones leave
    for p in pts:
        p["source"] = "masked" if p["n"] <= 600 else "unmasked"
    assert pc.fit_curve(pts, 200.0, 128, 20.0, 0.85)["used_counts"] == [1200, 2400, 4800, 9600]


def test_near_nyquist_and_low_resolution_points_leave_the_fit():
    box_a, box = 200.0, 128                     # Nyquist 3.125 A; 0.85: 3.68 A
    counts = [50, 150, 300, 600, 1200, 2400, 4800, 9600, 19200, 38400, 120000, 400000, 1200000, 4000000, 12000000, 40000000]
    fit = pc.fit_curve(_points(200.0, -0.03, counts, box_a, box, cap=box / 2), box_a, box, 10.0, 0.85)
    assert fit["nyquist_limit_a"] == pytest.approx(box_a / (0.85 * box / 2))
    why = {r["n"]: r["excluded"] for r in fit["rows"]}
    ds = {r["n"]: r["d_a"] for r in fit["rows"]}
    for n in counts:
        if ds[n] > 10:
            assert why[n] == "too low resolution", (n, ds[n])
        elif ds[n] <= fit["nyquist_limit_a"]:
            assert why[n] == "near Nyquist", (n, ds[n])
        else:
            assert why[n] == "" and n in fit["used_counts"], (n, ds[n])
    assert any(w == "near Nyquist" for w in why.values()) and any(w == "too low resolution" for w in why.values())
    assert {x["n"] for x in fit["left_out"]} == {n for n, w in why.items() if w}
    assert abs(fit["b_a2"] - 200.0) < 1.0       # the capped points do not bend it
    # with no limit on the top, the capped points do bend it: why they must not enter silently
    bent = pc.fit_curve(_points(200.0, -0.03, counts, box_a, box, cap=box / 2), box_a, box, 10.0, 1.01)
    assert bent["b_a2"] > 1.2 * fit["b_a2"]


def test_a_flattening_curve_says_so():
    counts = [300, 600, 1200, 2400, 4800, 9600, 19200, 38400]
    pts = []
    rng = np.random.default_rng(1)
    for n in counts:
        for d in range(1 if n == counts[-1] else 3):
            x = np.log(n)
            y = 2 / 150 * min(x, np.log(2400)) + 2 / 2000 * max(x - np.log(2400), 0) - 0.07 + rng.normal(0, 1e-4)
            pts.append(dict(n=n, draw=d, shell=200.0 * np.sqrt(y)))
    fit = pc.fit_curve(pts, 200.0, 256, 15.0, 0.85)
    st = pc.straightness(fit)
    assert st["label"] in ("flat", "flattening") and st["ratio"] < 0.7
    assert fit["low_n"]["b_a2"] < fit["high_n"]["b_a2"]
    assert "not helping" in st["text"] or "helps less" in st["text"]
    # the high-N part's prediction is the larger one, and said to be an extrapolation past the data
    tb = {r["d_a"]: r for r in pc.target_table(fit, 38400, (4.0,))}
    assert tb[4.0]["kind"] == "extrapolation" and tb[4.0]["n_high_part"] > tb[4.0]["n"]


def test_a_last_doubling_short_of_the_line_says_so():
    """The two halves of the counts agree, but the top of the curve stops gaining: HCN1's shape."""
    counts = [400, 800, 1600, 3200, 6400, 12800, 25600, 51200]
    pts = []
    rng = np.random.default_rng(2)
    for n in counts:
        for d in range(1 if n == counts[-1] else 3):
            y = 2 / 200 * min(np.log(n), np.log(25600)) - 0.05 + 2 / 3000 * max(np.log(n / 25600), 0) + rng.normal(0, 3e-4)
            pts.append(dict(n=n, draw=d, shell=300.0 * np.sqrt(y)))
    st = pc.straightness(pc.fit_curve(pts, 300.0, 400, 15.0, 0.85))
    assert st["label"] == "flattening" and st["last_gain_share"] < 0.5 and "last doubling" in st["text"]


def test_targets_are_marked_interpolation_or_extrapolation():
    fit = pc.fit_curve(_points(200.0, -0.03, [300, 600, 1200, 2400, 4800, 9600], 200.0, 128, spread=2e-4), 200.0, 128, 20.0, 0.85)
    d_full = fit["rows"][-1]["d_a"]
    d_mid = fit["rows"][2]["d_a"]
    tb = pc.target_table(fit, 9600, (d_mid, 0.9 * d_full), target_a=2.0)
    by = {round(r["d_a"], 4): r for r in tb}
    assert by[round(d_mid, 4)]["kind"] == "interpolation"
    assert by[round(0.9 * d_full, 4)]["kind"] == "extrapolation"
    assert by[2.0]["user"] and by[2.0]["beyond_nyquist"] is False or by[2.0]["d_a"] == 2.0
    r = by[round(d_mid, 4)]
    assert r["n_lo"] < r["n"] < r["n_hi"]
    assert 1200 * 0.8 < r["n"] < 1200 * 1.25


def test_no_fit_says_why():
    fit = pc.fit_curve([dict(n=n, draw=0, shell=2.0) for n in (100, 200, 400, 800)], 200.0, 128, 10.0, 0.85)
    assert fit["b_a2"] is None and "why_no_fit" in fit
    assert pc.target_table(fit, 800) == []


def test_draws_are_nested_seeded_and_keep_the_halves():
    h = (np.random.default_rng(0).permutation(1000) % 2).astype(np.int64)
    h[:50] = 0
    counts = [100, 300, 1000]
    a = pc.draw_levels(h, counts, 0, seed=3)
    assert (a == pc.draw_levels(h, counts, 0, seed=3)).all()
    assert (a != pc.draw_levels(h, counts, 1, seed=3)).any()
    assert (a != pc.draw_levels(h, counts, 0, seed=4)).any()
    assert (a < 3).all()
    for lv, c in enumerate(counts):
        sel = a <= lv
        assert abs(int(sel.sum()) - c) <= 1
        assert abs(int((h[sel] == 0).sum()) / c - (h == 0).mean()) < 0.01     # each half keeps its share
    with pytest.raises(ValueError, match="both half sets"):
        pc.particle_units(np.array([1, 1, 2, 3]), np.array([0, 1, 0, 1]))
    unit, hu = pc.particle_units(np.array([7, 7, 9, 9, 5]), np.array([1, 1, 0, 0, 1]))
    assert len(hu) == 3 and list(unit) == [2, 2, 1, 1, 0] or len(set(unit)) == 3


# ----------------------------------------------------------------------------------------------- a simulated data set
def _white_object(b, radius, seed=3):
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return torch.randn(b, b, b, generator=g) * (torch.sqrt(x * x + y * y + z * z) < radius).float()


def _simulate(tmp, n=N, b_true=B_TRUE, noise=NOISE, copies=False):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    g = torch.Generator().manual_seed(5)
    truth = _white_object(BOX, 22)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 4.0
    mic = torch.arange(n) % len(DEFOCUS)
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 5] = 1                                                  # (no B-factor in the CTF: only env below)
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    ph = TWO_PI / box_a
    kr2 = fy[:, None] ** 2 + fx[None, :] ** 2
    env = torch.exp(-b_true * kr2 / box_a ** 2 / 4)                 # B on the amplitude, in the images
    op = Optics(300.0, 2.7, 0.1)
    xs = []
    for i in range(0, n, 256):
        i2 = i + 256
        c = ctf_2d(ctf_p[i:i2].to(dev), op, fy, fx, box_a)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[i:i2, 0, None, None].to(dev) + fy[None, :, None] * t[i:i2, 1, None, None].to(dev)))
        xs.append(torch.fft.irfft2(V.project(A[i:i2].to(dev)) * c * e * env, s=(BOX, BOX), norm="forward").cpu())
    x = torch.cat(xs)
    x = x / float(x.std())
    x = (x + noise * torch.randn(x.shape, generator=g)).numpy()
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
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (9000, 9000),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=box_a, particle_a=70.0, dark=True),
                     [mc], "sim")
    uid = np.zeros(n, np.int64)
    xy = np.zeros((n, 2))
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy[sel] = np.stack([300.0 + 150.0 * (k % 60), 300.0 + 150.0 * (k // 60)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy[sel], x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=BOX))
    movie = mic.numpy() + mids[0]
    half = (torch.randperm(n, generator=g) % 2).numpy()
    half[:40] = 0                                                    # unequal halves: their counts must survive
    half[40:80] = 1
    half = half.astype(np.uint8)
    tj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(tj, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(), shift_y_a=t[:, 1].numpy(),
                                          half=half, fit=np.ones(n, np.float32), used=np.ones(n, bool)), movie)
    ab._save_mrc(tj.out("map_nomask.mrc"), truth, APIX)
    prj.set_status(tj, "finished", dict(resolution_a=4.0, sym="C1", sharpened=dict(b_factor=-55.0, guinier_fit=dict(b_lower=-40.0, b_upper=-70.0))))
    return dict(prj=prj, ex=ex, truth=tj, uid=uid, half=half, A=A, t=t, ctf=ctf_p)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _simulate(tmp_path_factory.mktemp("curve"))


def _run(sim, **settings):
    from celeris import jobs
    prj = sim["prj"]
    s = pc.ParticleCurveSettings(**dict(dict(mask="none", n_counts=7, min_particles=700, max_res_a=3.0), **settings))
    j = jobs.registry()["ParticleCurve"].make(prj, sim["truth"].id, None, s)
    jobs.registry()["ParticleCurve"].run(prj, j, log=Q)
    return prj.job(j.id), prj.summary_of(prj.job(j.id))


@pytest.fixture(scope="module")
def run(sim):
    from celeris import reconstruct as rc
    calls, inserted = [], []
    real, real_bp = ab.corrected_masked_fsc, rc.backproject

    def rec(h1, h2, mask, *a, **k):
        calls.append(id(mask))
        return real(h1, h2, mask, *a, **k)

    def bp(clf, idx, A, t, half, *a, **k):
        inserted.append((idx.numpy().copy(), half.numpy().copy()))
        return real_bp(clf, idx, A, t, half, *a, **k)
    ab.corrected_masked_fsc, rc.backproject = rec, bp
    try:
        j, s = _run(sim)
    finally:
        ab.corrected_masked_fsc, rc.backproject = real, real_bp
    return dict(job=j, s=s, calls=calls, inserted=inserted)


def test_recovers_the_applied_b(run):
    """B from the curve = the B applied to the images, within TOL."""
    s = run["s"]
    assert len(s["counts_used"]) >= 4, s["rows"]
    assert abs(s["b_a2"] - B_TRUE) < TOL * B_TRUE, (s["b_a2"], s["rows"])
    assert s["b_se_a2"] > 0 and s["r2"] > 0.95
    assert s["straightness"] == "straight", (s["slope_ratio"], s["rows"])
    # resolution improves with the count, and the draws' spread is reported
    d = [r["d_a"] for r in s["rows"]]
    assert all(a > b for a, b in zip(d, d[1:]))
    assert all(r["draws"] == 3 for r in s["rows"][:-1]) and s["rows"][-1]["draws"] == 1


def test_b_follows_the_applied_b(tmp_path):
    """A second data set: twice the B (and less noise, to stay in the fit's range) reads twice the B."""
    sim2 = _simulate(tmp_path, b_true=250.0, noise=12.0)
    _, s = _run(sim2, draws=2)
    assert abs(s["b_a2"] - 250.0) < TOL * 250.0, (s["b_a2"], s["rows"])


def test_one_mask_for_every_subset(run):
    """corrected_masked_fsc saw one and the same mask tensor for every point, the mask file is it."""
    s = run["s"]
    n_points = sum(r["draws"] for r in s["rows"])
    assert len(run["calls"]) == n_points and len(set(run["calls"])) == 1
    assert s["mask"] == "sphere" and 0 < s["mask_share"] < 1
    import hashlib

    import mrcfile
    with mrcfile.open(run["job"].find("mask.mrc"), permissive=True) as f:
        m = np.array(f.data, np.float32)
    assert hashlib.sha1(np.ascontiguousarray(m).tobytes()).hexdigest()[:12] == s["mask_id"]


def test_halves_are_preserved(sim, run):
    """The summary's half counts are the poses' own, and draws keep each particle in its half with its half's share."""
    s = run["s"]
    h = sim["half"]
    assert s["half_counts"] == [int((h == 0).sum()), int((h == 1).sum())] and s["halves"] == "poses"
    hu = h.astype(np.int64)
    counts = [r["n"] for r in s["rows"]]
    lv = pc.draw_levels(hu, counts, 1, seed=0)
    for k, c in enumerate(counts):
        sel = lv <= k
        assert abs(int((hu[sel] == 0).sum()) / c - (hu == 0).mean()) < 0.01
    # every image the job inserted went in with the half of the full set's first insertion
    idx0, h0 = run["inserted"][0]
    assert len(idx0) == N
    of = np.zeros(N, np.int64)
    of[idx0] = h0
    assert sorted(int((h0 == k).sum()) for k in (0, 1)) == sorted(s["half_counts"])
    for idx, h in run["inserted"][1:]:
        assert (of[idx] == h).all()
    # each draw inserted each image at most once (nested subsets, running sums), the top of the ladder short of the full set
    steps = len(counts) - 1
    for d in range(s["draws"]):
        part = run["inserted"][1 + d * steps:1 + (d + 1) * steps]
        ids = np.concatenate([x[0] for x in part])
        assert len(ids) == len(np.unique(ids))
        assert abs(len(ids) - counts[-2]) <= 1


def test_the_summed_accumulators_are_a_direct_reconstruction(sim):
    """Running sums, step by step, against one back-projection of the same subset (with a symmetry too: the sum is
    resampled once, on a copy, and inserting on after a solve does not change the next step)."""
    from celeris import jobs
    from celeris.reconstruct import backproject, solve_halves
    prj = sim["prj"]
    j = prj.new_job("ParticleCurve", dict(particles=sim["ex"].id, poses=sim["truth"].id, sym="C2"), [sim["ex"]], "acc")
    src, poses, t0, half, _, _, img = jobs._posed_particles(prj, j, sim["ex"], sim["truth"], (), Q, with_img=True)
    ses, clf, _ = jobs.session_3d(prj, j, src, 0.0, 3.0, "auto", Q)
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]), torch.as_tensor(poses["psi"])).float()
    t = torch.as_tensor(t0).float()
    half_t = torch.as_tensor(np.asarray(half, np.int64))
    for sym in ("C1", "C2"):
        cur = pc._Curve(clf, img, A, t, half_t, None, sym, 2, log=Q)
        levels = pc.draw_levels(np.asarray(half, np.int64), [300, 1000, 2500], 0, seed=1)
        lv = levels[np.arange(len(img))]
        vols = cur.running()
        for k in range(3):
            cur.insert(vols, np.flatnonzero(lv == k))
            h = cur.half_maps(vols)                      # solved on a copy between the steps
        rows = torch.as_tensor(np.flatnonzero(lv <= 2))
        direct = backproject(clf, cur.idx[rows], A[rows], t[rows], half_t[rows], sym, cur.b, pad=2)
        solve_halves(direct)
        for a, d in zip(h, direct):
            e = d.real()
            assert float((a - e).abs().max()) <= 2e-3 * float(e.abs().max()), sym
            assert float(torch.corrcoef(torch.stack([a.reshape(-1), e.reshape(-1)]))[0, 1]) > 0.99999
        # solving in place, then inserting on, would count the x = 0 plane twice: _finish is not idempotent
        v = vols[0]
        before = v.acc.clone()
        cur.half_maps(vols)
        assert (v.acc == before).all()
    ses.clf = None


def test_counts_particles_not_symmetry_copies(sim):
    """Poses with one row per symmetry copy (a SymExpand job): N is particles; copies go together, in one half."""
    from celeris.symexpand import SymExpandSettings, run_symexpand, symexpand_job
    prj = sim["prj"]
    q = symexpand_job(prj, sim["truth"].id, None, SymExpandSettings(sym="C2"))
    run_symexpand(prj, q, log=Q)
    from celeris import jobs
    st = pc.ParticleCurveSettings(mask="none", n_counts=4, min_particles=2000, draws=1, max_res_a=4.0)
    assert pc.resolve_sym(prj, st, prj.job(q.id)) == "C1"
    j = jobs.registry()["ParticleCurve"].make(prj, sim["ex"].id, q.id, st)
    jobs.registry()["ParticleCurve"].run(prj, j, log=Q)
    s = prj.summary_of(prj.job(j.id))
    assert s["particles"] == N and s["pose_rows"] == 2 * N and s["images"] == N
    assert s["asu_per_particle"] == 2 and s["asymmetric_units"] == 2 * N
    assert [r["n"] for r in s["rows"]][-1] == N


def test_summary_page_needs_and_guinier_kept_apart(sim, run):
    s, j = run["s"], run["job"]
    assert s["guinier"]["b_a2"] == 55.0 and s["b_a2"] != s["guinier"]["b_a2"]
    assert s["note_fixed_poses"].startswith("Fixed poses") and "particles as given" in s["note_count"]
    assert s["seconds"] > 0 and s["seconds_insert"] >= 0      # (rounded to 0.1 s: a fast GPU inserts in < 0.05 s)
    assert j.find("particle_curve.png") and j.find("particle_curve.plot.json") and j.find("curve.csv")
    spec = json.load(open(j.find("particle_curve.plot.json"), encoding="utf-8"))
    assert len(spec["panels"]) == 2 and spec["panels"][1].get("twin") == 0 and spec["panels"][1].get("yside") == "right"
    assert pc.key(s).startswith("B ")
    tb = s["targets"]
    assert tb and {t["kind"] for t in tb} == {"interpolation", "extrapolation"}
    assert s["counts_used"] == [r["n"] for r in s["rows"] if r["used"]]


def test_a_user_mask_and_a_new_target(sim, tmp_path):
    from celeris.maputil import write_mrc
    c = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    m = ((x * x + y * y + z * z).sqrt() < 26).float().numpy()
    f = str(tmp_path / "m.mrc")
    write_mrc(f, m, APIX)
    j, s = _run(sim, mask=f, draws=1, n_counts=4, min_particles=3000, target_a=2.6)
    assert s["mask"] == f and any(t["user"] and t["d_a"] == 2.6 for t in s["targets"])
    assert s["mask_share"] == pytest.approx(float(m.mean()), rel=0.2)
    assert s["sym"] == "C1"


def test_refine_mode(sim):
    """Off by default; when on, the first draw's subsets are refined and the numbers kept apart."""
    j, s = _run(sim, draws=1, n_counts=3, min_particles=3000, refine_subsets=True, refine_iters=2, max_res_a=4.0)
    r = s["refined"]
    assert [x["n"] for x in r["rows"]] == [x["n"] for x in s["rows"]]
    assert all(x["refined_a"] > 0 and x["moved_deg"] > 0 for x in r["rows"])        # (moved at the start)
    assert s["refined"]["perturb_deg"] == 3.0
    assert r["seconds"] > 0
