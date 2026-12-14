# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The particle sieve (sieve.py) on a simulated set with a known share of bad particles: a white object (flat spectrum, the
fall-off only the B applied to the images), known poses, CTF, shifts and noise; 10 % of the particles carry a wrong pose
(their images are right, the table's pose is random) and 10 % are pure noise at a random pose. The sieve must remove mostly
those, and the kept set's map must be at least as close to the truth as all particles' map. Also the rules around it: the
removal per half set / view bin, the round choice, the half sets kept, one mask, the record of the cross-half selection.
Needs a GPU or CELERIS_DEVICE=cpu, ~1-2 min.

    pytest -q tests/test_sieve.py
"""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris import sieve as sv
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N = 64, 1.5, 6000
B_TRUE = 80.0
NOISE = 14.0
DEFOCUS = (12000.0, 16000.0, 20000.0, 24000.0)
BAD_POSE, BAD_NOISE = 0.10, 0.10                 # shares of wrong-pose and pure-noise particles
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


# ------------------------------------------------------------------------------------------------- the rules alone
def test_removal_takes_the_lowest_share_of_each_group():
    score = np.arange(20, dtype=float)[::-1].copy()             # row 19 lowest
    groups = np.array([0] * 10 + [1] * 10)
    cur = np.ones(20, bool)
    gone = sv.removal(score, cur, groups, 0.2)
    assert sorted(gone.tolist()) == [8, 9, 18, 19]               # two per group, the lowest of each
    cur[gone] = False
    gone2 = sv.removal(score, cur, groups, 0.25)
    assert sorted(gone2.tolist()) == [6, 7, 16, 17]              # only rows still in the set
    assert len(sv.removal(score, np.zeros(20, bool), groups, 0.5)) == 0


def test_quarters_keep_filaments_together():
    """Segments of a filament overlap (neighbours share most of their pixels): the quarters split filaments, not uids,
    so no segment is scored against a map holding its neighbours. By uid, 40 filaments of 10 segments each had every
    filament in both quarters; ordinary particles stay by uid."""
    import pandas as pd
    n_f, per = 40, 10
    mic = np.repeat(np.arange(n_f) // 4, per)
    tube = np.repeat(np.arange(n_f) % 4 + 1, per)
    x = np.tile(np.arange(per) * 30.0, n_f) + 1000.0 * (tube - 1)
    parts = pd.DataFrame(dict(celMovie=mic, rlnHelicalTubeID=tube, rlnCoordinateX=x, rlnCoordinateY=np.zeros(n_f * per)))
    img = np.arange(n_f * per)
    uid = np.arange(n_f * per) + 100
    fil = mic * 10 + tube
    by_uid = sv.quarters(uid, 0)
    assert all(len(set(by_uid[fil == f])) == 2 for f in np.unique(fil))
    q = sv.quarters(sv.quarter_units(parts, img, uid), 0)
    assert all(len(set(q[fil == f])) == 1 for f in np.unique(fil))
    assert 0.3 < q.mean() < 0.7
    plain = parts.drop(columns=["rlnHelicalTubeID"])
    assert (sv.quarter_units(plain, img, uid) == uid).all()


def test_no_empty_quarter():
    """A half set of few units (filaments; a small set) whose random split leaves one quarter empty: that quarter had no
    map (NaN), so its partner quarter's scores were NaN. quarter_split deals such a half's units again inside the half
    (units whole, every row in its own half: the gold standard holds); a half of one unit is refused; a large set's
    split is the plain one, unchanged."""
    half = np.r_[np.zeros(60, np.int64), np.ones(60, np.int64)]
    units = np.r_[np.repeat([1, 2, 3], 20), np.repeat([4, 5, 6], 20)]      # three filaments in each half
    seed = next(s for s in range(200)                                        # a seed whose plain split empties one
                if any(len(set(sv.quarters(units, s)[half == h])) == 1 for h in (0, 1)))
    q = sv.quarter_split(units, half, seed)
    assert ((q // 2) == half).all()                                          # every row in its own half
    for h in (0, 1):
        assert {2 * h, 2 * h + 1} <= set(q[half == h].tolist())              # no quarter empty
    assert all(len(set(q[units == u].tolist())) == 1 for u in np.unique(units))   # filaments whole
    assert (sv.quarter_split(units, half, seed) == q).all()                  # seeded
    with pytest.raises(ValueError, match="one filament"):
        sv.quarter_split(np.r_[np.full(60, 1), np.repeat([4, 5, 6], 20)], half, seed)
    uid = np.arange(4000) + 7
    h = (np.arange(4000) % 2).astype(np.int64)
    assert (sv.quarter_split(uid, h, 3) == h * 2 + sv.quarters(uid, 3)).all()


def test_view_bins_with_an_empty_quarter_are_removal_groups_only():
    """keep_views: a view bin can hold rows of one quarter only. Bins only group the removal (the reference stays the
    whole other quarter's map), so such a bin removes from its own quarter and nothing breaks."""
    score = np.arange(12, dtype=float)
    quarter = np.r_[np.zeros(8, np.int64), np.ones(4, np.int64)]
    vb = np.r_[np.zeros(8, np.int64), np.ones(4, np.int64)]                 # bin 0: quarter 0 only, bin 1: quarter 1
    groups = quarter * 2 + vb
    gone = sv.removal(score, np.ones(12, bool), groups, 0.25)
    assert gone.tolist() == [0, 1, 8]


def test_better_and_as_good():
    r0 = dict(round=0, d=4.0, band=0.40)
    assert sv.as_good(dict(d=4.01, band=0.399), r0)
    assert not sv.as_good(dict(d=4.05, band=0.45), r0)           # coarser crossing
    assert not sv.as_good(dict(d=3.9, band=0.39), r0)            # lower band
    best = dict(d=3.9, band=0.43)
    assert sv.better(dict(d=3.9, band=0.44), best, r0)
    assert not sv.better(dict(d=3.9, band=0.4305), best, r0)     # within GAIN
    assert not sv.better(dict(d=4.1, band=0.50), best, r0)       # band up, crossing coarser
    assert sv.better(dict(d=4.0, band=0.398), best, r0, "smallest")


def test_a_round_measured_by_another_fsc_is_never_kept():
    """A mask too tight for the mask correction makes the corrected FSC come back as the unmasked one (FSC bridge rule
    2), at some noise levels and not at others: a round read from the masked curve against a full set read from the
    unmasked one (or the reverse) looked far better (or worse) for a reason that is not its particles."""
    r0 = dict(round=0, d=9.0, band=0.10, fsc_source="unmasked")            # the full set fell back
    row = dict(round=1, d=4.0, band=0.45, fsc_source="masked")             # this round did not: not a gain
    assert not sv.same_measure(row, r0)
    assert not sv.better(row, r0, r0) and not sv.better(row, r0, r0, "smallest")
    assert sv.better(dict(row, fsc_source="unmasked"), r0, r0)             # the same measurement: compared as before
    assert sv.better(dict(round=1, d=4.0, band=0.45), dict(d=4.0, band=0.40), dict(d=4.0, band=0.40))   # (no key)


def test_view_bins_are_the_same_for_symmetry_copies():
    g = torch.Generator().manual_seed(0)
    A = ab.euler_to_matrix(torch.rand(400, generator=g) * 360, torch.rand(400, generator=g) * 180,
                           torch.rand(400, generator=g) * 360).float()
    ops = ab.symmetry_ops("D2").float()
    b0 = sv.view_bins(A, "D2", 15.0)
    for S in ops:                                                 # A S: the same projection in a symmetric map
        assert (sv.view_bins(S.T @ A if False else A @ S, "D2", 15.0) == b0).all()
    assert len(np.unique(sv.view_bins(A, "C1", 15.0))) > 50


def test_key_compares_kept_and_all_by_one_rule():
    """The job list's key number: the kept set's resolution beside the full set's, both by the same rule. The summary's
    headline is the shell rule's number and all_resolution_a the interpolated crossing: on one curve the shell rule
    reads coarser (2.924 vs 2.90 A), so a kept set as good as all particles read as worse than them."""
    base = dict(particles=18000, particles_in=30000, resolution_a=2.92, resolution_solvent_mask_a=2.92,
                all_resolution_a=2.9, kept_resolution_interp_a=2.9)
    k = sv.key(dict(base, all_resolution_shell_a=2.92))
    assert "2.92 Å (all 2.92)" in k, k
    k = sv.key(base)                                # a job written before the shell-rule number: both interpolated
    assert "2.90 Å (all 2.90, interpolated)" in k, k
    assert "(all" not in sv.key(dict(particles=5, particles_in=9, resolution_a=3.0))


def test_description_names_the_reference_scored_against():
    """Each particle is scored against the other quarter of its own half set, never the other half's map (that couples
    the halves): the job's description (forms, MCP new_job) said the other half's map."""
    d = sv.spec().title.lower()
    assert "other half's map" not in d and "quarter" in d


def test_scale_fit_shell_ignores_the_means():
    """The shell the map's scale is fitted to: where the quarter maps' FSC falls below 0.8, from shell 1 on. Shell 0
    (the two maps' means: 0 after clipping when their signs differ) read as the fall, and the scale came from shell 2."""
    f = np.r_[1.0, np.full(11, 0.95), np.linspace(0.75, 0.0, 12)]
    assert sv.fit_shell(f, 64) == 12
    f[0] = 0.0                                              # means of opposite sign
    assert sv.fit_shell(f, 64) == 12                        # (not 2)
    assert sv.fit_shell(np.ones(24), 48) == 23              # never below 0.8: the band's last shell
    assert sv.fit_shell(np.r_[1.0, 0.1, 0.1, 0.1], 64) == 2     # never fewer than shells up to 2


def test_band_mean():
    c = np.linspace(1, 0, 33)
    assert sv.band_mean(c, 64.0, 8.0, 4.0) == pytest.approx(c[8:17].mean())


# ----------------------------------------------------------------------------------------------- a simulated data set
def _white_object(b, radius, seed=3):
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return torch.randn(b, b, b, generator=g) * (torch.sqrt(x * x + y * y + z * z) < radius).float()


def _simulate(tmp):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    g = torch.Generator().manual_seed(5)
    truth = _white_object(BOX, 20)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    n = N

    def euler(k):
        rot, psi = torch.rand(k, generator=g) * 360 - 180, torch.rand(k, generator=g) * 360 - 180
        tilt = torch.rad2deg(torch.arccos(torch.rand(k, generator=g) * 2 - 1))
        return ab.euler_to_matrix(rot, tilt, psi)
    A = euler(n)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 4.0
    mic = torch.arange(n) % len(DEFOCUS)
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 5] = 1
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    ph = TWO_PI / box_a
    kr2 = fy[:, None] ** 2 + fx[None, :] ** 2
    env = torch.exp(-B_TRUE * kr2 / box_a ** 2 / 4)
    op = Optics(300.0, 2.7, 0.1)
    xs = []
    for i in range(0, n, 256):
        i2 = i + 256
        c = ctf_2d(ctf_p[i:i2].to(dev), op, fy, fx, box_a)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[i:i2, 0, None, None].to(dev) + fy[None, :, None] * t[i:i2, 1, None, None].to(dev)))
        xs.append(torch.fft.irfft2(V.project(A[i:i2].to(dev)) * c * e * env, s=(BOX, BOX), norm="forward").cpu())
    x = torch.cat(xs)
    x = x / float(x.std())
    rng = np.random.default_rng(7)
    kind = np.zeros(n, np.int8)                                  # 0 good, 1 wrong pose, 2 pure noise
    bad = rng.permutation(n)
    kind[bad[:int(BAD_POSE * n)]] = 1
    kind[bad[int(BAD_POSE * n):int((BAD_POSE + BAD_NOISE) * n)]] = 2
    x[torch.as_tensor(kind == 2)] = 0.0
    x = (x + NOISE * torch.randn(x.shape, generator=g)).numpy()
    A_tab = A.clone()
    wrong = torch.as_tensor(kind > 0)
    A_tab[wrong] = euler(int(wrong.sum()))                       # the table's pose of every bad particle: random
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
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=box_a, particle_a=60.0, dark=True),
                     [mc], "sim")
    uid = np.zeros(n, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 150.0 * (k % 60), 300.0 + 150.0 * (k // 60)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=BOX))
    movie = mic.numpy() + mids[0]
    half = (torch.randperm(n, generator=g) % 2).numpy().astype(np.uint8)
    tj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A_tab))
    prj.table(tj, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(), shift_y_a=t[:, 1].numpy(),
                                          half=half, fit=np.ones(n, np.float32), used=np.ones(n, bool)), movie)
    ab._save_mrc(tj.out("map_nomask.mrc"), truth, APIX)
    prj.set_status(tj, "finished", dict(resolution_a=5.0, sym="C1"))
    return dict(prj=prj, ex=ex, truth=tj, uid=uid, half=half, kind=kind, map=truth)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _simulate(tmp_path_factory.mktemp("sieve"))


@pytest.fixture(scope="module")
def run(sim):
    from celeris import jobs
    prj = sim["prj"]
    calls = []
    real = ab.corrected_masked_fsc

    def rec(h1, h2, mask, *a, **k):
        calls.append(id(mask))
        return real(h1, h2, mask, *a, **k)
    st = sv.SieveSettings(mask="none", remove_share=0.1, max_rounds=6, patience=2, min_particles=500, max_res_a=3.0,
                          sharpen=False, directional=True)
    j = jobs.registry()["Sieve"].make(prj, sim["truth"].id, st)
    ab.corrected_masked_fsc = rec
    try:
        jobs.registry()["Sieve"].run(prj, j, log=Q)
    finally:
        ab.corrected_masked_fsc = real
    j = prj.job(j.id)
    return dict(job=j, s=prj.summary_of(j), calls=calls)


def _fsc_truth(h1, h2, truth, lo=8.0, hi=3.5):
    """Mean FSC of the half maps' average against the truth over lo - hi A, in the particle sphere."""
    avg = torch.as_tensor(0.5 * (h1 + h2))
    m = ab.sphere_mask(BOX, 25, 3, avg.device)
    f = np.abs(ab.fsc_maps(avg * m, torch.as_tensor(truth).to(avg.device) * m).cpu().numpy())   # (contrast: dark)
    return sv.band_mean(f, BOX * APIX, lo, hi), f


def test_removes_mostly_the_bad_particles(sim, run):
    s, prj = run["s"], sim["prj"]
    assert s["chosen_round"] >= 1, s["rounds"]
    t = prj.table(run["job"], "sieve").read()
    o = np.argsort(t["uid"])
    kind = sim["kind"][np.searchsorted(sim["uid"], t["uid"][o])] if (np.diff(sim["uid"]) > 0).all() else None
    if kind is None:
        pos = {u: i for i, u in enumerate(sim["uid"])}
        kind = sim["kind"][[pos[u] for u in t["uid"][o]]]
    kept = t["kept"][o].astype(bool)
    removed = ~kept
    precision = float((kind[removed] > 0).mean())
    recall = float((kind[kept] == 0).sum() / (kind == 0).sum())
    print(f"\nsieve: kept {kept.sum()} of {len(kept)}; removed are bad {precision:.2f}; bad removed "
          f"{(removed & (kind > 0)).sum() / (kind > 0).sum():.2f} (wrong pose {(removed & (kind == 1)).sum() / (kind == 1).sum():.2f}, "
          f"noise {(removed & (kind == 2)).sum() / (kind == 2).sum():.2f}); good kept {recall:.2f}; rounds "
          + "; ".join(f"{r['round']}: {r['particles']} {r['resolution_a']:.2f} A {r['band']:.3f}"
                      + (f" (removed bad {(kind[t['removed_round'][o] == r['round']] > 0).mean():.2f})" if r["round"] else "")
                      for r in s["rounds"]))
    assert precision > 0.75                                      # what goes is mostly junk (20 % of the input)
    assert (removed & (kind > 0)).sum() / (kind > 0).sum() > 0.6
    assert recall > 0.9
    # the summary's kept set is the particle table's
    assert s["particles"] == int(kept.sum()) and len(prj.table(run["job"], "particles").read(["uid"])["uid"]) == s["particles"]
    assert len(prj.selected_uids(run["job"], rejected=True)) == s["removed"]


def test_kept_map_is_at_least_as_good(sim, run):
    """Against the truth: the kept set's map vs all particles' map (a Reconstruct of the same poses), and the honest
    question, how much finer the kept set's own half-map FSC reads than its FSC to the truth (each half sieved with its
    own images: no more than all particles' does)."""
    from celeris import jobs
    from celeris.maputil import read_mrc
    from celeris.reconstruct import ReconstructSettings
    prj = sim["prj"]
    rc = jobs.registry()["Reconstruct"].make(prj, sim["ex"].id, sim["truth"].id, None,
                                             ReconstructSettings(mask="none", max_res_a=3.0, sharpen=False))
    jobs.registry()["Reconstruct"].run(prj, rc, log=Q)
    rc = prj.job(rc.id)
    out = {}
    for name, j in (("all", rc), ("kept", run["job"])):
        h1, h2 = read_mrc(j.find("half1_unfil.mrc"))[0], read_mrc(j.find("half2_unfil.mrc"))[0]
        m, f_t = _fsc_truth(h1, h2, sim["map"])
        dev = gpu.default()
        sph = ab.sphere_mask(BOX, 25, 3, dev)
        f_h = ab.fsc_maps(torch.as_tensor(h1, device=dev) * sph, torch.as_tensor(h2, device=dev) * sph).cpu().numpy()
        pred = np.sqrt(np.clip(2 * f_h / (1 + f_h), 0, 1))          # FSC to the truth the half maps' FSC implies
        out[name] = dict(truth=m, inflation=sv.band_mean(pred - f_t, BOX * APIX, 8.0, 3.5))
    print(f"\nFSC to the truth 8-3.5 A: all {out['all']['truth']:.4f}, kept {out['kept']['truth']:.4f}; half-map FSC "
          f"over what the truth says: all {out['all']['inflation']:+.4f}, kept {out['kept']['inflation']:+.4f}")
    assert out["kept"]["truth"] >= out["all"]["truth"] - 0.002
    assert out["kept"]["inflation"] < out["all"]["inflation"] + 0.02


def test_halves_one_mask_record(sim, run):
    s, prj = run["s"], sim["prj"]
    # one mask for every round's FSC (the job's own measure; the final report's FSC set adds its own masks)
    n_rounds = len(s["rounds"])
    assert len(set(run["calls"][:n_rounds])) == 1
    # every particle keeps its half
    t = prj.table(run["job"], "particles").read(["uid", "half"])
    pos = {u: i for i, u in enumerate(sim["uid"])}
    assert (t["half"] == sim["half"][[pos[u] for u in t["uid"]]]).all()
    # each round takes the same share from both halves
    for r in s["rounds"][1:]:
        a, b = r["half_counts"]
        assert abs(a - b) <= 0.05 * (a + b)
    # each half was sieved with its own images: no cross-half selection in the record
    v = s["validation"]
    assert v["scope"] != "selection_dependent" and not any(r["code"] == "selection_dependent" for r in v["reasons"])
    assert "own images" in s["sieve_halves"]
    r0 = s["rounds"][0]                                 # (a directional FSC per round: cFAR, or its cones too noisy)
    assert r0["particles"] == N and (r0.get("cfar") is not None or r0.get("directional") == "not measured")
    assert run["job"].find("sieve.png") and run["job"].find("map.mrc") and run["job"].find("half1_unfil.mrc")
    assert sv.key(s).endswith(")") and "kept" in sv.key(s)


def test_refine3d_takes_the_kept_set(sim, run):
    """A particles input given the Sieve job resolves to its images and its poses: only the kept particles."""
    from celeris import jobinputs, jobs
    prj = sim["prj"]
    reg = jobs.registry()
    ins, _ = jobinputs.apply(prj, reg["Refine3D"], {"particles": run["job"].id}, {})
    assert ins["particles"] == sim["ex"].id and ins["poses"] == run["job"].id
    j = prj.new_job("Refine3D", dict(particles=sim["ex"].id, poses=run["job"].id, sym="C1"), [run["job"]], "chk")
    src, poses, *_ = jobs._posed_particles(prj, j, sim["ex"], run["job"], (), Q)
    assert src.N == run["s"]["particles"]
    assert any(x["type"] == "Refine3D" for x in jobinputs.suggest_next(prj, run["job"].id))
