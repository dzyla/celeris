# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MapScore on simulated particles (a GPU: seconds; CELERIS_DEVICE=cpu: ~2 min): projections of a known map in
noise must fit it far more often than structureless images with the same power spectrum and than projections of
another object, and a phase-randomised control must pass at about the chance rate; then the job as a selection tool
in a small project (below). Measured: 95 % of the particles fit, 0 % of pure-noise images, 36 % of another compact object of the same size (at 16 A two globular blob objects look
alike: the score tells particle-like density from empty ice / noise attractors, not one protein from another)."""
import os

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import mapscore as ms
from celeris.engine import Optics, ctf_2d, freqs
from celeris.mapscore import Scorer, class_shares
from celeris.project import Project

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N = 64, 4.0, 600


def _blobs(seed, n=14):
    r = np.random.default_rng(seed)
    return [tuple(r.uniform(-13, 13, 3)) + (r.uniform(1.8, 3.5), r.uniform(0.6, 1.2)) for _ in range(n)]


def _volume(blobs, b=BOX):
    x = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(x, x, x, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _particles(vol, n, noise, g):
    V = ab.Volume(BOX, gpu.default())
    V.set_real(vol.to(gpu.default()))
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    img = torch.fft.irfft2(V.project(ab.euler_to_matrix(rot, tilt, psi).to(gpu.default())), s=(BOX, BOX), norm="forward")
    img = img / img.std()
    return img + noise * torch.randn(img.shape, generator=g).to(gpu.default())


def test_mapscore_separates_particles_from_junk():
    g = torch.Generator().manual_seed(3)
    vol = _volume(_blobs(7))
    good = _particles(vol, N, 3.0, g)                                  # SNR ~ 0.1
    other = _particles(_volume(_blobs(21)), N, 3.0, g)                 # another object, same noise
    noise = 3.0 * torch.randn(N, BOX, BOX, generator=g).to(gpu.default())        # empty ice
    sc = Scorer(vol.numpy(), APIX, BOX, APIX, Optics(300.0, 2.7, 0.1, no_ctf=True), diameter_a=120, res_a=16,
                n_dirs=150, psi_step=10, shift_a=8)
    ctf = torch.zeros(N, 6)
    out = {}
    for name, im in (("good", good), ("other", other), ("noise", noise)):
        x, r = sc.prepare(im, ctf, torch.Generator().manual_seed(1))
        out[name] = (sc.score(x).cpu().numpy(), sc.score(r).cpu().numpy())
    thr = np.quantile(np.concatenate([out[k][1] for k in out]), 0.99)
    fit = {k: float(np.mean(v[0] > thr)) for k, v in out.items()}
    ctrl = float(np.mean(np.concatenate([out[k][1] for k in out]) > thr))
    assert fit["good"] > 0.5, fit
    assert fit["noise"] < 0.05 and fit["other"] < 0.5 * fit["good"], fit
    assert abs(ctrl - 0.01) < 0.01
    cls = np.repeat([0, 1, 2], N)
    sh = class_shares(cls, np.concatenate([out[k][0] > thr for k in ("good", "other", "noise")]), 0.01)
    assert sh[0]["lo"] > 0.03 and sh[2]["lo"] < 0.03, sh


AMP = 6.0


def test_decoy_rejects_junk_blobs():
    """High-contrast junk of the particle's size (ice / contamination blobs, a quarter of the stack) correlates with
    projections of any object that size: by the map score alone 12 % of it fits (23 % while picking._rotate2d turned the
    templates about the grid's centre, not their centre pixel). By the map score minus the score
    against a structureless decoy (the map's envelope, phases random beyond 80 A) none does, 48 % of the particles do
    (decoy at 40 A: 6 %, too close to this blobby map)."""
    from celeris.jobs import decoy_map
    g = torch.Generator().manual_seed(5)
    vol = _volume(_blobs(7))
    good = _particles(vol, N, 3.0, g)
    yy = torch.arange(BOX, dtype=torch.float32)[:, None] - BOX / 2
    xx = torch.arange(BOX, dtype=torch.float32)[None, :] - BOX / 2
    NB = N // 4                                                      # junk a minority, as in real stacks
    c = (torch.rand(NB, 2, generator=g) - 0.5) * 8
    rad = 10 + 6 * torch.rand(NB, generator=g)                        # 80-128 A across, the particle's size
    d = ((xx - c[:, 0, None, None]) ** 2 + (yy - c[:, 1, None, None]) ** 2).sqrt()
    blob = torch.sigmoid((rad[:, None, None] - d) / 1.5) * AMP       # an ice / contamination blob
    blob = blob.to(gpu.default()) + 3.0 * torch.randn(NB, BOX, BOX, generator=g).to(gpu.default())
    kw = dict(diameter_a=120, res_a=16, n_dirs=150, psi_step=10, shift_a=8)
    opt = Optics(300.0, 2.7, 0.1, no_ctf=True)
    sc = Scorer(vol.numpy(), APIX, BOX, APIX, opt, **kw)
    sd = Scorer(decoy_map(vol.to(gpu.default()), BOX * APIX, 80.0, 144.0).cpu().numpy(), APIX, BOX, APIX, opt, **kw)
    ctf = torch.zeros(N, 6)
    out = {}
    for name, im in (("good", good), ("blob", blob)):
        x, r = sc.prepare(im, ctf[:len(im)], torch.Generator().manual_seed(1))
        out[name] = [sc.score(x).cpu().numpy(), sc.score(r).cpu().numpy(), sd.score(x).cpu().numpy(),
                     sd.score(r).cpu().numpy()]
    ctrl = np.concatenate([v[1] for v in out.values()])
    dctrl = ctrl - np.concatenate([v[3] for v in out.values()])
    t_map, t_dec = np.quantile(ctrl, 0.99), np.quantile(dctrl, 0.99)
    by_map = {k: float(np.mean(v[0] > t_map)) for k, v in out.items()}
    by_dec = {k: float(np.mean(v[0] - v[2] > t_dec)) for k, v in out.items()}
    assert by_map["blob"] > 0.05, by_map                    # the failure the decoy is for
    assert by_dec["good"] > 0.3 and by_dec["blob"] < 0.02, by_dec


# ------------------------------------------------------------------------------- the job as a selection tool
# MapScore end to end in a small project (CPU ~1 min): projections of the map with CTF and noise (two 2D classes) and
# noise-only junk (a third class) extracted on two micrographs, a Class2D job and a map job made directly; MapScore
# run, then its page's data (state, counts per micrograph and class, examples either side of the threshold), keep() as
# a Select of the kept / removed particles (classes dropped), Select jobs queued on the MapScore job (mode auto: the
# default threshold; mode wait: filled by the page's choice), auto_select, and the dashboard endpoints. Measured: at
# the default threshold (5 % of the controls pass) 80 % of the particles and 2.5 % of the junk are kept; mean P(real)
# 0.85 vs 0.25; pi0 0.42 (the junk is a third of the stack), expected structureless among the kept 3.8 %.
N_GOOD, N_JUNK, NOISE = 160, 80, 3.0
DEFOCUS = (12000.0, 20000.0)


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.jobs import Class2DSettings
    from celeris.jobspec import params_of
    tmp = tmp_path_factory.mktemp("ms")
    dev = gpu.default()
    g = torch.Generator().manual_seed(3)
    vol = _volume(_blobs(7))
    V = ab.Volume(BOX, dev)
    V.set_real(vol.to(dev))
    n = N_GOOD + N_JUNK
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    mic = np.arange(n) % len(DEFOCUS)
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[torch.as_tensor(mic)]
    ctf_p[:, 5] = 1
    fy, fx = freqs(BOX, dev)
    c = ctf_2d(ctf_p.to(dev), Optics(300.0, 2.7, 0.1), fy, fx, BOX * APIX)
    img = torch.fft.irfft2(V.project(ab.euler_to_matrix(rot, tilt, psi).to(dev)) * c, s=(BOX, BOX),
                           norm="forward").cpu()
    img = img / img[:N_GOOD].std()
    img[N_GOOD:] = 0                                                   # junk: empty ice
    x = (img + NOISE * torch.randn(img.shape, generator=g)).numpy()
    truth = np.r_[np.ones(N_GOOD, bool), np.zeros(N_JUNK, bool)]
    cls = np.where(truth, np.arange(n) % 2, 2)                         # classes 1, 2: particles; 3: junk

    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=110.0,
                                     dark=True), [mc], "sim")
    uid = np.zeros(n, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 300.0 * (k % 12), 300.0 + 300.0 * (k // 12)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=BOX))
    c2 = prj.new_job("Class2D", params_of(Class2DSettings()) | {"particles": ex.id}, [ex], "sim")
    prj.table(c2, "particles").write(dict(uid=uid, cls=cls.astype(np.int32)), np.asarray(mic + 1))
    prj.write_mrc(c2.out("classes.mrcs"), np.stack([x[cls == k].mean(0) for k in range(3)]), APIX)
    prj.set_status(c2, "finished", dict(particles=n, classes=3))
    rf = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "sim")
    prj.write_mrc(rf.out("map.mrc"), vol.numpy(), APIX)
    prj.set_status(rf, "finished", dict(resolution_a=8.0))
    j = ms.mapscore_job(prj, c2, rf, ms.MapScoreSettings(res_a=16, n_dirs=60, psi_step=15, shift_a=8, gpus="auto"))
    summ = ms.run_mapscore(prj, j)
    return prj, prj.job(j.id), summ, dict(zip(uid.tolist(), truth.tolist())), dict(zip(uid.tolist(), cls.tolist())), \
        ex, c2, rf


def test_scores_and_page(scored):
    prj, j, summ, truth, cls, ex, c2, rf = scored
    t = prj.table(j, "particles").read()
    assert {"z", "control_z", "p_real", "p_control", "cls"} <= set(t)
    good = np.array([truth[int(u)] for u in t["uid"]])
    kept = t["z"] >= summ["threshold_z"]
    assert abs(np.mean(t["control_z"] >= summ["threshold_z"]) - 0.05) < 0.02       # 5 % of the controls pass
    assert kept[good].mean() > 0.6 and kept[~good].mean() < 0.2, (kept[good].mean(), kept[~good].mean())
    assert t["p_real"][good].mean() > t["p_real"][~good].mean() + 0.3
    assert summ["kept"] == int(kept.sum()) and summ["class_job"] == c2.name and 0 < summ["pi0"] < 1
    p = np.argsort(t["z"])                                              # P(real) never falls as the score rises
    assert np.all(np.diff(t["p_real"][p]) >= -1e-6)
    # the page: histograms, per-class counts per bin, the classes' images
    st = ms.state(prj, j)
    assert sum(st["particles"]) == sum(st["controls"]) == len(good) and len(st["edges"]) == len(st["particles"]) + 1
    assert {c["cls"] for c in st["classes"]} == {1, 2, 3} and all(c["images"] for c in st["classes"])
    assert sum(sum(c["counts"]) for c in st["classes"]) == len(good)
    i = int(np.searchsorted(st["edges"], st["threshold"]))           # kept per class follows the bins
    by_bins = sum(sum(c["counts"][i:]) for c in st["classes"])
    assert abs(by_bins - summ["kept"]) <= max(3, 0.03 * len(good))
    c = ms.counts(prj, j, None, drop=[3])
    assert c["kept"] + c["removed"] == len(good) and len(c["mics"]) == 2 and c["fpr"] == pytest.approx(0.05, abs=0.02)
    assert sum(m["kept"] for m in c["mics"]) == c["kept"]
    assert c["kept"] == int((kept & (t["cls"] != 2)).sum())
    e = ms.examples(prj, j, None, n=4)
    assert [g["key"] for g in e["groups"]] == ["lowest", "below", "above", "highest"]
    assert all(len(g["tiles"]) == 4 for g in e["groups"] if g["key"] in ("lowest", "highest"))
    assert all(x["z"] < e["threshold"] for g in e["groups"][:2] for x in g["tiles"])
    assert all(x["z"] >= e["threshold"] for g in e["groups"][2:] for x in g["tiles"])


def test_keep_makes_selects(scored):
    from celeris.gallery import class_gallery
    from celeris.jobs import particle_source
    prj, j, summ, truth, cls, ex, c2, rf = scored
    d = ms.scores(prj, j)
    s1 = ms.keep(prj, j, None, drop=[3])
    u1 = set(prj.selected_uids(s1).tolist())
    want = {int(u) for u, z, k in zip(d["uid"], d["z"], d["cls"]) if z >= summ["threshold_z"] and k != 2}
    assert u1 == want and not any(cls[u] == 2 for u in u1)
    assert set(prj.selected_uids(s1, rejected=True).tolist()) == set(d["uid"].tolist()) - u1
    assert s1.params["source"] == c2.id and j.id in prj.job(s1.id).inputs and s1.params["mapscore"] == j.id
    assert particle_source(prj, s1).N == len(u1)                        # what Refine3D / Class2D read
    from celeris.jobs import InitialModelSettings, initial_model_job
    with pytest.raises(ValueError, match="map score"):                  # particles, not classes
        initial_model_job(prj, s1, InitialModelSettings(start="classes"))
    assert initial_model_job(prj, s1, InitialModelSettings()).params["start"] == "particles"
    g = class_gallery(prj, s1)
    assert g["chosen"] == [1, 2] and sum(c["n"] for c in g["classes"]) == len(u1)
    s2 = ms.keep(prj, j, 0.5, which="removed")                          # the removed ones, to look at
    u2 = set(prj.selected_uids(s2).tolist())
    assert u2 == {int(u) for u, z in zip(d["uid"], d["z"]) if z < 0.5} and s2.params["kept_set"] == "removed"
    with pytest.raises(ValueError, match="no particle"):
        ms.keep(prj, j, 1e9)
    assert {x.name for x in ms._selects_of(prj, j)} == {s1.name, s2.name}


def test_selects_queued_on_mapscore(scored):
    from celeris.jobs import SelectSettings, run_select, select_job
    prj, j, summ, truth, cls, ex, c2, rf = scored
    auto = select_job(prj, j, SelectSettings(mode="auto"))
    run_select(prj, auto)
    auto = prj.job(auto.id)
    assert auto.status == "finished" and auto.params["auto"] and len(prj.selected_uids(auto)) == summ["kept"]
    wait = select_job(prj, j, SelectSettings(mode="wait"))
    run_select(prj, wait)
    assert prj.job(wait.id).status == "waiting" and ms.state(prj, j)["waiting_select"] == [wait.name]
    filled = ms.keep(prj, j, 1.0)                                        # the page's choice fills it
    assert filled.id == wait.id and prj.job(wait.id).status == "finished"
    assert len(prj.selected_uids(filled)) == int((ms.scores(prj, j)["z"] >= 1.0).sum())
    # auto_select: a Select made when the job finishes (scores given directly: no second scoring)
    t = prj.table(j, "particles").read()
    j2 = ms.mapscore_job(prj, c2, rf, ms.MapScoreSettings(auto_select=True), label="auto")
    ms.finish(prj, j2, t["uid"], t["movie"], t["score"], t["control"], t["decoy"], t["control_decoy"])
    made = ms._selects_of(prj, prj.job(j2.id))
    assert len(made) == 1 and prj.summary_of(made[0])["particles"] == prj.summary_of(j2)["kept"]


def test_dashboard_endpoints(scored):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    prj, j, summ, truth, cls, ex, c2, rf = scored
    c = TestClient(create(os.path.join(prj.root, "..", "web"), project_dir=prj.root))
    st = c.get("/api/project/mapscore/state", params={"job": j.name}).json()
    assert st["n"] == N_GOOD + N_JUNK and st["classes"]
    r = c.get("/api/project/mapscore/counts", params={"job": j.name, "threshold": "1.5", "drop": "3"}).json()
    assert r["kept"] + r["removed"] == st["n"]
    assert c.get("/api/project/mapscore/examples", params={"job": j.name, "n": 2}).json()["groups"]
    k = c.post("/api/project/mapscore/keep", json={"job": j.name, "threshold": 1.5, "drop": [3]}).json()
    assert prj.summary_of(k["job"])["particles"] == r["kept"] == k["particles"]
    assert c.get("/api/project/mapscore/state", params={"job": ex.name}).status_code == 400
