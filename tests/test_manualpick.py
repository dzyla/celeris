# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ManualPick: an asymmetric object projected into noisy, CTF-flipped synthetic micrographs. Picks on one micrograph
train templates that find the particles of the others (suggestions and Pick all), a micrograph picked by hand keeps
its picks and gets the particles the user did not click (never one twice, removed suggestions stay out; `source`
column), the job finishes with the hand picks alone and no training (picks_from manual), the rejected suggestions set
the threshold, and Extract reads the job like a Pick job's output.
Also: the 2D class averages recover an image's orientation (rotation / shift conventions)."""
import json
import os

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import manualpick as mp
from celeris import picking as pk
from celeris.project import Project

APIX, D, NOISE = 2.0, 60.0, 10.0
needs_gpu = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def _volume(b=40):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for p, s in (((0, 0, 0), 5.0), ((9, 3, 0), 3.0), ((-4, -9, 4), 3.5), ((2, 6, -8), 3.0)):
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v.numpy()


def _micrograph(rng, proj, defocus, H=1024, W=1024):
    from celeris.engine import Optics
    mic = np.zeros((H, W), np.float32)
    pos = []
    for gy in range(80, H - 80, 105):
        for gx in range(80, W - 80, 105):
            y, x = gy + rng.integers(-15, 16), gx + rng.integers(-15, 16)
            im = np.rot90(proj[rng.integers(len(proj))], rng.integers(4)).copy()
            b = im.shape[0]
            mic[y - b // 2:y - b // 2 + b, x - b // 2:x - b // 2 + b] += im
            pos.append((x * APIX, y * APIX))
    F = torch.fft.rfft2(torch.as_tensor(mic))
    F = F * pk.ctf_sign(H, W, APIX, defocus, defocus, 0.0, Optics(300.0, 2.7, 0.1), "cpu")    # phases flipped
    mic = torch.fft.irfft2(F, s=(H, W)).numpy()
    mic = -mic / mic.std() + rng.normal(0, NOISE, mic.shape).astype(np.float32)        # dark protein, SNR ~ 0.1
    return mic.astype(np.float32), np.array(pos)


def _project(tmp_path, n_mics=4):
    """Import + MotionCtf jobs with synthetic micrographs (no movies), and the true particle positions."""
    from celeris.preprocess import CTFFit
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "syn")
    rng = np.random.default_rng(0)
    proj, _ = pk.templates_from_map(_volume(), APIX, n_dirs=200)
    mc = prj.new_job("MotionCtf", dict(apix=APIX, dose_total=50.0, bin=1.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1,
                                       patch_ctf="off", movies=imp.id), [imp], "syn")
    truth = {}
    for i in range(1, n_mics + 1):
        with prj._db() as c:
            c.execute("INSERT INTO movies VALUES (?,?,?,?,?,?,?)", (i, f"/syn/mic{i:02d}.tif", f"mic{i:02d}", "",
                                                                     f"{i:064x}", imp.id, 0.0))
        df = 12000.0 + 1500 * i
        mic, pos = _micrograph(rng, proj, df)
        path = os.path.join(mc.data_path, "Micrographs", f"mic{i:02d}.mrc")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        prj.write_mrc(path, mic, APIX, "float32")
        prj.add_micrograph(mc, i, path, APIX, mic.shape, CTFFit(df, df, 0.0, 6.0, 0.0, {}))
        truth[f"mic{i:02d}"] = pos
    prj.set_status(imp, "finished", dict(movies=n_mics))
    prj.set_status(mc, "finished", dict(micrographs=n_mics))
    return prj, mc, truth


def test_class_averages_align():
    """Rotated, shifted noisy copies of one asymmetric image average back to it (up to an overall rotation)."""
    rng = np.random.default_rng(1)
    proj, _ = pk.templates_from_map(_volume(), APIX, n_dirs=4)
    ref = torch.as_tensor(proj[1][::-1][:39, :39].copy())                       # odd box
    n = 200
    ang = torch.as_tensor(rng.uniform(0, 360, n), dtype=torch.float32)
    dy, dx = (torch.as_tensor(rng.integers(-2, 3, n), dtype=torch.float32) for _ in range(2))
    X = mp._shift(mp._rot(ref[None].expand(n, -1, -1), ang), dy, dx) + torch.randn(n, 39, 39) * 0.5 * ref.std()
    refs, cls, score = mp.class_averages(X, 1, 15.0)
    t = refs[0]
    best = max(float(torch.corrcoef(torch.stack([mp._rot(t[None], torch.tensor([a]))[0].flatten(),
                                                 ref.flatten()]))[0, 1]) for a in range(0, 360, 3))
    assert best > 0.9, best


def _align_fft(X, refs, angles, mask, smax):
    """The search as correlations by FFT: every image, reference and angle at every shift, the allowed ones kept."""
    K, A, b = len(refs), len(angles), X.shape[-1]
    R = mp._rot(refs.repeat_interleave(A, 0), angles.repeat(K)) * mask
    R = R - (R.sum((1, 2), keepdim=True) / mask.sum()) * mask
    R = R / R.flatten(1).norm(dim=1)[:, None, None]
    circ = (torch.arange(b) + b // 2) % b - b // 2
    cc = torch.fft.irfft2(torch.fft.rfft2(X)[:, None] * torch.fft.rfft2(R).conj()[None], s=(b, b))
    cc = cc.masked_fill((circ[:, None] ** 2 + circ[None, :] ** 2) > smax * smax, -float("inf"))
    v, j = cc.flatten(1).max(1)
    r, p = j // (b * b), j % (b * b)
    return r // A, angles[r % A], circ[p // b].float(), circ[p % b].float(), v


@pytest.mark.parametrize("b,smax", [(33, 4.0), (21, 2.5), (33, 1.0)])
def test_align_is_the_correlation_search(b, smax):
    """The matrix product finds the reference, angle and shift a correlation by FFT finds, with its score."""
    g = torch.Generator().manual_seed(3)
    X, refs = torch.randn(90, b, b, generator=g), mp._lowpass(torch.randn(5, b, b, generator=g), 1.5)
    c = torch.arange(b) - b // 2
    mask = torch.sigmoid(0.36 * b - torch.sqrt((c[:, None] ** 2 + c[None, :] ** 2).float()))
    for angles in (torch.arange(0, 360, 7.5), torch.zeros(1)):
        new, old = mp._align(X, refs, angles, mask, smax), _align_fft(X, refs, angles, mask, smax)
        assert torch.allclose(new[4], old[4], atol=2e-5)
        same = torch.stack([a == o for a, o in zip(new[:4], old[:4])]).all(0)
        assert same.float().mean() >= 0.98                              # (two equal scores may swap by rounding)


@needs_gpu
def test_manualpick_flow(tmp_path):
    from celeris import pipeline as pl
    from celeris.jobs import new_job
    from celeris.scheduler import queue_job
    prj, mc, truth = _project(tmp_path)
    j = queue_job(prj, "ManualPick", {"micrographs": mc.id}, {"diameter_a": str(D), "suggest": "2"})
    assert j.status == "waiting"                                       # the user picks first, not the queue
    rng = np.random.default_rng(2)
    mine = truth["mic01"][:40] + rng.normal(0, 3.0, (40, 2))           # 40 hand picks, a few A off
    mp.set_picks(prj, j, "mic01", picks=[[x, y, 0] for x, y in mine], state="reviewed")
    info = mp.train(prj, j)
    assert info["n"] >= 2 and info["threshold"] is not None and info["missing"] <= 2
    got = mp.suggest(prj, j, after="mic01")
    assert got == ["mic02", "mic03"]
    mi = mp.micrographs(prj, j)
    row = mi[mi["stem"] == "mic02"].iloc[0]
    sg = mp.suggestions(prj, j, row)
    th = mp.load_state(j)["threshold"]
    xy = np.asarray(sg["xy"])[(np.asarray(sg["score"]) >= th) & (np.asarray(sg["ok"]) > 0)]
    mpk, mref = pk.match(xy, truth["mic02"], 0.3 * D)
    assert mref.mean() > 0.85 and mpk.mean() > 0.8, (mref.mean(), mpk.mean())
    # the user removes a few false suggestions on mic02 (negatives) and accepts the rest; retrain uses both
    bad = xy[~mpk][:5]
    mpk2 = mpk
    mp.set_picks(prj, j, "mic02", picks=[[x, y, 1] for x, y in xy[mpk]], rejected=bad.tolist(), state="reviewed")
    info = mp.train(prj, j)
    assert info["micrographs"] == 2 and info["accepted"] == int(mpk.sum())
    # mic03 not checked: a pick of the user's and a removed suggestion there stay through Pick all
    row3 = mi[mi["stem"] == "mic03"].iloc[0]
    s3 = mp.suggestions(prj, j, row3)
    gone = np.asarray(s3["xy"])[int(np.argmax(s3["score"]))]
    mp.set_picks(prj, j, "mic03", picks=[[60.0, 60.0, 0]], rejected=[gone.tolist()], state="suggested")
    mp.set_picks(prj, j, "mic04", zones=[[5.0, 5.0, 5.0, -1]])          # a painted zone alone stays through Pick all
    # Pick all, through the queue's run function
    mp.queue_run(prj, j)
    assert prj.job(j.id).status == "queued"
    mp.run_manualpick(prj, j)
    j = prj.job(j.id)
    assert j.status == "finished"
    # mic01, picked by hand (40 of its 81 particles): the 40 picks as they are, and the particles not clicked added
    from scipy.spatial import cKDTree
    p1 = prj.picks(j, 1)
    k1, src1 = p1["xy_a"][p1["keep"]], p1["source"][p1["keep"]]
    hand = k1[src1 == 1]
    assert len(hand) == 40 and np.allclose(hand[np.argsort(hand[:, 0])], np.round(mine[np.argsort(mine[:, 0])], 1),
                                           atol=0.06)                                        # as picked
    assert (p1["manual"][p1["keep"]] == (src1 > 0)).all() and set(np.unique(src1)) == {0.0, 1.0}
    mpk, mref = pk.match(k1, truth["mic01"], 0.3 * D)
    assert mref.mean() > 0.85 and (src1 == 0).sum() >= 25, (mref.mean(), (src1 == 0).sum())  # the missed ones found
    assert len(cKDTree(k1).query_pairs(0.5 * D)) == 0                                        # no particle twice
    assert cKDTree(p1["xy_a"][p1["source"] == 0]).query(hand)[0].min() > 0.5 * D            # (nor a candidate left)
    # mic02, accepted suggestions and 5 removed ones: the accepted stay (source 2), the removed stay out
    p2 = prj.picks(j, 2)
    k2, src2 = p2["xy_a"][p2["keep"]], p2["source"][p2["keep"]]
    assert (src2 == 2).sum() == int(mpk2.sum()) and not (src2 == 1).any()
    assert len(bad) == 0 or cKDTree(p2["xy_a"]).query(bad)[0].min() > 0.3 * D
    for stem, mid in (("mic03", 3), ("mic04", 4)):
        p = prj.picks(j, mid)
        mpk, mref = pk.match(p["xy_a"][p["keep"]], truth[stem], 0.3 * D)
        assert mref.mean() > 0.85 and mpk.mean() > 0.8, (stem, mref.mean(), mpk.mean())
    p3 = prj.picks(j, 3)
    k3 = p3["xy_a"][p3["keep"]]
    assert np.hypot(*(k3 - [60.0, 60.0]).T).min() < 0.1                 # the user's pick
    assert np.hypot(*(k3 - gone).T).min() > 0.3 * D                      # the removed suggestion
    summ = prj.summary_of(j)
    assert summ["reviewed"] == 2 and summ["micrographs"] == 4 and j.find("templates.png")
    assert summ["picks_from"] == "both" and summ["added_to_yours"] >= 25 and summ["manual_picks"] == 41 + int(mpk2.sum())
    lim = json.load(open(j.find("added.json"), encoding="utf-8"))      # what the user's own picks allowed there
    assert lim["mic01"]["source"] == "clicked" and lim["mic01"]["picks"] == 40 and lim["mic01"]["added"] == int((src1 == 0).sum())
    assert lim["mic01"]["lowest"] >= summ["threshold"] and summ["own_score_low"] is not None
    assert p1["score"][p1["keep"] & (p1["source"] == 0)].min() >= lim["mic01"]["lowest"] - 1e-4
    # mic03: a pick of the user's on a micrograph not reviewed - the score limit there too (too few picks: the
    # training's scores); one pick beside unchecked suggestions does not count the micrograph: no limit by count
    assert lim["mic03"]["picks"] == 1 and lim["mic03"]["source"] == "training" and lim["mic03"]["counted"] is False
    assert lim["mic01"]["counted"] is True and lim["mic03"]["added"] == len(k3) - 1
    assert lim["mic03"]["lowest"] >= summ["threshold"]
    assert p3["score"][p3["keep"] & (p3["source"] == 0)].min() >= lim["mic03"]["lowest"] - 1e-4
    assert not [f for f in os.listdir(os.path.dirname(j.find("added.json"))) if "added.json.tmp" in f]
    from celeris.manualpick_api import router                          # the page: the learned picks added on mic01
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(router(lambda: prj))
    web = TestClient(app)
    m1 = web.get("/api/project/manualpick/mic", params={"job": j.name, "stem": "mic01"}).json()
    assert m1["state"] == "reviewed" and len(m1["picks"]) == 40 and len(m1["added"]) == int((src1 == 0).sum())
    assert mp.load_state(j)["mics"]["4"]["zones"] == [[5.0, 5.0, 5.0, -1]]
    # Extract takes it as a Pick job's output
    ex = new_job(prj, "Extract", {"picks": j.id}, {"particle_a": str(D)})
    pl.run(prj, [ex])
    n = sum(int(prj.picks(j, m)["keep"].sum()) for m in range(1, 5))
    assert prj.summary_of(ex)["particles"] == n
    from celeris import pipeline_movie as pm                           # the hand picks' uids, as the particles carry them
    hu = pm._hand_uids(prj, j, 1)                                      # (a re-centring Extract keeps those of a pair)
    u1 = np.asarray(prj.table(ex, "particles").read(["uid"], movies=[1])["uid"], np.int64)
    assert len(hu) == 40 and np.isin(hu, u1).all() and len(u1) == len(k1)
    assert len(pm._hand_uids(prj, j, 4)) == 0
    # the micrograph panel sees the picks of an Extract made from it
    from celeris.micview import family
    assert family(prj, ex)["pick"].id == j.id
    json.dumps(mp.load_state(j))
    # repick_mine off: the reviewed micrographs keep exactly the user's picks; the same job as hand picks alone
    mp.queue_run(prj, j, repick_mine=False)
    mp.run_manualpick(prj, j)
    j = prj.job(j.id)
    q1 = prj.picks(j, 1)
    assert len(q1["keep"]) == 40 and q1["keep"].all() and (q1["source"] == 1).all()
    q3 = prj.picks(j, 3)                                                # a pick of the user's, not reviewed: the same
    assert len(q3["keep"]) == 1 and np.allclose(q3["xy_a"], [[60.0, 60.0]])
    assert int(prj.picks(j, 4)["keep"].sum()) > 20                      # (no pick there: picked as before)
    mp.queue_run(prj, j, "manual", repick_mine=True)
    mp.run_manualpick(prj, j)
    j = prj.job(j.id)
    assert [int(prj.picks(j, m)["keep"].sum()) for m in range(1, 5)] == [40, int(mpk2.sum()), 1, 0]
    assert prj.summary_of(j)["picks_from"] == "manual" and prj.summary_of(j)["template_picks"] == 0
    assert j.find("added.json") is None                                 # (nothing was added: no limits of an older run)
    assert mp.has_templates(j)                                          # (kept: Pick all again uses them)
    mp.queue_run(prj, j, "both")
    mp.run_manualpick(prj, j)
    j = prj.job(j.id)
    assert int(prj.picks(j, 1)["keep"].sum()) == len(k1)
    # a template switched off: its picks leave the next training (negatives instead) until put back
    members = json.load(open(j.find("members.json"), encoding="utf-8"))
    in0 = sum(1 for v in members.values() for q in v if q[2] == 0)
    assert sum(len(v) for v in members.values()) == mp.load_state(j)["train"]["picks"] and in0 > 0
    total = sum(len(v["picks"]) for v in mp.load_state(j)["mics"].values())     # + the pick on mic03 since
    mp.set_off(prj, j, [0])
    info = mp.train(prj, j)
    assert info["junk"] == in0 and info["picks"] == total - in0 and mp.load_state(j)["off"] == []
    assert sum(len(v) for v in mp.load_state(j)["junk"].values()) == in0      # still junk after the training
    assert mp.put_back(prj, j) == in0 and mp.train(prj, j)["picks"] == total
    # templates off, the score range, then a new particle size: templates dropped, picks kept, label follows
    assert mp.set_off(prj, j, [1, 1]) == [1]
    row = mp.micrographs(prj, j).iloc[0]                 # matched again without it: its number never comes back
    mp.suggest(prj, j, stems=[row.stem], log=lambda *a: None)
    sg = mp.suggestions(prj, j, row)
    assert sg["off"] == [1] and len(sg["template"]) and 1 not in sg["template"]
    sp = mp._suggest_path(prj, j, row)                   # a file of an older version (no carbon): its zones made again
    with np.load(sp) as z:
        a = {k: z[k] for k in z.files if k != "zone_carbon"}
    np.savez(sp, **a)
    assert mp.suggestions(prj, j, row)["zones"]["carbon"] is not None and "zone_carbon" in np.load(sp).files
    with np.load(sp) as z:                               # ... and one before the junk network's cells
        a = {k: z[k] for k in z.files if k != "zone_junk"}
    np.savez(sp, **a)
    assert isinstance(mp.suggestions(prj, j, row)["zones"]["junk"], list) and "zone_junk" in np.load(sp).files
    assert mp.set_threshold(prj, j, zone_junk=False)["zone_junk"] is False
    assert mp.set_threshold(prj, j, zone_junk=True)["zone_junk"] is True
    assert mp.set_threshold(prj, j, power_lo=0.5, power_hi=None)["power_hi"] is None
    tr = mp.load_state(j)["train"]                       # one defocus on the synthetic micrographs: no calibration
    assert mp.load_state(j)["calib"] is None and tr["pos"] == tr["pos_raw"] and sg["scale"] == 1.0
    off_ = mp.set_threshold(prj, j, calibrate=False)
    assert off_["calibrate"] is False and off_["train"]["pos"] == tr["pos_raw"]
    n_before = len(mp.load_state(j)["mics"])
    mp.set_settings(prj, j, diameter_a=D + 20, templates=3)
    j = prj.job(j.id)
    st = mp.load_state(j)
    assert not mp.has_templates(j) and st["threshold"] is None and st["power_lo"] == 0.5 and st["off"] == []
    assert len(st["mics"]) == n_before and mp.settings(j).templates == 3 and mp.settings(j).diameter_a == D + 20
    assert j.label == f"d{D + 20:g}"


def test_auto_keep():
    c = pk.Candidates(xy_a=np.zeros((5, 2)), score=np.array([0.2, 0.4, 0.6, 0.8, 0.9]),
                      local_std=np.array([1.0, 1.0, 0.3, 3.0, 1.0]), local_mean=np.zeros(5),
                      template=np.array([0, 1, 0, 1, 0]))
    ok = np.array([1, 1, 1, 1, 0], bool)
    assert mp.auto_keep(c, ok, 0.3, []).tolist() == [0, 1, 1, 1, 0]
    assert mp.auto_keep(c, ok, 0.3, [], (0.5, 2.0)).tolist() == [0, 1, 0, 0, 0]    # empty ice, contamination
    assert mp.auto_keep(c, ok, 0.3, [1]).tolist() == [0, 0, 1, 0, 0]               # template 1 switched off
    assert mp.auto_keep(c, ok, 0.3, [], zone=np.array([0, 0, 1, 0, 0], bool)).tolist() == [0, 1, 0, 1, 0]


def test_zones():
    import torch
    rng = np.random.default_rng(0)
    img = rng.normal(size=(400, 400)).astype(np.float32)
    img[:, :150] -= 6.0                                               # carbon: a dense (darker) left third
    img[300:340, 300:340] -= 8.0                                      # contamination: a small dark ball
    s = mp.ManualPickSettings(diameter_a=40.0)
    zm = mp.zone_maps(torch.as_tensor(img), 2.0, s)
    bad = mp.zone_mask(zm, mp.ZONE_DARK, 3.0)
    c = zm["cell_a"]
    at = lambda x, y: bool(mp.in_zones(np.array([[x, y]]), zm, bad)[0])   # noqa: E731
    assert at(100, 400) and at(640, 640) and not at(560, 200)        # carbon, contamination, clean ice
    assert bad.shape == (zm["dark_z"].shape[0] * mp.ZONE_FINE, zm["dark_z"].shape[1] * mp.ZONE_FINE)
    assert at(640, 710) and not at(640, 780)                          # the ball's zone: grown by ~ a diameter
    assert not mp.zone_mask(zm, None, None, carbon=False).any()
    assert zm["carbon"][:, :13].all() and not zm["carbon"][:, 19:].any()   # the carbon third (15 cells), past its edge
    # painted: a stroke excludes, a later free stroke frees, also a found cell
    assert mp.in_zones(np.array([[560, 200]]), zm, bad, [[560, 200, 30, 1]])[0]
    assert not mp.in_zones(np.array([[100, 400]]), zm, bad, [[100, 400, 30, -1]])[0]
    assert c == 20.0



def test_junk_zones(monkeypatch):
    """The junk network's cells: where it calls junk, not grown (the object itself); off with zone_junk; none when it
    calls most of the micrograph junk, or when the best candidates lie on it (it took the particles for junk)."""
    import torch
    from celeris import junknet
    prob = torch.zeros(50, 50)                                        # the map at 16 A/px over 800 A
    prob[30:34, 30:34] = 0.9                                          # a crystal 480 - 544 A
    monkeypatch.setattr(junknet, "junk_prob", lambda img, apix, dark=True, model=None: junknet.JunkMap(prob, 16.0, 16.0))
    rng = np.random.default_rng(0)
    img = torch.as_tensor(rng.normal(size=(400, 400)).astype(np.float32))
    s = mp.ManualPickSettings(diameter_a=40.0)
    zm = mp.zone_maps(img, 2.0, s, junk=True)
    assert "junk" not in mp.zone_maps(img, 2.0, s)
    bad = mp.zone_mask(zm, None, None)
    at = lambda x, y, b=bad: bool(mp.in_zones(np.array([[x, y]]), zm, b)[0])   # noqa: E731
    assert at(500, 500) and at(540, 490) and not at(560, 500) and not at(470, 500) and not at(200, 200)
    assert not mp.zone_mask(zm, None, None, junk=False).any()
    xy = np.array([[500.0 + 5 * i, 500.0] for i in range(8)] + [[100.0 + 30 * i, 100.0] for i in range(12)])
    score = np.r_[np.full(8, 0.9), np.full(12, 0.5)]                  # the best candidates on the "junk"
    mp.junk_guard(zm, xy, score)
    assert not zm["junk"].any()
    prob[:] = 0.9                                                     # most of the micrograph: not trusted
    assert not mp.zone_maps(img, 2.0, s, junk=True)["junk"].any()


def test_carbon_cells():
    """The carbon past a hole edge: the denser side of a sharp edge is found; a smooth gradient of the same size and
    a micrograph of plain ice are not carbon."""
    rng = np.random.default_rng(1)
    h, w = 40, 56
    x = np.arange(w)[None, :].repeat(h, 0).astype(float)
    edge = 20 + 3 * np.sin(np.arange(h) / 7.0)[:, None]                     # a slightly wavy hole edge
    step = np.where(x < edge, 20.0, 0.0) + rng.normal(0, 1, (h, w))         # carbon on the left, 20 noise sd denser
    c = mp.carbon_cells(step)
    assert c[:, :12].mean() > 0.9 and c[:, 30:].mean() == 0
    ramp = x / w * 20.0 + rng.normal(0, 1, (h, w))                          # the same contrast, spread over the field
    assert not mp.carbon_cells(ramp).any() and not mp.carbon_cells(rng.normal(0, 1, (h, w))).any()
    zm = dict(cell_a=20.0, dark_z=np.zeros((h, w), np.float32), mean_z=np.zeros((h, w), np.float32), carbon=c)
    assert mp.zone_mask(zm, None, None).any() and not mp.zone_mask(zm, None, None, carbon=False).any()


def test_calibration():
    d = np.linspace(8000, 30000, 10)
    m = 0.6 - 1e-5 * d                                   # the picks' median score falls with defocus
    cal = mp.fit_calibration(d, m)
    assert cal["n"] == 10 and abs(cal["r"] + 1) < 1e-6
    st = dict(calib=cal, calibrate=True)
    assert all(abs(y * mp.score_scale(st, x) - cal["ref"]) < 1e-6 for x, y in zip(d, m))   # one level for all
    assert mp.score_scale(dict(st, calibrate=False), d[0]) == 1.0 and mp.score_scale(st, np.nan) == 1.0
    assert mp.score_scale(st, 1e6) == mp.score_scale(st, d[-1])          # outside the fitted range: its end
    assert mp.fit_calibration(d[:mp.CAL_MIN - 1], m[:mp.CAL_MIN - 1]) is None             # too few micrographs
    assert mp.fit_calibration(np.full(10, 1.5e4) + np.arange(10), m) is None             # one defocus
    info = dict(pos_raw=[0.4, 0.5], pos_scale=[1.1, 0.9], neg_raw=[0.3], neg_scale=[1.0])
    mp._train_scores(info, True)
    assert info["pos"] == [0.44, 0.45]
    mp._train_scores(info, False)
    assert info["pos"] == [0.4, 0.5] and info["neg"] == [0.3]


def test_threshold():
    pos = np.array([0.5, 0.6, 0.7, 0.8, -np.inf])
    assert 0.52 < mp.choose_threshold(pos, []) < 0.54                # 10th percentile of the picks found
    t = mp.choose_threshold(pos, [0.3, 0.35, 0.4, 0.45])           # between the worst pick and the best reject
    assert 0.45 < t < 0.5
    t = mp.choose_threshold(pos, [0.3, 0.35, 0.4, 0.55])           # one reject among the picks: above it
    assert 0.55 < t < 0.6
    assert mp.choose_threshold(np.array([-np.inf]), []) is None


def test_threshold_follows_the_share_of_rejections():
    """With the picks of checked micrographs the threshold weighs wrong suggestions by how many there are: few of them
    barely raise it, many raise it; too few checked picks leave the rule without proportions."""
    rng = np.random.default_rng(5)
    p, few, many = rng.normal(0.6, 0.1, 200), rng.normal(0.5, 0.1, 20), rng.normal(0.5, 0.1, 2000)
    on = np.ones(200, bool)
    f1 = lambda t, n: 2 * (p >= t).sum() / ((p >= t).sum() + (n >= t).sum() + 200)      # noqa: E731
    a, b = mp.choose_threshold(p, few, on), mp.choose_threshold(p, many, on)
    assert (p >= a).mean() > 0.95 and b > a + 0.1
    for t, n in ((a, few), (b, many)):
        assert f1(t, n) >= max(f1(x, n) for x in np.r_[p, n]) - 1e-9
    off = np.arange(200) < mp.MIN_CHECKED - 1
    assert mp.choose_threshold(p, few, off) == mp.choose_threshold(p, few)


def test_threshold_matches_exhaustive_counts():
    rng = np.random.default_rng(16)
    p = np.r_[np.round(rng.normal(0.6, 0.2, 100), 2), -np.inf, np.nan]
    n = np.round(rng.normal(0.4, 0.2, 150), 2)
    thresholds = np.unique(np.r_[p[np.isfinite(p)], n])
    quality = (p[None] >= thresholds[:, None]).mean(1) - (n[None] >= thresholds[:, None]).mean(1)
    best = thresholds[np.flatnonzero(quality >= quality.max() - 1e-9)[0]]
    lower = thresholds[thresholds < best]
    expected = (best + lower.max()) / 2 if len(lower) else best - 1e-4
    assert mp.choose_threshold(p, n) == expected


def test_micrograph_cache_byte_limit(tmp_path, monkeypatch):
    from collections import OrderedDict
    from types import SimpleNamespace
    import mrcfile
    monkeypatch.setattr(mp, "_mics", OrderedDict())
    monkeypatch.setattr(mp, "_MIC_CACHE_BYTES", 1024)
    project = SimpleNamespace(root=str(tmp_path), abs=lambda path: str(tmp_path / path))
    mc = SimpleNamespace(id=1)
    for i in range(3):
        shape = (8, 16) if i < 2 else (32, 32)
        data = np.full(shape, i, dtype=np.float32)
        path = f"mic{i}.mrc"
        with mrcfile.new(str(tmp_path / path)) as f:
            f.set_data(data)
        row = SimpleNamespace(movie_id=i, path=path, apix=1.0, defocus_u=0.0, defocus_v=0.0,
                              defocus_angle=0.0, ctf_fit_res=0.0)
        image, _, _ = mp.load_mic(project, mc, row, "cpu")
        np.testing.assert_array_equal(image.numpy(), data)
        assert sum(v[0].nbytes for v in mp._mics.values()) <= 1024
    assert not mp._mics                 # an oversized micrograph is returned without being retained


@needs_gpu
def test_manualpick_api_and_picks_only(tmp_path):
    """The dashboard endpoints (state, micrograph, picks, train, suggest, templates, run), and a job finished with the
    user's picks only (no templates: the other micrographs get none)."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    prj, mc, truth = _project(tmp_path, n_mics=3)
    c = TestClient(create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.post("/api/project/new", json={"type": "ManualPick", "inputs": {"micrographs": mc.id},
                                         "settings": {"diameter_a": str(D), "suggest": "1"}})
    assert r.status_code == 200 and r.json()["status"] == "waiting"
    j = r.json()["job"]
    st = c.get("/api/project/manualpick/state", params={"job": j}).json()
    assert [m["stem"] for m in st["mics"]] == ["mic01", "mic02", "mic03"] and st["version"] == 0
    m = c.get("/api/project/manualpick/mic", params={"job": j, "stem": "mic01"}).json()
    assert m["bin"] == 1 and m["shape"] == [1024, 1024] and m["picks"] == []
    assert c.post("/api/project/manualpick/train", json={"job": j}).status_code == 400       # no picks yet
    picks = [[float(x), float(y), 0] for x, y in truth["mic01"][:30]]
    assert c.post("/api/project/manualpick/picks", json={"job": j, "stem": "mic01", "picks": picks,
                                                          "state": "reviewed"}).json()["picks"] == 30
    tr = c.post("/api/project/manualpick/train", json={"job": j}).json()
    assert tr["version"] == 1 and len(tr["pos"]) == 30
    assert c.get("/api/project/manualpick/templates.png", params={"job": j}).headers["content-type"] == "image/png"
    assert c.post("/api/project/manualpick/suggest", json={"job": j, "after": "mic01"}).json()["stems"] == ["mic02"]
    m = c.get("/api/project/manualpick/mic", params={"job": j, "stem": "mic02"}).json()
    assert m["state"] == "suggested" and m["suggest"]["version"] == 1 and len(m["suggest"]["xy"]) > 50
    assert c.post("/api/project/manualpick/threshold", json={"job": j, "threshold": 0.5}).json()["threshold"] == 0.5
    assert c.post("/api/project/manualpick/run", json={"job": j}).json()["status"] == "queued"
    assert c.post("/api/project/manualpick/picks", json={"job": j, "stem": "mic01", "picks": []}).status_code == 400
    # picks only: a second job, no templates
    j2 = mp.manualpick_job(prj, mc, mp.ManualPickSettings(D))
    mp.set_picks(prj, j2, "mic02", picks=picks[:5], state="reviewed")
    with pytest.raises(ValueError, match="no templates yet"):          # Pick all needs a trained picker
        mp.queue_run(prj, j2)
    assert c.post("/api/project/manualpick/run", json={"job": j2.name, "picks_from": "manual"}).json()["status"] == "queued"
    mp.run_manualpick(prj, j2)
    assert [int(prj.picks(j2, k)["keep"].sum()) for k in (1, 2, 3)] == [0, 5, 0]
    assert "picks" in c.get("/api/project").json()["jobs"][-1]["key"]
    # no diameter yet: the picker measures it first; training waits for it, the label follows it
    from celeris import scheduler
    j3 = mp.manualpick_job(prj, mc, mp.ManualPickSettings())
    assert j3.status == "waiting" and j3.label == ""
    with pytest.raises(ValueError, match="measure the particle"):
        mp.train(prj, j3)
    assert c.post("/api/project/settings", json={"job": j3.name, "settings": {"diameter_a": D}}).json()["status"] == "waiting"
    j3 = prj.job(j3.id)
    assert j3.params["diameter_a"] == D and j3.label == f"d{D:g}" and mp.sized(j3).diameter_a == D


def _bare_project(tmp_path, n_mics=3):
    """Import + MotionCtf rows without one micrograph file: whatever reads a micrograph fails."""
    from celeris.preprocess import CTFFit
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(apix=APIX, dose_total=50.0, bin=1.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1,
                                       patch_ctf="off", movies=imp.id), [imp], "syn")
    for i in range(1, n_mics + 1):
        with prj._db() as c:
            c.execute("INSERT INTO movies VALUES (?,?,?,?,?,?,?)", (i, f"/syn/mic{i:02d}.tif", f"mic{i:02d}", "",
                                                                     f"{i:064x}", imp.id, 0.0))
        prj.add_micrograph(mc, i, os.path.join(mc.data_path, "Micrographs", f"mic{i:02d}.mrc"), APIX, (1024, 1024),
                           CTFFit(15000.0, 15000.0, 0.0, 6.0, 0.0, {}))
    prj.set_status(imp, "finished", dict(movies=n_mics))
    prj.set_status(mc, "finished", dict(micrographs=n_mics))
    return prj, mc


def test_manual_only_with_zero_training(tmp_path, monkeypatch):
    """A fresh job: picks by hand, Use my picks only. The output is exactly those picks - nothing trained, no
    template, no micrograph read, no GPU asked for - whatever the micrographs' states, and what Extract reads of a
    micrograph (its picks, on the micrograph, its duplicate rule) is those picks. Without a pick the run is refused; Pick all without templates too."""
    from celeris import scheduler
    from celeris.scheduler import queue_job
    prj, mc = _bare_project(tmp_path)
    j = queue_job(prj, "ManualPick", {"micrographs": mc.id}, {"diameter_a": str(D)})
    assert j.status == "waiting" and mp.settings(j).picks_from == "both" and mp.settings(j).repick_mine is True
    with pytest.raises(ValueError, match="no picks yet"):
        mp.queue_run(prj, j, "manual")
    with pytest.raises(ValueError, match="picks_from"):
        mp.queue_run(prj, j, "templates")
    a = [[100.0, 200.0, 0], [400.5, 300.0, 0], [700.0, 900.0, 0]]
    mp.set_picks(prj, j, "mic01", picks=a, state="reviewed")
    mp.set_picks(prj, j, "mic03", picks=[[50.0, 60.0, 0]])               # (no state: a pick is a pick)
    with pytest.raises(ValueError, match="no templates yet"):
        mp.queue_run(prj, j, "both")
    assert prj.job(j.id).status == "waiting" and not scheduler.light(prj.job(j.id))
    # a save of the page that arrives after a newer one of the same page (the beacon overtook it) is dropped
    mp.set_picks(prj, j, "mic02", picks=[[10.0, 10.0, 0], [90.0, 90.0, 0]], order=("pg1", 5))
    old = mp.set_picks(prj, j, "mic02", picks=[[10.0, 10.0, 0]], order=("pg1", 4))
    assert len(old["picks"]) == 2 and len(mp.load_state(j)["mics"]["2"]["picks"]) == 2
    mp.set_picks(prj, j, "mic02", picks=[], order=("pg1", 6))            # (emptied: the entry goes, its number stays)
    mp.set_picks(prj, j, "mic02", picks=[[10.0, 10.0, 0]], order=("pg1", 5))
    assert "2" not in mp.load_state(j)["mics"]
    mp.set_picks(prj, j, "mic02", picks=[[7.0, 7.0, 0]], order=("pg2", 1))   # another page: its own numbers
    assert mp.load_state(j)["mics"]["2"]["picks"] == [[7.0, 7.0, 0]]
    mp.set_picks(prj, j, "mic02", picks=[[1.0, 1.0, 0]], order=("pgA", 6))  # the page loaded again saves, then a
    mp.set_picks(prj, j, "mic02", picks=[[2.0, 2.0, 0]], order=("pgB", 1))  # delayed save of the page before arrives
    mp.set_picks(prj, j, "mic02", picks=[[3.0, 3.0, 0]], order=("pgA", 5))
    assert mp.load_state(j)["mics"]["2"]["picks"] == [[2.0, 2.0, 0]]
    for k_ in range(mp.SAVE_PAGES + 3):                                   # (the pages remembered stay few)
        mp.set_picks(prj, j, "mic02", picks=[[2.0, 2.0, 0]], order=(f"p{k_}", 1))
    assert len(mp.load_state(j)["saves"]["2"]) == mp.SAVE_PAGES
    mp.set_picks(prj, j, "mic02", picks=[])
    with open(prj.job(j.id).out("added.json"), "w", encoding="utf-8") as fh:   # an older run's limits: removed by the
        fh.write("{}")                                                    # remove that waits for a reader (Windows)
    gone = []
    rm = mp.pathmap.remove
    monkeypatch.setattr(mp.pathmap, "remove", lambda p_: (gone.append(os.path.basename(p_)), rm(p_))[1])
    monkeypatch.setattr(mp, "load_mic", lambda *a_, **k: pytest.fail("a micrograph was read"))
    monkeypatch.setattr(mp, "train", lambda *a_, **k: pytest.fail("trained"))
    monkeypatch.setattr(mp, "_device", lambda: pytest.fail("a GPU was asked for"))
    j = mp.queue_run(prj, j, "manual")
    assert j.status == "queued" and j.params["picks_from"] == "manual"
    assert scheduler.light(j) and scheduler.cpu_only(j)                  # starts at once, beside GPU jobs
    summ = mp.run_manualpick(prj, j)
    j = prj.job(j.id)
    assert j.status == "finished" and not mp.has_templates(j)
    assert any(g.endswith("added.json") for g in gone) and j.find("added.json") is None
    assert summ["picks"] == 4 and summ["manual_picks"] == 4 and summ["template_picks"] == 0 and summ["templates"] == 0
    got = {m: prj.picks(j, m) for m in (1, 2, 3)}
    assert np.allclose(got[1]["xy_a"], np.asarray(a)[:, :2]) and got[1]["keep"].all()
    assert len(got[2]["keep"]) == 0 and np.allclose(got[3]["xy_a"], [[50.0, 60.0]])
    assert all((got[m]["source"] == 1).all() and (got[m]["manual"] == 1).all() for m in (1, 3))
    assert mp.SOURCES[1] == "manual" and mp.SOURCES[0] == "learned"
    kept = {int(m): xy for m, xy in ((m, got[m]["xy_a"][got[m]["keep"]]) for m in (1, 2, 3))}
    assert sum(len(v) for v in kept.values()) == 4
    st = mp.load_state(j)["mics"]                                        # the picks stay the user's, to go on from
    assert st["1"]["state"] == "reviewed" and len(st["1"]["picks"]) == 3
    assert prj.pick_table(j)["n_kept"].tolist() == [3, 0, 1]
    from celeris import pipeline_movie as pm_                            # a pick made by hand that is not kept (a
    two_ = dict(xy_a=np.array([[500.0, 500.0], [500.02, 500.0]]), score=np.ones(2), local_std=np.ones(2),   # review
                local_mean=np.zeros(2), inside=np.ones(2), template=np.zeros(2), manual=np.array([1.0, 0.0]),  # took
                source=np.array([1.0, 0.0]))                             # it out) beside a kept learned one with the
    prj.add_picks(j, 2, two_, np.array([False, True]), np.nan)           # same uid: not a hand pick's uid
    assert len(pm_._hand_uids(prj, j, 2)) == 0 and len(pm_._hand_uids(prj, j, 1)) == 3
    from celeris.jobs import new_job                                     # Extract's own reading of each micrograph
    from celeris import pipeline_movie as pm
    ex = new_job(prj, "Extract", {"picks": j.id}, {"particle_a": str(D)})
    for m, want in ((1, np.asarray(a)[:, :2]), (2, np.zeros((0, 2))), (3, np.array([[50.0, 60.0]]))):
        z = pm.picks_for_extract(prj, j, m) or prj.picks(j, m)
        k = z["keep"] & pm.on_micrograph(z["xy_a"], APIX, (1024, 1024))
        k = pm._extract_unique(prj, ex, j, z["xy_a"], z.get("score"), k, z.get("filament_id"), first=z.get("manual"))
        assert np.allclose(z["xy_a"][k], want)


def test_merge_picks_keeps_the_users_and_adds_the_rest():
    """merge_picks on one micrograph: the user's picks at their own positions, a learned candidate near one of them
    not a second time, a removed suggestion out (out of the table: no threshold brings it back), the others added."""
    s = mp.ManualPickSettings(diameter_a=100.0)
    cand = np.array([[100.0, 100.0], [500.0, 500.0], [900.0, 100.0], [300.0, 800.0], [700.0, 700.0]])
    n = len(cand)
    cols = dict(xy_a=cand, score=np.linspace(0.9, 0.5, n), local_std=np.full(n, 1.2), local_mean=np.zeros(n),
                inside=np.ones(n), template=np.arange(n) % 2, manual=np.zeros(n), source=np.zeros(n))
    keep = np.array([True, True, True, True, False])                     # the last one under the threshold
    m = dict(picks=[[112.0, 95.0, 0],             # the user's click on the particle of candidate 0, 13 A off
                    [540.0, 500.0, 1],            # an accepted suggestion 40 A from candidate 1 (< 0.5 x diameter)
                    [50.0, 950.0, 0]],            # a particle the picker has no candidate for
             rejected=[[905.0, 102.0]], state="reviewed")
    out, k = mp.merge_picks(cols, keep, m, s, th=0.6)
    xy, src = out["xy_a"][k], out["source"][k]
    assert sorted(map(tuple, xy[src > 0])) == [(50.0, 950.0), (112.0, 95.0), (540.0, 500.0)]      # never moved
    assert sorted(src[src > 0]) == [1.0, 1.0, 2.0] and (out["manual"] == (out["source"] > 0)).all()
    assert xy[src == 0].tolist() == [[300.0, 800.0]]                     # the one particle not clicked: added
    assert len(xy) == 4
    gone = [[100.0, 100.0], [500.0, 500.0], [900.0, 100.0]]              # doubles and the removed one: not in the table
    assert not any((np.abs(out["xy_a"] - g).sum(1) < 1e-6).any() for g in gone)
    assert [700.0, 700.0] in out["xy_a"].tolist() and not k[out["xy_a"].tolist().index([700.0, 700.0])]
    sc = dict(zip(map(tuple, out["xy_a"]), out["score"]))
    assert sc[(112.0, 95.0)] == pytest.approx(0.9) and sc[(50.0, 950.0)] == pytest.approx(0.6)   # matched / none
    out0, k0 = mp.merge_picks({k_: v[:0] for k_, v in cols.items()}, keep[:0], m, s, th=0.6)      # no candidates
    assert len(out0["xy_a"]) == 3 and k0.all()


def test_a_hand_pick_is_never_the_duplicate_dropped():
    """A learned candidate 40 A from a hand pick (diameter 100 A, minimum distance 0.3 x diameter = 30 A; Extract
    calls picks 50 A apart one particle and kept the better score: the candidate). merge_picks takes the candidate
    out at Extract's distance; and Extract's duplicate choice (a larger distance given there) keeps the pick made by
    hand whatever the scores."""
    from types import SimpleNamespace
    from celeris.jobs import pick_duplicate_distance
    from celeris.pipeline_movie import _extract_unique
    s = mp.ManualPickSettings(diameter_a=100.0, min_dist_frac=0.3)
    assert pick_duplicate_distance("ManualPick", dict(diameter_a=100.0, min_dist_frac=0.3)) == 50.0
    assert mp.own_radius(s) == 50.0 and mp.own_radius(mp.ManualPickSettings(diameter_a=100.0, min_dist_frac=0.7)) == 70.0
    cand = np.array([[540.0, 500.0], [551.0, 500.0], [300.0, 800.0]])   # 40 A and 51 A from the pick, one elsewhere
    n = len(cand)
    cols = dict(xy_a=cand, score=np.array([0.9, 0.8, 0.7]), local_std=np.ones(n), local_mean=np.zeros(n),
                inside=np.ones(n), template=np.zeros(n), manual=np.zeros(n), source=np.zeros(n))
    out, k = mp.merge_picks(cols, np.ones(n, bool), dict(picks=[[500.0, 500.0, 0]]), s, th=0.2)
    assert sorted(map(tuple, out["xy_a"][k])) == [(300.0, 800.0), (500.0, 500.0), (551.0, 500.0)]
    assert [540.0, 500.0] not in out["xy_a"].tolist()                    # (out of the table: no threshold brings it back)
    # Extract with its own, larger distance (dedup_a): of the pick and the candidate 51 A away, the pick stays
    job, pj = SimpleNamespace(params=dict(dedup_a=60.0)), SimpleNamespace(type="ManualPick", params={})
    kept = _extract_unique(None, job, pj, out["xy_a"], out["score"], k, first=out["manual"])
    assert sorted(map(tuple, out["xy_a"][kept])) == [(300.0, 800.0), (500.0, 500.0)]
    no = _extract_unique(None, job, pj, out["xy_a"], out["score"], k)    # without the column: the better score, as ever
    assert sorted(map(tuple, out["xy_a"][no])) == [(300.0, 800.0), (551.0, 500.0)]
    nan = _extract_unique(None, job, pj, np.array([[0.0, 0.0], [40.0, 0.0]]), np.array([0.9, np.nan]), np.ones(2, bool),
                          first=np.array([0.0, 1.0]))                    # the user's pick without a score: still kept
    assert nan.tolist() == [False, True]
    # a candidate just outside the radius that float32 storage puts on it (Extract's cutoff includes the radius)
    edge = dict(cols, xy_a=np.array([[550.20001220703125, 500.0]]), **{k_: v[:1] for k_, v in cols.items() if k_ != "xy_a"})
    oe, ke = mp.merge_picks(edge, np.ones(1, bool), dict(picks=[[500.2, 500.0, 0]]), s, th=0.2)
    assert oe["xy_a"].tolist() == [[500.2, 500.0]] and ke.all()
    far = dict(edge, xy_a=np.array([[550.25, 500.0]]))                   # 50.05 A away as stored: another particle
    of, kf = mp.merge_picks(far, np.ones(1, bool), dict(picks=[[500.2, 500.0, 0]]), s, th=0.2)
    assert len(of["xy_a"]) == 2 and kf.all()
    two = np.array([[0.0, 0.0], [20.0, 0.0], [200.0, 0.0]])             # two picks of the user's: the better score
    kk = _extract_unique(None, job, pj, two, np.array([0.3, 0.6, 0.9]), np.ones(3, bool), first=np.array([1, 2, 0.0]))
    assert kk.tolist() == [False, True, True]


def test_a_hand_pick_stays_when_two_picks_merge_after_alignment():
    """A re-centring Extract: a pick made by hand and a learned pick 200 A apart whose aligned centres are 10 A apart
    are one particle. The one kept is the user's pick whatever the fits (the better fit decided: the learned one);
    between two picks of one kind the fit decides as before."""
    from celeris.pipeline_movie import _hand_first, _recenter_unique
    pick = np.array([[100.0, 100.0], [300.0, 100.0], [900.0, 900.0], [1500.0, 100.0], [1700.0, 100.0]])
    xy = np.array([[195.0, 100.0], [205.0, 100.0], [900.0, 900.0], [1600.0, 100.0], [1604.0, 100.0]])   # aligned
    fit = np.array([0.2, 0.9, 0.5, 0.3, 0.8])
    uid = np.array([11, 12, 13, 14, 15], np.int64)
    on = np.ones(5, bool)
    assert _recenter_unique(xy, pick, fit, on, 50.0, uid).tolist() == [False, True, True, False, True]    # by fit
    k = _recenter_unique(xy, pick, fit, on, 50.0, uid, hand=np.array([11], np.int64))
    assert k.tolist() == [True, False, True, False, True]             # the hand pick 11 stays; 14 / 15: by fit
    k = _recenter_unique(xy, pick, fit, on, 50.0, uid, hand=np.array([11, 12, 14], np.int64))
    assert k.tolist() == [False, True, True, True, False]             # two of the user's: the fit; 14 over learned 15
    off = np.array([True, False, True, True, True])                   # (12 off the micrograph: nothing to merge with)
    assert _recenter_unique(xy, pick, fit, off, 50.0, uid, hand=np.zeros(0, np.int64)).tolist() == [True, False, True, False, True]
    hf = _hand_first(np.array([0.2, np.nan, 0.9, np.nan]), np.array([1, 0, 0, 1]))
    assert hf[0] > hf[3] > hf[2] and np.isnan(hf[1])                  # the user's: scored, then unscored; then the rest
    k = _recenter_unique(np.array([[0.0, 0.0], [4.0, 0.0]]), np.array([[0.0, 0.0], [200.0, 0.0]]), np.array([np.nan, 0.3]),
                         np.ones(2, bool), 50.0, np.array([11, 12], np.int64), hand=np.array([11, 12], np.int64))
    assert k.tolist() == [False, True]                                # two of the user's: the one with a fit


def test_finish_card_offers_both_ways():
    """picker.js finishHtml (under node): the Finish card always shows the two ways - Use my picks only (enabled with
    one pick, no training needed) and the learned picker (Train a picker on my picks, then Pick all micrographs with
    the choice of adding particles on the micrographs picked by hand) - and names what the last run did."""
    import re
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    src = (Path(__file__).parents[1] / "celeris/web/picker.js").read_text(encoding="utf-8")
    fn = re.search(r"^function finishHtml\(.*?^\}$", src, re.S | re.M).group(0)
    script = fn + r"""
const assert = require('node:assert/strict');
const btn = (h, id) => { const m = h.match(new RegExp(`<button id="${id}"[^>]*>([^<]*)</button>`)); assert.ok(m, id); return {text: m[1], off: /disabled/.test(m[0])}; };
const base = {status: 'waiting', summary: {}, version: 0, mics: 12, nMine: 0, nMineMics: 0, ed: true, repick: true, mineOnly: false};
let h = finishHtml(base);                                      // a fresh job, nothing picked: both shown, both off
assert.deepEqual(btn(h, 'pk-mine'), {text: 'Use my picks only', off: true});
assert.deepEqual(btn(h, 'pk-run'), {text: 'Train a picker on my picks', off: true});
h = finishHtml({...base, nMine: 3, nMineMics: 1});             // three picks, no training: my picks can be used now
assert.equal(btn(h, 'pk-mine').off, false); assert.equal(btn(h, 'pk-run').off, false);
assert.ok(h.includes('Writes the 3 picks you have now on 1 micrograph') && h.includes('Nothing is trained'));
assert.ok(!h.includes('pk-rpm'));
h = finishHtml({...base, nMine: 40, nMineMics: 2, version: 1});   // trained: Pick all, with the choice for my micrographs
assert.deepEqual(btn(h, 'pk-run'), {text: 'Pick all micrographs', off: false});
assert.equal(btn(h, 'pk-mine').off, false);
assert.ok(/id="pk-rpm" checked/.test(h) && h.includes('Also add the particles I did not click'));
assert.ok(!/id="pk-rpm" checked/.test(finishHtml({...base, nMine: 40, nMineMics: 2, version: 1, repick: false})));
assert.ok(h.indexOf('pk-path-mine') < h.indexOf('pk-path-all'));
const sm = {picks: 300, micrographs: 12, manual_picks: 40, template_picks: 260, added_to_yours: 55, seconds: 9};
h = finishHtml({...base, status: 'finished', summary: sm, nMine: 40, nMineMics: 2, version: 1});
assert.ok(h.includes('last run, all micrographs') && h.includes('40 yours') && h.includes('55 of them added on micrographs you picked'));
assert.ok(h.includes("The job's output now") && !h.includes('finish again'));     // 40 in the output, 40 now: nothing to say
assert.equal(btn(h, 'pk-run').text, 'Pick all micrographs again');
h = finishHtml({...base, status: 'finished', summary: {...sm, picks: 40, template_picks: 0, added_to_yours: 0}, nMine: 40, nMineMics: 2, version: 1, mineOnly: true});
assert.ok(h.includes('last run, your picks only') && !h.includes('trained picker ('));
// the output holds 6 picks, the user has 40 now: the two numbers are told apart
h = finishHtml({...base, status: 'finished', summary: {...sm, picks: 6, manual_picks: 6, template_picks: 0}, nMine: 40, nMineMics: 1, version: 1, mineOnly: true});
assert.ok(/The job's output now<\/b> \(last run, your picks only\): <b[^>]*>6<\/b> picks/.test(h));
assert.ok(h.includes('You have 40 picks now: finish again to put them in the output.') && h.includes('Writes the 40 picks you have now on 1 micrograph')); assert.equal(btn(h, 'pk-run').text, 'Pick all micrographs');
h = finishHtml({...base, nMine: 3, nMineMics: 1, ed: false});  // while it runs elsewhere: nothing to press
assert.ok(btn(h, 'pk-mine').off && btn(h, 'pk-run').off);
"""
    subprocess.run([node, "-"], input=script, check=True, capture_output=True, text=True, timeout=15, encoding="utf-8")


def _node_picker(script: str):
    """Run a script under node after picker.js's pure functions (the part before its styles)."""
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    src = (Path(__file__).parents[1] / "celeris/web/picker.js").read_text(encoding="utf-8")
    head = src[src.index("'use strict';"):src.index("const STYLE = `")]
    r = subprocess.run([node, "-e", head + "\nconst assert = require('node:assert/strict');\n" + script],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-3000:]


def test_editing_a_pick_all_result_keeps_one_list():
    """picker.js clickEdit / adoptOutput (under node). A pick made by hand on a micrograph with suggestions, the
    suggestions not accepted, Pick all: the micrograph shows the run's picks, the user's among them. A click on the
    user's pick then removes THAT pick - it removed the first pick of the run's list and made the user's click an
    accepted suggestion - and a click elsewhere keeps every clicked pick a clicked one."""
    _node_picker(r"""
const fresh = () => ({picks: [[10, 10, 0]], rejected: [], state: '',
                      output: [[500, 500, 0], [900, 900, 0], [10, 10, 1]]});   // (the user's rows come last in a run)
let m = fresh();
clickEdit(m, ['pick', [10, 10, 0]], [10, 10]);                  // the user's own pick: removed, nothing else
assert.deepEqual(m.picks, [[500, 500, 1], [900, 900, 1]]);
assert.deepEqual(m.rejected, []);                               // (a click taken back is not a rejected suggestion)
assert.equal(m.state, 'reviewed'); assert.equal(m.output, null);
m = fresh();
clickEdit(m, ['out', [10, 10, 1]], [10, 10]);                   // the same pick, hit as a row of the run's result
assert.deepEqual(m.picks, [[500, 500, 1], [900, 900, 1]]); assert.deepEqual(m.rejected, []);
m = fresh();
clickEdit(m, ['out', [900, 900, 0]], [900, 900]);               // a pick of the trained picker: removed and rejected
assert.deepEqual(m.picks, [[10, 10, 0], [500, 500, 1]]);        // the user's click is still a click (source 0)
assert.deepEqual(m.rejected, [[900, 900]]);
m = fresh();
clickEdit(m, null, [300, 300]);                                 // a new pick: the result becomes the user's, all kept
assert.deepEqual(m.picks, [[10, 10, 0], [500, 500, 1], [900, 900, 1], [300, 300, 0]]);
m = {picks: [], rejected: [], state: '', output: [[10, 10, 1], [20, 20, 2], [30, 30, 0]]};   // sources of the run
adoptOutput(m);
assert.deepEqual(m.picks, [[10, 10, 0], [20, 20, 1], [30, 30, 1]]);
m = {picks: [[10, 10, 0], [50, 50, 1]], rejected: [], state: 'suggested', output: null};      // no result shown
clickEdit(m, ['sug', [70, 70]], [70, 70]); clickEdit(m, ['pick', [50, 50, 1]], [50, 50]);
assert.deepEqual(m.picks, [[10, 10, 0]]); assert.deepEqual(m.rejected, [[70, 70], [50, 50]]);
assert.equal(m.state, 'suggested');
""")


def test_finish_waits_for_the_save():
    """picker.js saveQueue (under node): Finish asks save() before it starts a run. With an autosave in flight it
    waits for it (it returned at once: the run read the picks before the save); after a failed save it answers
    false, so nothing is started with older picks; the next try sends again."""
    _node_picker(r"""
(async () => {
  const log = []; let fail = false, release = null;
  const sq = saveQueue(() => new Promise((ok, no) => { log.push('send'); release = () => { log.push('sent'); fail ? no(new Error('offline')) : ok(); }; }));
  assert.equal(await sq.flush(), true); assert.deepEqual(log, []);          // nothing to save
  sq.mark();
  const auto = sq.flush();                                                  // the autosave: on its way
  let finished = null;
  const finish = sq.flush().then(v => { log.push('finish'); finished = v; });   // Finish, while it is
  await new Promise(r => setTimeout(r, 20));
  assert.equal(finished, null);                                             // waits
  release(); await auto; await finish;
  assert.deepEqual(log, ['send', 'sent', 'finish']); assert.equal(finished, true);
  sq.mark(); fail = true;                                                   // the save fails
  const a2 = sq.flush(), f2 = sq.flush();
  await new Promise(r => setTimeout(r, 20)); release();
  assert.equal(await a2, false);
  await new Promise(r => setTimeout(r, 20)); release();                      // Finish tried once more: fails too
  assert.equal(await f2, false); assert.equal(sq.dirty, true);
  fail = false;
  const a3 = sq.flush(); await new Promise(r => setTimeout(r, 20)); release();
  assert.equal(await a3, true); assert.equal(sq.dirty, false);
  // a pick made while Finish's save is on its way: sent too before Finish is told everything is saved
  log.length = 0; sq.mark();
  let done = null;
  const f4 = sq.flush().then(v => { done = v; });
  await new Promise(r => setTimeout(r, 20));
  sq.mark(); release();                                                     // (the edit, then the first save lands)
  await new Promise(r => setTimeout(r, 20));
  assert.equal(done, null); assert.deepEqual(log, ['send', 'sent', 'send']);   // not answered yet: a second save
  release(); await f4;
  assert.equal(done, true); assert.equal(sq.dirty, false);
  // edits of two micrographs waiting at once (a click on one while the next loads, then one on the next): both sent;
  // when the first fails both stay, and the next try sends both
  const sent = []; let down = true;
  const q2 = saveQueue(async m => { if (down) throw new Error('offline'); sent.push(m.stem); });
  const A = {stem: 'a'}, B = {stem: 'b'};
  q2.mark(A); q2.mark(B); q2.mark(A);
  assert.equal(await q2.flush(), false); assert.deepEqual(q2.waiting().map(m => m.stem), ['a', 'b']);
  down = false;
  assert.equal(await q2.flush(), true); assert.deepEqual(sent, ['a', 'b']); assert.equal(q2.dirty, false);
})().catch(e => { console.error(e); process.exit(1); });
""")


def test_finish_saves_again_before_it_queues_the_run():
    """picker.js finishRun (under node), with the page's own saveQueue: a pick made after the first save - while the
    question is open or the score range is stored - is saved before the run is queued, and when that save fails
    nothing is queued. Declined: nothing saved again, nothing queued."""
    _node_picker(r"""
(async () => {
  const run = async (opts) => {
    const log = []; let fail = false;
    const sq = saveQueue(async () => { log.push('save'); if (fail) throw new Error('offline'); });
    sq.mark();
    const how = await finishRun({
      save: () => sq.flush(),
      ask: async () => { log.push('ask'); return opts.yes !== false; },
      before: async () => { log.push('range'); if (opts.edit) sq.mark(); fail = !!opts.offline; },
      post: async () => { log.push('run'); },
    });
    return [how, log, sq.dirty];
  };
  assert.deepEqual(await run({}), ['started', ['save', 'ask', 'range', 'run'], false]);
  assert.deepEqual(await run({edit: true}), ['started', ['save', 'ask', 'range', 'save', 'run'], false]);
  assert.deepEqual(await run({edit: true, offline: true}), ['unsaved', ['save', 'ask', 'range', 'save'], true]);
  assert.deepEqual(await run({yes: false}), ['declined', ['save', 'ask'], false]);
  const first = [];                                             // the first save fails: not even asked
  const sq = saveQueue(async () => { throw new Error('offline'); }); sq.mark();
  assert.equal(await finishRun({save: () => sq.flush(), ask: async () => first.push('ask'), before: async () => {}, post: async () => first.push('run')}), 'unsaved');
  assert.deepEqual(first, []);
})().catch(e => { console.error(e); process.exit(1); });
""")
    import re
    from pathlib import Path
    src = (Path(__file__).parents[1] / "celeris/web/picker.js").read_text(encoding="utf-8")
    body = re.search(r"const runAll = async mode => \{.*?\n  \};", src, re.S).group(0)     # the page's Finish uses it
    assert "await finishRun({" in body and "post: async () =>" in body and body.count("/run'") == 1


def test_additions_are_held_to_the_users_own_picks():
    """own_limits / cap_additions: on a micrograph the user picked, nothing is added that scores under the 10th
    percentile of the scores the model gives the user's own picks (never under the job's threshold), and the additions
    stay within 2 x the user's count unless they score at least the lower quartile of the user's picks."""
    mine = np.linspace(0.50, 0.90, 41)                                   # the model's scores of 41 clicked picks
    clicked = np.ones(41, bool)
    lo, sure, what = mp.own_limits(mine, clicked, None, th=0.2)
    assert what == "clicked" and lo == pytest.approx(0.54) and sure == pytest.approx(0.60)
    assert mp.own_limits(mine, clicked, None, th=0.7)[0] == 0.7           # never under the job's threshold
    few = np.r_[0.8, 0.7, np.nan, np.nan]                                # 2 scored picks: the training's scores instead
    assert mp.own_limits(few, np.ones(4, bool), mine, th=0.2) == (pytest.approx(0.54), pytest.approx(0.60), "training")
    assert mp.own_limits(few, np.ones(4, bool), None, th=0.2) == (0.2, float("inf"), "none")
    acc = np.r_[np.full(6, 0.9), np.linspace(0.3, 0.5, 3)]               # 6 accepted, 3 clicked: all the picks' scores
    assert mp.own_limits(acc, np.r_[np.zeros(6, bool), np.ones(3, bool)], None, th=0.2)[2] == "picks"
    # a weak picker: 300 candidates over the lowest score but none as good as the user's: 2 x 40 added, the best ones
    score = np.r_[np.linspace(0.541, 0.599, 300), np.full(40, 0.8)]
    add = np.r_[np.ones(300, bool), np.zeros(40, bool)]                  # (the last 40 rows: the user's own)
    out = mp.cap_additions(score, add, 40, sure)
    assert out.sum() == 80 and not out[300:].any() and score[out].min() > np.sort(score[:300])[-81]
    # a good picker: 200 candidates scoring as the user's picks do: all added, whatever the user's count
    good = mp.cap_additions(np.full(200, 0.75), np.ones(200, bool), 5, sure)
    assert good.sum() == 200
    assert mp.cap_additions(np.full(200, 0.55), np.ones(200, bool), 5, sure).sum() == 10
    assert mp.cap_additions(np.zeros(0), np.zeros(0, bool), 5, sure).sum() == 0
