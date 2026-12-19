# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ManualPick: an asymmetric object projected into noisy, CTF-flipped synthetic micrographs. Picks on one micrograph
train templates that find the particles of the others (suggestions and Pick all), the reviewed micrograph keeps
exactly its picks, the rejected suggestions set the threshold, and Extract reads the job like a Pick job's output.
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
    p1 = prj.picks(j, 1)
    assert p1["keep"].sum() == 40
    assert np.allclose(np.sort(p1["xy_a"][:, 0]), np.sort(np.round(mine[:, 0], 1)), atol=0.06)    # as picked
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
    assert mp.load_state(j)["mics"]["4"]["zones"] == [[5.0, 5.0, 5.0, -1]]
    # Extract takes it as a Pick job's output
    ex = new_job(prj, "Extract", {"picks": j.id}, {"particle_a": str(D)})
    pl.run(prj, [ex])
    n = sum(int(prj.picks(j, m)["keep"].sum()) for m in range(1, 5))
    assert prj.summary_of(ex)["particles"] == n
    # the micrograph panel sees the picks of an Extract made from it
    from celeris.micview import family
    assert family(prj, ex)["pick"].id == j.id
    json.dumps(mp.load_state(j))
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
    mp.queue_run(prj, j2)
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
