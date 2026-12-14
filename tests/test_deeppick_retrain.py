# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""DeepPick retrained from a 2D selection of its own picks, and the training loss (CPU, a few seconds; tiny networks):
the loss rule (picknet.choose_loss: nnPU only for sparse labels, the particles per micrograph estimated when not given),
the route (a Select of 2D classes of a DeepPick's picks retrains that picker: picker_of, the job's retrain_of and label,
the "Retrain picker from this selection" suggestion on the Select and on the DeepPick page), the negatives of earlier
rounds carried forward (earlier_negatives; off with carry_negatives) only from rounds on the same micrographs (frame_of,
frame_mismatch: another MotionCtf with flip_y changed or another pixel size is skipped with the reason; good particles
on other micrographs are refused), the estimated count's interval, and start "picker" fine-tuning the picker's own
network.

    pytest -q tests/test_deeppick_retrain.py
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import deeppick as dp
from celeris import jobs
from celeris import jobinputs as ji
from celeris import picknet as pn
from celeris import scheduler
from celeris.jobspec import params_of
from celeris.project import Project

APIX, SIZE, DIAM = 4.0, 384, 120.0


# ------------------------------------------------------------------------------------------------ the loss
def test_choose_loss_rule():
    assert pn.choose_loss("bce", 200, 100, 40.0)[0] == "bce"
    assert pn.choose_loss("auto", 50, 20, 40.0)[0] == "bce"              # too few: no gain measured (50 labels: mixed)
    assert pn.choose_loss("auto", 5000, 100, 40.0)[0] == "bce"           # many labels: near complete
    assert pn.choose_loss("auto", 200, 100, 40.0)[0] == "nnpu"           # 2 of 40 per micrograph: sparse
    assert pn.choose_loss("auto", 600, 20, 40.0)[0] == "bce"             # 30 of 40 per micrograph: near complete
    assert pn.choose_loss("auto", 200, 100, 0.0)[0] == "estimate"        # nothing given: estimated first
    assert pn.choose_loss("nnpu", 5000, 100, 0.0)[0] == "estimate"       # asked for: estimated when not given
    assert pn.choose_loss("nnpu", 5000, 100, 40.0)[0] == "nnpu"
    with pytest.raises(ValueError):
        pn.choose_loss("focal", 200, 100, 40.0)


def _micrograph(rng, n=30, size=640, apix=4.0, d=DIAM):
    img = rng.normal(0, 1.0, (size, size)).astype(np.float32)
    yy, xx = np.mgrid[:size, :size]
    pts = []
    r = d / 2 / apix
    while len(pts) < n:
        c = rng.uniform(2 * r, size - 2 * r, 2)
        if all(np.hypot(*(c - q)) > 2.2 * r for q in pts):
            pts.append(c)
    for x, y in pts:
        img -= 2.5 * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / r ** 2) ** 3)
    return torch.as_tensor(img), apix, np.array(pts) * apix


def test_fine_tune_loss_auto(monkeypatch):
    """Sparse labels without the user's count: a BCE network first, the particles per micrograph estimated from its picks,
    then nnPU with that prior; labels covering every particle stay BCE (one training)."""
    monkeypatch.setattr(pn, "PU_POSITIVES", (5, 1000))
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    mics = [_micrograph(rng) for _ in range(4)]
    get = lambda m: (mics[m][0], mics[m][1], None)                                  # noqa: E731
    trained = []
    real = pn.train

    def train(samples, net=None, steps=0, **kw):
        trained.append((kw.get("loss_kind"), [s.prior for s in samples]))
        return real(samples, net, steps, **kw)
    monkeypatch.setattr(pn, "train", train)
    sparse = {m: mics[m][2][:4] for m in range(3)}                                  # 4 of 30 labelled
    net, th, info = pn.fine_tune(None, get, [0, 1, 2], sparse, {}, DIAM, None, True, 20, 0, "cpu", log=lambda *a: None,
                                 loss="auto", estimate_ids=[3])
    assert [k for k, _ in trained] == ["bce", "pu"], trained
    assert info["loss"] == "nnpu" and info["expected_estimated"] >= 0 and 0 < info["prior"] <= 0.5
    assert all(p > 0 for p in trained[1][1])                                          # each micrograph's prior set
    n, iv = info["held_back_scored"], info["expected_interval"]                     # the count's 95 % interval
    assert (iv is None) == (n < 2)
    if iv is not None:
        assert iv[0] <= info["expected_estimated"] + 0.05 <= iv[1] + 0.1
    trained.clear()
    full = {m: mics[m][2] for m in range(3)}                                        # every particle labelled
    net, th, info = pn.fine_tune(None, get, [0, 1, 2], full, {}, DIAM, None, True, 20, 0, "cpu", log=lambda *a: None,
                                 loss="auto", expected=30.0)
    assert [k for k, _ in trained] == ["bce"] and info["loss"] == "bce" and "near complete" in info["loss_why"]
    trained.clear()
    net, th, info = pn.fine_tune(None, get, [0, 1, 2], sparse, {}, DIAM, None, True, 20, 0, "cpu", log=lambda *a: None,
                                 loss="nnpu", expected=30.0)               # the user's count: one nnPU training
    assert [k for k, _ in trained] == ["pu"] and info["expected_used"] == 30.0


def test_nnpu_without_an_estimate_falls_back_to_bce(monkeypatch):
    """loss nnpu without the user's count and no held-back good particle to estimate it from (a few labels: none held
    back): the estimate is 0, and nnPU at the prior's 1e-4 floor learned nothing (summary: "100000% of the expected
    particles labelled") - the BCE network is kept and the summary says why."""
    monkeypatch.setattr(pn, "HOLD_BACK", 0.0)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    mics = [_micrograph(rng) for _ in range(4)]
    get = lambda m: (mics[m][0], mics[m][1], None)                                  # noqa: E731
    trained = []
    real = pn.train

    def train(samples, net=None, steps=0, **kw):
        trained.append(kw.get("loss_kind"))
        return real(samples, net, steps, **kw)
    monkeypatch.setattr(pn, "train", train)
    net, th, info = pn.fine_tune(None, get, [0, 1, 2], {m: mics[m][2][:1] for m in range(3)}, {}, DIAM, None, True, 20,
                                 0, "cpu", log=lambda *a: None, loss="nnpu", estimate_ids=[3])
    assert trained == ["bce"], trained
    assert info["loss"] == "bce" and "could not be estimated" in info["loss_why"] and "prior" not in info, info


def test_interval_note():
    """The count's uncertainty is said in loss_why when its interval spans more than 2x or rests on few particles."""
    assert pn.interval_note(10, 20.0, 39.0) == ""
    assert "interval 10 - 40" in pn.interval_note(10, 10.0, 40.0)
    assert "3 held-back" in pn.interval_note(3, 29.0, 30.0)
    assert "no interval" in pn.interval_note(1, None, None)


def test_estimate_expected_counts_picks():
    """Elkan & Noto at the peaks: three bumps scoring as the held-back particles count 3; a share c twice that, half."""
    img = torch.zeros(128, 128)
    net = SimpleNamespace()
    import celeris.picknet as m
    prob = torch.zeros(128, 128)
    for y, x in ((30, 30), (64, 90), (100, 40)):
        prob[y - 2:y + 3, x - 2:x + 3] = 0.9
    orig = m.score_map
    try:
        m.score_map = lambda n, i, smooth=1.0: prob
        c = 1 / (1 + np.exp(-np.log(0.9 / 0.1)))                       # the held-back particles score as the bumps
        assert pn.estimate_expected(net, [(img, 4.0)], 0.0, c, 40.0, "cpu") == pytest.approx(3, abs=1e-3)
        c2 = 1 / (1 + np.exp(-(np.log(0.9 / 0.1) - 2.0)))              # labelled share with a shift of 2
        assert pn.estimate_expected(net, [(img, 4.0)], 2.0, c2, 40.0, "cpu") == pytest.approx(3, abs=1e-3)
        assert pn.estimate_expected(net, [(img, 4.0)], 0.0, 2 * c, 40.0, "cpu") == pytest.approx(1.5, abs=1e-3)
        assert pn.estimate_expected(net, [(img, 4.0)], 0.0, 0.0, 40.0, "cpu") == 0
        est, lo, hi = pn.estimate_interval(net, [(img, 4.0)], 0.0, c, dict(n_held=10, c_lo=c / 2, c_hi=2 * c), 40.0, "cpu")
        assert (est, lo, hi) == (pytest.approx(3, abs=1e-3), pytest.approx(1.5, abs=1e-3), pytest.approx(3, abs=1e-3))
        assert pn.estimate_interval(net, [(img, 4.0)], 0.0, c, dict(n_held=1), 40.0, "cpu")[1:] == (None, None)
    finally:
        m.score_map = orig


# ------------------------------------------------------------------------------------------------ the route
def _project(tmp_path, n_movies=2):
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    mids = sorted(int(m) for m in p.movies(imp)["id"])
    for m in mids:
        r = np.random.default_rng(m)
        img = r.normal(0, 1, (SIZE, SIZE)).astype(np.float32)
        j = p.job(mc.id)
        path = j.per_movie("Micrographs", p.movie(m), ".mrc")
        p.write_mrc(path, img, APIX)
        p.add_micrograph(j, m, path, APIX, img.shape, SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0,
                                                                     fit_res_a=5.0))
    p.set_status(p.job(mc.id), "finished", dict(micrographs=len(mids)))
    return p, p.job(mc.id), mids


def _picker(p, mc, positives, label):
    """A finished DeepPick that trained a tiny network on `positives`."""
    j = p.new_job("DeepPick", dict(params_of(dp.DeepPickSettings(diameter_a=DIAM)), micrographs=mc.id,
                                   positives=positives.id, threshold_used=0.3, threshold_auto=0.3), [mc, positives], label)
    torch.manual_seed(0)
    torch.save(pn.PickNet((8, 8, 8, 8, 8)).state_dict(), p.job(j.id).out("picknet.pt"))
    p.set_status(p.job(j.id), "finished", dict(picks=10, model="new", positives=10))
    return p.job(j.id)


def _selection(p, mc, picker, mids, base, label, n=40):
    """picker's picks -> Extract -> Class2D (4 classes) -> Select of classes 1-2 (rejected 3-4)."""
    ex = p.new_job("Extract", dict(picks=picker.id, micrographs=mc.id, particle_a=DIAM), [picker], f"{label}_ex")
    uid = np.arange(base, base + n, dtype=np.int64)
    mv = np.array([mids[i % len(mids)] for i in range(n)], np.uint32)
    p.table(ex, "particles").write(dict(uid=uid, x_a=(100 + 20 * np.arange(n)).astype(np.float32) % 1400 + 50,
                                        y_a=np.full(n, 300.0 + base / 10, np.float32)), mv)
    p.set_status(ex, "finished", dict(particles=n))
    c2 = p.new_job("Class2D", params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=4), [ex], f"{label}_c2")
    p.table(c2, "particles").write(dict(uid=uid, cls=(np.arange(n) % 4).astype(np.int16)), mv)
    p.write_mrc(c2.out("classes.mrcs"), np.zeros((4, 8, 8), np.float32), 1.0)
    p.set_status(c2, "finished", dict(particles=n, classes=4))
    return jobs.select_classes(p, c2, [1, 2], label=label)


@pytest.fixture
def chain(tmp_path):
    p, mc, mids = _project(tmp_path)
    hand = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=DIAM), [mc], "hand")
    p.set_status(hand, "finished", dict(picks=5))
    d0 = _picker(p, mc, hand, "r0")
    s1 = _selection(p, mc, d0, mids, 0, "sel1")
    return SimpleNamespace(p=p, mc=mc, mids=mids, hand=hand, d0=d0, s1=s1)


def test_picker_and_retrain_job(chain):
    p = chain.p
    assert dp.picker_of(p, chain.s1).id == chain.d0.id
    assert dp.picker_of(p, chain.hand) is None and dp.picker_of(p, p.job(int(chain.s1.params["rejected_job"]))) is None
    j = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings())
    assert j.params["retrain_of"] == chain.d0.id and j.label == f"retrain{chain.d0.id:03d}"
    k = jobs.new_job(p, "DeepPick", {"micrographs": chain.mc.id, "positives": chain.s1.id},
                     {"loss": "nnpu", "expected_per_micrograph": 30})                  # the form's route
    assert k.params["retrain_of"] == chain.d0.id and k.params["loss"] == "nnpu"
    with pytest.raises(ValueError, match="start picker"):            # no picker behind hand picks
        dp.deeppick_job(p, chain.mc, chain.hand, dp.DeepPickSettings(start="picker"))


def test_retrain_suggestions(chain):
    p = chain.p
    sug = ji.suggest_next(p, chain.s1.id)
    r = [x for x in sug if x.get("title") == ji.RETRAIN_TITLE]
    assert len(r) == 1 and r[0]["type"] == "DeepPick" and r[0]["inputs"]["positives"] == chain.s1.id
    assert r[0]["inputs"]["micrographs"] == chain.mc.id and chain.d0.name in r[0]["why"]
    first = ji.suggest_next(p, chain.d0.id)[0]                       # the picker's page: retrain first
    assert first.get("title") == ji.RETRAIN_TITLE and first["inputs"]["positives"] == chain.s1.id
    rej = p.job(int(chain.s1.params["rejected_job"]))                # the left-out half suggests nothing
    assert ji.suggest_next(p, rej.id) == []
    j = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings())  # once retrained from it: not suggested again
    p.set_status(j, "finished", {})
    assert all(x.get("title") != ji.RETRAIN_TITLE for x in ji.suggest_next(p, chain.d0.id))
    plain = ji.suggest_next(p, chain.hand.id)                         # a Pick: no retrain
    assert all(x.get("title") != ji.RETRAIN_TITLE for x in plain)


def _run(p, j, monkeypatch):
    got = {}

    def fake(net, get_mic, train_ids, pos, neg, diam, optics, dark, steps, seed, dev, log=print, **kw):
        got.update(net=net, pos=pos, neg=neg, kw=kw)
        torch.manual_seed(0)
        return pn.PickNet((8, 8, 8, 8, 8)).to(dev), 0.4, dict(positives=sum(map(len, pos.values())), loss="bce",
                                                      negatives=sum(map(len, neg.values())))
    monkeypatch.setattr(pn, "fine_tune", fake)
    dp.run_deeppick(p, j, log=lambda *a: None)
    return got


def test_negatives_carried_forward(chain, monkeypatch):
    """Round 2 (a Select of the retrained picker's picks) keeps round 1's rejected classes as negatives; off with
    carry_negatives; the summary says how many and from where."""
    p = chain.p
    d1 = _picker(p, chain.mc, chain.s1, "r1")
    s2 = _selection(p, chain.mc, d1, chain.mids, 1000, "sel2")
    carried, names, skipped = dp.earlier_negatives(p, s2, chain.mc)
    assert names == [chain.s1.name] and sum(map(len, carried.values())) == 20 and skipped == []   # sel1's classes 3-4
    assert dp.earlier_negatives(p, chain.s1) == ({}, [], [])                        # round 1: hand picks before it
    j = dp.deeppick_job(p, chain.mc, s2, dp.DeepPickSettings(diameter_a=DIAM))
    got = _run(p, j, monkeypatch)
    assert sum(map(len, got["neg"].values())) == 40 and got["net"] is None          # 20 own + 20 carried; scratch
    s = p.summary_of(p.job(j.id))
    assert s["negatives_carried"] == 20 and s["carried_from"] == [chain.s1.name] and s["retrain_of"] == d1.name
    j2 = dp.deeppick_job(p, chain.mc, s2, dp.DeepPickSettings(diameter_a=DIAM, carry_negatives=False), label="nc")
    got = _run(p, j2, monkeypatch)
    assert sum(map(len, got["neg"].values())) == 20


def _motion_again(p, mc, label, apix=APIX, flip_y=False):
    """Another MotionCtf of the same movies: the same micrographs, at another pixel size or read y-flipped."""
    j = scheduler.queue_job(p, "MotionCtf", dict(movies=int(mc.params["movies"])),
                            dict(apix=1.0, dose_total=40, figures="none", flip_y=flip_y), label=label)
    j = p.job(j.id)
    for _, r in p.micrographs(mc).iterrows():
        m = int(r.movie_id)
        img = np.zeros((SIZE, SIZE), np.float32)
        path = j.per_movie("Micrographs", p.movie(m), ".mrc")
        p.write_mrc(path, img, apix)
        p.add_micrograph(j, m, path, apix, img.shape, SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0,
                                                                     fit_res_a=5.0))
    p.set_status(j, "finished", dict(micrographs=len(p.micrographs(mc))))
    return p.job(j.id)


def test_negatives_carried_only_on_the_same_micrographs(chain, monkeypatch):
    """Positions are Å on a MotionCtf job's micrographs: a round on another MotionCtf of the same movies is carried
    only when it reads them the same way (flip_y) at the same pixel size; otherwise its negatives are left out, the
    summary and the log say why. Good particles on other micrographs are refused when the job is made and when it runs."""
    p = chain.p
    same = _motion_again(p, chain.mc, "mc_same")
    flipped = _motion_again(p, chain.mc, "mc_flip", flip_y=True)
    binned = _motion_again(p, chain.mc, "mc_bin2", apix=2 * APIX)
    assert dp.frame_mismatch(p, chain.mc, same) == ""
    assert "flip_y" in dp.frame_mismatch(p, chain.mc, flipped)
    assert "Å/px" in dp.frame_mismatch(p, chain.mc, binned)
    assert dp.frame_of(p, chain.s1).id == chain.mc.id and dp.frame_of(p, chain.d0).id == chain.mc.id
    stand_in = p.new_job("MotionCtf", dict(imported=True, apix=APIX), [], "imported")    # flip_y not recorded:
    p.add_micrograph(stand_in, chain.mids[0], "x.mrc", APIX, (SIZE, SIZE),              # pixel size only
                     SimpleNamespace(defocus_u=1.0, defocus_v=1.0, angle=0.0, fit_res_a=5.0))
    assert dp.frame_mismatch(p, stand_in, flipped) == "" and "Å/px" in dp.frame_mismatch(p, stand_in, binned)
    for mc2, carried_ok in ((same, True), (flipped, False)):
        d1 = _picker(p, mc2, chain.s1, f"r1_{mc2.label}")       # round 1 picked on the new micrographs
        s2 = _selection(p, mc2, d1, chain.mids, 2000 + 100 * mc2.id, f"sel2_{mc2.label}")
        assert dp.frame_of(p, s2).id == mc2.id
        carried, names, skipped = dp.earlier_negatives(p, s2, mc2)
        if carried_ok:
            assert names == [chain.s1.name] and not skipped
        else:
            assert names == [] and carried == {} and skipped[0][0] == chain.s1.name and "flip_y" in skipped[0][1]
        j = dp.deeppick_job(p, mc2, s2, dp.DeepPickSettings(diameter_a=DIAM))
        lines = []
        got = {}

        def fake(net, get_mic, train_ids, pos, neg, diam, optics, dark, steps, seed, dev, log=print, **kw):
            got.update(neg=neg)
            return pn.PickNet((8, 8, 8, 8, 8)).to(dev), 0.4, dict(loss="bce")
        monkeypatch.setattr(pn, "fine_tune", fake)
        dp.run_deeppick(p, j, log=lines.append)
        summ = p.summary_of(p.job(j.id))
        assert sum(map(len, got["neg"].values())) == (40 if carried_ok else 20)
        if carried_ok:
            assert summ["negatives_carried"] == 20 and "negatives_skipped" not in summ
        else:
            assert summ["negatives_skipped"][0]["select"] == chain.s1.name and "flip_y" in summ["negatives_skipped"][0]["why"]
            assert any("not carried" in str(x) for x in lines)
        with pytest.raises(ValueError, match="other micrographs"):              # s2's particles are on mc2's frame
            dp.deeppick_job(p, binned, s2, dp.DeepPickSettings(diameter_a=DIAM), label=f"bad_{mc2.label}")
        if not carried_ok:
            with pytest.raises(ValueError, match="other micrographs"):
                jobs.new_job(p, "DeepPick", {"micrographs": chain.mc.id, "positives": s2.id}, {"diameter_a": DIAM})


def test_start_picker_fine_tunes_its_network(chain, monkeypatch):
    p = chain.p
    j = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings(diameter_a=DIAM, start="picker", loss="nnpu",
                                                                   expected_per_micrograph=12))
    got = _run(p, j, monkeypatch)
    ref = dp.load_network(chain.d0.find("picknet.pt"))
    assert got["net"] is not None and all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(got["net"].state_dict().values(),
                                                                             ref.state_dict().values()))
    assert got["kw"]["loss"] == "nnpu" and got["kw"]["expected"] == 12.0 and chain.d0.name in got["kw"]["what"]
    assert p.summary_of(p.job(j.id))["model"] == "retrained"


def test_start_picker_refuses_a_missing_network_file(chain, monkeypatch):
    """start "picker" whose picker trained a network whose picknet.pt is gone: the general model was loaded in its
    place, silently, and the log still said "retraining <picker>'s network". It is refused, as reused_network does."""
    p = chain.p
    os.remove(chain.d0.find("picknet.pt"))
    j = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings(diameter_a=DIAM, start="picker"))
    with pytest.raises(ValueError, match="picknet.pt"):
        _run(p, j, monkeypatch)


# ------------------------------------------------------------------------------------------------ retrain routes
RES = {1: 8.0, 2: 12.0, 3: 6.0, 4: 20.0}           # class resolutions (A) of _selection's 4 classes (kept: 1, 2)


def _scored(p, chain, low=(0, 4)):
    """chain's Class2D given class resolutions; its picker's picks at every particle, scored 0.9 (particles `low`: 0.2)."""
    sel = chain.s1
    c2 = p.job(int(sel.params["source"]))
    p.write_summary(c2, dict(p.summary_of(c2), table=[dict(cls=k, particles=10, res_a=r) for k, r in RES.items()]))
    ex = p.ancestor(c2, ("Extract",))
    e = p.table(ex, "particles").read(["uid", "x_a", "y_a"])
    score = np.full(len(e["uid"]), 0.9, np.float32)
    score[list(low)] = 0.2
    p.table(chain.d0, "picks").write(dict(x_a=e["x_a"], y_a=e["y_a"], score=score, keep=np.ones(len(score), np.uint8)),
                                     np.asarray(e["movie"], np.uint32))
    return e


def _run_route(p, j, monkeypatch):
    got = {}

    def fake(net, get_mic, train_ids, pos, neg, diam, optics, dark, steps, seed, dev, log=print, **kw):
        got.update(net=net, pos=pos, neg=neg, steps=steps, kw=kw)
        return pn.PickNet((8, 8, 8, 8, 8)).to(dev), 0.4, dict(loss="bce")
    monkeypatch.setattr(pn, "fine_tune", fake)
    dp.run_deeppick(p, j, log=lambda *a: None)
    return got


def test_retrain_route_settings_and_migrate(chain):
    """New jobs store the current settings_version with retrain_route "selection" (the default); a job stored before the setting
    (version 1) reads as "selection", the route it ran; a stored route is kept."""
    p = chain.p
    assert dp.DeepPickSettings().retrain_route == "selection" and dp.DeepPickSettings.VERSION >= 2
    k = jobs.new_job(p, "DeepPick", {"micrographs": chain.mc.id, "positives": chain.s1.id}, {})
    assert k.params["settings_version"] == dp.DeepPickSettings.VERSION and k.params["retrain_route"] == "selection"
    assert dp.DeepPickSettings.migrate(dict(start="auto"), 1)["retrain_route"] == "selection"
    old = SimpleNamespace(params=dict(diameter_a=DIAM, start="auto"))              # version 1: no key, no version
    assert dp.settings_of(old, dp.DeepPickSettings).retrain_route == "selection"
    kt = SimpleNamespace(params=dict(diameter_a=DIAM, retrain_route="kept_top", settings_version=2))
    assert dp.settings_of(kt, dp.DeepPickSettings).retrain_route == "kept_top"
    with pytest.raises(ValueError):
        jobs.new_job(p, "DeepPick", {"micrographs": chain.mc.id, "positives": chain.s1.id},
                     {"retrain_route": "best"}, label="bad_route")


def test_retrain_route_kept_top(chain, monkeypatch):
    """kept_top: the general model fine-tuned (1,500 steps at 1e-4) on the kept classes at or better than their median
    resolution (classes 1, 2 kept at 8 / 12 A: class 1), less the picks the picker scored < 0.5; the rejected classes
    (3, 4) are the negatives; class 2 is unlabelled. The summary says so."""
    p = chain.p
    _scored(p, chain)
    j = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings(diameter_a=DIAM, retrain_route="kept_top"))
    got = _run_route(p, j, monkeypatch)
    assert got["net"] is not None and got["steps"] == dp.TOP_STEPS and got["kw"]["lr"] == dp.TOP_LR
    assert sum(map(len, got["pos"].values())) == 8 and sum(map(len, got["neg"].values())) == 20
    s = p.summary_of(p.job(j.id))
    assert s["positives_from"] == "kept_top" and s["top_classes"] == [1] and s["dropped_low_score"] == 2
    assert p.job(j.id).params["retrain_route_used"] == "kept_top" and s["model"] == "fine-tuned"


def test_retrain_route_top_overrides_the_selection(chain, monkeypatch):
    """top (E3 as measured): the better half of ALL classes by resolution (median of 8 / 12 / 6 / 20 A = 10: classes 1
    and 3, class 3 rejected) are positives; negatives the rejected classes outside them (class 4)."""
    p = chain.p
    _scored(p, chain)
    j = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings(diameter_a=DIAM, retrain_route="top"))
    got = _run_route(p, j, monkeypatch)
    assert sum(map(len, got["pos"].values())) == 18 and sum(map(len, got["neg"].values())) == 10
    assert p.summary_of(p.job(j.id))["top_classes"] == [1, 3]


def test_retrain_route_selection_and_fallback(chain, monkeypatch):
    """selection (the default, and every job made before the setting): a new network on the kept classes, the rejected
    ones negatives. kept_top without class resolutions falls back to it and says why."""
    p = chain.p
    j = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings(diameter_a=DIAM))
    got = _run_route(p, j, monkeypatch)
    assert got["net"] is None and got["kw"]["lr"] is None
    assert sum(map(len, got["pos"].values())) == 20 and sum(map(len, got["neg"].values())) == 20
    old = p.new_job("DeepPick", dict(diameter_a=DIAM, start="auto", micrographs=chain.mc.id, positives=chain.s1.id,
                                     retrain_of=chain.d0.id), [chain.mc, chain.s1], "old_v1")     # version 1, no key
    _scored(p, chain)
    got = _run_route(p, old, monkeypatch)
    assert got["net"] is None and sum(map(len, got["pos"].values())) == 20       # the route it was made with
    c2 = p.job(int(chain.s1.params["source"]))
    p.write_summary(c2, dict(p.summary_of(c2), table=[dict(cls=k, particles=10, res_a=None) for k in RES]))
    fb = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings(diameter_a=DIAM, retrain_route="kept_top"),
                         label="fb")
    got = _run_route(p, fb, monkeypatch)
    assert got["net"] is None and "no resolution" in p.summary_of(p.job(fb.id))["route_fallback"]
    assert p.job(fb.id).params["retrain_route_used"] == "selection"


def test_retrain_route_that_cannot_run_is_said(chain, monkeypatch):
    """A non-default retrain_route on good particles that are no selection of a learned picker's picks (a Select's
    rejected half), or
    with a start other than auto, trains the selection route - and says so in the log and the summary."""
    p = chain.p
    lines = []

    def fake(net, get_mic, train_ids, pos, neg, diam, optics, dark, steps, seed, dev, log=print, **kw):
        return pn.PickNet((8, 8, 8, 8, 8)).to(dev), 0.4, dict(loss="bce")
    monkeypatch.setattr(pn, "fine_tune", fake)
    rej = p.job(int(chain.s1.params["rejected_job"]))
    j = dp.deeppick_job(p, chain.mc, rej, dp.DeepPickSettings(diameter_a=DIAM, retrain_route="kept_top"),
                        label="rej_top")
    dp.run_deeppick(p, j, log=lines.append)
    why = p.summary_of(p.job(j.id))["route_fallback"]
    assert "not a 2D selection" in why and any("retrain route kept_top" in str(x) for x in lines), lines
    assert "a new network on the selection" in why
    for start, says in (("scratch", "a new network on the selection"),
                        ("general", "the model in Celeris fine-tuned on the selection"),
                        ("picker", "the picker's network fine-tuned on the selection")):
        lines.clear()
        k = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings(diameter_a=DIAM, retrain_route="top",
                                                                       start=start), label=f"{start}_top")
        dp.run_deeppick(p, k, log=lines.append)
        fb = p.summary_of(p.job(k.id))["route_fallback"]
        assert f"start {start}" in fb and says in fb, fb             # the start that actually runs, not "a new network"
        assert any(says in str(x) for x in lines if "WARNING" in str(x)), lines
    plain = dp.deeppick_job(p, chain.mc, rej, dp.DeepPickSettings(diameter_a=DIAM), label="rej_sel")
    dp.run_deeppick(p, plain, log=lambda *a: None)
    assert "route_fallback" not in p.summary_of(p.job(plain.id))


@pytest.mark.parametrize("kind", ["TemplateMatch", "Pick"])
def test_diameter_from_a_template_match_positive(tmp_path, kind):
    """DeepPick with diameter_a 0 takes the positives' picking job's diameter: its own list of picking types left out
    TemplateMatch (PICK_TYPES has it), so positives from a TemplateMatch job (or a job below one) were refused with
    "set diameter_a"."""
    p = Project(str(tmp_path / "prj"))
    tm = p.new_job(kind, dict(diameter_a=180.0))
    below = p.new_job("Select", dict(source=tm.id), inputs=[tm.id])
    for j in (tm, below):
        assert dp._diameter(p, j.id, dp.DeepPickSettings()) == 180.0


def test_the_summary_keeps_the_particles_given_apart_from_those_trained_on(chain, monkeypatch):
    """The Training card showed the training's positives (after the held-back share) as "Particles given" and fell
    back to the capped training count for "Micrographs with them": DeepPick never wrote what was given. It records
    given_positives / given_micrographs; the card shows the general model or a reused network as not trained here."""
    import pathlib
    p = chain.p
    j = dp.deeppick_job(p, chain.mc, chain.s1, dp.DeepPickSettings(diameter_a=DIAM, train_micrographs=1))
    monkeypatch.setattr(pn, "fine_tune", lambda net, get_mic, train_ids, pos, neg, *a, **kw: (
        pn.PickNet((8, 8, 8, 8, 8)).to(a[5]), 0.4, dict(positives=15, training_micrographs=len(train_ids), held_back_scored=5)))
    dp.run_deeppick(p, j, log=lambda *a: None)
    s = p.summary_of(p.job(j.id))
    given = dp.positive_positions(p, chain.s1)
    assert s["given_positives"] == sum(len(v) for v in given.values()) == 20 and s["given_micrographs"] == 2
    assert s["positives"] == 15 and s["training_micrographs"] == 1
    js = (pathlib.Path(dp.__file__).parent / "web" / "dash.js").read_text(encoding="utf-8")
    assert "s.given_positives" in js and "s.model === 'general' || s.model === 'reused'" in js
