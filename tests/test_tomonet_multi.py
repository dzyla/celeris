# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The pretrained tomogram picker's training targets and inference (celeris/tomonet_multi.py), on the CPU."""
import numpy as np
import pytest
import torch

from celeris import tomonet_multi as tm


def _vol(classes=("ribosome", "apo-ferritin"), n=4, shape=(40, 64, 64), seed=0):
    g = np.random.default_rng(seed)
    data = g.normal(size=shape).astype(np.float16)
    picks = {c: np.c_[np.full(n, shape[0] / 2), g.uniform(10, shape[1] - 10, n), g.uniform(10, shape[2] - 10, n)]
             for c in classes}
    return tm.Volume(data=data, picks=picks, classes=tuple(classes))


def test_partial_labels_only_annotated_channels():
    v = _vol(("ribosome",))
    x, tg = tm.sample_batch([v], np.random.default_rng(0), 2, (32, 48, 48), torch.device("cpu"))
    assert x.shape == (2, 1, 32, 48, 48)
    for t in tg:
        assert set(t) <= {0, tm.CHANNELS.index("ribosome")}          # generic + the one annotated class


def test_other_class_cores_are_background():
    v = _vol(("ribosome", "apo-ferritin"), n=6)
    g = np.random.default_rng(1)
    found = False
    for _ in range(6):
        _, tg = tm.sample_batch([v], g, 1, (32, 48, 48), torch.device("cpu"))
        t = tg[0]
        ri, ai = tm.CHANNELS.index("ribosome"), tm.CHANNELS.index("apo-ferritin")
        if ri in t and ai in t and t[ai][1].any():
            y, peak, near, unl, neg, prior = t[ri]
            assert not (neg & near).any() and not (neg & unl).any()
            found |= bool(neg.any())
    assert found


def test_heat_peaks_at_points():
    G = torch.stack(torch.meshgrid(*[torch.arange(20.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    y, near, core = tm._heat(G, np.array([[10.0, 10.0, 10.0]]), np.array([12.0]))
    i = int(torch.argmax(y))
    assert tuple(G[i].tolist()) == (10.0, 10.0, 10.0) and float(y.max()) == 1.0
    assert near.sum() > core.sum() > 0


def test_loss_finite_and_heatmaps_shape(tmp_path):
    net = tm.MultiNet((4, 8, 16))
    v = _vol()
    x, tg = tm.sample_batch([v], np.random.default_rng(2), 2, (32, 32, 32), torch.device("cpu"))
    out = net(x).flatten(2)
    terms = [tm.focal_pu(out[b, ci], *t[ci][:4], t[ci][5], t[ci][4]) for b, t in enumerate(tg) for ci in t]
    L = torch.stack(terms).mean()
    assert torch.isfinite(L)
    L.backward()
    P = tm.heatmaps(net, v.data, window=32, dev=torch.device("cpu"))
    assert P.shape == (len(tm.CHANNELS),) + v.data.shape and float(P.min()) >= 0 and float(P.max()) <= 1
    idx, s = tm.picks(P, "ribosome", floor=0.0, max_n=10)
    assert idx.shape[1] == 3 and len(idx) == len(s)
    tm.save(net, str(tmp_path / "n.pt"))
    net2, info = tm.load(str(tmp_path / "n.pt"))
    assert info["channels"] == tm.CHANNELS
    with torch.no_grad():
        assert torch.allclose(net.half().float()(x), net2(x), atol=1e-2)


def test_prior_bounds():
    assert tm._prior(10, 1.0, 10 ** 6, 30) == 0.0
    assert 0 < tm._prior(100, 3.0, 10 ** 6, 30) <= 0.2


def _pretrained_project(tmp_path, monkeypatch):
    """A synthetic tomogram (20 balls, 40 x 128 x 128 at 10 Å), a star TomoPick of 15 of them, and a tiny network in
    place of the shipped one (tm.shipped_path)."""
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import project_volume
    from test_tomo_pick_extract import APIX, PSI, TILTS, ball, write_particles_star, write_relion_series
    monkeypatch.setattr(tm, "CROP", (16, 32, 32))
    monkeypatch.setattr(tm, "BATCH", 2)
    monkeypatch.setattr(tm, "WINDOW", 32)
    rng = np.random.default_rng(3)
    shape = (40, 128, 128)
    vol = np.zeros(shape, np.float32)
    balls = []
    while len(balls) < 20:
        c = np.array([rng.uniform(10, 118), rng.uniform(10, 118), rng.uniform(14, 26)])
        if all(np.linalg.norm(c - b) > 11 for b in balls):
            balls.append(c)
            ball(vol, c, 4.0, 1.0)
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shifts = np.zeros((len(TILTS), 2))
    ims = -project_volume(vol, APIX, A, shifts, (160, 160))
    ims += rng.normal(0, 0.5 * ims.std(), ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_p", ims, TILTS, shifts, 25000.0, APIX, (128, 128, 40))
    truth = np.array([[(b[0] - 64) * APIX, (b[1] - 64) * APIX, (b[2] - 20) * APIX] for b in balls])
    write_particles_star(str(tmp_path / "rel" / "pos.star"), "TS_p", truth[:15])
    torch.manual_seed(0)
    tm.save(tm.MultiNet((4, 8, 16)), str(tmp_path / "pre.pt"), data="test network",
            thresholds={"generic": 0.05, "ribosome": 0.04})
    monkeypatch.setattr(tm, "shipped_path", lambda: str(tmp_path / "pre.pt"))
    monkeypatch.setattr(tm, "_META", None)                              # (the metadata of this file, read once)
    from celeris import tomo_pick as tk
    monkeypatch.setattr(tk, "_VAL_TH", None)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=400.0, halves=False,
                                                                         size_a=(1280.0, 1280.0)))
    reg["TomoReconstruct"].run(P, j2)
    jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="star", star=str(tmp_path / "rel" / "pos.star")))
    reg["TomoPick"].run(P, jp)
    return P, reg, j2, jp


def test_pretrained_mode(tmp_path, monkeypatch):
    """TomoPick mode pretrained on the CPU: zero-shot (no positives; nothing saved; the generic class's warning),
    fine-tuned on positives (its network saved and reused by another job), a named class at its own diameter."""
    import pytest
    from celeris import tomo_pick as tk
    from celeris import tomojobs
    P, reg, j2, jp = _pretrained_project(tmp_path, monkeypatch)
    jz = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", diameter_a=80.0,
                                                                     steps=1500))   # (learned's default: no refusal)
    assert P.job(jz.id).name.endswith("pre_generic")
    sz = reg["TomoPick"].run(P, jz)
    assert sz["training"]["picked_class"] == "generic" and sz["training"]["data"] == "test network"
    assert not P.job(jz.id).find("tomonet_multi.pt")
    assert sz["threshold_rule"] == "validation" and sz["threshold"] == sz["threshold_validation"] == 0.05
    k = tm.overpick_count((40, 128, 128), (10.0, 10.0, 10.0), 80.0)     # (the generic over-pick floor)
    assert sz["overpick_floor"] == k and sz["picks"] >= min(k, sz["candidates"])
    assert any("pretrained network" in w for w in sz.get("warnings", ()))
    jc = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", pretrained_class="ribosome"))
    sc = reg["TomoPick"].run(P, jc)
    assert sc["training"]["picked_class"] == "ribosome" and not sc.get("warnings")
    jg = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", diameter_a=80.0,
                                                                     pretrained_threshold="fdr"))
    assert reg["TomoPick"].run(P, jg)["threshold_rule"] == "fdr"
    jf = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", diameter_a=80.0,
                                                                     positives=str(jp.id), finetune_steps=20))
    assert jp.id in [int(i) for i in P.job(jf.id).inputs]
    sf = reg["TomoPick"].run(P, jf)
    assert sf["training"]["positives"] + sf["training"]["held_back"] == 15 and sf["training"]["steps"] == 20
    assert sf["threshold_rule"] == "heldout"                            # (auto, fine-tuned)
    assert P.job(jf.id).find("tomonet_multi.pt") and sf["candidates"] > 0
    jr = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", network=str(jf.id),
                                                                     diameter_a=80.0, pretrained_threshold="heldout"))
    sr = reg["TomoPick"].run(P, jr)
    assert sr["training"]["network_of"] == jf.id and sr["candidates"] > 0
    assert len(tk.load_picks(P, jr, keep_only=False)[0]["x_a"]) == sr["candidates"]
    # a reused network whose file was fine-tuned for another class than the job's: refused when it runs
    f = P.job(jf.id).find("tomonet_multi.pt")
    net, info = tm.load(f)
    tm.save(net, f, **dict({k: v for k, v in info.items() if k not in ("widths", "channels", "input_apix")},
                           picked_class="ribosome"))
    jx = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", network=str(jf.id),
                                                                     diameter_a=80.0))
    with pytest.raises(ValueError, match="fine-tuned for ribosome"):
        reg["TomoPick"].run(P, jx)


def test_pretrained_refusals(tmp_path, monkeypatch):
    """What mode pretrained refuses when the job is made: an unknown class, generic without a diameter, positives and
    network together, the held-out threshold without positives, the input settings the network does not use, the
    learned mode's own settings, a network that is not a fine-tuned pretrained job (or of another class), and
    another job's pretrained network in mode learned."""
    import pytest
    from celeris import tomojobs
    P, reg, j2, jp = _pretrained_project(tmp_path, monkeypatch)
    jz = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", diameter_a=80.0))
    jf = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", diameter_a=80.0,
                                                                     positives=str(jp.id), finetune_steps=5))
    for bad, why in ((dict(pretrained_class="nothing", diameter_a=80.0), "pretrained_class"),
                     (dict(), "diameter"),
                     (dict(diameter_a=80.0, positives=str(jp.id), network=str(jf.id)), "not both"),
                     (dict(diameter_a=80.0, pretrained_threshold="heldout"), "heldout"),
                     (dict(diameter_a=80.0, pretrained_threshold="validation", positives=str(jp.id)), "fine-tuned"),
                     (dict(pretrained_class="groel", pretrained_threshold="validation"), "no validation threshold"),
                     (dict(diameter_a=80.0, pretrained_threshold="nothing"), "pretrained_threshold"),
                     (dict(diameter_a=80.0, finetune_steps=100), "trains nothing"),
                     (dict(diameter_a=80.0, train_series=("TS_p",)), "trains nothing"),
                     (dict(diameter_a=80.0, expected_factor=3.0), "trains nothing"),
                     (dict(diameter_a=80.0, steps=500), "steps"),             # (learned's: gated off here)
                     (dict(diameter_a=80.0, threshold_rule="heldout"), "threshold_rule"),
                     (dict(diameter_a=80.0, pick_apix=20.0), "pick_apix"),
                     (dict(diameter_a=80.0, highpass_a=500.0), "highpass_a"),
                     (dict(diameter_a=80.0, loss="mse"), "loss"),
                     (dict(diameter_a=80.0, membranes="7"), "membranes"),
                     (dict(diameter_a=80.0, negatives="7"), "negatives"),
                     (dict(diameter_a=80.0, network=str(jz.id)), "fine-tuned"),
                     (dict(pretrained_class="ribosome", network=str(jf.id)), "generic"),
                     (dict(diameter_a=80.0, network=str(jp.id)), "fine-tuned")):
        with pytest.raises(ValueError, match=why):
            tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="pretrained", **bad))
    with pytest.raises(ValueError, match="not a learned TomoPick job"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="learned", diameter_a=80.0,
                                                                    network=str(jf.id)))
    with pytest.raises(ValueError, match="pretrained_class"):          # (a pretrained setting in another mode)
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=80.0,
                                                                    pretrained_class="ribosome"))


TEST_DEPOSITIONS = {10000, 10003, 10300, 10334}       # (NOTICE 4a: the portal depositions the network was tested on)


def test_shipped_network_and_its_provenance():
    """The network shipped in the package: its size (under 10 MB), float16 weights of the channels the code names, the
    10 Å input; its training data stated as CC0 CryoET Data Portal datasets, each with its deposition, none of them a
    test deposition (and NOTICE 4a names both); a validation threshold for every channel but groel (no validation
    tomogram labels it)."""
    import os
    import re
    path = tm.shipped_path()
    assert os.path.isfile(path) and os.path.getsize(path) < 10e6
    net, info = tm.load(path)
    assert info["channels"] == tm.CHANNELS and tuple(info["widths"]) == tm.WIDTHS and info["input_apix"] == tm.APIX
    assert 4e6 < sum(p.numel() for p in net.parameters()) < 6e6
    assert all(p.dtype == torch.float16 for p in torch.load(path, weights_only=False)["model"].values())
    assert "CC0" in info["data"] and "CryoET Data Portal" in info["data"]
    named = {int(x) for x in re.findall(r"\b\d{5}\b", info["data"])}
    deps = {int(k): int(v) for k, v in info["training_depositions"].items()}
    assert set(deps) == named and len(named) == 10                       # every trained dataset has its deposition
    assert not set(deps.values()) & TEST_DEPOSITIONS                    # depositions against depositions
    notice = open(os.path.join(os.path.dirname(path), "licenses", "NOTICE"), encoding="utf-8").read()
    sec = notice[notice.index("tomopicknet.pt"):notice.index("5. Test data")]
    assert "CC0" in sec and all(str(d) in sec for d in named) and all(str(d) in sec for d in TEST_DEPOSITIONS)
    th = info["thresholds"]
    assert set(th) == set(tm.CHANNELS) - {"groel"} and all(0 < v < 1 for v in th.values())


def test_slabs_match_the_whole_map():
    """The slab paths on the CPU: heatmaps in forced slabs of 12 voxels equal the whole map; candidates searched in
    slabs (_picks_slabs) equal one search of the whole map."""
    from celeris import tomonet as tn
    torch.manual_seed(1)
    net = tm.MultiNet((4, 8, 16))
    v = np.random.default_rng(5).normal(size=(40, 48, 36)).astype(np.float32)
    cpu = torch.device("cpu")
    whole = tm.heatmaps(net, v, window=32, dev=cpu, channels=[0])
    parts = tm.heatmaps(net, v, window=32, dev=cpu, channels=[0], slab=12)
    assert torch.allclose(whole, parts, atol=1e-5)
    idx, sc = tn.candidates(whole[0], 3.0, 200, floor=0.0)
    X, s2 = tm._picks_slabs(whole[0], 3.0, 200, 0.0, cpu, slab=8)
    assert len(X) == len(idx) == 200 and np.allclose(idx, X) and np.allclose(sc, s2)


def test_heatmaps_planned_from_gpu_free(monkeypatch):
    """GPU memory for the heatmaps comes from engine.gpu_free (mocked here): each piece's maps plus one forward's
    activations (ACT_BYTES a window voxel, measured) stay within 90 % of it - a 10.5 GB card with 2.8 GB free ran out
    of memory when the forward was not counted; less memory: slabs, then batch 1 and smaller windows, then the host."""
    from celeris import gpu
    shape = (300, 1024, 1024)
    for free in (2.8e9, 1.2e9, 20e9):
        w, b, slab = tm.plan(shape, 1, tm.WINDOW, 2, free)
        assert slab >= 0
        n = slab + 2 * w if slab else max(shape)
        assert 5 * 4 * n * np.prod(shape) / max(shape) + tm.ACT_BYTES * b * w ** 3 <= 0.9 * free, (free, w, b, slab)
    assert tm.plan(shape, 1, tm.WINDOW, 2, 20e9)[2] == 0                 # (it fits whole)
    assert tm.plan(shape, 1, tm.WINDOW, 2, 2.8e9)[1] == 1               # (batch 1 beside slabs)
    assert tm.plan(shape, 1, tm.WINDOW, 2, 0.1e9)[2] == -1               # (the host)
    calls = []

    def fake(net, data, window, overlap, batch, flips, dev, chans):        # (records each piece; no network run)
        calls.append((tuple(data.shape), window, batch, dev.type))
        return torch.zeros((len(chans),) + tuple(data.shape))
    monkeypatch.setattr(tm, "_heatmaps", fake)
    monkeypatch.setattr(gpu, "is_gpu", lambda dev: True)
    net = tm.MultiNet((4, 8, 16))
    data = np.zeros((40, 300, 300), np.float32)
    monkeypatch.setattr(tm, "_free", lambda dev: 0.2e9)
    P = tm.heatmaps(net, data, dev=torch.device("cpu"), channels=[0])
    assert P.shape == (1,) + data.shape and len(calls) > 1               # slabs along the longest axis
    w, b, slab = tm.plan(data.shape, 1, tm.WINDOW, 2, 0.2e9)
    assert all(c[1] == w and c[2] == b and c[0][1] <= slab + 2 * w for c in calls)
    calls.clear()
    monkeypatch.setattr(tm, "_free", lambda dev: 0.05e9)
    tm.heatmaps(net, data, dev=torch.device("cpu"), channels=[0])
    assert calls == [(data.shape, 64, 1, "cpu")]                         # not even a slab fits: the host


def test_candidates_bounded_by_host_memory(monkeypatch):
    """Host memory comes from engine._host_available (mocked): a grid whose map does not fit is searched slab by slab
    (no full map kept; every piece within the plan's bound), with the same candidates as one search of the whole
    map; the 10 Å preparation and the null copy of the fdr rule are refused when the host cannot hold them."""
    from celeris import tomo_pick as tk
    from celeris import tomonet as tn
    from celeris.tomo_pick import Tomogram
    torch.manual_seed(2)
    net = tm.MultiNet((4, 8, 16))
    v = np.random.default_rng(6).normal(size=(20, 240, 24)).astype(np.float32)
    cpu = torch.device("cpu")
    host = 20 * 240 * 24 * 6 * 4 * 1.2                    # (less than twice the whole search's 6 grids)
    monkeypatch.setattr(tm, "_host_free", lambda: host)
    monkeypatch.setattr(tm, "ACT_BYTES", 0)                 # (a forward's own memory left out at this toy size)
    pieces = []
    real = tm._heatmaps

    def rec(net_, data, window, overlap, batch, flips, dev, chans):
        pieces.append(tuple(data.shape))
        return real(net_, data, window, overlap, batch, flips, dev, chans)
    monkeypatch.setattr(tm, "_heatmaps", rec)
    X, S = tm.candidates(net, v, 0, 3.0, 300, floor=0.0, dev=cpu, window=32)
    w, b, slab = tm.plan(v.shape, 1, 32, 1, 0.5 * host)
    assert len(pieces) > 1 and all(p[1] <= slab + 2 * max(w, 2) for p in pieces)     # slabs along y, no full map
    monkeypatch.setattr(tm, "_heatmaps", real)              # (the same slabs' map in one piece: the same candidates)
    ref_x, ref_s = tn.candidates(tm.heatmaps(net, v, window=w, dev=cpu, channels=[0], slab=slab)[0], 3.0, 300,
                                 floor=0.0)
    from scipy.spatial import cKDTree                        # (batch 1 against 2: float noise can swap near ties)
    d, _ = cKDTree(ref_x).query(X)
    assert len(X) == len(ref_x) and np.mean(d < 1e-2) > 0.97 and abs(S.sum() - ref_s.sum()) < 1e-3 * ref_s.sum()
    monkeypatch.setattr(tm, "_host_free", lambda: 1e6)
    with pytest.raises(ValueError, match="needs about"):
        tm.prepare(Tomogram(torch.as_tensor(v), (10.0, 10.0, 10.0), 0.0), True, cpu)
    with pytest.raises(ValueError, match="does not fit in memory"):
        tk._null_input(torch.as_tensor(v))


def test_workflow_of_an_old_blob_pick_applies(tmp_path):
    """A workflow captured from a blob TomoPick that stored a learned-only setting away from its default (a job made
    before the setting was gated, steps 500) holds the default (capture applies when_reset) and makes its job."""
    from celeris import jobworkflows as wf
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    P = Project(str(tmp_path / "p"))
    tomojobs.ensure_types()
    rec = P.new_job("TomoReconstruct", {}, [], "rec")
    n = 3
    cols = dict(ts=np.zeros(n, np.int32), tilt_deg=np.array([-3.0, 0, 3], np.float32), enabled=np.ones(n, bool),
                x_tilt=np.zeros(n, np.float32), y_tilt=np.array([-3.0, 0, 3], np.float32),
                z_rot=np.full(n, 85.0, np.float32), x_shift_a=np.zeros(n, np.float32), y_shift_a=np.zeros(n, np.float32))
    TiltSeriesSet([dict(name="TS_1", tomogram=dict(path="x.mrc", apix=10.0, shape=[8, 8, 8], z_offset_a=0.0))],
                  cols).save(rec)
    P.set_status(rec, "finished", {})
    old = P.new_job("TomoPick", dict(mode="blob", diameter_a=120.0, steps=500, tomograms=rec.id), [rec], "old")
    P.set_status(old, "finished", {})
    c = wf.capture(P, [old.id])
    vals = c["workflow"]["jobs"][0]["values"]
    assert vals.get("mode") == "blob" and "steps" not in vals, vals
    wf.save(c, "old blob", scope="project", project=P)
    r = wf.apply(P, "old blob", {c["workflow"]["slots"][0]["name"]: rec.id})
    made = P.job(r["jobs"][0]["name"])
    assert made.params["mode"] == "blob" and made.params["steps"] == 1500


def test_mined_negatives_and_heavy_augmentation():
    v = _vol(("ribosome",), n=1)
    v.picks["ribosome"] = np.array([[20.0, 8.0, 8.0]])
    v.negatives = {"ribosome": np.array([[20.0, 54.0, 54.0]])}
    g = np.random.default_rng(4)
    seen = False
    for _ in range(20):
        x, tg = tm.sample_batch([v], g, 1, (32, 48, 48), torch.device("cpu"), aug_level="heavy", balanced=True)
        assert torch.isfinite(x).all()
        y, peak, near, unl, neg, prior = tg[0][tm.CHANNELS.index("ribosome")]
        assert not (neg & near).any() and not (neg & unl).any()
        seen |= bool(neg.any())
    assert seen
    im = torch.zeros((1, 9, 9, 9))
    im[0, 4, 4, 4] = 1.0
    b = tm._blur(im, 1.0)
    assert abs(float(b.sum()) - 1.0) < 1e-4 and float(b[0, 4, 4, 4]) < 0.2
