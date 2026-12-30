# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's training code (training/structor) on the CPU in seconds: two small PDB fragments with maps made from them
go through the whole recipe - fetch.preprocess, a few detector updates (train.py's main, and the loss falling on a fixed
batch), candidate caches (cache.py, from the prep crop and from the raw map), the linker (loss falling, linker.py's
train writing a checkpoint), the weight file packed by scripts/structor_weights.py and loaded by the runtime
(celeris.structor.load_weights: the same state dicts), and evaluate.py on the packed file.

    CELERIS_DEVICE=cpu pytest -q tests/test_training_structor.py
"""
import argparse
import importlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "training", "structor")
NAMES = ("net", "data", "fetch", "predict", "evaluate", "cache", "train", "linker", "fields", "paths")
DATA = os.path.join(ROOT, "tests", "data")
ENTRIES = (("EMD-90001", "tbpt", "frag_bpti.pdb", 3.0), ("EMD-90002", "tprt", "frag_protein.pdb", 3.2))

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def T():
    """The training modules under their own (bare) names, as the scripts import each other; restored afterwards."""
    saved = {n: sys.modules.pop(n) for n in NAMES if n in sys.modules}
    sys.path.insert(0, TRAIN_DIR)
    try:
        mods = argparse.Namespace(**{n: importlib.import_module(n) for n in NAMES})
        for n in NAMES:
            assert os.path.dirname(os.path.abspath(getattr(mods, n).__file__)) == TRAIN_DIR, n
        yield mods
    finally:
        sys.path.remove(TRAIN_DIR)
        for n in NAMES:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def _write_inputs(raw, emdb, pdb, src, apix=1.2, pad=12.0, seed=0):
    """raw/emd_N.map (Gaussian atoms + a little noise, voxel apix, origin in the header) and raw/<pdb>.cif."""
    import gemmi
    import mrcfile
    st = gemmi.read_structure(os.path.join(DATA, src))
    st.setup_entities()
    st.remove_hydrogens()
    xyz = np.array([a.pos.tolist() for ch in st[0] for r in ch for a in r], np.float64)
    lo = np.floor(xyz.min(0) - pad)
    n = int(np.ceil((np.ptp(xyz, axis=0).max() + 2 * pad) / apix)) // 2 * 2
    g = lo[None] + apix * np.arange(n)[:, None]                                     # (n, 3): x, y, z axes
    vol = np.zeros((n, n, n), np.float32)                                            # (z, y, x)
    for p in xyz:
        ex = [np.exp(-(g[:, k] - p[k]) ** 2 / (2 * 1.0 ** 2)) for k in range(3)]
        vol += np.einsum("z,y,x->zyx", ex[2], ex[1], ex[0]).astype(np.float32)
    vol += np.random.default_rng(seed).normal(0, 0.02, vol.shape).astype(np.float32)
    num = emdb.split("-")[1]
    with mrcfile.new(os.path.join(raw, f"emd_{num}.map"), overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = apix
        m.header.origin = tuple(float(v) for v in lo)
    st.make_mmcif_document().write_file(os.path.join(raw, f"{pdb}.cif"))


@pytest.fixture(scope="module")
def data(T, tmp_path_factory):
    """DATA/split.json, raw/ and prep/ as fetch.py get leaves them (raw maps kept)."""
    d = str(tmp_path_factory.mktemp("structor_data"))
    raw, prep = os.path.join(d, "raw"), os.path.join(d, "prep")
    os.makedirs(raw)
    os.makedirs(prep)
    rows = []
    for k, (emdb, pdb, src, res) in enumerate(ENTRIES):
        _write_inputs(raw, emdb, pdb, src, seed=k)
        info = T.fetch.preprocess(os.path.join(raw, f"emd_{emdb.split('-')[1]}.map"), os.path.join(raw, f"{pdb}.cif"),
                                  os.path.join(prep, f"{emdb}.npz"), res)
        assert info["n_ca"] >= 45 and info["fit"] > 0.25, info
        rows.append(dict(emdb=emdb, pdb=pdb, res=res, date="2020-01-01", kb=1.0))
    json.dump(dict(train=rows, val=rows[1:], test=rows[:1]), open(os.path.join(d, "split.json"), "w"))
    return d


def test_prep_entry_and_targets(T, data):
    """A prep entry loads (normalised as the runtime normalises) and a crop's targets put a C-alpha at heat 1."""
    e = T.data.load_entry(os.path.join(data, "prep", "EMD-90001.npz"))
    assert e["vol"].dtype == np.float16 and len(e["ca"]) >= 50
    x, heat, ign, idx, reg, reg_m, aa = T.data.targets(e, e["ca"][len(e["ca"]) // 2], T.data._ROT[0], 32)
    assert x.shape == (32,) * 3 and heat.shape == (2, 32, 32, 32)
    assert (heat[0] == 1.0).sum() >= 5 and len(idx) == len(reg) == len(aa) > 0
    assert float(x[heat[0] == 1.0].mean()) > float(x.mean())          # C-alphas sit in density


def test_detector_loss_falls(T, data):
    """A tiny detector fitted to one fixed batch: the training loss falls."""
    e = T.data.load_entry(os.path.join(data, "prep", "EMD-90001.npz"))
    crops = T.data.Crops([e], crop=24, seed=1)
    rng = np.random.default_rng(1)
    x, heat, ign, idx, reg, reg_m, aa = T.data.collate([crops.sample(rng) for _ in range(2)])
    torch.manual_seed(0)
    net = T.net.detector((8, 16), (1, 1))
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    hist = []
    for _ in range(20):
        loss, _ = T.train.losses(net(x), heat, ign, idx, reg, reg_m, aa)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    assert np.isfinite(hist).all() and hist[-1] < 0.7 * hist[0], hist


def _cache_like(T, path, seed):
    """A cache.py file made from a prep entry's deposited model: one candidate per C-alpha (moved < 0.5 A, its N, C and
    neighbours as predicted vectors) plus decoys, the truth columns as cache.py writes them."""
    rng = np.random.default_rng(seed)
    z = np.load(path)
    sp = z["spacing"].astype(np.float64)
    to_a = lambda q: (np.asarray(q, np.float64) * sp)[..., ::-1]          # noqa: E731
    ca, n, c = to_a(z["ca"]), to_a(z["n"]), to_a(z["c"])
    nxt, prv = z["nxt"], z["prv"]
    k = len(ca)
    jit = lambda a: a + rng.normal(0, 0.3, a.shape)                        # noqa: E731
    p_nxt = np.where(nxt[:, None] >= 0, ca[np.maximum(nxt, 0)], ca + rng.normal(0, 3.8, ca.shape))
    p_prv = np.where(prv[:, None] >= 0, ca[np.maximum(prv, 0)], ca + rng.normal(0, 3.8, ca.shape))
    d = 25
    dec = ca[rng.integers(k, size=d)] + rng.normal(0, 4.0, (d, 3))
    aa = np.full((k + d, 21), 0.5 / 20, np.float32)
    aa[np.arange(k), np.clip(z["aa"], 0, 20)] = 0.5
    aa[k:] = 1 / 21
    cat = lambda a, b: np.concatenate([a, b]).astype(np.float64)          # noqa: E731
    return dict(ca=cat(jit(ca), dec), n=cat(jit(np.nan_to_num(n)), dec + 1.2), c=cat(jit(np.nan_to_num(c)), dec - 1.2),
                nxt=cat(jit(p_nxt), dec + 3.8), prv=cat(jit(p_prv), dec - 3.8),
                score=np.concatenate([rng.uniform(0.4, 0.95, k), rng.uniform(0.1, 0.4, d)]), aa_prob=aa,
                t_ca=ca, t_aa=z["aa"].astype(np.int8), t_nxt=nxt.astype(np.int32))


def test_linker_loss_falls(T, data):
    """The runtime's Linker on one synthetic cache: the training loss falls on a fixed graph."""
    c = _cache_like(T, os.path.join(data, "prep", "EMD-90001.npz"), 0)
    sel = np.flatnonzero(c["score"] >= 0.1)
    b = T.linker.tensors(c, sel, "cpu")
    assert (b[3] < T.linker.K_NBR).sum() > 20               # successors labelled among the neighbours
    torch.manual_seed(0)
    m = T.linker.Linker(b[0].shape[1], b[1].shape[2], d=32, de_h=16, layers=2, heads=2)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    hist = []
    for _ in range(30):
        loss, _ = T.linker.losses(m, b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    assert hist[-1] < 0.6 * hist[0], hist


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_structor_{name}", os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_recipe_end_to_end(T, data, tmp_path):
    """train.py -> cache.py (prep and raw) -> linker.py -> scripts/structor_weights.py pack -> the runtime loads the file
    with the trained tensors -> evaluate.py scores the packed detector."""
    from celeris import structor as so
    from celeris import structor_nets as sn
    run = str(tmp_path / "S")
    T.train.main([data, run, "--widths", "8,16", "--blocks", "1,1", "--iters", "6", "--batch", "2", "--workers", "0",
                  "--val_every", "3", "--warm", "2", "--crop", "32", "--val_batches", "1", "--ema", "0.9"])
    val = json.load(open(os.path.join(run, "val.json")))
    # --ema: validated at each validation and saved without changing the weights' own checkpoint
    assert all("ema_val" in v for v in val) and os.path.exists(os.path.join(run, "ema.pt"))
    ce = torch.load(os.path.join(run, "ema.pt"), map_location="cpu", weights_only=False)
    cb = torch.load(os.path.join(run, "last.pt"), map_location="cpu", weights_only=False)
    assert set(ce["state"]) == set(cb["state"]) and any(not torch.equal(ce["state"][k], cb["state"][k]) for k in ce["state"])
    assert [v["it"] for v in val] == [3, 6] and all(np.isfinite(v["score_sel"]) for v in val)
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    assert ck["config"] == dict(widths=(8, 16), blocks=(1, 1)) and ck["select"] == "new"
    # candidate caches with the trained (barely) detector: both routes run and write the truth columns
    T.cache.main([data, os.path.join(run, "best.pt"), str(tmp_path / "cache_tr"), "--split", "train", "--from_prep"])
    T.cache.main([data, os.path.join(run, "best.pt"), str(tmp_path / "cache_va"), "--split", "val"])
    for f, nt in (("cache_tr/EMD-90001.npz", 58), ("cache_va/EMD-90002.npz", 45)):
        z = np.load(tmp_path / f)
        assert len(z["t_ca"]) == nt and json.loads(str(z["prov"]))["from_prep"] == f.startswith("cache_tr")
    # the linker on synthetic caches (an untrained detector finds too few candidates to link)
    for d, entry, seed in (("lk_tr", "EMD-90001", 1), ("lk_va", "EMD-90002", 2)):
        os.makedirs(tmp_path / d)
        np.savez(tmp_path / d / f"{entry}.npz", **_cache_like(T, os.path.join(data, "prep", f"{entry}.npz"), seed))
    lk_path = str(tmp_path / "linker.pt")
    hist = T.linker.main(["train", str(tmp_path / "lk_tr"), str(tmp_path / "lk_va"), lk_path, "--epochs", "2",
                          "--min_candidates", "20"])
    assert len(hist) == 2 and os.path.exists(lk_path)
    # packed and loaded by the runtime: the very tensors trained (convolutions as bfloat16)
    sw = _load_script("structor_weights")
    out = str(tmp_path / "structor-test.pt")
    sw.pack(argparse.Namespace(detector=os.path.join(run, "best.pt"), linker=lk_path, out=out, name="test",
                               code="tests/test_training_structor.py"))
    W = so.load_weights(out, "cpu", log=lambda *a: None)
    assert isinstance(W.detector, sn.UNet3D) and isinstance(W.linker, sn.Linker)
    bf = sw._bf16_keys(W.detector)
    for k, v in ck["state"].items():
        want = v.to(torch.bfloat16).float() if k in bf else v.float()
        assert torch.equal(W.detector.state_dict()[k], want), k
    lk = torch.load(lk_path, map_location="cpu", weights_only=False)
    assert all(torch.equal(W.linker.state_dict()[k], v.float()) for k, v in lk["state"].items())
    assert W.settings["det_cut"] == sw.SETTINGS["det_cut"] and W.info["provenance"]["code"].startswith("tests/")
    # the training code reads the packed file's detector too (evaluate.py on the test split)
    rows = T.evaluate.main([data, out, str(tmp_path / "eval.json"), "--split", "test", "--thr", "0.3"])
    assert len(rows) == 1 and rows[0]["ours"]["n_truth"] == 58 and "recall_1.5" in rows[0]["ours"]
    assert T.evaluate.summary(rows)["maps"] == 1


def test_runtime_classes_are_the_training_classes(T):
    """The training code builds the runtime's networks (no copy to drift apart): a detector made for training and one
    made by the runtime have the same parameter names and shapes, and the linker features are the runtime's."""
    from celeris import structor_nets as sn
    assert T.net.UNet3D is sn.UNet3D and T.linker.Linker is sn.Linker and T.linker.graph is sn.graph
    a, b = T.net.detector((24, 48, 96, 192)), sn.UNet3D((24, 48, 96, 192))
    assert {k: v.shape for k, v in a.state_dict().items()} == {k: v.shape for k, v in b.state_dict().items()}
    assert float(a.geo[-1].bias[:2].max()) == -4.0
    assert sum(p.numel() for p in a.parameters()) == 5_944_670             # the shipped detector's size


def test_blur_arm_lowpass_and_lowres_share(T, data):
    """Low-resolution arm B: the blur lowers the crop's high-frequency power and keeps its top quantile; it changes
    nothing at share 0; the lowres share draws the flagged entries at that rate."""
    e = T.data.load_entry(os.path.join(data, "prep", "EMD-90001.npz"))
    crops = T.data.Crops([e], crop=32, seed=3)
    rng = np.random.default_rng(3)
    x = torch.from_numpy(np.stack([crops.sample(rng)[0] for _ in range(4)]))[:, None]
    g = torch.Generator().manual_seed(0)
    assert torch.equal(T.train.blur_to_resolution(x, g, 0.0), x)
    T.train.BLUR_SNR, snr = (0.0, 0.0), T.train.BLUR_SNR                 # the noise is white: look at the filter alone
    try:
        y = T.train.blur_to_resolution(x, g, 1.0, (6.0, 6.0))
    finally:
        T.train.BLUR_SNR = snr
    hp = lambda v: float((torch.fft.rfftn(v, dim=(-3, -2, -1)).abs() ** 2)[..., 8:].sum())      # noqa: E731
    assert hp(y) < 0.2 * hp(x)
    q = lambda v: float(torch.quantile(v.flatten(1).float(), 0.999, dim=1).mean())            # noqa: E731
    assert 0.7 * q(x) < q(y) < 1.5 * q(x)
    e2 = dict(e, lowres=True)
    c2 = T.data.Crops([e, e2], crop=24, seed=1, lowres=0.7)
    n = 0
    for _ in range(300):
        c2.sample(rng)
        n += c2.last_lowres
    assert 0.6 < n / 300 < 0.8
    T.data.set_ign_level(0.1)
    assert T.data.IGN_LEVEL == 0.1
    T.data.set_ign_level(0.15)


@pytest.mark.parametrize("extra", [[], ["--ext_det_every", "2"]])
def test_arm_data_builder_filters_splits_and_never_touches_the_test_list(tmp_path, extra):
    """mk_arm_data: low-resolution entries below the correlation filter are dropped and listed, every third kept training
    entry goes to the second stage only, links replace copies, the low-resolution test list is not read."""
    sys.path.insert(0, TRAIN_DIR)
    try:
        mk = importlib.import_module("mk_arm_data")
    finally:
        sys.path.remove(TRAIN_DIR)
    ent = lambda i, r: dict(emdb=f"EMD-{i}", pdb=f"p{i}", res=r)                  # noqa: E731
    sh, lr = tmp_path / "sh", tmp_path / "lr"
    for d in (sh, lr):
        (d / "prep").mkdir(parents=True)
        (d / "raw").mkdir()
    json.dump(dict(train=[ent(1, 3.0)], val=[ent(2, 3.0)], train_ext=[ent(3, 3.0)]), open(sh / "split.json", "w"))
    json.dump(dict(train=[ent(10 + i, 6.0) for i in range(7)], val=[ent(20, 6.0), ent(21, 6.0)], test=[ent(30, 6.0)]),
              open(lr / "split.json", "w"))
    chk = {f"EMD-{10 + i}": dict(cc=0.8) for i in range(7)} | {"EMD-12": dict(cc=0.3), "EMD-20": dict(cc=0.9),
                                                                "EMD-21": dict(cc=0.4), "EMD-30": dict(cc=0.9)}
    json.dump(chk, open(lr / "check.json", "w"))
    for e in [1, 2, 3] + [10 + i for i in range(7)] + [20, 21, 30]:
        d = sh if e < 10 else lr
        (d / "prep" / f"EMD-{e}.npz").write_bytes(b"x")
        (d / "raw" / f"p{e}.cif").write_bytes(b"x")
    out = tmp_path / "arm"
    mk.main(["--shipped", str(sh), "--lowres", str(lr), "--out", str(out), *extra])
    s = json.load(open(out / "split.json"))
    dr = json.load(open(out / "dropped.json"))
    assert [e["emdb"] for e in dr["train"]] == ["EMD-12"] and [e["emdb"] for e in dr["val"]] == ["EMD-21"]
    assert [e["emdb"] for e in s["val"]] == ["EMD-2", "EMD-20"]
    assert len(s["lowres_s2"]) == 2 and len(s["lowres_det"]) == 4
    assert not {e["emdb"] for e in s["lowres_s2"]} & {e["emdb"] for e in s["lowres_det"]}
    assert [e["emdb"] for e in s["train_ext"]] == ["EMD-3", "EMD-13", "EMD-16"]
    assert os.path.islink(out / "prep" / "EMD-1.npz") and not os.path.exists(out / "prep" / "EMD-30.npz")
    ctl = tmp_path / "ctl"
    mk.main(["--shipped", str(sh), "--out", str(ctl)])
    c = json.load(open(ctl / "split.json"))
    assert c["lowres_det"] == [] and [e["emdb"] for e in c["val"]] == ["EMD-2"]
    (lr / "check.json").rename(lr / "check_train_val.json")
    (lr / "check.json").write_text(json.dumps({"EMD-20": {"cc": .9}}))
    opts = ["--shipped", str(sh), "--lowres", str(lr), "--out", str(tmp_path / "retry")]
    with pytest.raises(ValueError, match="training"):
        mk.main(opts)
    mk.main(opts + ["--check", str(lr / "check_train_val.json"), *extra])
    assert json.loads((tmp_path / "retry" / "split.json").read_text()) == s


def test_ign_check_reports_per_bin(T, data, tmp_path):
    """ign_check on the two test entries: one summary row per resolution bin present, shares in [0, 1]."""
    sys.path.insert(0, TRAIN_DIR)
    try:
        ic = importlib.import_module("ign_check")
    finally:
        sys.path.remove(TRAIN_DIR)
    out = tmp_path / "ign.json"
    ic.main([data, str(out), "--keys", "train"])
    r = json.load(open(out))
    assert r["summary"] and all(0 <= v <= 1 for s in r["summary"].values() for v in s["ca_below_0.15"])
    assert set(r["per_entry"]) == {"EMD-90001", "EMD-90002"}


def test_activation_checkpointing_keeps_outputs_gradients_and_state_names(T):
    """--ckpt_act: the same forward values, gradients and state-dict keys as the plain network."""
    torch.manual_seed(0)
    a = T.net.detector((8, 16), (1, 1))
    b = T.net.detector((8, 16), (1, 1))
    b.load_state_dict(a.state_dict())
    T.train.checkpoint_blocks(b)
    assert list(a.state_dict()) == list(b.state_dict())
    x = torch.randn(2, 1, 16, 16, 16)
    ya, yb = a(x), b(x)
    assert torch.allclose(ya, yb, atol=1e-6)
    ya.square().mean().backward()
    yb.square().mean().backward()
    for (n, pa), pb in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6), n


def test_tta_half_turns_average_an_equivariant_field_back_to_itself(T, monkeypatch):
    """mkcache.tta_forward: for a field that is exactly equivariant under half-turns (periodic gradient offsets), the
    averaged output equals the plain output (offset channels change sign along the flipped axes), and the decoder
    features are the identity pass's."""
    sys.path.insert(0, TRAIN_DIR)
    try:
        mk = importlib.import_module("mkcache")
    finally:
        sys.path.remove(TRAIN_DIR)

    def fake(model, x):
        d = x[:, 0]
        o = torch.zeros(1, 17 + 21, *d.shape[1:])
        o[:, 0] = o[:, 1] = d
        for k in range(5):
            for a in range(3):
                o[:, 2 + 3 * k + a] = torch.roll(d, -1, 1 + a) - torch.roll(d, 1, 1 + a)
        return o, d[:, None].expand(-1, 3, -1, -1, -1)

    monkeypatch.setattr(mk, "forward_feat", fake)
    x = torch.randn(1, 1, 12, 12, 12)
    plain, f0 = fake(None, x)
    avg, f = mk.tta_forward(None, x)
    assert torch.allclose(avg[2:], plain[0, 2:], atol=1e-5)
    assert torch.allclose(torch.sigmoid(avg[:2]), torch.sigmoid(plain[0, :2]), atol=1e-4)
    assert torch.equal(f, f0[0])


def test_resolution_input_starts_as_the_plain_network_and_trains(T, data, tmp_path):
    """net.ResUNet3D: zero-start FiLM = the plain detector's output for any resolution; once the FiLM weights move the
    resolution changes the output; --cond trains (blurred crops carry their blur resolution) and the checkpoint reloads
    with predict.load_model, whose set_res feeds the detector."""
    torch.manual_seed(0)
    a = T.net.detector((8, 16), (1, 1), cond=True)
    b = T.net.UNet3D((8, 16), (1, 1))
    b.load_state_dict({k: v for k, v in a.state_dict().items() if not k.startswith("film")})
    x = torch.randn(2, 1, 16, 16, 16)
    a.res = torch.tensor([3.0, 7.0])
    assert torch.allclose(a(x), b(x), atol=1e-6)
    with torch.no_grad():
        a.film_out.weight.fill_(0.5)
    ya = a(x)
    a.res = torch.tensor([7.0, 3.0])
    assert not torch.allclose(ya, a(x), atol=1e-4)
    a.res = None
    assert torch.allclose(a(x), b(x), atol=1e-6)                         # (no resolution set: no modulation)
    run = str(tmp_path / "C")
    T.train.main([data, run, "--widths", "8,16", "--blocks", "1,1", "--iters", "4", "--batch", "2", "--workers", "0",
                  "--val_every", "2", "--warm", "2", "--crop", "32", "--val_batches", "1", "--cond", "--blur", "1.0"])
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    assert ck["config"]["cond"] is True and "film_in.weight" in ck["state"]
    m = T.predict.load_model(os.path.join(run, "best.pt"), "cpu")
    T.predict.set_res(m, 4.5)
    assert m.res == 4.5


def test_sealed_lowres_lists_are_the_recorded_ones_and_in_no_training_list():
    """manifest/lowres: test_sealed.json / val_sealed.json are the lists rule.json records (SHA-256 of
    json.dumps(list, sort_keys=True)) and the ones in split.json; no sealed test entry (EMDB or PDB id) is in a training
    or validation list of the shipped or the low-resolution manifests, and no sealed validation entry in a training
    list."""
    import hashlib
    man = os.path.join(TRAIN_DIR, "manifest")
    rule = json.load(open(os.path.join(man, "lowres", "rule.json")))["sealed"]
    split = json.load(open(os.path.join(man, "lowres", "split.json")))
    sealed = {}
    for k in ("test", "val"):
        sealed[k] = json.load(open(os.path.join(man, "lowres", f"{k}_sealed.json")))[k]
        assert hashlib.sha256(json.dumps(sealed[k], sort_keys=True).encode()).hexdigest() == rule[f"{k}_sha256"], k
        assert sealed[k] == split[k], k
    assert len(sealed["test"]) == 30 and len({e["emdb"] for e in sealed["test"]}) == 30
    ids = lambda L: {e["emdb"].upper() for e in L} | {e["pdb"].lower() for e in L}          # noqa: E731
    lists = {"lowres train": split["train"]}
    for f in ("split.json", "split_ext.json", "train_full.json", "split_v1_val.json"):
        for k, L in json.load(open(os.path.join(man, f))).items():
            if isinstance(L, list) and L and isinstance(L[0], dict):
                lists[f"{f} {k}"] = L
    assert {"split_ext.json train_ext", "split.json train", "train_full.json train_full"} <= set(lists)
    for name, L in lists.items():
        assert not ids(L) & ids(sealed["test"]), name
        if "val" not in name and "test" not in name:
            assert not ids(L) & ids(sealed["val"]), name
    assert not ids(split["val"]) & ids(sealed["test"])


def test_arm_data_builder_ext_det_takes_every_nth_train_ext_but_not_the_whole_map_entries(tmp_path):
    """mk_arm_data --ext_det_every: the detector's extra entries leave train_ext and exclude every 7th entry."""
    sys.path.insert(0, TRAIN_DIR)
    try:
        mk = importlib.import_module("mk_arm_data")
    finally:
        sys.path.remove(TRAIN_DIR)
    ent = lambda i: dict(emdb=f"EMD-{i}", pdb=f"p{i}", res=3.0)                    # noqa: E731
    sh = tmp_path / "sh"
    (sh / "prep").mkdir(parents=True)
    json.dump(dict(train=[ent(1)], val=[ent(2)], train_ext=[ent(100 + i) for i in range(15)]), open(sh / "split.json", "w"))
    mk.main(["--shipped", str(sh), "--out", str(tmp_path / "o"), "--ext_det_every", "2"])
    s = json.load(open(tmp_path / "o" / "split.json"))
    assert [e["emdb"] for e in s["ext_det"]] == [f"EMD-{100 + i}" for i in (2, 4, 6, 8, 10, 12)]       # not 0, 14 (every 7th)
    assert len(s["train_ext"]) == 15 - 6 and not {e["emdb"] for e in s["ext_det"]} & {e["emdb"] for e in s["train_ext"]}


def test_graph_sampler_reserves_lowres_steps_and_rejects_missing_or_leaked_caches():
    from training.structor.train2 import graph_sampler
    maps = [dict(name="whole", whole=True), dict(name="sharp", whole=False), dict(name="coarse", whole=False)]
    sample = graph_sampler(maps, .35, {"coarse"}, .25)
    rng = np.random.default_rng(3)
    names = [sample(rng)["name"] for _ in range(5000)]
    for key, target in [("coarse", .25), ("sharp", .4), ("whole", .35)]:
        assert abs(names.count(key) / len(names) - target) < .025
    with pytest.raises(ValueError, match="missing"):
        graph_sampler(maps, .35, {"absent"}, .25)
    with pytest.raises(ValueError, match="overlap"):
        graph_sampler(maps, .35, {"coarse"}, .25, {"coarse"})
    with pytest.raises(ValueError, match="share"):
        graph_sampler(maps, .8, {"coarse"}, .25)


def test_structor_field_follows_bonds_is_reversal_invariant_and_has_finite_gradients(T):
    import fields
    # A single x-directed bond at z=4, y=4. With no neighbour mask there is no backbone target.
    idx = torch.tensor([4*16**2 + 4*16 + 4])
    mask = torch.tensor([[1., 1., 1., 1., 0.]])
    reg = torch.zeros(1, 15)
    reg[0, 11] = 4
    y = fields.targets(idx, reg, mask, 1, 16)
    assert y.shape == (1, 7, 8, 8, 8)
    assert y[0, 0, 2, 2, 3] > .95 and y[0, 0, 6, 2, 3] < .01
    assert y[0, 3, 2, 2, 3] == 1 and y[0, 1, 2, 2, 3] == 0
    assert torch.equal(y, fields.targets(idx + 4, -reg, mask, 1, 16))
    assert fields.targets(idx, reg, mask * 0, 1, 16).sum() == 0
    net = fields.FieldNet()
    x = torch.randn(1, 1, 16, 16, 16)
    loss = fields.field_loss(net(x), y, torch.zeros_like(x[:, 0], dtype=torch.bool))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_structor_graph_caches_use_crop_xyz_spacing_and_keep_truth_out_of_features(T):
    import paths
    z = dict(vol=np.zeros((16, 16, 16), np.float16), spacing=np.array([1., 1., 1.1]),
             ca=np.array([[1., 2., 3.]]), nxt=np.array([-1]), res=6.)
    from celeris import structor
    w = structor.load_weights(dev="cpu")
    out = paths.prepared_graph(z, w, "cpu")
    np.testing.assert_allclose(out["t_ca"], [[3.3, 2., 1.]])
    assert not len(out["pos"])


def test_structor_triples_require_two_true_bonds_in_the_same_direction(T):
    import paths
    triples = np.array([[0, 1, 2], [2, 1, 0], [0, 2, 1], [0, 1, 3], [1, 2, 3]])
    labels = paths.labels(triples, np.array([0, 1, 2, -1]), np.array([1, 2, -1]))
    assert labels.tolist() == [1, 2, 0, 0, 0]


def test_path_training_refuses_validation_and_scores_reversed_runs_separately(T):
    import paths
    with pytest.raises(ValueError, match="training"):
        paths.check_split({"EMD-40027"}, "train")
    # Four nearby C-alphas, but one run is in the wrong direction.
    pos = np.column_stack([np.arange(4)*3.8, np.zeros((4, 2))])
    r = dict(pos=pos, t_ca=pos.copy(), t_nxt=np.array([1, 2, 3, -1]))
    assert paths.counts(r, [[0, 1, 2, 3]]) == [4, 4, 4, 4, 0, 4]
    assert paths.counts(r, [[3, 2, 1, 0]]) == [4, 4, 4, 0, 4, 4]
    assert paths.counts(r, []) == [4, 0, 0, 0, 0, 0]


def test_path_report_resamples_maps_in_pairs_and_keeps_empty_traces(T):
    rows = [dict(res=5.5, w2=[90, 0, 0, 0, 0, 0], paths=[90, 0, 0, 0, 0, 0]),
            dict(res=7., w2=[10, 5, 5, 4, 0, 3], paths=[10, 5, 5, 4, 0, 3])]
    s = T.paths.compare(rows)
    assert s["paths"]["empty"] == 1
    assert s["paths"]["pooled"]["recall"] == 5
    assert s["paths"]["macro"]["recall"] == 25
    assert s["paths"]["delta95"]["chained"] == [0, 0]


def test_bond_diagnostic_distinguishes_missing_weak_and_accepted_edges(T):
    # Of four reference bonds, two are proposed, one beats opening, and one lacks a candidate.
    pos = np.column_stack([np.arange(5)*3.8, np.zeros((5, 2))])
    r = dict(t_ca=pos, pos=pos[:4], t_nxt=np.array([1, 2, 3, 4, -1]),
             order=np.arange(4), keep=np.ones(4), src=np.array([0, 1, 1, 2]), dst=np.array([1, 0, 2, 1]),
             ls=np.array([-.1, -9., -9., -9.]), lp=np.array([-9., -.1, -9., -9.]),
             lns=np.full(4, -1.), lnp=np.full(4, -1.))
    assert T.paths.bonds(r, 1.5) == [4, 3, 2, 1, 1]
    r["keep"][:] = 0
    assert T.paths.bonds(r, 3.) == [4, 0, 0, 0, 0]


def test_paths_rejects_prepared_validation_input(T, tmp_path):
    np.savez(tmp_path / "EMD-40027.npz", from_prep=True)
    with pytest.raises(ValueError, match="whole"):
        list(T.paths.graphs([tmp_path], "val"))
    np.savez(tmp_path / "EMD-40027.npz", from_prep=False)
    assert next(T.paths.graphs([tmp_path], "val"))[0] == "EMD-40027"


def test_modelangelo_models_are_read_in_its_padded_grid_not_by_the_map_header(T, tmp_path):
    """ModelAngelo 1.0.13 writes coordinates relative to its own grid (gnn/inference*.py pass a zero global origin;
    utils/grid.make_cubic centres the map in an even cube of at least 128 voxels), so only that padding is taken off
    its models. A map with voxel starts (-76, -77, -76) at 1.852 A, a cube of 128: offset 0 - the header rule put
    its 1,791 C-alphas 141 A away from the deposited model on each axis (0 matches within 3 A; 1,188 without it)."""
    import mrcfile
    path = str(tmp_path / "map.mrc")
    with mrcfile.new(path) as m:
        m.set_data(np.zeros((128, 128, 128), np.int8))
        m.voxel_size = 1.852
        m.header.nxstart, m.header.nystart, m.header.nzstart = -76, -77, -76
    np.testing.assert_array_equal(T.evaluate.ma_origin(path), [0, 0, 0])
    with mrcfile.new(path, overwrite=True) as m:                  # z, y, x = 73, 124, 103 -> a cube of 128
        m.set_data(np.zeros((73, 124, 103), np.int8))
        m.voxel_size = 2
        m.header.origin.x = 17
    np.testing.assert_array_equal(T.evaluate.ma_origin(path), [26, 4, 56])
    with mrcfile.open(path, mode="r+") as m:                      # columns along y
        m.header.mapc, m.header.mapr, m.header.maps = 2, 1, 3
    np.testing.assert_array_equal(T.evaluate.ma_origin(path), [4, 26, 56])
