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
NAMES = ("net", "data", "fetch", "predict", "evaluate", "cache", "train", "linker")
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
                  "--val_every", "3", "--warm", "2", "--crop", "32", "--val_batches", "1"])
    val = json.load(open(os.path.join(run, "val.json")))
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
