# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Smoke test of the general particle picker's training code (training/picknet/): a tiny synthetic picking set in the
pb.py layout, `train_net.py pretrain` for a few steps on the CPU, `ship.py`, and the result loaded by celeris.picknet.
Seconds on a CPU; checks that the code runs and the loss falls, not what the shipped network reaches
(docs/training.md)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "training", "picknet")


def _make_set(base: str, name: str = "syn", n_mics: int = 4, size: int = 256, apix: float = 4.0, diam_a: float = 100.0,
              seed: int = 0, amp: float = 2.5):
    """Dark Gaussian blobs of the particle's size on white noise; truth = their centres (A)."""
    d = os.path.join(base, "sets", name)
    os.makedirs(os.path.join(d, "b4"))
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    sig = diam_a / apix / 4
    mics, truth = [], []
    for i in range(n_mics):
        st = f"m{i:02d}"
        img = g.normal(0, 1, (size, size)).astype(np.float32)
        c = g.uniform(20, size - 20, (14, 2))
        for y, x in c:
            img -= amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sig ** 2)).astype(np.float32)
        np.save(os.path.join(d, "b4", st + ".npy"), img)
        mics.append(dict(stem=st, path="", apix=apix, ny=size, nx=size, du=15000.0, dv=15000.0, ang=0.0,
                         x0=0, x1=size, y0=0, y1=size))
        truth += [dict(stem=st, x_a=x * apix, y_a=y * apix) for y, x in c]
    pd.DataFrame(mics).to_csv(os.path.join(d, "mics.csv"), index=False)
    pd.DataFrame(truth).to_csv(os.path.join(d, "truth.csv"), index=False)
    json.dump(dict(diameter_a=diam_a, kv=300.0, cs_mm=2.7, q0=0.07, dark=True), open(os.path.join(d, "meta.json"), "w"))


def _run(args, env):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def _strict_json(path):
    """JSON as the standard has it: NaN / Infinity refused."""
    def refuse(c):
        raise ValueError(f"{c} in {path}")
    return json.loads(open(path).read(), parse_constant=refuse)


def _train_net():
    sys.path.insert(0, TRAIN)
    try:
        import pb
        import train_net
    finally:
        sys.path.remove(TRAIN)
    return pb, train_net


def test_picknet_training_runs_and_ships(tmp_path):
    base = str(tmp_path / "bench")
    _make_set(base)
    env = dict(os.environ, PICKBENCH=base, CELERIS_DEVICE="cpu", PYTHONPATH=ROOT)
    # initial weights from a fixed seed: drawn at random per process, the two sets' APs below were both 13/14 in 1 of 4
    # unpinned runs and 'a != b' failed. With 4: 0.929 and 0.821, loss 0.36 -> 0.063, the same with 1, 2, 4, 8 threads.
    out = _run([os.path.join(TRAIN, "train_net.py"), "pretrain", "smoke", "--train", "syn", "--steps", "80",
                "--batch", "4", "--crop", "64", "--loss", "bce", "--npx", "24", "--widths", "8,8,16,16,16",
                "--noflip", "--init-seed", "4", "--device", "cpu"], env)
    losses = [float(x) for x in re.findall(r"step \d+/80 loss ([0-9.]+)", out)]
    assert len(losses) >= 4, out
    assert np.mean(losses[-2:]) < np.mean(losses[:2]), losses
    net_path = os.path.join(base, "nets", "smoke.pt")
    shipped = str(tmp_path / "picknet.pt")
    _run([os.path.join(TRAIN, "ship.py"), net_path, shipped, "--trained-on", "synthetic"], env)

    from celeris import picknet as pn
    net = pn.load(shipped, "cpu")
    d = torch.load(shipped, map_location="cpu", weights_only=True)
    assert d["trained_on"] == "synthetic" and int(d["npx"]) == 24 and int(d["steps"]) == 80
    assert tuple(net.widths) == (8, 8, 16, 16, 16)
    img = torch.randn(96, 96)
    p = pn.score_map(net, img)
    assert p.shape == img.shape and bool(torch.isfinite(p).all())

    # pick at given scales on two sets of different difficulty: per-set scores and their mean at full precision
    # (run.sh's seed choice compares these means), the scales, spacing and threshold with the picks and in the summary
    _make_set(base, "syn2", seed=1, amp=1.0)
    summary = str(tmp_path / "dev.json")
    _run([os.path.join(TRAIN, "train_net.py"), "pick", "smoke", "syn,syn2", "--multiscale", "--scales", "20,24",
          "--min-dist", "0.35", "--threshold", "0.15", "--arm", "smoke_sc", "--summary", summary, "--device", "cpu"], env)
    s = _strict_json(summary)
    a, b = s["sets"]["syn"]["ap_exact"], s["sets"]["syn2"]["ap_exact"]
    assert a != b and abs(s["mean_ap"] - (a + b) / 2) < 1e-12, s
    assert s["scales"] == [20, 24] and s["min_dist"] == 0.35 and s["threshold"] == 0.15, s
    for name in ("syn", "syn2"):
        info = json.loads(str(np.load(os.path.join(base, "arms", name, "smoke_sc.npz"))["info"]))
        assert info["scored_with"] == dict(scales=[20, 24], min_dist=0.35, threshold=0.15), info
        assert info["weights"] == "float32", info
    assert s["weights"] == "float32", s

    # the packed file (ship.py, as shipped) is scored as such: float16 in the summary
    _run([os.path.join(TRAIN, "ship.py"), net_path, os.path.join(base, "nets", "smoke_packed.pt")], env)
    packed = str(tmp_path / "packed.json")
    _run([os.path.join(TRAIN, "train_net.py"), "pick", "smoke_packed", "syn", "--multiscale", "--scales", "20,24",
          "--min-dist", "0.35", "--threshold", "0.15", "--summary", packed, "--device", "cpu"], env)
    p = _strict_json(packed)
    assert p["network"] == "smoke_packed" and p["weights"] == "float16" and np.isfinite(p["mean_ap"]), p


def test_picknet_ge_binomial_with_junk_negatives_runs(tmp_path):
    """The shipped recipe's options: the GE-binomial criterion and negatives where the junk network sees junk."""
    base = str(tmp_path / "bench")
    _make_set(base)
    env = dict(os.environ, PICKBENCH=base, CELERIS_DEVICE="cpu", PYTHONPATH=ROOT)
    out = _run([os.path.join(TRAIN, "train_net.py"), "pretrain", "smoke_ge", "--train", "syn", "--steps", "60",
                "--batch", "4", "--crop", "64", "--loss", "ge_bin", "--junk-neg", "--npx", "24",
                "--widths", "8,8,16,16,16", "--noflip", "--device", "cpu"], env)
    assert re.search(r"junk negatives: \d+ pixels", out), out
    losses = [float(x) for x in re.findall(r"step \d+/60 loss (\S+)", out)]     # (nan / inf read too)
    assert len(losses) >= 4 and all(np.isfinite(losses)), out
    d = torch.load(os.path.join(base, "nets", "smoke_ge.pt"), map_location="cpu", weights_only=True)
    assert d["loss"] == "ge_bin" and d["junk_neg"] is True


def test_picknet_pretrain_repeats_from_its_recorded_init_seed(tmp_path):
    """--seed does not set the initial weights: PyTorch's default generator draws them, seeded at random in every
    process. pretrain records that seed (init_seed); --init-seed with it repeats the run bit for bit on the CPU, the
    junk network's construction before the picker's included."""
    base = str(tmp_path / "bench")
    _make_set(base)
    env = dict(os.environ, PICKBENCH=base, CELERIS_DEVICE="cpu", PYTHONPATH=ROOT)
    args = ["--train", "syn", "--steps", "6", "--batch", "2", "--crop", "64", "--loss", "ge_bin", "--junk-neg",
            "--npx", "24", "--widths", "8,8,16,16,16", "--noflip", "--seed", "2", "--device", "cpu"]
    out = _run([os.path.join(TRAIN, "train_net.py"), "pretrain", "first"] + args, env)
    a = torch.load(os.path.join(base, "nets", "first.pt"), map_location="cpu", weights_only=True)
    seed = int(a["init_seed"])
    assert f"default generator seed {seed}" in out, out
    _run([os.path.join(TRAIN, "train_net.py"), "pretrain", "again"] + args + ["--init-seed", str(seed)], env)
    b = torch.load(os.path.join(base, "nets", "again.pt"), map_location="cpu", weights_only=True)
    assert int(b["init_seed"]) == seed
    assert a["model"].keys() == b["model"].keys()
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])


def test_picknet_initial_weights_follow_init_seed_not_seed(tmp_path):
    """With the learning rate 0 the saved parameters are the initial ones: --init-seed sets them (0 included), --seed
    does not."""
    base = str(tmp_path / "bench")
    _make_set(base)
    env = dict(os.environ, PICKBENCH=base, CELERIS_DEVICE="cpu", PYTHONPATH=ROOT)
    common = ["--train", "syn", "--steps", "2", "--batch", "2", "--crop", "64", "--loss", "ge_bin", "--junk-neg",
              "--npx", "24", "--widths", "8,8,16,16,16", "--noflip", "--lr", "0", "--device", "cpu"]

    def initial(name, seed, init_seed):
        _run([os.path.join(TRAIN, "train_net.py"), "pretrain", name] + common
             + ["--seed", str(seed), "--init-seed", str(init_seed)], env)
        d = torch.load(os.path.join(base, "nets", name + ".pt"), map_location="cpu", weights_only=True)
        assert int(d["init_seed"]) == init_seed
        return d["model"]
    from celeris import picknet as pn
    params = [k for k, _ in pn.PickNet((8, 8, 16, 16, 16)).named_parameters()]
    a, b, c = initial("i0s2", 2, 0), initial("i1s2", 2, 1), initial("i0s3", 3, 0)
    assert all(bool(torch.isfinite(a[k]).all()) for k in params)
    assert not all(torch.equal(a[k], b[k]) for k in params)
    assert all(torch.equal(a[k], c[k]) for k in params)


def test_scores_means_and_the_seed_choice():
    """A set with curated particles but no candidate scores 0 and counts in the mean; one without curated particles
    has no score and no mean is given. The choice compares full-precision means, takes the first on an exact tie and
    refuses a network without a score on every set or scored at other settings."""
    pb, tn = _train_net()
    truth = {"m0": np.array([[10.0, 10.0], [50.0, 50.0]])}
    empty = dict(xy_a=np.zeros((0, 2)), score=np.zeros(0), keep=np.zeros(0, bool))
    none_found = pb.score_arm({"m0": empty}, truth, ["m0"], 100.0)
    assert none_found["ap"] == 0 and none_found["ap_exact"] == 0 and none_found["n_truth"] == 2
    assert pb.score_arm({}, truth, ["m0"], 100.0)["ap_exact"] == 0
    no_truth = pb.score_arm({"m0": empty}, {}, ["m0"], 100.0)
    assert np.isnan(no_truth["ap_exact"])
    one = pb.score_arm({"m0": dict(xy_a=np.array([[11.0, 10.0], [200.0, 200.0]]), score=np.array([0.9, 0.8]),
                                   keep=np.ones(2, bool))}, truth, ["m0"], 100.0)
    assert one["ap_exact"] == 0.5
    assert tn.mean_ap({"a": one, "b": none_found}) == 0.25
    assert tn.mean_ap({"a": one, "c": no_truth}) is None
    written = json.dumps(tn._json_safe(dict(mean_ap=None, sets={"c": no_truth})), allow_nan=False)
    assert json.loads(written)["sets"]["c"]["ap"] is None

    def sm(aps, scales=(20, 24)):
        return dict(sets={k: dict(ap_exact=v) for k, v in aps.items()}, scales=list(scales), min_dist=0.35,
                    threshold=0.15)
    sets = ["a", "b"]
    assert tn.choose_best({"s0": sm({"a": 0.5, "b": 0.0}), "s1": sm({"a": 0.45, "b": 0.45})}, sets) == "s1"
    assert tn.choose_best({"s0": sm({"a": 0.4501, "b": 0.4501}), "s1": sm({"a": 0.4504, "b": 0.4504})}, sets) == "s1"
    close = {"s0": sm({"a": 0.45011, "b": 0.45011}), "s1": sm({"a": 0.45014, "b": 0.45014})}   # the better one second
    assert tn.choose_best(close, sets) == "s1"
    assert tn.choose_best({"s0": sm({"a": 0.45, "b": 0.45}), "s1": sm({"a": 0.45, "b": 0.45})}, sets) == "s0"
    for bad in ({"s0": sm({"a": 0.5, "b": None})}, {"s0": sm({"a": 0.5})},
                {"s0": sm({"a": 0.5, "b": 0.5}), "s1": sm({"a": 0.6, "b": 0.6}, scales=(16,))}):
        with pytest.raises(SystemExit):
            tn.choose_best(bad, sets)
    # settings every summary lacks (or records wrongly) do not count as equal settings
    for field, value in [("scales", None), ("scales", []), ("scales", [0, 24]), ("scales", ["20"]),
                         ("min_dist", None), ("threshold", None), ("threshold", float("nan"))]:
        both = {n: sm({"a": v, "b": v}) for n, v in (("s0", 0.5), ("s1", 0.6))}
        for x in both.values():
            if value is None:
                del x[field]
            else:
                x[field] = value
        with pytest.raises(SystemExit, match=field):
            tn.choose_best(both, sets)


def test_choose_reads_each_networks_own_summary(tmp_path):
    """A summary under another network's name (copied or swapped) is refused, naming the file and both networks."""
    _, tn = _train_net()

    def write(path, network, ap):
        json.dump(dict(network=network, sets={"a": dict(ap_exact=ap)}, scales=[20, 24], min_dist=0.35, threshold=0.15),
                  open(path, "w"))
    template = str(tmp_path / "dev_{name}.json")
    write(template.replace("{name}", "s0"), "s0", 0.4)
    write(template.replace("{name}", "s1"), "s1", 0.5)
    assert tn.choose_best(tn.load_summaries(["s0", "s1"], template), ["a"]) == "s1"
    write(template.replace("{name}", "s0"), "s1", 0.5)          # swapped: s1's scores under s0's name
    write(template.replace("{name}", "s1"), "s0", 0.4)
    with pytest.raises(SystemExit, match=r"dev_s0\.json.*'s1'.*'s0'"):
        tn.load_summaries(["s0", "s1"], template)


def test_scales_are_checked(tmp_path):
    """--scales takes positive whole numbers only, and only with --multiscale."""
    _, tn = _train_net()
    assert tn._scales("16,20,24,28") == (16, 20, 24, 28)
    for bad in ("", "0,24", "-4", "a,24", "20,,24", "2.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            tn._scales(bad)
    env = dict(os.environ, PICKBENCH=str(tmp_path), CELERIS_DEVICE="cpu", PYTHONPATH=ROOT)
    for extra in (["--multiscale", "--scales", "0,24"], ["--scales", "20,24"]):
        r = subprocess.run([sys.executable, os.path.join(TRAIN, "train_net.py"), "pick", "x", "syn"] + extra,
                           capture_output=True, text=True, env=env, timeout=600)
        assert r.returncode == 2 and "--scales" in r.stderr, r.stdout + r.stderr


def test_ge_binomial_risk_prefers_the_prior_count():
    """The KL term is smallest when the predicted count of positives among the unlabelled pixels matches the prior."""
    sys.path.insert(0, TRAIN)
    try:
        import train_net
    finally:
        sys.path.remove(TRAIN)
    from celeris import picknet as pn
    lab = torch.full((1, 64, 64), pn.LAB_UNL, dtype=torch.long)
    pri = torch.tensor([0.05])

    def risk(p):
        return float(train_net.ge_binomial_risk(torch.full((1, 64, 64), float(np.log(p / (1 - p)))), lab, pri))
    assert risk(0.05) < risk(0.2) and risk(0.05) < risk(0.01)
