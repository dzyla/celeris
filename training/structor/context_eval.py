# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Blind prediction on validation caches, then paired tracing and sequence metrics. No test option."""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from celeris import structor
from celeris import structor_context as ctx
from celeris import structor_v2 as v
from training.structor.context_data import MANIFEST
from training.structor.evaluate import match


def copy_matches(ent, cop, correct, chains):
    """Match copies one-to-one to reference chains, maximizing correctly placed residues."""
    strict = np.zeros(len(correct), bool)
    for e in np.unique(ent[correct]):
        rows = np.flatnonzero(correct & (ent == e))
        _, i = np.unique(cop[rows], return_inverse=True)
        _, j = np.unique(chains[rows], return_inverse=True)
        counts = np.zeros((i.max() + 1, j.max() + 1), int)
        np.add.at(counts, (i, j), 1)
        use = np.zeros_like(counts, bool)
        use[linear_sum_assignment(-counts)] = True
        strict[rows] = use[i, j]
    return strict


def sequence(z, ref, weights):
    ca, prob = z["base_ca"], z["base_aa_prob"]
    chain = ctx.sequence_chain(ca, z["base_chain"])
    fs = ctx.groups(chain)
    seq = {k[4:]: str(ref[k]) for k in ref.files if k.startswith("seq_")}
    model = ctx.load(weights / "sequence17.pt", "sequence", "cpu")
    pred = ctx.infer(model, ctx.features(z["base_geo"], z["base_grid"]), chain)
    methods = [("W2", 0, False), ("center", 0.5, False), ("window", 0.5, True)]
    for name, weight, flanks in methods:
        (ent, cop, lab), _ = ctx.register(fs, ca, prob, seq, pred, weight, flanks)
        t, p = match(ref["t_ca"], ca, 3)
        labels = ref["t_label_seq"]
        valid = labels[t] > 0
        good = valid & (ent[p] == ref["t_entity"][t]) & (lab[p] == labels[t])
        strict = copy_matches(ent[p], cop[p], good, ref["t_chain"][t])
        local = ref["t_lres"]
        assert np.isfinite(local).all()
        bands = np.digitize(local, [3, 3.5, 4, 5])
        for k in range(5):
            use = bands[t] == k
            yield [
                name,
                k,
                int(((bands == k) & (labels > 0)).sum()),
                int((use & valid).sum()),
                int((use & valid & (lab[p] > 0)).sum()),
                int((use & good).sum()),
                int((use & strict).sum()),
            ]


def measure(xyz, fs, ref):
    t = ref["t_ca"]
    nxt = ref["t_nxt"]
    hits = [len(match(t, xyz, d)[0]) for d in (1.0, 2.0)]
    ti, pi = match(t, xyz, 3.0)
    idx = np.full(len(xyz), -1, int)
    idx[pi] = ti
    forward = set()
    either = set()
    for f in fs:
        if len(f) < 3:
            continue
        a, b = idx[f[:-1]], idx[f[1:]]
        ok = (a >= 0) & (b >= 0)
        for reverse, edges in [(False, ok & (nxt[a] == b)), (True, ok & (nxt[b] == a))]:
            for i in np.flatnonzero(edges[1:] & edges[:-1]):
                either.update(f[i : i + 3])
                if not reverse:
                    forward.update(f[i : i + 3])
    return [len(t), len(xyz), *hits, len(ti), len(forward), len(either), len(fs)]


def recovery(z, ref, weights):
    ca, chain = z["ca"], z["chain"]
    base = z["base_ca"]
    fs = ctx.groups(z["base_chain"])
    pred = ctx.infer(
        ctx.load(weights / "fragment17.pt", "fragment", "cpu"), ctx.features(z["geo"], z["grid"]), chain
    )
    moved, q = ctx.refine_ca(ca, z["basis"], pred)
    yield ["W2", *measure(base, fs, ref)]
    for name, x, confidence, m in [
        ("loose", ca, np.ones_like(q), 2),
        ("filtered", ca, q, 2),
        ("refined", moved, q, 2),
        ("triples", moved, q, 3),
    ]:
        extra = ctx.recover(base, x, chain, confidence, minimum=m)
        ids = [i for f in extra for i in f]
        xyz = np.vstack([base, x[np.asarray(ids, int)]])
        new = list(fs)
        off = len(base)
        for f in extra:
            new.append(list(range(off, off + len(f))))
            off += len(f)
        yield [name, *measure(xyz, new, ref)]


def combined(inp, companion, ref, weights):
    base = inp["base_ca"]
    ca, chain = inp["ca"], inp["chain"]
    pred = ctx.infer(
        ctx.load(weights / "fragment17.pt", "fragment", "cpu"), ctx.features(inp["geo"], inp["grid"]), chain
    )
    _, q = ctx.refine_ca(ca, inp["basis"], pred)
    for paired in (None, companion):
        xyz = base
        fs = ctx.groups(inp["base_chain"])
        partner, runs, points = ctx.layers(base, ca, chain, q, paired)

        def add(x, parts, fragments=fs):
            nonlocal xyz
            off = len(xyz)
            xyz = np.vstack((xyz, x[[i for f in parts for i in f]]))
            for f in parts:
                fragments.append(list(range(off, off + len(f))))
                off += len(f)

        if paired is not None:
            add(paired["ca"], partner)
            yield ["partner", *measure(xyz, fs, ref)]
        add(ca, runs)
        if paired is not None:
            yield ["combined", *measure(xyz, fs, ref)]
        add(ca, points)
        yield ["combined_points" if paired is not None else "filtered_points", *measure(xyz, fs, ref)]


def b2_arms(path, ref, a, inp):
    with np.load(path) as z:
        np.testing.assert_allclose(z["t_ca"], ref["t_ca"], atol=1e-4, rtol=0)
        meta = json.loads(str(z["prov"]))
        if (
            meta["from_prep"]
            or meta["ckpt_sha256"] != "7b219f9ae2c70c7e5bcccded6472610b379ce89e073c91d409ae9e9b9a711b99"
        ):
            raise ValueError("wrong B2 inputs")
        c = {k: z[k] for k in ("ca", "n", "c", "nxt", "prv", "score", "aa_prob", "feat")}
        vol = np.load(path.parent / "vol" / (path.stem + ".npy")).astype("f")
        arms = [("B2", a.original)]
        if a.balanced:
            arms.append(("balanced", a.balanced))
        for name, p in arms:
            model = structor.load_weights(str(p), dev="cpu")
            r = ctx.stage.infer(model.stage2, c, "cpu", vol=vol, sp=z["sp"])
            if a.combine:
                yield from combined(inp, ctx.trace_view(r, z["sp"], float(z["res"]), False), ref, a.weights)
                return
            frags = v.decode(r)
            ids = [i for f in frags for i in f]
            xyz = r["pos"][np.array(ids, int)]
            chain = np.repeat(np.arange(len(frags)), [len(f) for f in frags]) if frags else []
            yield [name, *measure(xyz, ctx.groups(chain), ref)]


def case(job):
    a, tag, i, e = job
    name = e["emdb"] + ".npz"
    key = ("S" if tag == "val" else "L") + f"{i:02d}"
    path = a.data / tag / name
    dst = a.out / f"{key}.csv"
    if dst.exists():
        return key
    if tag == "low":
        for _ in range(300):
            if path.exists():
                break
            time.sleep(3)
    refdir = a.cache / "val" if tag == "val" else a.low
    with np.load(path) as inp, np.load(refdir / name) as ref:
        if tag == "val" and not a.combine:
            regs = list(sequence(inp, ref, a.weights))
            write(
                a.out / f"{key}_register.csv",
                ["case", "arm", "band", "labelled", "matched", "assigned", "correct", "strict"],
                [[key, *r] for r in regs],
            )
        scores = [] if a.combine else list(recovery(inp, ref, a.weights))
        if a.original:
            folder = a.b2val if tag == "val" else a.b2low
            scores.extend(b2_arms(folder / name, ref, a, inp))
    write(
        dst,
        [
            "case",
            "res",
            "arm",
            "reference",
            "predicted",
            "hits1",
            "hits2",
            "hits3",
            "directed",
            "either",
            "fragments",
        ],
        [[key, e["res"], *r] for r in scores],
    )
    return key


def write(path, fields, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        w.writerows(rows)
    temp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for x in ("data", "weights", "cache", "low", "out"):
        ap.add_argument(x, type=Path)
    for x in ("original", "balanced", "b2val", "b2low"):
        ap.add_argument("--" + x, type=Path)
    ap.add_argument("--combine", action="store_true", help="score the independent B2 and W2 layers only")
    a = ap.parse_args()
    if (a.combine or a.balanced or a.original) and not all((a.original, a.b2val, a.b2low)):
        ap.error("B2 comparisons require --original, --b2val and --b2low")
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    for tag, manifest in (("val", "split_ext.json"), ("low", "lowres/split.json")):
        entries = sorted(json.loads((MANIFEST / manifest).read_text())["val"], key=lambda e: e["emdb"])
        jobs = [(a, tag, i, e) for i, e in enumerate(entries, 1)]
        with ProcessPoolExecutor(max_workers=4 if tag == "val" else 2) as pool:
            for name in pool.map(case, jobs):
                print(name, flush=True)
