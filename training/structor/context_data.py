# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Prepare supervised fixed W2 traces and relaxed alternatives. No sealed cases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from celeris import structor
from celeris import structor_context as ctx
from celeris import structor_stage2 as stage

DETECTOR = "c7f6fdafaf9cf19cbbaf7edc2f9d1150d7a1009ff539a38abed871f2367197c6"
W2 = "ab9c84310be394ca1f6051d17f00a8c3ece16a8ed57037505cb771f1de2490df"
MANIFEST = Path(__file__).parent / "manifest"


def targets(ca, basis, chain, z):
    """Reciprocal matches for training only. Neighbour labels never bridge a chain break."""
    t, aa, nxt = z["t_ca"], z["t_aa"], z["t_nxt"].astype(int)
    if not len(t):
        raise ValueError("No reference C-alpha sites")
    d, k = cKDTree(t).query(ca)
    mutual = cKDTree(ca).query(t)[1][k] == np.arange(len(ca))
    ok = mutual & (d <= 3)
    valid = mutual & (d <= 2.25)
    shift = np.einsum("ni,nij->nj", t[k] - ca, basis)
    prv = np.full(len(t), -1, int)
    linked = np.flatnonzero(nxt >= 0)
    prv[nxt[linked]] = linked
    ids = np.full((len(ca), 5), -1, int)
    ids[valid, 2] = k[valid]
    for axis, edge in ((1, nxt), (-1, prv)):
        for i in (1, 2):
            p = ids[:, 2 + axis * (i - 1)]
            ids[:, 2 + axis * i] = np.where(p >= 0, edge[p], -1)
    letters = np.where((ids >= 0) & (aa[ids] >= 0) & (aa[ids] < 20), aa[ids], -1)
    good = np.zeros(len(ca), bool)
    good[:-1] = ok[:-1] & ok[1:] & (np.diff(chain) == 0) & (nxt[k[:-1]] == k[1:])
    quality = np.column_stack([mutual & (d <= 1), mutual & (d <= 2), ok, good])
    return {"letters": letters.astype(np.int8), "quality": quality, "shift": shift.clip(-3, 3).astype("f")}


def prepare(job):
    kind, name, source, archive, dest = job
    out = dest / kind / (name + ".npz")
    if out.exists():
        return 0
    with np.load(source / (name + ".npz")) as z:
        meta = json.loads(str(z["prov"]))
        if meta["ckpt_sha256"] != DETECTOR or bool(meta["from_prep"]) != (kind in ("standard", "relaxed")):
            raise ValueError(f"Unexpected input {kind} {name}")
        if kind == "standard":
            with np.load(archive / (name + ".npz")) as a:
                ca, basis, chain, geo, grid = (a[key] for key in ("ca", "basis", "chain", "geo", "grid"))
                if abs(geo[0, 1] + 3.5 - float(z["res"])) > 0.01:
                    raise ValueError("Resolution mismatch")
        else:
            cloud = {k: z[k] for k in ("ca", "n", "c", "nxt", "prv", "score", "aa_prob", "feat")}
            vol = np.load(source / "vol" / (name + ".npy")).astype(np.float32)
            w = structor.load_weights("", dev="cpu")
            if structor._sha256(w.path) != W2:
                raise ValueError("Expected W2")
            r = stage.infer(w.stage2, cloud, "cpu", vol=vol, sp=z["sp"])
            trace = ctx.trace_view(r, z["sp"], float(z["res"]), True)
            ca, chain = trace["ca"], trace["chain"]
            geo, grid, basis = ctx.observe(trace, cloud, vol)
        data = {
            "geo": geo,
            "grid": grid,
            "chain": chain.astype(np.int32),
            "ca": ca.astype("f"),
            "basis": basis,
        }
        if kind in ("standard", "relaxed"):
            if not len(ca):
                return 0
            data.update(targets(ca, basis, chain, z))
        else:
            base = ctx.trace_view(r, z["sp"], float(z["res"]), False)
            data.update({"base_" + k: base[k] for k in ("ca", "chain", "aa_prob", "keep")})
            if kind == "val":
                bg, bgrid, _ = ctx.observe(base, cloud, vol)
                data.update(base_geo=bg, base_grid=bgrid)
        if not np.isfinite(geo).all() or not np.isfinite(grid).all():
            raise ValueError("Nonfinite observations")
        tmp = out.with_suffix(".partial.npz")
        np.savez(tmp, **data)
        tmp.replace(out)
        return len(ca)


def jobs(args):
    manifest = json.loads((MANIFEST / "split_ext.json").read_text())
    coarse = json.loads((MANIFEST / "lowres/split.json").read_text())
    train = {e["emdb"] for e in manifest["train_ext"]}
    protected = {e["emdb"] for s in (manifest, coarse) for part in ("val", "test") for e in s[part]}
    names = sorted(p.stem for p in args.archive.glob("EMD-*.npz"))
    if not names or not set(names) <= train or set(names) & protected:
        raise ValueError("Training inputs must be exclusively train_ext")
    rng = np.random.default_rng(17)
    chosen = sorted(rng.choice(names, min(len(names), args.samples), replace=False))
    for kind, source, ids in [
        ("standard", args.cache / "train", names),
        ("relaxed", args.cache / "train", chosen),
        ("val", args.cache / "val", sorted(e["emdb"] for e in manifest["val"])),
        ("low", args.low, sorted(e["emdb"] for e in coarse["val"])),
    ]:
        (args.out / kind).mkdir(exist_ok=True, parents=True)
        yield kind, [(kind, n, source, args.archive, args.out) for n in ids]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "archive", "low", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=384)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for tag, items in jobs(args):
        with ProcessPoolExecutor(max_workers=args.workers if tag != "low" else 1) as pool:
            total = 0
            for i, k in enumerate(pool.map(prepare, items), 1):
                total += k
                if i % 40 == 0 or i == len(items):
                    print(tag, i, len(items), total, flush=True)
