# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Train and evaluate a C-alpha fragment scorer on frozen W2 graphs. Run with PYTHONPATH=."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from evaluate import match

from celeris import structor
from celeris import structor_nets as sn
from celeris import structor_stage2 as ss
from celeris import structor_v2 as v


def prepared_graph(z, w, dev):
    """A training crop in the grid's own frame. Labels enter only after inference."""
    if "vol_q" in z and abs(float(z["vol_q"]) - sn.NORM_Q) > 1e-3:
        raise ValueError("reprocess this crop with the current detector normalisation")
    v, sp = z["vol"].astype(np.float32), z["spacing"].astype(float)
    cand = sn.candidates(v, sp, w.detector, w.settings["thr"], dev, w.settings["halo"])
    graph = ss.infer(w.stage2, cand, dev, vol=v, sp=sp)
    graph.update(t_ca=(z["ca"] * sp)[:, ::-1], t_nxt=z["nxt"], res=z["res"], sp=sp, from_prep=True)
    return graph


def labels(triples, t_of, nxt):
    """0 for false paths, 1 for correct forward paths, 2 for reverse. -1 is never a match."""
    a, b, c = t_of[triples].T
    valid = (a >= 0) & (b >= 0) & (c >= 0)
    target = np.zeros(len(a), np.int64)
    a, b, c = a[valid], b[valid], c[valid]
    fwd = (nxt[a] == b) & (nxt[b] == c)
    rev = (nxt[c] == b) & (nxt[b] == a)
    target[valid] = fwd.astype(np.int64) + 2 * rev
    return target


def cache(args):
    w = structor.load_weights(args.weights, dev=args.device)
    args.out.mkdir(exist_ok=True, parents=True)
    for p in sorted(args.data.glob("EMD-*.npz")):
        if p.name.count(".") != 1:
            continue
        dst = args.out / p.name
        with np.load(p) as z:
            if args.prep:
                if "vol_q" not in z:
                    raise ValueError(f"unknown crop normalisation for {p}, reprocess with fetch.py")
                r = prepared_graph(z, w, args.device)
            else:
                from_prep = json.loads(str(z["prov"]))["from_prep"]
                c = {k: z[k] for k in ("ca", "n", "c", "nxt", "prv", "score", "aa_prob", "feat")}
                vol = np.load(p.parent / "vol" / (p.stem + ".npy")).astype(np.float32)
                r = ss.infer(w.stage2, c, args.device, vol=vol, sp=z["sp"])
                r.update({k: z[k] for k in ("t_ca", "t_nxt", "res", "sp")})
                r["from_prep"] = from_prep
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp, **r)
        os.replace(tmp, dst)
        print(p.stem, len(r["pos"]), flush=True)


def check_split(ids, split):
    base = Path(__file__).parent / "manifest"
    high = json.loads((base / "split_ext.json").read_text())
    low = json.loads((base / "lowres" / "split.json").read_text())
    key = "train_ext" if split == "train" else "val"
    allowed = {e["emdb"] for e in high[key] + low[split]}
    if not ids or ids - allowed:
        mode = "training" if split == "train" else "validation"
        raise ValueError(f"empty or invalid {mode} selection: {sorted(ids - allowed)[:4]}")


def counts(r, paths):
    """Truth, predicted, hits at 3 A, correctly directed runs, reversed runs, hits at 1.5 A."""
    ids = np.array([i for f in paths for i in f], dtype=int)
    pos = r["pos"][ids]
    ti, pi = match(r["t_ca"], pos, 3.0)
    mapping = np.full(len(r["pos"]), -1, int)
    mapping[ids[pi]] = ti
    directed = [set(), set()]
    for f in paths:
        tri = np.lib.stride_tricks.sliding_window_view(np.asarray(f), 3)
        lab = labels(tri, mapping, r["t_nxt"])
        for i in (0, 1):
            directed[i].update(tri[lab == i + 1].ravel().tolist())
    return [len(r["t_ca"]), len(ids), len(ti), len(directed[0]), len(directed[1]), len(match(r["t_ca"], pos, 1.5)[0])]


def graphs(folders, split):
    paths = sorted(p for d in folders for p in d.glob("EMD-*.npz"))
    names = {p.stem for p in paths}
    check_split(names, split)
    if len(names) != len(paths):
        raise ValueError("duplicate graph IDs")
    for p in paths:
        with np.load(p) as z:
            if split == "val" and z.get("from_prep", True):
                raise ValueError(f"validation requires a whole map with recorded provenance: {p}")
            yield p.stem, {k: z[k] for k in z.files}


def bonds(r, radius, cut=0.04, u=0.75):
    """Reference bonds remaining after each W2 step. Fix the one-to-one assignment before linking."""
    ix = r["order"][r["keep"][r["order"]] >= cut]
    nxt = r["t_nxt"]
    left = np.flatnonzero(nxt >= 0)
    total = len(left)
    ti, pi = match(r["t_ca"], r["pos"][ix], radius)
    loc = np.full(len(nxt), -1, int)
    loc[ti] = pi
    a, b = loc[left], loc[nxt[left]]
    have = (a >= 0) & (b >= 0)
    a, b = a[have], b[have]
    if not len(a):
        return [total, 0, 0, 0, 0]
    # Mirror stage2.links: mass on discarded neighbours moves to the open end.
    n = len(r["pos"])
    selected = np.zeros(n, bool)
    selected[ix] = True
    src, dst = r["src"], r["dst"]
    drop = ~selected[dst]
    open_cost = []
    for side in ("s", "p"):
        p = np.exp(r["ln" + side].astype(float))
        np.add.at(p, src[drop], np.exp(r["l" + side][drop].astype(float)))
        open_cost.append(-np.log(np.clip(p, 1e-30, None)) + u)
    key = src.astype(np.int64) * n + dst
    pair = ix[a] * n + ix[b]
    edge = np.isin(pair, key)
    fwd = np.searchsorted(key, pair[edge])
    rev = np.searchsorted(key, ix[b[edge]] * n + ix[a[edge]])
    cost = -(r["ls"][fwd] + r["lp"][rev])
    beats_open = cost < open_cost[0][ix[a[edge]]] + open_cost[1][ix[b[edge]]]
    chosen = ss.links(r, ix, u)[a] == b
    return [total, len(a), int(edge.sum()), int(beats_open.sum()), int(chosen.sum())]


def diagnose(args):
    rows = [
        {"emdb": tag, "res": float(r["res"]), "at_3": bonds(r, 3.0), "at_1_5": bonds(r, 1.5)}
        for tag, r in graphs(args.data, "val")
    ]
    args.out.write_text(json.dumps(rows, indent=1))


def fit(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    pools = [[], []]
    for tag, r in graphs(args.data, "train"):
        ix = r["order"][r["keep"][r["order"]] >= 0.04]
        tri = v.triples(r, ix)
        if not len(tri):
            continue
        # One-to-one correspondence before labelling any competing paths.
        ti, pi = match(r["t_ca"], r["pos"][ix], 3.0)
        t = np.full(len(r["pos"]), -1, int)
        t[ix[pi]] = ti
        if len(tri) > 12000:
            tri = tri[rng.choice(len(tri), 12000, replace=False)]
        x = v.features(r, tri)
        y = torch.from_numpy(labels(tri, t, r["t_nxt"]))
        pools[int(float(r["res"]) > 4.5)].append((tag, x, y))
    pools = [p for p in pools if p]
    if not pools:
        raise ValueError("no candidate triples in training graphs")
    ids = [tag for pool in pools for tag, _, _ in pool]
    print("maps", [len(p) for p in pools], "triples", [sum(len(y) for _, _, y in p) for p in pools], flush=True)
    model = v.PathNet().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(1, args.steps + 1):
        pool = pools[rng.integers(len(pools))]
        _, x, y = pool[rng.integers(len(pool))]
        sel = torch.randint(len(x), (512,))
        logits = model(x[sel].to(args.device))
        loss = torch.nn.functional.cross_entropy(logits, y[sel].to(args.device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 500 == 0 or step == args.steps:
            print(step, loss.item(), flush=True)
    torch.save(
        {
            "state": model.cpu().state_dict(),
            "path_format": v.PATH_FORMAT,
            "step": args.steps,
            "seed": args.seed,
            "trained": ids,
        },
        args.out,
    )


def compare(rows):
    """Percentage scores, with intervals on paired pooled differences in percentage points."""
    keys = ("recall", "precision", "chained", "reversed", "recall_1.5")

    def rates(c):
        # An empty trace contributes zero to equal-map precision.
        return 100.0 * c[..., [2, 2, 3, 4, 5]] / np.maximum(1, c[..., [0, 1, 0, 0, 0]])

    draw = np.random.default_rng(0).integers(len(rows), size=(2000, len(rows)))
    result = {}
    for name in ("w2", "strict", "paths"):
        if name not in rows[0]:
            continue
        counts = np.array([r[name] for r in rows])
        samples = rates(counts[draw].sum(1))
        if name == "w2":
            reference = samples
        delta = np.percentile(samples - reference, [2.5, 97.5], axis=0).T
        result[name] = {
            "maps": len(rows),
            "empty": int((counts[:, 1] == 0).sum()),
            "pooled": dict(zip(keys, rates(counts.sum(0)))),
            "macro": dict(zip(keys, rates(counts).mean(0))),
            "delta95": dict(zip(keys, delta.tolist())),
        }
    return result


def evaluate(args):
    model = v.load_paths(args.paths, args.device)
    rows = []
    for tag, r in graphs(args.data, "val"):
        w2 = v.w2_paths(r)
        base = list(v.strict_paths(r, w2))
        trial = v.decode(r, model=model, threshold=args.threshold, resolution=float(r["res"]), extend=args.extend)
        original = counts(r, w2)
        base_score = original if base == w2 else counts(r, base)
        row = {
            "emdb": tag,
            "res": float(r["res"]),
            "w2": original,
            "strict": base_score,
            "paths": original if trial == w2 else counts(r, trial),
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    summary = {}
    for name, lo, hi in (("sharp", 0, 4.5), ("transition", 4.5, 5), ("coarse", 5, 8.01)):
        panel = [r for r in rows if lo <= r["res"] < hi]
        if panel:
            summary[name] = compare(panel)
    args.out.write_text(
        json.dumps({"threshold": args.threshold, "extend": args.extend, "rows": rows, "summary": summary}, indent=1)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_subparsers(dest="mode", required=True)
    for name in ("cache", "fit", "eval", "diagnose"):
        p = mode.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name == "cache":
            p.add_argument("data", type=Path)
            p.add_argument("--weights", default="")
            p.add_argument("--prep", action="store_true", help="training crops instead of mkcache output")
        else:
            p.add_argument("data", type=Path, nargs="+")
        if name == "fit":
            p.add_argument("--steps", type=int, default=10000)
            p.add_argument("--seed", type=int, default=17)
        if name == "eval":
            p.add_argument("--paths", required=True)
            p.add_argument("--threshold", type=float, default=v.PATH_THRESHOLD)
            p.add_argument("--extend", action="store_true")
    args = ap.parse_args()
    if args.mode != "cache" and args.out.exists():
        ap.error("choose a fresh output path")
    {"cache": cache, "fit": fit, "eval": evaluate, "diagnose": diagnose}[args.mode](args)


if __name__ == "__main__":
    main()
