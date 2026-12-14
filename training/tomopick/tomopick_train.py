# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Train the pretrained tomogram picker (celeris/tomonet_multi.py, the shipped celeris/tomopicknet.pt) on stored grids
(tomopick_data.py).

usage:
  python training/tomopick/tomopick_train.py STORE [STORE ...] --spec SPEC.json --out RUN [--steps 30000] [--gpu 0]
         [--seed 0] [--no-automated] [--exclude t02 t03] [--widths 24,48,96,192] [--lr 1e-3] [--init NET.pt]
         [--every 2000]

Volumes: every stored run of the cases whose split is train, each processing a volume of its own (weight 1 / the
processings, each case weighted alike: CASE_WEIGHT = 1 / its runs, scaled by the case's "weight" in SPEC). Label
kinds: --no-automated drops every class whose labels are not ground truth (the ablation). Expected particles (the PU
priors) by the case's "kind" in SPEC (simulated / phantom / cell): EXPECTED. Checkpoints RUN/net_<step>.pt, the last
RUN/net.pt, RUN/train.json (settings, losses; cases by ID only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))

# (class labels: particles per tomogram = this x the labelled, generic channel: the same)
EXPECTED = {"simulated": (1.05, 1.1), "phantom": (1.5, 1.6), "cell": (1.5, 4.0)}
AUTOMATED_FACTOR = 1.3      # automated labels: x this on the class's expected factor (they miss more)


def load_volumes(stores, spec, split="train", no_automated=False, exclude=(), log=print):
    from celeris import tomonet_multi as tm
    cases = {c["case"]: c for c in spec["cases"]}
    vols = []
    for store in stores:
        index = json.load(open(os.path.join(store, "index.json")))
        for cid, info in index["cases"].items():
            if info["split"] != split or cid in exclude or cid not in cases:
                continue
            case = cases[cid]
            ce, ge = EXPECTED[case.get("kind", "cell")]
            diam = {k.lower(): float(v) for k, v in (case.get("diameters") or {}).items()}
            cv = []
            for run in info["runs"]:
                meta = json.load(open(os.path.join(store, cid, run + ".json")))
                picks, classes, extra, auto = {}, [], [], False
                for k, p in meta["picks"].items():
                    if no_automated and p["kind"] != "gt":
                        continue
                    P = np.asarray(p["zyx"], float).reshape(-1, 3)
                    if k.startswith("generic:"):
                        d = diam.get(k.split(":", 1)[1])
                        if d:
                            extra.append(np.c_[P, np.full(len(P), d)])
                        continue
                    if k not in tm.DIAMETER_A:
                        continue
                    picks[k] = P
                    classes.append(k)
                    auto |= p["kind"] != "gt"
                if not classes and not extra:
                    continue
                for proc in meta["processings"]:
                    data = np.load(os.path.join(store, cid, f"{run}.{proc}.npy"), mmap_mode="r")
                    cv.append(tm.Volume(data=data, picks=picks, classes=tuple(classes),
                                        generic_extra=np.concatenate(extra) if extra else np.zeros((0, 4)),
                                        expected=ce * (AUTOMATED_FACTOR if auto else 1.0), generic_expected=ge,
                                        weight=1.0 / len(meta["processings"]), name=f"{cid}/{run}.{proc}"))
            if not cv:
                continue
            tot = sum(v.weight for v in cv)
            for v in cv:
                v.weight *= float(case.get("weight", 1.0)) / tot
            vols += cv
            log(f"{cid}: {len(cv)} volumes, classes {sorted({c for v in cv for c in v.classes})}"
                f"{', generic objects' if any(len(v.generic_extra) for v in cv) else ''}")
    return vols


def main(argv=None):
    import torch
    from celeris import tomonet_multi as tm
    from public_record import public_arguments
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stores", nargs="+")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ledger", action="store_true", help="hold the GPU in the machine's ledger (gpulock)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-automated", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--widths", default=",".join(map(str, tm.WIDTHS)))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=tm.BATCH)
    ap.add_argument("--crop", default=",".join(map(str, tm.CROP)), help="training crop Z,Y,X (voxels)")
    ap.add_argument("--init", default="")
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--balanced", action="store_true", help="crops centred class by class (tomonet_multi.train)")
    ap.add_argument("--negatives", default="", help="mined false picks (tomopick_eval.py mine): {case: {run: {class: zyx}}}")
    ap.add_argument("--aug", default="standard", choices=("standard", "heavy"))
    ap.add_argument("--device", default="", help="torch device (default: cuda:GPU when available, else cpu)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from tomopick_eval import hold_gpu
    _hold = hold_gpu(a.gpu, "tomopick") if a.ledger else None
    dev = torch.device(a.device or (f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    logf = open(os.path.join(a.out, "train.log"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
    spec = json.load(open(a.spec))
    vols = load_volumes(a.stores, spec, no_automated=a.no_automated, exclude=a.exclude, log=log)
    if a.negatives:
        mined = json.load(open(a.negatives))
        n = 0
        for v in vols:
            cid, rest = v.name.split("/", 1)
            run = rest.rsplit(".", 1)[0]
            for cls, P in mined.get(cid, {}).get(run, {}).items():
                v.negatives[cls] = np.asarray(P, float).reshape(-1, 3)
                n += len(P)
        log(f"{n} mined false picks as negatives")
    log(f"{len(vols)} training volumes")
    if a.init:
        net, _ = tm.load(a.init, dev)
    else:
        net = tm.MultiNet(tuple(int(x) for x in a.widths.split(","))).to(dev)
    losses = []

    def ckpt(step, n):
        tm.save(n, os.path.join(a.out, f"net_{step}.pt"), step=step)
    info = tm.train(net, vols, steps=a.steps, batch=a.batch, crop=tuple(int(x) for x in a.crop.split(",")), lr=a.lr, seed=a.seed, dev=dev, log=log, checkpoint=ckpt,
                    every=a.every, balanced=a.balanced, aug_level=a.aug)
    tm.save(net, os.path.join(a.out, "net.pt"), step=a.steps)
    json.dump(dict(arguments=public_arguments(a), info=info, volumes=[v.name for v in vols], losses=losses),
              open(os.path.join(a.out, "train.json"), "w"), indent=1)
    log(json.dumps(info))


if __name__ == "__main__":
    main()
