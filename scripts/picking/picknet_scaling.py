# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""DeepPick's general model trained on more labelled sets: the learning curve and the test (its
successor study: records/benchmarks/picknet-complete.md). $PICKBENCH = the work root (sets/ as pb.py; nets/, results/ written here).

    picknet_scaling.py train NAME --sets A,B,... [--seed S] [--widths 32,48,64,96,128] [--steps 20000]
        the shipped model's recipe (training/picknet/train_net.py pretrain: BCE, 24 px per diameter, 20k steps, batch 16, crop 128,
        lr 1e-3, jitter 0.2, CryoPPP's excluded particles as negatives, every micrograph of each set, sets equally
        weighted) -> nets/NAME.pt
    picknet_scaling.py score NAME --sets T1,T2,... [--net PATH]
        the DeepPick job's general route with that network on each set's odd micrographs (multiscale score map,
        candidates, kept = probability >= picknet.GENERAL_THRESHOLD, local std / mean filters, inside the real area,
        region map P(ice) >= regions.MIN_ICE) -> results/NAME.json: AP over all candidates (pb.score_arm), recall /
        precision at 1 x the truth, kept recall / precision, picks per truth, seconds per micrograph (median, the
        micrograph on the GPU: scoring only; and with the full-size file read where it exists, --full)
    picknet_scaling.py table NAME[,NAME...] --sets ...    the per-set AP table, mean and worst set
    picknet_scaling.py record NAME[,NAME...] --out JSON [--extra JSON]   the public record (case IDs, no paths)

NAME "shipped" scores celeris/picknet.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTHS = "32,48,64,96,128"          # the shipped model's
STEPS = 20000


def net_path(name):
    if name == "shipped":
        from celeris import picknet as pn
        return pn.WEIGHTS
    return os.path.join(pb.ROOT, "nets", name + ".pt")


def train(a):
    cmd = [sys.executable, "-u", os.path.join(HERE, "..", "..", "training", "picknet", "train_net.py"), "pretrain", a.name, "--train", a.sets,
           "--steps", str(a.steps), "--loss", a.loss, "--npx", "24", "--widths", a.widths, "--seed", str(a.seed)]
    if a.prior_factor:
        cmd += ["--prior-factor", a.prior_factor]
    t0 = time.time()
    print(" ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, check=True)
    rec = dict(name=a.name, sets=a.sets.split(","), seed=a.seed, widths=a.widths, steps=a.steps, loss=a.loss,
               prior_factor=a.prior_factor,
               train_s=round(time.time() - t0, 1))
    os.makedirs(os.path.join(pb.ROOT, "results"), exist_ok=True)
    json.dump(rec, open(os.path.join(pb.ROOT, "results", f"train_{a.name}.json"), "w"), indent=1)


def _pick(net, mic, apix, ctf, optics, diam, dev):
    """deeppick.run_deeppick's pick() for the general model (multiscale), without a project."""
    import torch
    from celeris import deeppick as dp
    from celeris import picking as pk
    from celeris import picknet as pn
    from celeris import regions as rg
    img, wa = pn.prepare(mic, apix, diam, ctf, optics, True)
    prob = pn.score_map_multi(net, mic, apix, diam, ctf, optics, True, img)
    c = pn.candidates(prob, img, wa, diam, 0.5)
    v = dp._valid(img, wa, 0.0)
    px = np.round(pk.xy_to_px(c.xy_a, wa)).astype(int)
    inside = v[px[:, 1].clip(0, img.shape[0] - 1), px[:, 0].clip(0, img.shape[1] - 1)].cpu().numpy()
    keep = np.zeros(len(c.score), bool)
    keep[pk.select(c, pn.GENERAL_THRESHOLD, 2.0, 3.0)] = True
    keep &= inside
    region = rg.region_map(mic, apix, dark=True).ice_margin(c.xy_a, 0.5 * diam)
    keep &= region >= rg.MIN_ICE
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return dict(xy_a=c.xy_a, score=c.score, keep=keep)


def score(a):
    import torch
    from celeris import deeppick as dp
    dev = torch.device("cuda")
    path = a.net or net_path(a.name)
    net = dp.load_network(path, dev)
    out_p = os.path.join(pb.ROOT, "results", f"score_{a.name}.json")
    out = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for sname in a.sets.split(","):
        if sname in out and not a.again:
            continue
        s = pb.BenchSet(sname)
        op = s.optics()
        stems = s.stems()[1::2]                      # the odd micrographs (the panel's test half)
        rows, secs, full_secs = {}, [], []
        for i, st in enumerate(stems):
            mic, apix, ctf, r = s.load(st, dev)
            t1 = time.perf_counter()
            rows[st] = _pick(net, mic, apix, ctf, op, s.diameter, dev)
            secs.append(time.perf_counter() - t1)
            if a.full and i < a.full and os.path.exists(str(r.path)):
                t2 = time.perf_counter()
                m2, ap2, c2, _ = s.full(st, dev)
                _pick(net, m2, ap2, c2, op, s.diameter, dev)
                full_secs.append(time.perf_counter() - t2)
        res = pb.score_arm(rows, s.truth, stems, s.diameter)
        mirrored = None
        if a.mirror:                                  # frame check: the truth mirrored in y scores near zero
            ny = {st: float(s.mics[s.mics.stem == st].iloc[0].ny * s.mics[s.mics.stem == st].iloc[0].apix) for st in stems}
            tm = {st: np.stack([v[:, 0], ny[st] - v[:, 1]], 1) for st, v in s.truth.items() if st in ny}
            mirrored = pb.score_arm(rows, tm, stems, s.diameter).get("ap")
        out[sname] = dict(res, micrographs=len(stems), s_per_mic=round(float(np.median(secs)), 4),
                          s_per_mic_full=round(float(np.median(full_secs)), 4) if full_secs else None,
                          ap_y_mirrored=mirrored)
        print(a.name, sname, json.dumps(out[sname]), flush=True)
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        json.dump(out, open(out_p + ".tmp", "w"), indent=1)
        os.replace(out_p + ".tmp", out_p)


def table(a):
    sets = a.sets.split(",")
    for name in a.name.split(","):
        p = os.path.join(pb.ROOT, "results", f"score_{name}.json")
        if not os.path.exists(p):
            print(name, "not scored")
            continue
        r = json.load(open(p))
        ap = [r[s]["ap"] for s in sets if s in r]
        t = [r[s]["s_per_mic"] for s in sets if s in r]
        print(f"{name:24s}", " ".join(f"{r[s]['ap']:.3f}" if s in r else "  -  " for s in sets),
              f"| mean {np.mean(ap):.3f} worst {min(ap):.3f} ({len(ap)} sets) | s/mic {np.mean(t):.3f}")


def record(a):
    """Every scored network on the test group -> one public record: sets by case ID (private/cases.json maps them),
    training sets by ID, no paths (public_record.leftovers checks)."""
    sys.path.insert(0, os.path.join(HERE, ".."))
    from public_record import leftovers
    cases = json.load(open(os.path.join(pb.ROOT, "private", "cases.json")))
    ids = {v: k for grp in ("test", "train", "excluded") for k, v in cases[grp].items()}
    test = list(cases["test"])
    out = dict(protocol="picknet-scaling (benchmarks record)", test=test, networks={})
    for name in a.name.split(","):
        p = os.path.join(pb.ROOT, "results", f"score_{name}.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        tr_p = os.path.join(pb.ROOT, "results", f"train_{name}.json")
        tr = json.load(open(tr_p)) if os.path.exists(tr_p) else {}
        per = {ids.get(s, "?"): {k: v for k, v in res.items()} for s, res in r.items() if ids.get(s) in test}
        aps = [per[c]["ap"] for c in test if c in per]
        out["networks"][name] = dict(
            trained_on=[ids.get(s, "?") for s in tr.get("sets", [])], seed=tr.get("seed"), widths=tr.get("widths"),
            steps=tr.get("steps"), train_s=tr.get("train_s"), per_set=per,
            mean_ap=round(float(np.mean(aps)), 4) if len(aps) == len(test) else None,
            worst_ap=round(float(min(aps)), 4) if len(aps) == len(test) else None,
            worst_set=test[int(np.argmin([per[c]["ap"] for c in test]))] if len(aps) == len(test) else None,
            s_per_mic_mean=round(float(np.mean([per[c]["s_per_mic"] for c in test if c in per])), 4) if per else None)
    if a.extra:
        out.update(json.load(open(a.extra)))
    bad = leftovers(out)
    if bad:
        raise SystemExit(f"path-like strings: {bad[:5]}")
    json.dump(out, open(a.out, "w"), indent=1)
    print("record", a.out, len(out["networks"]), "networks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("train", "score", "table", "record"))
    ap.add_argument("--out", default="")
    ap.add_argument("--extra", default="", help="record: a JSON of further numbers (after-2D, decisions) to merge")
    ap.add_argument("name")
    ap.add_argument("--sets", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--widths", default=WIDTHS)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--net", default="")
    ap.add_argument("--loss", default="bce", help="train: bce (the shipped recipe) or pu (nnPU, per-set prior)")
    ap.add_argument("--prior-factor", dest="prior_factor", default="", help="train with --loss pu: SET=F,...")
    ap.add_argument("--full", type=int, default=0, help="also time this many micrographs from the full-size file")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--again", action="store_true")
    a = ap.parse_args()
    dict(train=train, score=score, table=table, record=record)[a.what](a)
