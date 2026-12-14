# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The DeepPick job's retrain route and loss choice against the trained-picker experiments (trained_arms.py), through the
job itself: the same sets, the even / odd split, 200 random true particles as the first positives, two draws.

    retrain_check.py run SET [--draws 0,1]       $ARMS_OUT/build/SET.jsonl (resumes: jobs already finished are kept)
    retrain_check.py table                        mean (min - max) per set and arm, beside the trained_arms numbers

Per draw, in a project of the even micrographs (trained_arms.project):
  r0          DeepPick, positives = a Pick job holding the 200 particles (hand picks), loss bce - the arms' baseline
  nnpu_truth  loss nnpu, expected_per_micrograph = the truth's mean count (the arms' nnpu)
  nnpu_en     loss auto, nothing given: picknet.choose_loss estimates the particles per micrograph from a BCE network
  r1          r0's picks -> Extract -> Class2D -> Select of the classes judged good by the truth (the user's selection
              stand-in, as the arms) -> DeepPick on that Select (start scratch: a new network, the arms' self r1)
  r1_ft       the same Select, start picker: r0's network fine-tuned
  r2          r1's picks -> Extract -> Class2D -> Select -> DeepPick (round 1's rejected classes carried: selfacc r2)
  r2_nc       the same, carry_negatives off (self r2)
Each network is scored on the odd micrographs as trained_arms.evaluate does (AP, kept recall / precision at its own
threshold). The estimate of the particles per micrograph from r0's network is recorded against the truth (arm est).
  nnpu_x0.5 / nnpu_x2  (stage sens) nnpu with the truth's count halved / doubled: how far an estimate may miss.
  nnpu_auto   (older records) loss auto with the first estimator, the r0 network's picks at its threshold (replaced).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402
import trained_arms as ta  # noqa: E402
from celeris import deeppick as dp  # noqa: E402
from celeris import picknet as pn  # noqa: E402

OUT = os.path.join(ta.OUT, "build")
ARMS = {"r0": ("pu", "bce"), "nnpu_truth": ("pu", "nnpu"), "r1": ("self", "r1"), "r2_nc": ("self", "r2"),
        "r2": ("selfacc", "r2")}


class Log:
    def __init__(self, name):
        os.makedirs(OUT, exist_ok=True)
        self.path = os.path.join(OUT, name + ".jsonl")
        self.done = {}
        if os.path.exists(self.path):
            for ln in open(self.path):
                r = json.loads(ln)
                self.done[r["key"]] = r

    def add(self, key, **rec):
        rec = dict(key=key, **rec)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        self.done[key] = rec
        print(json.dumps(rec, default=float), flush=True)


def by_label(p, label):
    jt = p.jobs()
    k = jt[(jt.label == label) & (jt.status == "finished")] if len(jt) else jt
    return p.job(int(k.id.iloc[-1])) if len(k) else None


def hand_job(p, mc, data, d):
    """A Pick job holding draw d's 200 true particles as kept picks (the hand picks)."""
    j = by_label(p, f"hand{d}")
    if j is not None:
        return j
    from celeris import pipeline as pl
    pos = data.draw(200, d)
    mics = p.micrographs(mc)
    by = dict(zip(mics.stem, mics.movie_id))
    pj = p.new_job("Pick", dict(diameter_a=data.d, micrographs=mc.id, figures="none", threshold=0.5,
                                dark=data.s.meta["dark"]), [mc], f"hand{d}")
    for st in data.even:
        xy = np.asarray(pos.get(st, np.zeros((0, 2))), np.float64).reshape(-1, 2)
        if st in by:
            n = len(xy)
            p.add_picks(pj, int(by[st]), dict(xy_a=xy, score=np.ones(n, np.float32), local_std=np.zeros(n, np.float32),
                                                local_mean=np.zeros(n, np.float32), inside=np.ones(n, np.float32)),
                        np.ones(n, bool), 0.5)
    p.table(pj, "picks").close()
    pl.finish(p, pj)
    return p.job(pj.id)


def deeppick(p, mc, pos, label, **kw):
    j = by_label(p, label)
    if j is None:
        s = dp.DeepPickSettings(**kw)
        j = dp.deeppick_job(p, mc, pos, s, label=label)
        dp.run_deeppick(p, j, log=lambda *a: None)
    return p.job(j.id)


def score(data, p, j):
    j = p.job(j.id)
    net = dp.load_network(j.find("picknet.pt"), data.dev)
    th = float(j.params["threshold_auto"])
    s = p.summary_of(j)
    res = ta.evaluate(data, [net], th)
    keep = {k: s.get(k) for k in ("positives", "negatives", "loss", "loss_why", "prior", "expected_used",
                                  "expected_estimated", "negatives_carried", "carried_from", "retrain_of", "model",
                                  "train_seconds", "picks")}
    return dict(res, **keep)


def selection(data, p, mc, picker, label):
    """picker's kept picks -> Extract -> Class2D -> Select of the classes the truth calls good (trained_arms.classes_round
    without its own picking: the job's picks, with its filters)."""
    from celeris import jobs, pipeline as pl
    j = by_label(p, label)
    if j is not None:
        return j, {}
    mics = p.micrographs(mc)
    apix = float(mics.apix.iloc[0])
    t0 = time.perf_counter()
    raw = pl.pk.suggest_box(max(1.5 * data.d * 1.3, data.d + 120), apix)
    es = pl.ExtractSettings(particle_a=1.3 * data.d, raw_box=raw, box_px=raw, dtype="float16")
    ej = pl.extract_job(p, picker, es, label=f"{label}_extract")
    pl.run(p, [ej], log=lambda *a: None)
    n_picks = int(p.summary_of(ej).get("particles", 0))
    K = int(np.clip(n_picks // 200, 10, 50))
    cj = jobs.class2d_job(p, ej, jobs.Class2DSettings(n_classes=K, gpus="auto"), label=f"{label}_class2d")
    jobs.run_class2d(p, cj, log=lambda *a: None)
    ext = p.table(ej, "particles").read(["uid", "x_a", "y_a"])
    c2 = p.table(cj, "particles").read(["uid", "cls"])
    stem_of = dict(zip(mics.movie_id, mics.stem))
    on = np.zeros(len(ext["uid"]), bool)
    for m, st in stem_of.items():
        k = np.nonzero(ext["movie"] == int(m))[0]
        if len(k):
            on[k] = pb.match_ranked(np.stack([ext["x_a"][k], ext["y_a"][k]], 1), data.s.truth.get(st, np.zeros((0, 2))),
                                    0.25 * data.d)
    byuid = {int(u): i for i, u in enumerate(ext["uid"].tolist())}
    rr = np.array([byuid[int(u)] for u in c2["uid"]])
    hit, cls = on[rr], np.asarray(c2["cls"])
    good = [int(c) + 1 for c in np.unique(cls) if hit[cls == c].mean() >= 0.5]
    sj = jobs.select_classes(p, cj, good, label=label)
    return sj, dict(sel_picks=n_picks, sel_classes=K, sel_good_classes=len(good),
                    extract_class2d_s=round(time.perf_counter() - t0, 1))


@torch.no_grad()
def estimators(data, p, mc, r0, hand):
    """Particles per micrograph from r0's network by picknet.estimate_expected (Elkan & Noto at its peaks, c from the
    held-back positives as the job draws them) on micrographs without hand picks (other) and on the training ones,
    each beside the truth's mean on the same micrographs (the even micrographs without one of 200 random particles hold
    fewer particles than the average one)."""
    from celeris.pipeline import _load_mic, optics_of
    net = dp.load_network(p.job(r0.id).find("picknet.pt"), data.dev)
    pos = dp.positive_positions(p, hand)
    mics = p.micrographs(mc)
    stem = dict(zip(mics.movie_id, mics.stem))
    train = [int(m) for m in mics.movie_id if int(m) in pos]
    other = [int(m) for m in mics.movie_id if int(m) not in pos]
    optics = optics_of(p, mc)
    samples, held, _, _ = pn.training_set(lambda m: _load_mic(p, mc, m), train, pos, {}, data.d, optics,
                                          data.s.meta["dark"], int(r0.params.get("seed") or 0), data.dev)
    shift, c, _ = pn.labelled_share(net, samples, held, data.d, data.dev)
    out = dict(truth_mean=round(data.expected, 1), n_other=len(other), labelled_share=round(c, 4),
               labelled_true=round(sum(map(len, pos.values())) / max(sum(len(data.s.truth.get(stem[m], ())) for m in train), 1), 4))
    for name, ids in (("other", other), ("train", train)):
        ids = ids[:pn.ESTIMATE_MICS]
        imgs = [data.get(stem[m])[:2] for m in ids]
        out[f"est_{name}"] = round(pn.estimate_expected(net, imgs, shift, c, data.d, data.dev), 1) if imgs else None
        out[f"truth_{name}"] = round(float(np.mean([len(data.s.truth.get(stem[m], ())) for m in ids])), 1) if ids else None
    del samples
    return out


def run(a):
    dev = torch.device(a.device)
    data = ta.Data(a.set, dev)
    log = Log(a.set)
    for d in [int(x) for x in a.draws.split(",")]:
        p, mc = ta.project(data, f"build_{d}")
        hand = hand_job(p, mc, data, d)

        def rec(name, j, **extra):
            key = f"{name}|{d}"
            if key not in log.done:
                log.add(key, set=a.set, arm=name, draw=d, job=p.job(j.id).name, **extra, **score(data, p, j))

        r0 = deeppick(p, mc, hand, f"r0_{d}", seed=d, loss="bce")
        rec("r0", r0)
        if f"est|{d}" not in log.done:
            log.add(f"est|{d}", set=a.set, arm="est", draw=d, **estimators(data, p, mc, r0, hand))
        if "pu" in a.stages:
            rec("nnpu_truth", deeppick(p, mc, hand, f"nnpu_truth_{d}", seed=d, loss="nnpu",
                                        expected_per_micrograph=data.expected), truth_mean=round(data.expected, 1))
            rec("nnpu_en", deeppick(p, mc, hand, f"nnpu_en_{d}", seed=d, loss="auto"), truth_mean=round(data.expected, 1))
        if "sens" in a.stages:                      # nnPU with the prior off by a factor: how much an estimate may miss
            for f in (0.5, 2.0):
                rec(f"nnpu_x{f:g}", deeppick(p, mc, hand, f"nnpu_x{f:g}_{d}", seed=d, loss="nnpu",
                                             expected_per_micrograph=f * data.expected), truth_mean=round(data.expected, 1))
        if "retrain" in a.stages:
            s1, st1 = selection(data, p, mc, r0, f"sel1_{d}")
            r1 = deeppick(p, mc, s1, f"r1_{d}", seed=d, start="scratch")
            rec("r1", r1, **st1)
            rec("r1_ft", deeppick(p, mc, s1, f"r1_ft_{d}", seed=d, start="picker"))
            s2, st2 = selection(data, p, mc, r1, f"sel2_{d}")
            rec("r2", deeppick(p, mc, s2, f"r2_{d}", seed=d, start="scratch"), **st2)
            rec("r2_nc", deeppick(p, mc, s2, f"r2_nc_{d}", seed=d, start="scratch", carry_negatives=False))
        torch.cuda.empty_cache()


def table(a):
    import glob
    import pandas as pd
    rows = [json.loads(x) for f in glob.glob(os.path.join(OUT, "*.jsonl")) for x in open(f)]
    arms = [json.loads(x) for x in open(a.arms)] if a.arms else []
    df = pd.DataFrame(rows)
    print("| set | arm | AP (min - max) | kept R | kept P | arms' AP | n |")
    print("|---|---|---|---|---|---|---|")
    for (st, arm), g in df[df.arm != "est"].groupby(["set", "arm"], sort=False):
        ref = ""
        if arm in ARMS:
            aa, var = ARMS[arm]
            v = [r["ap"] for r in arms if r.get("set") == st and r.get("arm") == aa and r.get("variant") == var
                 and str(r.get("level")) == "200"]
            ref = f"{np.mean(v):.3f} ({min(v):.2f}-{max(v):.2f})" if v else ""
        print(f"| {st} | {arm} | {g.ap.mean():.3f} ({g.ap.min():.2f}-{g.ap.max():.2f}) | {g.kept_recall.mean():.2f} | "
              f"{g.kept_precision.mean():.2f} | {ref} | {len(g)} |")
    est = df[df.arm == "est"]
    if len(est):
        cols = [c for c in est.columns if c.startswith(("est_", "truth_", "labelled_")) and est[c].notna().any()]
        print(est[["set", "draw"] + cols].to_string(index=False))
    au = df[df.arm.isin(["nnpu_auto", "nnpu_en"])]
    if len(au):
        print(au[["set", "arm", "draw", "loss", "expected_estimated", "truth_mean", "ap"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "table"])
    ap.add_argument("set", nargs="?", default="")
    ap.add_argument("--draws", default="0,1")
    ap.add_argument("--stages", default="pu,retrain")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default="", help="table: the trained_arms results (jsonl) to show beside")
    a = ap.parse_args()
    table(a) if a.what == "table" else run(a)
