# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Topaz on a benchmark set (comparator only: its own environment, never a dependency of Celeris).

    run_topaz.py pre SET            topaz preprocess at ~8 A/px (its usual binning)
    run_topaz.py pretrained SET [--model resnet16_u64]
    run_topaz.py train SET [--picks 1000] [--epochs 10]      trains on the even micrographs' truth (a random --picks of them)

Writes arms/<set>/topaz_*.npz (pb.py). Scores are Topaz's log-likelihood ratio; keep = score >= 0 (p >= 0.5).
Run with the Celeris env's python for the npz step; the topaz command comes from TOPAZ_BIN.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402

TOPAZ = os.environ.get("TOPAZ_BIN", f"{pb.ROOT}/env_topaz/bin/topaz")
PIX = 8.0                # Topaz's usual working pixel size


def scale_of(s: pb.BenchSet) -> int:
    return max(1, int(round(PIX / float(s.mics.apix.iloc[0]))))


def pre_dir(s):
    return f"{pb.ROOT}/topaz/{s.name}/pre"


def preprocess(s):
    d = pre_dir(s)
    os.makedirs(d, exist_ok=True)
    have = len(glob.glob(f"{d}/*.mrc"))
    if have >= len(s.mics):
        return
    # stems as links, so the file names Topaz keeps are the set's stems
    ln = f"{pb.ROOT}/topaz/{s.name}/links"
    os.makedirs(ln, exist_ok=True)
    for r in s.mics.itertuples():
        q = f"{ln}/{r.stem}.mrc"
        if not os.path.exists(q):
            os.symlink(r.path, q)
    t0 = time.time()
    subprocess.run([TOPAZ, "preprocess", "-s", str(scale_of(s)), "-d", "0", "-t", "4", "-o", d + "/"]
                   + sorted(glob.glob(f"{ln}/*.mrc")), check=True, stdout=subprocess.DEVNULL)
    print(s.name, f"preprocess {time.time() - t0:.0f} s, {(time.time() - t0) / len(s.mics):.2f} s per micrograph")


def extract(s, model, arm, seconds_train=0.0, radius=None, **info):
    d = pre_dir(s)
    sc = scale_of(s)
    apix = float(s.mics.apix.iloc[0]) * sc
    r = int(round((radius or 0.5 * s.diameter) / apix))
    out = f"{pb.ROOT}/topaz/{s.name}/{arm}.txt"
    t0 = time.time()
    subprocess.run([TOPAZ, "extract", "-m", model, "-r", str(r), "-t", "-6", "-x", "1", "-d", "0", "-o", out]
                   + sorted(glob.glob(f"{d}/*.mrc")), check=True, stdout=subprocess.DEVNULL)
    sec = (time.time() - t0) / len(s.mics)
    t = pd.read_csv(out, sep="\t")
    rows = {}
    ap = dict(zip(s.mics.stem, s.mics.itertuples()))
    for st, g in t.groupby("image_name"):
        st = str(st)
        m = ap.get(st)
        if m is None:
            continue
        # binned pixel centre: x_full = x_binned * (full size / binned size)
        xy = g[["x_coord", "y_coord"]].to_numpy(np.float64) * apix
        score = g["score"].to_numpy(np.float32)
        ok = (xy[:, 0] / m.apix >= m.x0) & (xy[:, 0] / m.apix < m.x1) & (xy[:, 1] / m.apix >= m.y0) & (xy[:, 1] / m.apix < m.y1)
        rows[st] = dict(xy_a=xy, score=score, keep=(score >= 0) & ok)
    pb.save_arm(s.name, arm, rows, seconds=sec, train_s=seconds_train, **info)
    print(s.name, arm, f"extract {sec:.2f} s per micrograph, train {seconds_train:.0f} s")


def train(s, a):
    stems = s.stems()
    tr = stems[::2]
    sc = scale_of(s)
    apix = float(s.mics.apix.iloc[0]) * sc
    base = f"{pb.ROOT}/topaz/{s.name}/train_{a.picks}"
    os.makedirs(base, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = [(st, *xy) for st in tr for xy in s.truth.get(st, [])]
    if a.picks and a.picks < len(rows):
        rows = [rows[i] for i in rng.choice(len(rows), a.picks, replace=False)]
    df = pd.DataFrame(rows, columns=["image_name", "x", "y"])
    df["x_coord"] = (df.x / apix).round().astype(int)
    df["y_coord"] = (df.y / apix).round().astype(int)
    # the labelled micrographs; at least 10 % held out by Topaz' own train/test files to choose the epoch
    used = sorted(df.image_name.unique())
    tst = set(used[::10])
    img = pd.DataFrame(dict(image_name=used))
    img["path"] = [f"{pre_dir(s)}/{u}.mrc" for u in used]
    img[~img.image_name.isin(tst)].to_csv(f"{base}/train_images.txt", sep="\t", index=False)
    img[img.image_name.isin(tst)].to_csv(f"{base}/test_images.txt", sep="\t", index=False)
    cols = ["image_name", "x_coord", "y_coord"]
    df[~df.image_name.isin(tst)][cols].to_csv(f"{base}/train_targets.txt", sep="\t", index=False)
    df[df.image_name.isin(tst)][cols].to_csv(f"{base}/test_targets.txt", sep="\t", index=False)
    per = len(s.truth.get(used[0], [])) if False else int(1.25 * np.mean([len(s.truth.get(u, [])) for u in used]))
    t0 = time.time()
    done = os.path.exists(f"{base}/model_epoch{a.epochs}.sav")
    done or subprocess.run([TOPAZ, "train", "-n", str(per), "--num-workers", "4", "--train-images", f"{base}/train_images.txt",
                    "--train-targets", f"{base}/train_targets.txt", "--test-images", f"{base}/test_images.txt",
                    "--test-targets", f"{base}/test_targets.txt", "--num-epochs", str(a.epochs), "--radius", "3",
                    "-d", "0", "--save-prefix", f"{base}/model", "-o", f"{base}/results.txt"],
                   check=True, stdout=subprocess.DEVNULL)
    sec = time.time() - t0
    if done:                                  # (a run that had finished: its time from the files)
        sec = os.path.getmtime(f"{base}/model_epoch{a.epochs}.sav") - os.path.getctime(f"{base}/train_images.txt")
    res = pd.read_csv(f"{base}/results.txt", sep="\t")
    q = res[res.split == "test"].copy()
    q["auprc"] = pd.to_numeric(q.auprc, errors="coerce")      # "-" while it has no test score
    ep = int(q.sort_values("auprc", ascending=False).iloc[0].epoch) if len(q) else a.epochs
    print(s.name, f"train {sec:.0f} s, best epoch {ep} (auprc {q.auprc.max():.3f})")
    extract(s, f"{base}/model_epoch{ep}.sav", f"topaz_train{a.picks}", seconds_train=sec, epoch=ep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what"), ap.add_argument("set")
    ap.add_argument("--model", default="resnet16_u64")
    ap.add_argument("--picks", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    s = pb.BenchSet(a.set)
    preprocess(s)
    if a.what == "pretrained":
        extract(s, a.model, f"topaz_{a.model}")
    elif a.what == "train":
        train(s, a)
