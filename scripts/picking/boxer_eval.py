# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reproducible boxer comparison on generated particles and lookalikes, with held-out micrographs.

    OMP_NUM_THREADS=2 PYTHONPATH=. python scripts/picking/boxer_eval.py --device cuda --seeds 0 1 2 --out /tmp/boxer.json

All micrographs, annotations and projects are generated in a temporary directory. Reports contain aggregate
synthetic results only. This evaluates discrimination and runtime, not real-data reconstruction quality.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from celeris import gpu, manualpick as mp, picking as pk
from celeris.pipeline import optics_of
from celeris.preprocess import CTFFit
from celeris.project import Project

APIX, DIAM = 4.0, 80.0


def micrograph(rng, shape=(768, 896), noise=1.2):
    yy, xx = np.mgrid[-24:25, -24:25].astype(np.float32)
    image = rng.normal(0, noise, shape).astype(np.float32)
    particles, rejected = [], []
    for j, y in enumerate(range(72, shape[0] - 60, 84)):
        for i, x in enumerate(range(72, shape[1] - 60, 84)):
            x, y = x + int(rng.integers(-8, 9)), y + int(rng.integers(-8, 9))
            a = rng.uniform(0, 2 * np.pi)
            u, v = xx * np.cos(a) + yy * np.sin(a), yy * np.cos(a) - xx * np.sin(a)
            core = np.exp(-((u - 3) ** 2 + (v + 1) ** 2) / 18)
            core += 0.75 * np.exp(-((u + 4) ** 2 + (v - 2) ** 2) / 13)
            junk = (i + j) % 2 == 0
            if junk:
                # A particle-like center inside a broader aggregate. Strong local correlation can rank this
                # above a noisy isolated particle, while radial context provides independent evidence.
                core = core + 0.5 * np.exp(-(u * u + v * v) / 115)
            strength = rng.uniform(2.0, 3.5)
            image[y - 24:y + 25, x - 24:x + 25] -= strength * core
            (rejected if junk else particles).append([x * APIX, y * APIX])
    return image, np.asarray(particles), np.asarray(rejected)


def project(root, seed, n=5):
    prj = Project(str(root))
    imp = prj.new_job("Import", {}, [], "synthetic")
    mc = prj.new_job("MotionCtf", dict(apix=APIX, kv=300., cs_mm=0., amp_contrast=0.1, bin=1.,
                                       dose_total=0., patch_ctf="off", movies=imp.id), [imp], "synthetic")
    rng, truth, wrong = np.random.default_rng(seed), {}, {}
    for m in range(1, n + 1):
        with prj._db() as db:
            db.execute("INSERT INTO movies VALUES (?,?,?,?,?,?,?)", (m, f"/synthetic/mic{m}.mrc", f"mic{m}", "",
                                                                     f"{m:064x}", imp.id, 0.))
        image, truth[m], wrong[m] = micrograph(rng)
        path = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
        prj.write_mrc(path, image, APIX, "float32")
        prj.add_micrograph(mc, m, path, APIX, image.shape, CTFFit(0., 0., 0., 6., 0., {}))
    prj.set_status(imp, "finished", dict(movies=n))
    prj.set_status(mc, "finished", dict(micrographs=n))
    return prj, mc, truth, wrong


def evaluate(prj, mc, job, truth, wrong, info, dev):
    tm, ta = mp.templates_of(job)
    state = mp.load_state(job)
    model = mp.boxer_of(job, tm, ta, state)
    settings, optics = mp.settings(job), optics_of(prj, mc)
    out = {}
    for name, scorer, threshold in (("template", None, info["boxer"]["template_threshold"]),
                                     ("boxer", model, info["threshold"])):
        tp = kept = found = total = junk = 0
        all_scores, all_hits = [], []
        seconds, memory = [], []
        for row in mp.micrographs(prj, job).itertuples():
            m = int(row.movie_id)
            if m <= 2:
                continue
            image, apix, ctf = mp.load_mic(prj, mc, row, dev)
            if gpu.is_gpu(dev):
                gpu.synchronize(dev)
                gpu.reset_peak_memory_stats(dev)
                baseline_memory = gpu.memory_allocated(dev)
            t0 = time.perf_counter()
            c, ok, _ = mp._candidates(image, apix, ctf, optics, settings, tm, ta, boxer=scorer)
            if gpu.is_gpu(dev):
                gpu.synchronize(dev)
                memory.append((gpu.max_memory_allocated(dev) - baseline_memory) / 2**20)
            seconds.append(time.perf_counter() - t0)
            keep = ok & (c.score >= threshold)
            hit, recovered = pk.match(c.xy_a[keep], truth[m], 0.3 * DIAM)
            _, junk_found = pk.match(c.xy_a[keep], wrong[m], 0.3 * DIAM)
            tp += int(hit.sum()); kept += int(keep.sum()); found += int(recovered.sum()); total += len(truth[m])
            junk += int(junk_found.sum())
            # Match high-scoring candidates first so AP does not count multiple candidates for one particle.
            order = np.argsort(-c.score)
            from scipy.spatial import cKDTree
            tree = cKDTree(truth[m])
            labels, used = np.zeros(len(order), bool), np.zeros(len(truth[m]), bool)
            for i, q in enumerate(c.xy_a[order]):
                neighbors = np.asarray(tree.query_ball_point(q, 0.3 * DIAM), int)
                available = neighbors[~used[neighbors]]
                if len(available):
                    nearest = available[np.argmin(np.sum((truth[m][available] - q) ** 2, axis=1))]
                    labels[i], used[nearest] = True, True
            all_scores.extend(c.score[order].tolist()); all_hits.extend(labels.tolist())
        order = np.argsort(-np.asarray(all_scores), kind="stable")
        hits = np.asarray(all_hits)[order]
        ap = float(np.sum(np.cumsum(hits) / np.arange(1, len(hits) + 1) * hits) / total)
        out[name] = dict(picks=kept, precision=tp / max(kept, 1), recall=found / total, ap=ap,
                         lookalikes_kept=junk, median_ms=float(np.median(seconds) * 1000))
        if memory:
            out[name]["extra_peak_mib"] = float(max(memory))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    os.environ["CELERIS_DEVICE"] = args.device
    os.environ.setdefault("CELERIS_GPU_LOCKS", "off")
    torch.set_num_threads(2)
    results = []
    for seed in args.seeds:
        with tempfile.TemporaryDirectory(prefix="boxer_eval_") as tmp:
            prj, mc, truth, wrong = project(Path(tmp) / "project", seed)
            job = mp.manualpick_job(prj, mc, mp.ManualPickSettings(diameter_a=DIAM, templates=3))
            for m in (1, 2):
                mp.set_picks(prj, job, f"mic{m}", picks=[[x, y, 0] for x, y in truth[m][:24]],
                             rejected=wrong[m].tolist(), state="reviewed")
            info = mp.train(prj, job, log=lambda *args: None)
            result = dict(seed=seed, training_seconds=info["seconds"], validation=info["boxer"],
                          held_out=evaluate(prj, mc, job, truth, wrong, info, args.device))
            results.append(result)
            print(json.dumps(result), flush=True)
    report = dict(description="Generated particles and particle-like aggregates; two annotated and three held-out micrographs per seed",
                  device=args.device, seeds=results)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
