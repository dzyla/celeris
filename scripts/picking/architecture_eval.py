# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Private-data architecture trial driven by a local manifest; never writes source projects.

    python scripts/picking/architecture_eval.py --manifest /tmp/trial.json --work /tmp/trial --prepare
    python scripts/picking/architecture_eval.py --work /tmp/trial --run --steps 800 --seeds 0 1

Manifest datasets specify anonymous name, source root, read-only catalog snapshot and a ManualPick job id,
or an automatic seed Pick job id. Results and weights stay in --work, outside public documentation. Reviewed
coordinates measure annotation agreement; automatic-seed data are explicitly evaluated as proxy labels.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time

import mrcfile
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree

from celeris import gpu, manualpick as mp, picking as pk, picknet as pn, picknet_v2 as v2
from celeris.engine import Optics
from celeris.preprocess import CTFFit
from celeris.project import Project
from celeris.tables import ShardedTable

VARIANTS = ("baseline", "local_norm", "compact_group", "compact_local", "compact_offsets")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def split_ids(ids):
    ids = sorted(ids)
    if len(ids) < 9:
        raise ValueError("at least nine distinct annotated micrographs are required")
    order = np.random.default_rng(42).permutation(ids)
    n_train, n_val = int(round(0.6 * len(ids))), max(2, int(round(0.2 * len(ids))))
    return dict(train=sorted(order[:n_train].tolist()), validation=sorted(order[n_train:n_train + n_val].tolist()),
                test=sorted(order[n_train + n_val:].tolist()))


def raw_image(root, row, device, no_ctf=False):
    path = Path(row["path"])
    if not path.is_absolute():
        path = Path(root) / path
    with mrcfile.open(path, permissive=True, mode="r") as f:
        image = torch.as_tensor(np.array(f.data, dtype=np.float32), device=device)
    valid_ctf = not no_ctf and all(np.isfinite(row[k]) for k in ("defocus_u", "defocus_v", "defocus_angle"))
    ctf = CTFFit(row["defocus_u"], row["defocus_v"], row["defocus_angle"], row["ctf_fit_res"], 0., {}) if valid_ctf else None
    return image, float(row["apix"]), ctf


def source_annotations(spec, work):
    root = Path(spec["root"])
    db = sqlite3.connect(Path(spec["catalog"]).as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    job_id = spec.get("manual_job", spec.get("seed_pick_job"))
    job = dict(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
    params = json.loads(job["params"])
    mc = json.loads(db.execute("SELECT params FROM jobs WHERE id=?", (params["micrographs"],)).fetchone()[0])
    rows = {int(r["movie_id"]): dict(r) for r in db.execute("SELECT * FROM micrographs WHERE job_id=?", (params["micrographs"],))}
    for row in rows.values():
        for key in ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res"):
            if row[key] is None:
                row[key] = float("nan")
    db.close()
    positive, negative = {}, {}
    folder = root / "jobs" / job["name"]
    if spec.get("manual_job"):
        paths = list((folder / "data").glob("*manualpick.json")) + list(folder.glob("*manualpick.json"))
        state = json.loads(paths[0].read_text())
        for key, mic in state["mics"].items():
            mid = int(key)
            if mic.get("state") != "reviewed" or mid not in rows:
                continue
            p = np.asarray(mic.get("picks") or [], float).reshape(-1, 3)[:, :2]
            junk = np.asarray((state.get("junk") or {}).get(key) or [], float).reshape(-1, 2)
            if len(junk) and len(p):
                distance, _ = cKDTree(junk).query(p)
                p = p[distance > 1.]
            n = np.concatenate([junk, np.asarray(mic.get("rejected") or [], float).reshape(-1, 2)])
            if len(p) and len(n):
                distance, _ = cKDTree(p).query(n)
                n = n[distance > 0.3 * params["diameter_a"]]
            positive[mid], negative[mid] = p, n
        provenance = "reviewed_boxer_annotations"
    else:
        # Copy a completed table before constructing its read API, which creates its staging directory.
        local = work / "seed_picks"
        shutil.copytree(folder / "picks", local, dirs_exist_ok=True)
        table = ShardedTable(str(local)).read(["x_a", "y_a", "keep"])
        for mid in np.unique(table["movie"]):
            use = (table["movie"] == mid) & table["keep"].astype(bool)
            if int(mid) in rows:
                positive[int(mid)] = np.stack([table["x_a"][use], table["y_a"][use]], 1)
                negative[int(mid)] = np.empty((0, 2))
        provenance = "automatic_seed_proxy"
    available = {}
    seen = set()
    for mid in sorted(positive):
        path = Path(rows[mid]["path"])
        path = path if path.is_absolute() else root / path
        resolved = str(path.resolve())
        if path.is_file() and resolved not in seen:
            available[mid] = rows[mid]
            seen.add(resolved)
    return available, positive, negative, params, mc, provenance


def prepare_dataset(spec, work, device):
    source_root = Path(spec["root"]).resolve()
    destination = work.resolve()
    if destination == source_root or source_root in destination.parents:
        raise ValueError("experiment output must be outside the source project")
    work.mkdir(parents=True, exist_ok=True)
    if (work / "dataset.json").exists():
        return
    rows, positive, negative, params, mc, provenance = source_annotations(spec, work)
    splits = split_ids(rows)
    diam, dark = float(params["diameter_a"]), bool(params.get("dark", True))
    no_ctf = mc.get("ctf", "fit") == "none"
    optics = Optics(mc.get("kv", 300.), mc.get("cs_mm", 2.7), mc.get("amp_contrast", 0.1), no_ctf=no_ctf)
    # Build the boxer using training annotations only, in a new local project pointing at read-only images.
    teacher = Project(str(work / "teacher"))
    imp = teacher.new_job("Import", {}, [], "local")
    motion = teacher.new_job("MotionCtf", dict(kv=mc.get("kv", 300.), cs_mm=optics.cs_mm, amp_contrast=optics.q0,
                                              ctf=mc.get("ctf", "fit"), apix=1., dose_total=0., bin=1.,
                                              patch_ctf="off", movies=imp.id), [imp], "local")
    for mid, row in rows.items():
        with teacher._db() as db:
            db.execute("INSERT INTO movies VALUES (?,?,?,?,?,?,?)", (mid, f"/local/m{mid}.mrc", f"m{mid}", "", f"{mid:064x}", imp.id, 0.))
        source = Path(row["path"])
        source = source if source.is_absolute() else Path(spec["root"]) / source
        fit = CTFFit(row["defocus_u"], row["defocus_v"], row["defocus_angle"], row["ctf_fit_res"], 0., {})
        teacher.add_micrograph(motion, mid, str(source), row["apix"], (row["ny"], row["nx"]), fit)
    teacher.set_status(imp, "finished", {})
    teacher.set_status(motion, "finished", {})
    job = mp.manualpick_job(teacher, motion, mp.ManualPickSettings(diameter_a=diam, dark=dark, templates=4))
    for mid in splits["train"]:
        teacher_points = positive[mid]
        mp.set_picks(teacher, job, f"m{mid}", picks=[[x, y, 0] for x, y in teacher_points],
                     rejected=negative[mid].tolist(), state="reviewed")
    print(spec["name"], "training boxer on training split", flush=True)
    info = mp.train(teacher, job, log=lambda *a: None)
    tm, ta = mp.templates_of(job)
    state = mp.load_state(job)
    boxer = mp.boxer_of(job, tm, ta, state)
    teacher_settings = mp.settings(job)
    records = []
    for number, mid in enumerate(sorted(rows)):
        row = rows[mid]
        image, apix, ctf = raw_image(spec["root"], row, device, no_ctf)
        candidates, ok, _ = mp._candidates(image, apix, ctf, optics, teacher_settings, tm, ta, boxer=boxer)
        scale = mp.score_scale(state, mp._defocus(ctf))
        keep = mp.auto_keep(candidates, ok, info["threshold"] / scale, [], (None, mp.MAX_STD))
        teacher_xy = candidates.xy_a[keep]
        positions = teacher_xy if provenance == "automatic_seed_proxy" else positive[mid]
        prepared, wa = pn.prepare(image, apix, diam, ctf, optics, dark)
        bounds = tuple(float(v) * apix for v in pk.valid_bounds(image))
        labels = pn.label_map(prepared.shape, wa, diam, positions, negative[mid], bounds)
        filename = f"image_{number:04d}.npz"
        np.savez_compressed(work / filename, image=prepared.cpu().numpy().astype(np.float16), labels=labels,
                            positive=positions.astype(np.float32), reference=positive[mid].astype(np.float32),
                            negative=negative[mid].astype(np.float32), teacher=teacher_xy.astype(np.float32))
        split = next(k for k, ids in splits.items() if mid in ids)
        records.append(dict(file=filename, split=split, wa_y=float(wa), wa_x=wa.x))
        print(spec["name"], "prepared", number + 1, "of", len(rows), flush=True)
        del image, prepared, candidates
    metadata = dict(name=spec["name"], provenance=provenance, diameter_a=diam, records=records,
                    split_seed=42, boxer_threshold=float(info["threshold"]), boxer_correction=bool(info["boxer"]["active"]))
    write_json(work / "dataset.json", metadata)
    mp._mics.clear()
    gpu.empty_cache()


def load_dataset(work, device):
    meta = json.loads((work / "dataset.json").read_text())
    records = []
    for r in meta["records"]:
        with np.load(work / r["file"], allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        data["image"] = torch.as_tensor(data["image"], device=device)
        data["labels"] = torch.as_tensor(data["labels"], device=device)
        data.update(r)
        data["wa"] = pk.WorkApix(r["wa_y"], r["wa_x"])
        records.append(data)
    return meta, records


def model_for(name):
    if name == "baseline":
        return pn.PickNet()
    return v2.PickNetV2(compact=name != "local_norm", norm="group" if name == "compact_group" else "pixel",
                        offsets=name == "compact_offsets")


def train_model(name, records, meta, seed, steps, batch=16, crop=128):
    device = records[0]["image"].device
    train = [r for r in records if r["split"] == "train"]
    samples = [pn.Sample(r["image"], r["labels"], 0.1) for r in train]
    torch.manual_seed(seed)
    net = model_for(name).to(device).train()
    has_offsets = getattr(net, "has_offsets", False)
    centers = [v2.center_map(r["image"].shape, r["positive"], r["wa"], meta["diameter_a"]).to(device) for r in train] if has_offsets else []
    weights, generator = torch.ones(len(samples), dtype=torch.float64), torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps, pct_start=.1)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024., enabled=device.type == "cuda")
    count = dict(updates=0)
    def completed_step(*args):
        count["updates"] += 1
    optimizer.register_step_post_hook(completed_step)
    # Architecture initialization consumes different random counts. Reset the independent augmentation-noise
    # stream afterwards, so every arm sees the same crop geometry and additive noise for a given seed.
    torch.manual_seed(seed + 100000)
    gpu.synchronize(device)
    gpu.reset_peak_memory_stats(device)
    start_memory = gpu.memory_allocated(device)
    start = time.perf_counter()
    attempts = 0
    while count["updates"] < steps:
        attempts += 1
        if attempts > 2 * steps + 100:
            raise RuntimeError("too many mixed-precision overflows")
        values = pn._batch(samples, weights, generator, batch, crop, .2, device, return_geometry=has_offsets)
        x, labels, prior = values[:3]
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            prediction = net(x, return_offsets=True) if has_offsets else net(x)
        logit = prediction[0] if has_offsets else prediction
        loss, _ = pn.bce_risk(logit.float(), labels)
        if has_offsets:
            target = v2.offset_targets(centers, values[3], crop, device)
            mask = labels == pn.LAB_POS
            distance = F.smooth_l1_loss(prediction[1].float() / 4., target / 4., reduction="none")
            loss = loss + .25 * (distance * mask[:, None]).sum() / (2 * mask.sum()).clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        previous = count["updates"]
        scaler.step(optimizer)
        scaler.update()
        if count["updates"] == previous:
            continue
        schedule.step()
        if count["updates"] % max(1, steps // 4) == 0:
            value = float(loss.detach())
            if not np.isfinite(value):
                raise RuntimeError("non-finite training loss")
            print(meta["name"], name, seed, count["updates"], "loss", round(value, 5), flush=True)
    gpu.synchronize(device)
    timing = dict(seconds=time.perf_counter() - start, extra_peak_mib=(gpu.max_memory_allocated(device) - start_memory) / 2**20,
                  parameters=sum(p.numel() for p in net.parameters()), steps=steps, skipped_updates=attempts - steps,
                  batch=batch, crop=crop)
    return net.eval(), timing


def ranked_labels(xy, reference, radius):
    hit = np.zeros(len(xy), bool)
    if not len(reference):
        return hit
    tree, used = cKDTree(reference), np.zeros(len(reference), bool)
    for i, q in enumerate(xy):
        near = np.asarray(tree.query_ball_point(q, radius), int)
        near = near[~used[near]]
        if len(near):
            j = near[np.argmin(np.sum((reference[near] - q) ** 2, axis=1))]
            hit[i], used[j] = True, True
    return hit


def detection(net, record, diameter_a, tiled=False):
    image, wa = record["image"], record["wa"]
    probability, flow = v2.infer(net, image, tiled=tiled)
    c = pn.candidates(probability, image.float(), wa, diameter_a)
    if flow is not None and len(c.score):
        ij = np.round(pk.xy_to_px(c.xy_a, wa)).astype(int)
        xy = ij + flow[:, ij[:, 1], ij[:, 0]].T.cpu().numpy()
        c.xy_a = pk.xy_to_a(xy, wa)
        keep = pk.dedup(c.xy_a, c.score, 0.5 * diameter_a)
        c.xy_a, c.score = c.xy_a[keep], c.score[keep]
    order = np.argsort(-c.score, kind="stable")
    return c.xy_a[order], c.score[order]


def collect(net, records, diameter, split, tiled=False):
    result, elapsed, memory = [], [], []
    for r in records:
        if r["split"] != split:
            continue
        device = r["image"].device
        gpu.synchronize(device)
        gpu.reset_peak_memory_stats(device)
        base = gpu.memory_allocated(device)
        start = time.perf_counter()
        xy, score = detection(net, r, diameter, tiled)
        gpu.synchronize(device)
        elapsed.append((time.perf_counter() - start) * 1000)
        memory.append((gpu.max_memory_allocated(device) - base) / 2**20)
        result.append(dict(xy=xy, score=score, reference=r["reference"], teacher=r["teacher"], negative=r["negative"]))
    return result, dict(median_ms=float(np.median(elapsed)), extra_peak_mib=float(max(memory)))


def summarize(rows, diameter, threshold):
    reference_count = sum(len(r["reference"]) for r in rows)
    kept = true = teacher_true = teacher_total = rejected = 0
    labels, scores, distances = [], [], []
    for r in rows:
        hits = ranked_labels(r["xy"], r["reference"], .25 * diameter)
        labels.extend(hits.tolist()); scores.extend(r["score"].tolist())
        selected = r["score"] >= threshold
        matched = ranked_labels(r["xy"][selected], r["reference"], .25 * diameter)
        kept += int(selected.sum()); true += int(matched.sum())
        teacher_true += int(ranked_labels(r["xy"][selected], r["teacher"], .25 * diameter).sum())
        teacher_total += len(r["teacher"])
        rejected += int(ranked_labels(r["xy"][selected], r["negative"], .25 * diameter).sum())
        if len(r["reference"]) and matched.any():
            d, _ = cKDTree(r["reference"]).query(r["xy"][selected][matched])
            distances.extend((d / diameter).tolist())
    order = np.argsort(-np.asarray(scores), kind="stable")
    hit = np.asarray(labels)[order]
    sorted_scores = np.asarray(scores)[order]
    if len(hit):
        ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(hit) - 1]
        tp = np.cumsum(hit)[ends]
        ap = float(np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / max(reference_count, 1))
    else:
        ap = 0.
    p, r = true / max(kept, 1), true / max(reference_count, 1)
    return dict(ap=ap, precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-12), picks=kept,
                references=reference_count, teacher_recall=teacher_true / max(teacher_total, 1), rejected_hits=rejected,
                median_error_diameter=float(np.median(distances)) if distances else None)


def select_threshold(rows, diameter):
    scores, hits = [], []
    for r in rows:
        scores.extend(r["score"].tolist())
        hits.extend(ranked_labels(r["xy"], r["reference"], .25 * diameter).tolist())
    scores, hits = np.asarray(scores), np.asarray(hits)
    order = np.argsort(-scores, kind="stable")
    scores, hits = scores[order], hits[order]
    if not len(scores):
        return 1.
    ends = np.r_[np.flatnonzero(np.diff(scores) != 0), len(scores) - 1]
    tp = np.cumsum(hits)[ends]
    total = sum(len(r["reference"]) for r in rows)
    f1 = 2 * tp / (ends + 1 + total)
    return float(scores[ends[np.argmax(f1)]])


def run_trial(work, steps, seeds, variants, device):
    report_path = work / f"results_{steps}.private.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else dict(protocol=dict(steps=steps, seeds=seeds), datasets={})
    for dataset in sorted(work.glob("*/dataset.json")):
        meta, records = load_dataset(dataset.parent, device)
        group = report["datasets"].setdefault(meta["name"], dict(provenance=meta["provenance"], runs=[]))
        if "boxer" not in group:
            teacher_rows = [dict(xy=r["teacher"], score=np.ones(len(r["teacher"])), reference=r["reference"],
                                 teacher=r["teacher"], negative=r["negative"]) for r in records if r["split"] == "test"]
            group["boxer"] = summarize(teacher_rows, meta["diameter_a"], .5)
            group["boxer"].pop("ap")     # only the teacher's retained coordinates are cached, not its full ranking
        for seed in seeds:
            for variant in variants:
                if any(r["variant"] == variant and r["seed"] == seed and r["training"]["steps"] == steps for r in group["runs"]):
                    continue
                net, timing = train_model(variant, records, meta, seed, steps)
                validation, _ = collect(net, records, meta["diameter_a"], "validation")
                threshold = select_threshold(validation, meta["diameter_a"])
                test, inference = collect(net, records, meta["diameter_a"], "test")
                result = dict(variant=variant, seed=seed, threshold=threshold, training=timing, inference=inference,
                              validation=summarize(validation, meta["diameter_a"], threshold),
                              test=summarize(test, meta["diameter_a"], threshold))
                if variant in ("compact_local", "compact_offsets"):
                    tiled, tile_time = collect(net, records, meta["diameter_a"], "test", tiled=True)
                    result["tiled"] = dict(inference=tile_time, test=summarize(tiled, meta["diameter_a"], threshold))
                checkpoint = dataset.parent / f"{variant}_s{seed}_{steps}.pt"
                torch.save(dict(variant=variant, state=net.state_dict()), checkpoint)
                group["runs"].append(result)
                write_json(report_path, report)
                print("RESULT", meta["name"], json.dumps(result), flush=True)
                del net
                gc.collect(); gpu.empty_cache()
        del records
        gc.collect(); gpu.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    a = p.parse_args()
    torch.set_num_threads(2)
    os.environ["CELERIS_DEVICE"] = a.device
    os.environ.setdefault("CELERIS_GPU_LOCKS", "off")
    a.work.mkdir(parents=True, exist_ok=True)
    if a.prepare:
        specs = json.loads(a.manifest.read_text())["datasets"]
        for spec in specs:
            prepare_dataset(spec, a.work / spec["name"], a.device)
    if a.run:
        run_trial(a.work, a.steps, a.seeds, a.variants, a.device)


if __name__ == "__main__":
    main()
