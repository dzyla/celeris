# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Training / evaluation data of the pretrained tomogram picker (tomonet_multi.py) from the CryoET Data Portal.

usage:
  python training/tomopick/tomopick_data.py fetch SPEC.json STORE [--only CASE] [--workers 3] [--gpu 0]
  python training/tomopick/tomopick_data.py check STORE                      # contrast check: annotated centres vs random
  python training/tomopick/tomopick_data.py index SPEC.json STORE            # rebuild STORE/index.json from what is on disk

SPEC (training/tomopick/spec.json is the shipped network's):
  {"apix": 10.0, "cases": [{"case": "t01", "dataset": 10440, "split": "train", "family": "f01",
     "runs": [] | ["TS_5_4", ...], "max_runs": 0, "voxel": 10.012, "processing": ["denoised", "filtered"],
     "classes": {"cytosolic ribosome": "ribosome", "ferritin complex": "apo-ferritin", "*": "generic"},
     "labels": "gt" | "all" | "automated", "dense": "dark" | "bright"}, ...]}
  `classes` maps portal object names (lower case; "*": every other object, into the generic channel only, needs
  "diameters") to the network's classes (tomonet_multi.CLASSES). `labels`: gt = ground-truth annotations only; all =
  ground truth, else (for an object without ground truth in the run) the automated / hybrid annotation with the most
  points; each class's label kind is kept, so a training run can leave automated labels out.
Each run is fetched (MRC), resampled to `apix` (Fourier crop or pad: voxel 0 stays at 0), band-passed (Gaussian
high-pass HIGHPASS_A, cosine low-pass at 2.5 voxels), turned dense = bright (`dense` dark: inverted), robust z-scored,
clipped +-5 and stored as float16: STORE/<case>/<run>.<processing>.npy, picks STORE/<case>/<run>.json ({class: {"zyx":
voxel indices of the stored grid, "kind": gt | automated}}); the MRC is removed once stored. STORE/index.json lists
everything. Records keep no paths.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

HIGHPASS_A = 600.0
LOWPASS_VOX = 2.5
_lock = threading.Lock()


def _ann_files(a: dict, voxel: float):
    """An annotation's point files, the one at the voxel spacing nearest `voxel` first."""
    fs = [f for f in a["files"] if f.get("format") == "ndjson" and f.get("shape") in ("Point", "OrientedPoint")]
    return sorted(fs, key=lambda f: abs(float(f.get("voxel_spacing") or 0) - voxel))


def pick_labels(detail: dict, case: dict, dest_dir: str, voxel_a: float):
    """{class: (X Å (n, 3) x y z in the portal's physical frame, kind)} for one run."""
    from celeris import czportal as cz
    cmap = {k.lower(): v for k, v in case["classes"].items()}
    want = case.get("labels", "all")
    by = {}
    for a in detail["annotations"]:
        name = str(a["objectName"]).strip().lower()
        c = cmap.get(name, cmap.get("*"))
        if c is None:
            continue
        gt = bool(a.get("groundTruthStatus"))
        if (want == "gt" and not gt) or (want == "automated" and gt):
            continue
        fs = _ann_files(a, voxel_a)
        if not fs:
            continue
        f = fs[0]
        dest = os.path.join(dest_dir, f"ann_{f['id']}.ndjson")
        cz.fetch(f["httpsPath"], dest)
        X, _ = cz.read_points(dest)
        X = X[np.isfinite(X).all(1)] * float(f["voxel_spacing"])
        key = (c, name) if c == "generic" else (c, "")
        cur = by.get(key)
        better = cur is None or (gt and not cur[2]) or (gt == cur[2] and len(X) > len(cur[0]))
        if better:
            by[key] = (X, "gt" if gt else "automated", gt, name)
    out = {}
    for (c, name), (X, kind, _, obj) in by.items():
        k = c if c != "generic" else f"generic:{obj}"
        out[k] = (X, kind)
    return out


def prepare(path: str, apix: float, dense: str, dev):
    """MRC -> the stored grid (float16 numpy) and its voxel size per axis (z, y, x)."""
    import mrcfile
    import torch
    from celeris.tomo_pick import Tomogram, bandpass, rebin
    from celeris.tomonet import robust_z
    with mrcfile.mmap(path, permissive=True, mode="r") as m:
        a0 = float(m.voxel_size.x)
        v = torch.as_tensor(np.asarray(m.data, np.float32), device=dev)
    v = torch.nan_to_num(v)
    t = rebin(Tomogram(v, (a0, a0, a0)), apix)
    t_apix = t.apix
    del v
    d = t.data.float()
    d = torch.fft.irfftn(bandpass(torch.fft.rfftn(d), d.shape, t.apix, HIGHPASS_A, LOWPASS_VOX * apix), s=d.shape)
    if dense == "dark":
        d = -d
    z = robust_z(d).half().cpu().numpy()
    del d, t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return z, tuple(float(x) for x in t_apix), a0


def fetch_run(case, run, store, apix, dev, log):
    from celeris import czportal as cz
    cdir = os.path.join(store, case["case"])
    os.makedirs(cdir, exist_ok=True)
    meta_path = os.path.join(cdir, f"{run['name']}.json")
    procs = case.get("processing") or ["denoised"]
    if os.path.isfile(meta_path):
        meta = json.load(open(meta_path))
        if all(os.path.isfile(os.path.join(cdir, f"{run['name']}.{p}.npy")) for p in meta.get("processings", [])):
            return meta
    det = cz.run_detail(run["id"])
    tmp = os.path.join(cdir, "tmp_" + cz.safe_name(run["name"]))
    os.makedirs(tmp, exist_ok=True)
    labs = pick_labels(det, case, tmp, float(case.get("voxel") or apix))
    if not labs:
        log(f"{case['case']} {run['name']}: no labels, skipped")
        return None
    meta = dict(run=run["name"], case=case["case"], processings=[], picks={})
    for p in procs:
        t = cz.choose_tomogram(det["tomograms"], float(case.get("voxel") or 0), p)
        if t is None:
            continue
        mrc = os.path.join(tmp, f"{p}.mrc")
        cz.fetch(t["httpsMrcFile"], mrc, size=t.get("fileSizeMrc"))
        with _lock:                                       # one GPU: one tomogram at a time
            try:
                z, ap, a0 = prepare(mrc, apix, case.get("dense", "dark"), dev)
            except RuntimeError as e:                     # (too large for the GPU: on the CPU)
                if "out of memory" not in str(e).lower():
                    raise
                import torch
                torch.cuda.empty_cache()
                z, ap, a0 = prepare(mrc, apix, case.get("dense", "dark"), torch.device("cpu"))
        os.remove(mrc)
        np.save(os.path.join(cdir, f"{run['name']}.{p}.npy"), z)
        meta["processings"].append(p)
        meta.update(shape=list(z.shape), apix=list(ap), source_voxel=a0)
    if not meta["processings"]:
        log(f"{case['case']} {run['name']}: no tomogram of {procs}, skipped")
        return None
    ap = np.array(meta["apix"])                          # (z, y, x)
    for k, (X, kind) in labs.items():
        zyx = X[:, ::-1] / ap
        ok = ((zyx >= -0.5) & (zyx <= np.array(meta["shape"]) - 0.5)).all(1)
        meta["picks"][k] = dict(zyx=np.round(zyx[ok], 2).tolist(), kind=kind)
    json.dump(meta, open(meta_path, "w"))
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    log(f"{case['case']} {run['name']}: {meta['shape']} " +
        " ".join(f"{k}={len(v['zyx'])}({v['kind'][0]})" for k, v in meta["picks"].items()))
    return meta


def cmd_fetch(a):
    import torch
    from celeris import czportal as cz
    spec = json.load(open(a.spec))
    apix = float(spec.get("apix", 10.0))
    if a.ledger:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from tomopick_eval import hold_gpu
        _hold = hold_gpu(a.gpu, "tomopick data")                # noqa: F841 (held for the process's life)
    dev = torch.device(f"cuda:{a.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    def log(s):
        print(s, flush=True)
    for case in spec["cases"]:
        if a.only and case["case"] not in a.only:
            continue
        runs = cz.runs(int(case["dataset"]))
        if case.get("runs"):
            names = set(case["runs"])
            runs = [r for r in runs if r["name"] in names]
        rng = np.random.default_rng(int(case.get("seed", 0)))
        if case.get("max_runs") and len(runs) > case["max_runs"]:
            runs = [runs[i] for i in sorted(rng.choice(len(runs), case["max_runs"], replace=False))]
        with ThreadPoolExecutor(a.workers) as ex:
            metas = [m for m in ex.map(lambda r: _safe(fetch_run, case, r, a.store, apix, dev, log), runs) if m]
        log(f"{case['case']}: {len(metas)} runs stored")
    write_index(spec, a.store)


def write_index(spec, store):
    """STORE/index.json: the stored runs of each case of SPEC (runs with every processing on disk)."""
    index = dict(apix=float(spec.get("apix", 10.0)), cases={})
    for case in spec["cases"]:
        cdir = os.path.join(store, case["case"])
        if not os.path.isdir(cdir):
            continue
        runs = []
        for f in sorted(os.listdir(cdir)):
            if f.endswith(".json"):
                meta = json.load(open(os.path.join(cdir, f)))
                if meta.get("processings") and all(os.path.isfile(os.path.join(cdir, f"{meta['run']}.{p}.npy"))
                                                   for p in meta["processings"]):
                    runs.append(f[:-5])
        index["cases"][case["case"]] = dict(split=case["split"], family=case.get("family", case["case"]), runs=runs)
    json.dump(index, open(os.path.join(store, "index.json"), "w"), indent=1)
    return index


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:                                # a failed run is reported, the others go on
        args[-1](f"{args[0]['case']} {args[1]['name']}: failed ({type(e).__name__}: {e})")
        return None


def cmd_check(a):
    """Mean stored value at the annotated centres vs at random positions, per case and class (dense = bright:
    the annotated mean should be clearly higher)."""
    index = json.load(open(os.path.join(a.store, "index.json")))
    rng = np.random.default_rng(0)
    for case, info in index["cases"].items():
        vals = {}
        for run in info["runs"][:5]:
            meta = json.load(open(os.path.join(a.store, case, run + ".json")))
            v = np.load(os.path.join(a.store, case, f"{run}.{meta['processings'][0]}.npy"), mmap_mode="r")
            for k, p in meta["picks"].items():
                P = np.round(np.asarray(p["zyx"])).astype(int).reshape(-1, 3)
                P = P[((P >= 0) & (P < np.array(v.shape))).all(1)]
                if len(P):
                    R = np.stack([rng.integers(0, n, len(P)) for n in v.shape], 1)
                    s = vals.setdefault(k, [[], []])
                    s[0] += list(v[P[:, 0], P[:, 1], P[:, 2]].astype(np.float32))
                    s[1] += list(v[R[:, 0], R[:, 1], R[:, 2]].astype(np.float32))
        for k, (pa, pr) in sorted(vals.items()):
            print(f"{case} {k:28s} annotated {np.mean(pa):+.2f} random {np.mean(pr):+.2f} (n {len(pa)})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("spec")
    f.add_argument("store")
    f.add_argument("--only", nargs="*")
    f.add_argument("--workers", type=int, default=3)
    f.add_argument("--gpu", type=int, default=0)
    f.add_argument("--ledger", action="store_true", help="hold the GPU in the machine's ledger (gpulock)")
    c = sub.add_parser("check")
    c.add_argument("store")
    i = sub.add_parser("index")
    i.add_argument("spec")
    i.add_argument("store")
    a = ap.parse_args(argv)
    if a.cmd == "index":
        print(json.dumps(write_index(json.load(open(a.spec)), a.store)["cases"])[:2000])
    else:
        (cmd_fetch if a.cmd == "fetch" else cmd_check)(a)


if __name__ == "__main__":
    main()
