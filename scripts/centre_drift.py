# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Translation drift of finished refinements against their start: where the map sits in its box, and where the
particles' poses put it (the translation gauge, celeris/tomo_gauge.py).

    python scripts/centre_drift.py spa ROOT JOB [JOB ...] [--res 8] [--work DIR]

SPA (Refine3D / LocalRefine started from their poses job's half maps): per half set, the shift of the job's half map
against the half map it started from (tomo_gauge.map_shift below --res Å), and the 3D shift d the particles' 2D shift
changes imply by least squares over the particles of that half (a density moved by d: t -> t - (A d)_xy). Both are
density moves in the map frame (Å, x y z); a pure gauge drift has the two equal.

    python scripts/centre_drift.py maps A.mrc B.mrc [--res 8]

the shift of map B against map A (density moved by, Å, x y z).

    python scripts/centre_drift.py tomo ROOT JOB --mask MASK.mrc [--arms on,off] [--res 10] [--work DIR]

TomoRefine3D: the job's refinement run again here, from its own start, once per arm (hold_centre on / off, every
other setting the job's): per half set the shift of the final half map against its start (own half maps:
half_start; else the reference) and the particles' mean-centre drift per iteration (map frame, Å), and the
corrected FSC of the halves in MASK (the 0.143 resolution, mean FSC in bands); the job's own half maps measured the
same way. Results in WORK/tomo_JOB.json, the arms' half maps in WORK/.

Reads only: the catalog (and its WAL) is copied to --work (CELERIS_CATALOG) before the project is opened; nothing is
written into the project (no scratch copies: run with CELERIS_SCRATCH= set empty)."""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import numpy as np


def _open(root: str, work: str):
    os.makedirs(work, exist_ok=True)
    cat = os.path.join(work, "catalog_copy.db")
    for ext in ("", "-wal"):
        src = os.path.join(root, "project.db" + ext)
        if os.path.exists(cat + ext):
            os.remove(cat + ext)
        if os.path.exists(src):
            shutil.copy2(src, cat + ext)
    os.environ["CELERIS_CATALOG"] = cat
    os.environ["CELERIS_CATALOG_ROOT"] = os.path.abspath(root)
    os.environ.setdefault("CELERIS_CONFIG_DIR", os.path.join(work, "config"))
    from celeris.project import Project
    return Project(root, sync_maps=False)


def particle_shift(A: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Least-squares density move d (map frame) from 2D shift changes dt (n, 2) at poses A (n, 3, 3):
    dt = -(A d)_xy."""
    Axy = A[:, :2, :]                                     # (n, 2, 3)
    M = np.einsum("nki,nkj->ij", Axy, Axy)
    r = -np.einsum("nki,nk->i", Axy, dt)
    return np.linalg.solve(M, r)


def spa(args):
    from celeris import abinitio as ab, export, jobs
    from celeris.maputil import read_mrc
    from celeris.tomo_gauge import map_shift
    P = _open(args.root, args.work)
    for j in args.jobs:
        J = P.job(j)
        K = P.job(J.params["poses"])
        start = (P.summary_of(J) or {}).get("start")
        h_new = jobs.half_map_files(J)
        h_old = jobs.start_half_files(K)
        _, tn, _ = export.aligned_rows(P, J)
        _, to, _ = export.aligned_rows(P, K)
        if tn is None or to is None or "uid" not in tn or "uid" not in to:
            print(f"{J.name}: no poses table here or in {K.name} (purged?)")
            continue
        if "copy" in tn:
            tn = {k: v[tn["copy"] == 0] for k, v in tn.items()}
        if "copy" in to:
            to = {k: v[to["copy"] == 0] for k, v in to.items()}
        o = np.argsort(to["uid"])
        pos = np.clip(np.searchsorted(to["uid"][o], tn["uid"]), 0, len(o) - 1)
        hit = to["uid"][o][pos] == tn["uid"]
        ko = o[pos[hit]]
        A = ab.euler_to_matrix(tn["rot"][hit], tn["tilt"][hit], tn["psi"][hit]).double().numpy()
        dt = np.stack([tn["shift_x_a"][hit] - to["shift_x_a"][ko], tn["shift_y_a"][hit] - to["shift_y_a"][ko]], 1)
        half = np.asarray(tn["half"])[hit] if "half" in tn else np.zeros(int(hit.sum()), int)
        print(f"{J.name} (start {start!r}, poses {K.name}): {int(hit.sum())} particles, median |dt| "
              f"{float(np.median(np.linalg.norm(dt, axis=1))):.3f} Å")
        for h, hv in enumerate(sorted(set(half.tolist()))[:2]):
            k_ = half == hv
            dp = particle_shift(A[k_], dt[k_])
            line = f"  half {h + 1}: particles imply {np.round(dp, 3).tolist()} Å"
            if h_new[h] and h_old[h]:
                (a_, apix), (b_, _) = read_mrc(h_old[h]), read_mrc(h_new[h])
                if a_.shape == b_.shape:
                    dm = map_shift(a_, b_, apix, args.res)
                    line += f"; half map moved {np.round(dm, 3).tolist()} Å (|d| {np.linalg.norm(dm):.3f})"
                else:
                    line += f"; half maps on other grids ({a_.shape} vs {b_.shape})"
            print(line, flush=True)


BANDS = ((30, 15), (15, 10), (10, 8), (8, 7), (7, 6))


def _fsc_report(h1, h2, mask, box_a: float) -> dict:
    from celeris import abinitio as ab
    ft = ab.corrected_masked_fsc(h1, h2, mask)
    f = ft.double().cpu().numpy()
    k = np.arange(len(f))
    out = dict(res_a=round(float(ab.resolution_from_fsc(ft, box_a)), 3))
    for lo, hi in BANDS:
        sel = (k >= box_a / lo) & (k <= box_a / hi)
        if sel.any():
            out[f"fsc_{lo}_{hi}"] = round(float(f[sel].mean()), 4)
    return out


def tomo(args):
    import dataclasses
    import json
    import time
    import torch
    from celeris import gpu, tomo_refine as tf
    from celeris.jobs import half_map_files, map_to_box
    from celeris.jobspec import settings_of
    from celeris.maputil import read_mrc, write_mrc
    from celeris.tomo_gauge import map_shift
    P = _open(args.root, args.work)
    job = P.job(args.job)
    s = settings_of(job, tf.TomoRefine3DSettings)
    dev = gpu.default()
    rec = dict(job=job.name, settings={k: v for k, v in dataclasses.asdict(s).items()
                                       if k in ("sym", "n_iter", "res_start_a", "max_res_a", "mask", "half_start",
                                                "max_offset_a", "local_radius_a", "min_step_deg", "step_start_deg")},
               arms={})
    log = print
    mv, mapix = read_mrc(args.mask)
    starts = None
    for arm in args.arms.split(","):
        t0 = time.time()
        S = tf.TomoSet.load(P, job.params["stacks"], dev, log=log, classes=tf.class_list(s.classes),
                            dedup_a=s.duplicate_distance_a, diameter_a=s.diameter_a, keep_duplicates=s.keep_duplicates,
                            segments=float(s.helical_rise_a or 0) > 0)
        b = S.box_for(s.max_res_a)
        if s.half_start:
            start, _ = tf._own_halves(P, job, S, b, dev, log)
            starts = [torch.as_tensor(m_).float().cpu().numpy() for m_ in start]
        else:
            start = tf._reference(P, job, S, b, s, log=log)
            starts = None if isinstance(start, str) else [torch.as_tensor(start).float().cpu().numpy()] * 2
        apix = S.box_a / b
        M = torch.as_tensor(map_to_box(mv, mapix, b, apix)).float().to(dev)
        s2 = dataclasses.replace(s, hold_centre=arm == "on")
        out, _, _ = tf._refine_from(P, S, b, start, s2, dev, log, job=job)
        h1, h2 = (h.float() for h in out["halves"])
        r = dict(seconds=round(time.time() - t0, 1), centre_hold=out.get("centre_hold"),
                 centre=[x.get("centre") for x in out["history"]], **_fsc_report(h1.to(dev), h2.to(dev), M, S.box_a))
        if starts is not None:
            r["half_moved_a"] = [np.round(map_shift(starts[h], (h1, h2)[h].cpu().numpy(), apix, args.res), 4).tolist()
                                 for h in (0, 1)]
        for h, m_ in enumerate((h1, h2)):
            write_mrc(os.path.join(args.work, f"tomo{args.job}_{arm}_half{h + 1}.mrc"), m_.cpu().numpy(), apix)
        rec["arms"][arm] = r
        log(f"== {arm}: {json.dumps(r)}", flush=True)
        del S, out, h1, h2
        tf.release_cache()
    # the job's own half maps (as it ran), on the same grid when they are
    try:
        p1, p2 = half_map_files(job)
        (a1, ap1), (a2, _) = read_mrc(p1), read_mrc(p2)
        r = {}
        if starts is not None and a1.shape == starts[0].shape:
            r["half_moved_a"] = [np.round(map_shift(starts[h], (a1, a2)[h], ap1, args.res), 4).tolist() for h in (0, 1)]
        M = torch.as_tensor(map_to_box(mv, mapix, a1.shape[0], ap1)).float()
        r.update(_fsc_report(torch.as_tensor(a1).float(), torch.as_tensor(a2).float(), M, a1.shape[0] * ap1))
        rec["job_as_run"] = r
        log(f"== job as run: {json.dumps(r)}", flush=True)
    except Exception as e:                             # noqa: BLE001 - a comparison only
        log(f"(the job's own half maps not compared: {e})")
    with open(os.path.join(args.work, f"tomo_{args.job}.json"), "w") as f:
        json.dump(rec, f, indent=1)


def maps(args):
    from celeris.maputil import read_mrc
    from celeris.tomo_gauge import map_shift
    (a, apix), (b, _) = read_mrc(args.a), read_mrc(args.b)
    d = map_shift(a, b, apix, args.res)
    print(f"{args.b} against {args.a}: density moved {np.round(d, 3).tolist()} Å (|d| {np.linalg.norm(d):.3f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spa")
    s.add_argument("root")
    s.add_argument("jobs", nargs="+", type=int)
    s.add_argument("--res", type=float, default=8.0)
    s.add_argument("--work", default=os.path.join(os.getcwd(), "centre_drift_work"))
    t = sub.add_parser("tomo")
    t.add_argument("root")
    t.add_argument("job", type=int)
    t.add_argument("--mask", required=True)
    t.add_argument("--arms", default="on,off")
    t.add_argument("--res", type=float, default=10.0)
    t.add_argument("--work", default=os.path.join(os.getcwd(), "centre_drift_work"))
    m = sub.add_parser("maps")
    m.add_argument("a")
    m.add_argument("b")
    m.add_argument("--res", type=float, default=8.0)
    args = ap.parse_args(argv)
    {"spa": spa, "maps": maps, "tomo": tomo}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
