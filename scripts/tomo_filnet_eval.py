# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Learned filament picking in tomograms (TomoPick mode filament_net, tomo_filnet.py) against the classical 3D tracer
(mode filament, tomo_filament.py) on simulated scenes of hollow filaments (tests/filnet_sim.py: a few apart with a
crossing, dense parallel arrays, two arrays stacked in z crossing each other, a two-layer bundle; a vesicle and gold
beads as decoys; +-60 deg tilts, CTF, noise).

Training labels as a project would have them: the classical tracer runs on the training tomograms; its kept
filaments that lie on a true filament (>= 80 % of their segments within the tolerance: "refined well") are trusted,
every other candidate it traced (kept or not) is left out, nothing else is labelled. Optionally (--hand N) N true
filaments per training tomogram that the tracer missed are added as hand-drawn ones. Test tomograms are other seeds
of each scene (by default two, seeds 10 and 11; the guide's table used four, --test-seeds 10 11 12 13). Scores per scene: recall (share of the true paths' length within tol of a traced filament), precision
(share of segments within tol of a true path), filaments found (>= half of a path's length).

    python scripts/tomo_filnet_eval.py --out /scratch/filnet_eval --device cuda
    python scripts/tomo_filnet_eval.py --out /scratch/filnet_eval --device cuda --hand 2 --test-seeds 10 11 12 13
    python scripts/tomo_filnet_eval.py --out /scratch/filnet_eval --steps 2000 --noise 6 --test-seeds 10 11 12
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))

from celeris import tomo_filament as tf  # noqa: E402
from celeris import tomo_filnet as tfn  # noqa: E402
from celeris import tomonet as tn  # noqa: E402
from celeris.tomo_pick import Tomogram, rebin  # noqa: E402
from filnet_sim import SCENES, score_filaments, simulate_scene  # noqa: E402


def tomogram(args, kind, seed):
    p = os.path.join(args.out, f"sim_{kind}_{seed}_n{args.noise:g}.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        return z["tomo"], list(z["paths"])
    tomo, paths = simulate_scene(kind, tuple(args.shape), args.apix, args.width, args.noise, seed, device=args.device)
    np.savez_compressed(p, tomo=tomo, paths=np.array(paths, dtype=object))
    return tomo, paths


def tracer(T, args, bundles=False):
    """The classical mode as TomoPick runs it: binned to width / 6, traced, the automatic threshold, segments."""
    t0 = time.time()
    Tb = rebin(T, args.width / 6) if args.width / 6 > args.apix else T
    fil = tf.trace_filaments(Tb, args.width, dev=args.device, bundles=bundles, seed=0)
    th = tf.auto_threshold(fil.stats.get("null_scores") or [], fil.stats.get("null_volume_share", 1.0))
    cols, th, info = tf.filament_picks("TS", Tb, fil, 0.5 * args.width, threshold=th)
    return cols, th, time.time() - t0


def xyz_of(T, cols, keep=True):
    k = np.asarray(cols["keep"], bool) if keep else np.ones(len(cols["x_a"]), bool)
    X = np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][k]
    return T.to_voxel(X)[:, ::-1], np.asarray(cols["sphere"])[k]


def trusted_from_tracer(T, cols, paths, tol, w_a):
    """Lines (Å) of the tracer's kept filaments with >= 80 % of their segments on a true path; all candidates' lines."""
    from scipy.spatial import cKDTree
    from filament_sim import dense
    tree = cKDTree(np.concatenate([dense(p) for p in paths]))
    xyz, fid = xyz_of(T, cols)
    X = np.c_[cols["x_a"], cols["y_a"], cols["z_a"]]
    keep = np.asarray(cols["keep"], bool)
    on = {}
    for f in np.unique(fid):
        on[int(f)] = float(np.mean(tree.query(xyz[fid == f])[0] <= tol)) >= 0.8
    good = np.array([on.get(int(f), False) for f in np.asarray(cols["sphere"])], bool) & keep
    trusted = tfn.lines_from_objects(X[good], np.asarray(cols["sphere"])[good], np.asarray(cols["score"])[good],
                                     tfn.GAP_WIDTHS * w_a)
    cand = tfn.lines_from_objects(X, np.asarray(cols["sphere"]), np.asarray(cols["score"]), tfn.GAP_WIDTHS * w_a)
    return trusted, cand


def hand_lines(T, paths, trusted_xyz, tol, n, rng):
    """Up to n true paths the trusted lines do not cover (< 20 %), as hand-drawn lines (Å)."""
    from scipy.spatial import cKDTree
    from filament_sim import dense
    out = []
    tree = cKDTree(np.concatenate(trusted_xyz)) if trusted_xyz else None
    order = rng.permutation(len(paths))
    for i in order:
        q = dense(paths[i], 1.0)
        cov = float(np.mean(tree.query(q)[0] <= tol)) if tree is not None else 0.0
        if cov < 0.2:
            idx = np.c_[q[:, 2], q[:, 1], q[:, 0]]
            out.append(dict(pts=T.to_angstrom(idx), score=np.inf, n=len(q), obj=-1))
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--shape", type=int, nargs=3, default=(64, 256, 256))
    ap.add_argument("--apix", type=float, default=28.0)
    ap.add_argument("--width", type=float, default=340.0)
    ap.add_argument("--noise", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--train-seeds", type=int, nargs="+", default=(1, 2))
    ap.add_argument("--test-seeds", type=int, nargs="+", default=(10, 11))
    ap.add_argument("--hand", type=int, default=0, help="true filaments the tracer missed added per training tomogram")
    ap.add_argument("--tol", type=float, default=0.3, help="match tolerance (x width)")
    ap.add_argument("--prior", type=float, default=0.0, help="PU prior factor (0: tomo_filnet's default)")
    ap.add_argument("--no-left-out", action="store_true", help="do not leave the tracer's candidates out")
    ap.add_argument("--fdr-q", type=float, default=0.1, help="the FDR rule's q (TomoPick fdr_q)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--old-rules", action="store_true", help="trace with the rules before filament_arrays (direction "
                    "filter at the full width, no array exemption from the side-lobe rule); default: a new job's rules")
    args = ap.parse_args()
    rules = tfn.tracing_rules(not args.old_rules)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)
    w_px = args.width / args.apix
    tol = args.tol * w_px
    rng = np.random.default_rng(args.seed)
    rows = []
    # ---- training set
    vols = []
    t_lab = time.time()
    for kind in SCENES:
        for sd in args.train_seeds:
            tomo, paths = tomogram(args, kind, sd)
            T = Tomogram(torch.as_tensor(tomo, device=dev), (args.apix,) * 3)
            cols, th, secs = tracer(T, args)
            trusted, cand = trusted_from_tracer(T, cols, paths, tol, args.width)
            if args.hand:
                trusted += hand_lines(T, paths, [T.to_voxel(l["pts"])[:, ::-1] for l in trusted], tol, args.hand, rng)
            t = tn.prepare(T, args.width, npx=tfn.NPX_W, invert=True)
            w = args.width / float(np.mean(t.apix))
            tr = [t.to_voxel(l["pts"]) for l in trusted]
            ign = [] if args.no_left_out else tfn.drop_near([t.to_voxel(l["pts"]) for l in cand], tr, tfn.SAME_WIDTHS * w)
            lab = tfn.label_volume(tuple(t.shape), tr, ign, np.zeros((0, 3)), w)
            pts = np.concatenate([tfn.dense(q, 1.0) for q in tr]) if tr else np.zeros((0, 3))
            vols.append(tfn.FilTomo(t.data, torch.as_tensor(lab, device=dev), pts, max(1.0, len(pts))))
            print(f"train {kind} {sd}: {len(paths)} filaments, tracer kept {len(np.unique(xyz_of(T, cols)[1]))}, "
                  f"trusted {len(trusted)}, left out {len(ign)}; labels pos {int((lab == 1).sum())} neg "
                  f"{int((lab == 3).sum())} ign {int((lab == 2).sum())}", flush=True)
    factor = args.prior or (tfn.PRIOR_FACTOR_HAND if args.no_left_out else tfn.PRIOR_FACTOR)
    pi = tfn.class_prior(vols, factor)
    print(f"labels {time.time() - t_lab:.0f} s; prior {pi:.2e} (factor {factor})", flush=True)
    net, info = tfn.train(vols, steps=args.steps, prior=pi, seed=args.seed, log=print)
    print(json.dumps(info), flush=True)
    del vols
    # ---- test set
    later = []
    for kind in SCENES:
        for sd in args.test_seeds:
            tomo, paths = tomogram(args, kind, sd)
            T = Tomogram(torch.as_tensor(tomo, device=dev), (args.apix,) * 3)
            for name, bundles in (("tracer", False), ("tracer_bundles", True)):
                cols, th, secs = tracer(T, args, bundles)
                xyz, fid = xyz_of(T, cols)
                r = score_filaments(xyz, fid, paths, tol)
                rows.append(dict(scene=kind, seed=sd, method=name, threshold=round(float(th), 3),
                                 seconds=round(secs, 1), **r))
                print(rows[-1], flush=True)
            t0 = time.time()
            t = tn.prepare(T, args.width, npx=tfn.NPX_W, invert=True)
            w = args.width / float(np.mean(t.apix))
            P = tn.heatmap(net, t.data)
            fil = tfn.trace_prob(tfn.prob_field(P, w, dir_frac=rules[0]), tfn.CAND_SEED_P, tfn.LOW_P, 20.0, None, 50.0,
                                 lobe_sep=rules[1], lobe_array=rules[2])
            secs = time.time() - t0
            Pn = tn.heatmap(net, tn.phase_randomise(t.data, 1000 + sd))
            nf = tfn.trace_prob(tfn.prob_field(Pn, w, dir_frac=rules[0]), tfn.CAND_SEED_P, tfn.LOW_P, 20.0, None, 50.0,
                                lobe_sep=rules[1], lobe_array=rules[2])
            np.save(os.path.join(args.out, f"P_{kind}_{sd}.npy"), (P.clamp(0, 1) * 255).byte().cpu().numpy())
            later.append((kind, sd, t, T, paths, fil, nf, secs))
            for th in (0.3, 0.5):
                cols, _, _ = tf.filament_picks("TS", t, fil, 0.5 * args.width, threshold=th)
                xyz, fid = xyz_of(t, cols)
                xyz = T.to_voxel(t.to_angstrom(xyz[:, ::-1]))[:, ::-1]
                r = score_filaments(xyz, fid, paths, tol)
                rows.append(dict(scene=kind, seed=sd, method=f"net@{th}", threshold=th, seconds=round(secs, 1),
                                 null_filaments=int(np.sum(nf.score >= th)), **r))
                print(rows[-1], flush=True)
    # the automatic threshold of the job's default rule: FDR fdr_q against the phase-randomised copies, all test
    # tomograms together (as a job pools its tomograms)
    th_fdr, _ = tn.fdr_threshold(np.concatenate([x[5].score for x in later]), np.concatenate([x[6].score for x in later]),
                                 args.fdr_q)
    th_fdr = tfn.DEFAULT_THRESHOLD if th_fdr is None else float(th_fdr)
    print(f"FDR threshold (q {args.fdr_q}): {th_fdr:.3f}", flush=True)
    for kind, sd, t, T, paths, fil, nf, secs in later:
        cols, _, _ = tf.filament_picks("TS", t, fil, 0.5 * args.width, threshold=th_fdr)
        xyz, fid = xyz_of(t, cols)
        xyz = T.to_voxel(t.to_angstrom(xyz[:, ::-1]))[:, ::-1]
        r = score_filaments(xyz, fid, paths, tol)
        rows.append(dict(scene=kind, seed=sd, method="net@fdr", threshold=round(th_fdr, 3), seconds=round(secs, 1),
                         null_filaments=int(np.sum(nf.score >= th_fdr)), **r))
        print(rows[-1], flush=True)
    with open(os.path.join(args.out, "rows.json"), "w") as fh:
        json.dump(dict(args=vars(args), info=info, rows=rows), fh, indent=1)
    print("\nscene   method           recall  precision  found/paths  picks")
    for kind in SCENES:
        for m in sorted({r["method"] for r in rows}):
            rs = [r for r in rows if r["scene"] == kind and r["method"] == m]
            if not rs:
                continue
            print(f"{kind:8s}{m:16s}{np.mean([r['recall'] for r in rs]):7.3f}{np.mean([r['precision'] for r in rs]):10.3f}"
                  f"{sum(r['found'] for r in rs):8d}/{sum(r['paths'] for r in rs):<5d}"
                  f"{sum(r['picks'] for r in rs):7d}")


if __name__ == "__main__":
    main()
