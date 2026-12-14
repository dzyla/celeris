# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

r"""Further measurements on the Celeris / Dynamo comparison of scripts/dynamo_compare.py, for the preprint's section on
subtomogram averaging; results in records/data/dynamo-paper-<date>.json.

Each subcommand states what it is meant to show before it runs (the "intent" key of its output).

  poses PROJECT --relion JOB --arm LABEL=JOB [...] --pair A,B [...] [--out FILE]
      per arm: every particle's orientation difference from RELION's pose (the same frame fit as dynamo_compare's
      pose_errors, here kept per particle), a histogram (1-degree bins), the outliers (> 10 degrees) by size and the
      share within 10 degrees per tomogram; per pair (A, B: two arms on the same particles): the 2 x 2 table of
      "within 10 degrees of RELION", McNemar's exact test, a particle bootstrap of the difference of the two shares,
      and the particles both arms put > 10 degrees from RELION while agreeing with each other within 10 degrees
  halfbands PROJECT --model JOB --arm LABEL=JOB[:plain] [...] --defocus DF:W,... [--out FILE]
      the FSC against the model map in three bands (40-26, 25-20, 20-15 A) for each arm's full map (= the record) and
      for each half map alone, after the same fit onto the model map: the half-to-half difference is a scale for the
      sampling variation of a band mean
  mra OUT --snr S [...] --seeds K [...] [--n 600] [--gpu G]
      synthetic multireference alignment (SubtomoRefine nref 2, swap) on sets with known classes: two states
      (B = A + two blobs) and one state (A twice); per run the share of particles in their true class, each class's
      half-set reproducibility r and the summary's verdict
  collect OUT FILE [FILE ...] [--copy KEY=SOURCE_JSON ...]
      merges json files into one artifact, each under its file stem; --copy adds an existing json under KEY

Run (a workstation, this checkout on PYTHONPATH; the ribosome project of the comparison):
  python scripts/dynamo_paper.py poses ribosome/full/prj --relion 1 --arm C_global=8 --arm D_global=14 \
      --arm C_local=10 --arm D_local=23 --arm C_local_raw=11 --pair C_global,D_global --pair C_local,D_local \
      --out poses.json
  python scripts/dynamo_paper.py halfbands ribosome/full/prj --model 5 --arm A_relion_b2=19 --arm C_global_at_b2=20 \
      --arm D_global_at_b2=16 --arm C_local_off=10 --arm C_local_auto=17 --arm D_local_b2=23 \
      --arm C_local_raw=11:plain --defocus 37600:405,36940:494,44640:376,37770:454,43610:380,32880:439,43140:572 \
      --out halfbands.json
  python scripts/dynamo_paper.py mra mra_runs --snr 0.3 0.1 0.05 --seeds 4 5 --out mra.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _compare():
    """scripts/dynamo_compare.py as a module (its scoring functions)."""
    spec = importlib.util.spec_from_file_location("dynamo_compare", os.path.join(HERE, "dynamo_compare.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ poses

def _picks(P, job):
    """{tag: (M, X Å, tomogram)} of a job's picks, as dynamo_compare.eval_real reads them."""
    from celeris.tomo_pick import load_picks, matrices
    tabs = load_picks(P, job)
    c = {k: np.concatenate([np.asarray(t[k]) for t in tabs.values()]) for k in next(iter(tabs.values()))}
    if "tag" not in c:
        j = P.job(int(job))
        s = P.summary_of(j) or {}
        crop = s.get("subvolumes") or j.params.get("subvolumes")
        sv = P.table(int(crop), "subvolumes").read()
        m = dict(zip(np.asarray(sv["uid"]).tolist(), np.asarray(sv["tag"]).tolist()))
        c["tag"] = np.array([m[u] for u in np.asarray(c["uid"]).tolist()])
    X = np.stack([c["x_a"], c["y_a"], c["z_a"]], 1).astype(np.float64)
    M = matrices(np.stack([c["sub_rot"], c["sub_tilt"], c["sub_psi"]], 1)) @ \
        matrices(np.stack([c["rot"], c["tilt"], c["psi"]], 1))
    tomo = np.asarray(c.get("tomo", np.zeros(len(X))))
    return {int(t): (np.asarray(M[i], np.float64), X[i], int(tomo[i])) for i, t in enumerate(c["tag"])}


def per_particle_errors(M, Mt):
    """Orientation differences (deg) of M from Mt after the one rotation G between the frames: the frame fit of
    dynamo_compare.pose_errors (C1), kept per particle. Returns (e, G angle)."""
    dc = _compare()
    D = np.einsum("nji,njk->nik", Mt, M)

    def err(G):
        return dc.angle_deg(np.einsum("nij,kj->nik", D, G))     # D G^T

    rng = np.random.default_rng(0)
    cands = [np.eye(3)] + [D[j] for j in rng.choice(len(D), min(20, len(D)), replace=False)]
    G = min(cands, key=lambda g: np.median(err(g)))
    for _ in range(4):
        e = err(G)
        good = e <= np.median(e)
        G = dc._so3(D[good].sum(0))
    return err(G), float(dc.angle_deg(G))


def poses(project, relion, arms, pairs) -> dict:
    from celeris.project import Project
    P = Project(project)
    rel = _picks(P, relion)
    edges = np.arange(0, 181, 1.0)
    out = dict(intent=(
        "Pre-stated: show the shape of each arm's orientation-difference distribution against RELION's poses behind "
        "the 'within 10 degrees' shares (a tail of moderate errors or particles turned far away), whether the two "
        "programs miss the same particles, whether the difference in the shares is larger than particle sampling "
        "explains (paired: same particles), whether it holds in every tomogram, and how many particles both programs "
        "place alike but away from RELION (which would make RELION's pose the questionable one)."),
        relion_job=relion, arms={}, pairs={})
    err = {}
    for label, job in arms.items():
        mine = _picks(P, int(job))
        tags = np.array(sorted(set(mine) & set(rel)))
        e, g = per_particle_errors(np.stack([mine[t][0] for t in tags]), np.stack([rel[t][0] for t in tags]))
        tomo = np.array([rel[t][2] for t in tags])
        err[label] = dict(zip(tags.tolist(), e.tolist()))
        h, _ = np.histogram(e, edges)
        per_tomo = {int(k): dict(n=int((tomo == k).sum()), within_10deg=round(float((e[tomo == k] < 10).mean()), 4))
                    for k in np.unique(tomo)}
        out["arms"][label] = dict(
            job=int(job), n=int(len(e)), frame_deg=round(g, 3), median_deg=round(float(np.median(e)), 3),
            p90_deg=round(float(np.percentile(e, 90)), 3), within_5deg=round(float((e < 5).mean()), 4),
            within_10deg=round(float((e < 10).mean()), 4),
            outliers=dict(n=int((e >= 10).sum()), deg_10_30=int(((e >= 10) & (e < 30)).sum()),
                          deg_30_90=int(((e >= 30) & (e < 90)).sum()), deg_90_150=int(((e >= 90) & (e < 150)).sum()),
                          deg_150_180=int((e >= 150).sum()),
                          median_deg=round(float(np.median(e[e >= 10])), 2) if (e >= 10).any() else None),
            per_tomogram=per_tomo, hist_edges_deg=[0, 180, 1], hist=h.tolist())
        print(label, json.dumps({k: out["arms"][label][k] for k in ("n", "median_deg", "within_10deg", "outliers")}),
              flush=True)
    from scipy.stats import binomtest
    for a, b in pairs:
        tags = sorted(set(err[a]) & set(err[b]))
        ea = np.array([err[a][t] for t in tags])
        eb = np.array([err[b][t] for t in tags])
        ia, ib = ea < 10, eb < 10
        n01, n10 = int((ia & ~ib).sum()), int((~ia & ib).sum())
        p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        rng = np.random.default_rng(1)
        boot = []
        for _ in range(2000):
            k = rng.integers(0, len(tags), len(tags))
            boot.append(ib[k].mean() - ia[k].mean())
        # the two arms against each other (same frame fit)
        ma, mb = _picks(P, int(arms[a])), _picks(P, int(arms[b]))
        eab, gab = per_particle_errors(np.stack([ma[t][0] for t in tags]), np.stack([mb[t][0] for t in tags]))
        both_off = (~ia) & (~ib)
        relion_odd = both_off & (eab < 10)
        tomo = np.array([rel[t][2] for t in tags])
        out["pairs"][f"{a}|{b}"] = dict(
            n=len(tags), within_10deg=[round(float(ia.mean()), 4), round(float(ib.mean()), 4)],
            table=dict(both_within=int((ia & ib).sum()), only_first=n01, only_second=n10, neither=int(both_off.sum())),
            mcnemar_exact_p=float(p),
            diff_second_minus_first=round(float(ib.mean() - ia.mean()), 4),
            bootstrap_95=[round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
            per_tomogram_diff={int(k): round(float(ib[tomo == k].mean() - ia[tomo == k].mean()), 4)
                               for k in np.unique(tomo)},
            between_arms=dict(frame_deg=round(gab, 3), median_deg=round(float(np.median(eab)), 3),
                              within_10deg=round(float((eab < 10).mean()), 4)),
            both_off_relion_but_agreeing=int(relion_odd.sum()))
        print(a, b, json.dumps(out["pairs"][f"{a}|{b}"]), flush=True)
    return out


# ------------------------------------------------------------------------------------------------ half bands

def halfbands(project, model, arms, defocus) -> dict:
    from celeris.maputil import read_mrc
    from celeris.project import Project
    dc = _compare()
    P = Project(project)
    mv, _ = read_mrc(P.job(model).find("map.mrc"))
    mv = np.asarray(mv, np.float32)
    mres = float((P.job(model).params or {}).get("resolution_a") or 10)
    out = dict(intent=(
        "Pre-stated: give a scale for the sampling variation of the model-FSC band means that the comparison quotes "
        "(differences of 0.001-0.03 between arms): each half map (half the particles) is scored against the model "
        "alone after the fit used for the full map; if the half-to-half differences are of the size of the between-arm "
        "differences, those differences are not resolved by this measurement."),
        model_job=model, defocus_a=defocus, arms={})
    mask = None
    bands = ((40, 26), (25, 20), (20, 15))
    for label, spec in arms.items():
        job, _, mode = spec.partition(":")
        h1, h2, apix = dc._maps_of(P, job)
        n = h1.shape[0]
        box_a = n * apix
        if mask is None:
            mask = dc.model_mask(mv, apix, mres)
        a1, a2, fit = dc.onto(mv, h1, h2, apix, local=False)
        sign = None if mode == "plain" else dc.mixed_ctf_sign(n, apix, defocus)
        res = {}
        for name, v in (("full", (a1 + a2) / 2), ("half1", a1), ("half2", a2)):
            f = dc.fsc_np(v * mask, mv * mask, sign)
            res[name] = [round(float(dc.band_mean(f, box_a, lo, hi)), 4) for lo, hi in bands]
        res["half_diff"] = [round(abs(x - y), 4) for x, y in zip(res["half1"], res["half2"])]
        out["arms"][label] = dict(job=int(job), signed=mode != "plain", fit=fit, bands_a=[list(b) for b in bands],
                                  **res)
        print(label, json.dumps(out["arms"][label]), flush=True)
    return out


# ------------------------------------------------------------------------------------------------ MRA

def mra(root, snrs, seeds, n=600, gpu=None) -> dict:
    """SubtomoRefine nref 2 with swap on make_grid_project sets of known states (tests/dynamo_sim.py), the rounds and
    states of tests/test_sta3d.py's MRA test."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))
    import test_sta3d as ts  # noqa: E402  (blobs, render, MRA_EXTRA, MRA_ROUNDS)
    from dynamo_sim import make_grid_project  # noqa: E402

    from celeris import dynamo_io as dio
    from celeris import jobs, tomojobs
    from celeris.project import Project
    A = ts.blobs()
    B = A + ts.MRA_EXTRA
    va, vb = ts.render(A, box=24), ts.render(B, box=24)
    out = dict(intent=(
        "Pre-stated: measure how well multireference alignment (nref 2, swap) assigns particles to two known states "
        "as the signal-to-noise ratio falls, and whether the half-set reproducibility r tells a real split (two "
        "states) from a split of one population (one state) at each level; synthetic data only, no comparison with "
        "Dynamo's multireference alignment."),
        n=n, rounds=ts.MRA_ROUNDS, perturb_deg=10.0, wedge_deg=[-54.0, 66.0], voxel_a=10.8, box=ts.BOX,
        difference_power=round(float(((vb - va) ** 2).sum() / (va ** 2).sum()), 4),
        snr_definition="variance of one noise-free particle in a 32-voxel cube / noise variance, before the wedge",
        runs=[])
    os.makedirs(root, exist_ok=True)
    for snr in snrs:
        for seed in seeds:
            for states, kind in (([A, B], "two_states"), ([A, A], "one_state")):
                if kind == "one_state" and seed != seeds[0]:
                    continue
                folder = os.path.join(root, f"{kind}_snr{snr}_seed{seed}")
                t0 = time.time()
                truth = make_grid_project(os.path.join(folder, "dyn"), n=n, snr=snr, perturb_deg=10.0, seed=seed,
                                          refs=[ts.render(b_, box=24) for b_ in states])
                P = Project(os.path.join(folder, "prj"))
                imp = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"]))
                tomojobs.tomo_registry()["TomoImportDynamo"].run(P, imp, log=lambda m: None)
                crop = jobs.new_job(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=ts.BOX))
                jobs.registry()["TomoCropSubvolumes"].run(P, crop, log=lambda m: None)
                settings = dict(rounds=json.dumps(ts.MRA_ROUNDS), nref=2, swap=True, seed=1)
                if gpu is not None:
                    settings["gpus"] = str(gpu)
                j = jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), settings)
                t1 = time.time()
                s = jobs.registry()["SubtomoRefine"].run(P, j, log=lambda m: None)
                t2 = time.time()
                j = P.job(j.id)
                pz = P.table(j, "poses").read()
                pk = P.table(j, "picks").read()
                by_uid = dict(zip(np.asarray(pz["uid"], np.int64).tolist(), np.asarray(pz["cls"]).astype(int).tolist()))
                cls = np.array([by_uid[u] for u in np.asarray(pk["uid"], np.int64).tolist()])
                state = truth["state"][np.asarray(pk["tag"]).astype(int) - 1]
                acc = max(float((cls == state).mean()), float((cls == 1 - state).mean())) if kind == "two_states" \
                    else None
                rep = s.get("reproducibility") or {}
                row = dict(kind=kind, snr=snr, seed=seed, n=int(len(cls)), right_class=None if acc is None else
                           round(acc, 4), class_sizes=np.bincount(cls, minlength=2).tolist(),
                           r=[round(float(d["r"]), 3) for d in rep.get("pairs", [])],
                           reproduced=rep.get("reproduced"),
                           warned_not_reproduced=any("not reproduced by the half sets" in w
                                                     for w in s.get("warnings", [])),
                           refine_s=round(t2 - t1, 1), total_s=round(t2 - t0, 1),
                           resolution_a=[c.get("resolution_a") for c in s.get("class_table", [])])
                out["runs"].append(row)
                print(json.dumps(row), flush=True)
    return out


# ------------------------------------------------------------------------------------------------ main

def _pairs(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("poses")
    p.add_argument("project")
    p.add_argument("--relion", type=int, required=True)
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--pair", action="append", default=[])
    p.add_argument("--out")
    p = sub.add_parser("halfbands")
    p.add_argument("project")
    p.add_argument("--model", type=int, required=True)
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--defocus", required=True)
    p.add_argument("--out")
    p = sub.add_parser("mra")
    p.add_argument("root")
    p.add_argument("--snr", type=float, nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--gpu")
    p.add_argument("--out")
    p = sub.add_parser("collect")
    p.add_argument("out")
    p.add_argument("files", nargs="*")
    p.add_argument("--copy", action="append", default=[])
    p.add_argument("--meta")
    a = ap.parse_args(argv)
    if a.cmd == "poses":
        res = poses(a.project, a.relion, _pairs(a.arm), [tuple(x.split(",")) for x in a.pair])
    elif a.cmd == "halfbands":
        res = halfbands(a.project, a.model, _pairs(a.arm), a.defocus)
    elif a.cmd == "mra":
        res = mra(a.root, a.snr, a.seeds, a.n, a.gpu)
    else:
        res = json.load(open(a.meta)) if a.meta else {}
        for f in a.files:
            res[os.path.splitext(os.path.basename(f))[0]] = json.load(open(f))
        for c in a.copy:
            k, _, src = c.partition("=")
            res[k] = dict(source=src, data=json.load(open(src)))
    out = a.out
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
    print(out or json.dumps(res)[:2000])


if __name__ == "__main__":
    main()
