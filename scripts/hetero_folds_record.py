# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The data file of record hetero-folds (records/benchmarks/hetero-folds.md): HeteroRefine on simulated mixtures of
different proteins and of two states of one fold, read from a finished run tree.

    python scripts/hetero_folds_record.py RUN_ROOT [--out records/data/hetero-folds.json]

RUN_ROOT holds, as the harness wrote them:
  data/<case>/truth.json, data/<case>/pose_error.json   the simulated cases and the consensus refinement's pose errors
  runs2/<case>/<arm>/s<seed>/run.json                   one HeteroRefine run each: scores per true state
  runs2/<case>/<arm>/{s<seed>,pick}/start_check_*.json  the starting maps against the true maps and each other
  runs/f3/HRt/s0/run.json                               the three-protein set from the true maps at the consensus poses
  thresh.json                                           aligned FSC 20 - 8 A of start-map pairs, true-map pairs and
                                                        each true map against its decoy (startmaps.SIMILAR_FSC data)
Every value is copied as the harness wrote it, except per-state F1 = 2 P R / (P + R) from the recorded precision and
recall. No paths are recorded (scripts/public_record.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments  # noqa: E402

PROTEIN = {"r50s": "50S", "spike": "spike", "trpv1": "TRPV1"}
FOLD_CASES = ("f50", "f80", "f95", "f3")


def jload(p):
    with open(p) as f:
        return json.load(f)


def f1(p, r):
    return round(2 * p * r / (p + r), 4) if p + r > 0 else 0.0


def run_row(path, case, arm, seed, names):
    r = jload(path)
    sc = r["scores"]
    states = [dict(state=s["state"], protein=names[s["state"]] if names else None, true=s["true"], size=s["size"],
                   precision=s["precision"], recall=s["recall"], f1=f1(s["precision"], s["recall"]))
              for s in sc.get("states", [])]
    ff = r.get("fold_fsc") or {}
    return dict(case=case, arm=arm, seed=seed, poses=r.get("poses"), k=r.get("k"), ari=sc["ari"],
                worst_f1=min((s["f1"] for s in states), default=None), states=states,
                map_fsc_20_8=[dict(state=x["state"], fsc_20_8=x["fsc_20_8"]) for x in ff.get("per_state", [])],
                seconds=r.get("seconds"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--out", default="records/data/hetero-folds.json")
    a = p.parse_args(argv)
    R = a.root
    cases, pose_err, names = {}, {}, {}
    for c in FOLD_CASES:
        t = jload(f"{R}/data/{c}/truth.json")
        names[c] = [PROTEIN.get(x, x) for x in t["proteins"]]
        cases[c] = dict(proteins=names[c], populations=t["populations"], counts=t["counts"], particles=t["n"],
                        data_seed=t["seed"], box=t["box"], apix=round(t["apix"], 4), diameter_a=t["diameter_a"],
                        b_factor=t["b_env"], kv=t["kv"], cs_mm=t["cs"], amplitude_contrast=t["q0"])
        e = jload(f"{R}/data/{c}/pose_error.json")
        pose_err[c] = dict(resolution_a=e["resolution_a"], by_state=[
            dict(protein=names[c][int(s)], angle_median_deg=v["angle_median_deg"], share_gt20=v["share_gt20"])
            for s, v in sorted(e["by_state"].items())])
    runs = []
    for f in sorted(glob.glob(f"{R}/runs2/*/*/s*/run.json")):
        case, arm, s = f[len(R):].strip("/").split("/")[1:4]
        runs.append(run_row(f, case, arm, int(s[1:]), names.get(case)))
    runs.append(run_row(f"{R}/runs/f3/HRt/s0/run.json", "f3", "HRt-consensus-poses", 0, names["f3"]))
    starts = []
    for f in sorted(glob.glob(f"{R}/runs2/*/*/*/start_check_*_map.json")):
        case, arm, s = f[len(R):].strip("/").split("/")[1:4]
        r = jload(f)
        starts.append(dict(case=case, arm=arm, seed=None if s == "pick" else int(s[1:]),
                           maps="pick" if "pick" in os.path.basename(f) else "initialmodel",
                           truth=names.get(case), fsc_vs_truth=r["fsc_vs_truth"], similarity=r["similarity"]))
    th = jload(f"{R}/thresh.json")
    pairs = []
    for x in th["im"]:
        m = re.match(r"([^/]+)/([^/]+)/([^/]+)/start_check_(\w+?)_map\.json$", x["src"])
        case, arm, s, kind = m.groups()
        pairs.append(dict(case=case, arm=arm, seed=None if s == "pick" else int(s[1:]),
                          maps="pick" if kind == "pick" else "initialmodel", i=x["i"], j=x["j"], label=x["label"],
                          fsc_20_8=x["s"], best_truth_fsc=x["top"]))
    truth_pairs = [dict(case=x["case"], i=x["i"], j=x["j"], fsc_20_8=x["s"],
                        proteins=[PROTEIN.get(n, n) for n in x["proteins"]] if x["proteins"][0] else None)
                   for x in th["truth"]]
    decoys = [dict(case=x["case"], state=x["i"], fsc_20_8=x["s"]) for x in th["decoy"]]

    def span(v):
        v = sorted(v)
        return dict(n=len(v), min=v[0], max=v[-1]) if v else None
    folds = set(FOLD_CASES)
    groups = {
        "duplicates_in_fold_mixtures (f95, f3; label duplicate)": span(
            x["fsc_20_8"] for x in pairs if x["case"] in ("f95", "f3") and x["label"] == "duplicate"),
        "f80_second_map_vs_50S (label duplicate)": span(
            x["fsc_20_8"] for x in pairs if x["case"] == "f80" and x["label"] == "duplicate"),
        "duplicates_of_one_state (s90, a90, t90; label duplicate)": span(
            x["fsc_20_8"] for x in pairs if x["case"] not in folds and x["label"] == "duplicate"),
        "different_proteins_true_maps": span(x["fsc_20_8"] for x in truth_pairs if x["case"] in folds),
        "different_proteins_start_maps (label distinct)": span(
            x["fsc_20_8"] for x in pairs if x["case"] in folds and x["label"] == "distinct"),
        "two_states_of_one_fold_true_maps": span(x["fsc_20_8"] for x in truth_pairs if x["case"] not in folds),
        "two_states_of_one_fold_start_maps (label distinct)": span(
            x["fsc_20_8"] for x in pairs if x["case"] not in folds and x["label"] == "distinct"),
        "map_vs_its_decoy": span(x["fsc_20_8"] for x in decoys),
    }
    rec = dict(arguments=public_arguments(vars(a)), record="records/benchmarks/hetero-folds.md",
               measure="celeris/startmaps.py (map_similarity, aligned FSC, mean over 20 - 8 A, in the two maps' soft "
                       "mask, hand checked; fsc_vs_truth of start_maps in the true map's mask)",
               similar_fsc=0.9, cases=cases, consensus_pose_error=pose_err, runs=runs, start_maps=starts,
               threshold=dict(groups=groups, start_map_pairs=pairs, true_map_pairs=truth_pairs, map_vs_decoy=decoys))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    for k, v in groups.items():
        print(k, v)


if __name__ == "__main__":
    main()
