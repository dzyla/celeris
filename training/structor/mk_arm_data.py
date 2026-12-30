# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor low-resolution arms: one arm's data folder from the shipped data and the low-resolution data.

    python mk_arm_data.py --shipped DIR --out DIR_ARM [--lowres DIR_LR] [--min_cc 0.5] [--s2_every 3]

--shipped: a data folder of the shipped recipe (split.json with train / val / train_ext, prep/ with the files of
fetch.py get and aux). --lowres: a folder made with fetch.py get / aux / check on manifest/lowres/split.json (prep/,
check.json); without it the arm is the control A0 (shipped lists only, nothing else changes).
OUT/prep and OUT/raw hold symbolic links to the prep files, models and the kept raw maps (the sources are never written); OUT/split.json:
  train        the shipped training list
  val          the shipped validation list (+ the low-resolution validation list that passed the filter)
  lowres_det   low-resolution training entries the detector trains on (all but every --s2_every-th)
  lowres_s2    every --s2_every-th low-resolution training entry: never seen by the detector, so its candidates can train
               the second stage as train_ext's do (the shipped recipe's rule)
  train_ext    the shipped train_ext + lowres_s2 (key and name as run_all.sh uses)
  ext_det      with --ext_det_every N: every N-th entry of train_ext (not those of every 7th: the whole maps of
               train_full) that the detector trains on too, taken out of train_ext so that the second stage's
               candidates still come from entries the detector never saw
OUT/dropped.json: low-resolution training / validation entries that the quality filter removed (model-map correlation
below --min_cc, or no stored check) with their numbers. The low-resolution test list is never linked or read here.
"""
import argparse
import json
import os


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shipped", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lowres", default="")
    ap.add_argument("--check", help="explicit low-resolution training and validation quality JSON")
    ap.add_argument("--min_cc", type=float, default=0.5)
    ap.add_argument("--s2_every", type=int, default=3)
    ap.add_argument("--ext_det_every", type=int, default=0,
                    help="detector also trains on every N-th train_ext entry (key ext_det; 0 = none), except the "
                         "entries of every 7th (the whole maps of train_full); train_ext then keeps the others")
    a = ap.parse_args(argv)
    sp = json.load(open(os.path.join(a.shipped, "split.json")))
    os.makedirs(os.path.join(a.out, "prep"), exist_ok=True)
    out = {k: list(sp[k]) for k in ("train", "val", "train_ext")}
    out["lowres_det"], out["lowres_s2"] = [], []
    dropped = dict(min_cc=a.min_cc, train=[], val=[])
    srcs = [(a.shipped, e) for k in ("train", "val", "train_ext") for e in sp[k]]
    if a.lowres:
        lsp = json.load(open(os.path.join(a.lowres, "split.json")))
        chk = json.load(open(a.check or os.path.join(a.lowres, "check.json")))
        for k in ("train", "val"):
            keep = []
            for e in lsp[k]:
                c = chk.get(e["emdb"])
                have = os.path.exists(os.path.join(a.lowres, "prep", e["emdb"] + ".npz"))
                if c is None or not have or c["cc"] < a.min_cc:
                    dropped[k].append(dict(emdb=e["emdb"], res=e["res"], check=c, prepared=have))
                else:
                    keep.append(e)
            if k == "val":
                out["val"] += keep
            else:
                if not keep:
                    raise ValueError("No eligible low-resolution training maps. Check prep/ and --check.")
                out["lowres_s2"] = keep[a.s2_every - 1:: a.s2_every]
                s2 = {e["emdb"] for e in out["lowres_s2"]}
                out["lowres_det"] = [e for e in keep if e["emdb"] not in s2]
            srcs += [(a.lowres, e) for e in keep]
        out["train_ext"] = out["train_ext"] + out["lowres_s2"]
    out["ext_det"] = []
    if a.ext_det_every:
        ext = sp["train_ext"]                       # (the shipped part, in the order dl_full.py counts every 7th in)
        out["ext_det"] = [e for i, e in enumerate(ext) if i % a.ext_det_every == 0 and i % 7 != 0]
        det = {e["emdb"] for e in out["ext_det"]}
        out["train_ext"] = [e for e in out["train_ext"] if e["emdb"] not in det]
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    for d, e in srcs:
        n = e["emdb"]
        for sub, f in [("prep", n + ".npz"), ("prep", n + ".aux.npz"), ("raw", e["pdb"] + ".cif"),
                       ("raw", "emd_" + n.split("-")[1] + ".map")]:       # models of every entry, maps (kept ones only)
            s = os.path.join(d, sub, f)
            if os.path.exists(s):
                link(s, os.path.join(a.out, sub, f))
    json.dump(out, open(os.path.join(a.out, "split.json"), "w"), indent=1)
    json.dump(dropped, open(os.path.join(a.out, "dropped.json"), "w"), indent=1)
    print({k: len(v) for k, v in out.items()}, "dropped", {k: len(dropped[k]) for k in ("train", "val")})


if __name__ == "__main__":
    main()
