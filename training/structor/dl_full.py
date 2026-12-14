# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: whole raw maps for a subset of train_ext (the detector run on whole maps for the second stage).

    python dl_full.py DATA OUT [--every 7] [--workers 6]

OUT/raw/emd_N.map (downloaded from EMDB) and OUT/raw/<pdb>.cif (linked from DATA/raw/, else downloaded from RCSB),
OUT/split.json with "train_full" = every --every-th DATA/split.json train_ext entry (in split order) whose files are
present. manifest/train_full.json is the list the structor-w2 weights were trained on.
"""
import argparse
import gzip
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch  # noqa: E402

def one(e, out, data):
    num = e["emdb"].split("-")[1]
    mp = os.path.join(out, "raw", f"emd_{num}.map")
    cp = os.path.join(out, "raw", f"{e['pdb']}.cif")
    src = os.path.join(data, "raw", f"{e['pdb']}.cif")
    try:
        if not os.path.exists(cp):
            if os.path.exists(src):
                os.symlink(src, cp)
            else:
                open(cp, "wb").write(gzip.decompress(fetch._get(f"https://files.rcsb.org/download/{e['pdb']}.cif.gz")))
        if not os.path.exists(mp):
            gz = fetch._get(f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/{e['emdb']}/map/emd_{num}.map.gz",
                            timeout=600)
            tmp = mp + f".tmp{os.getpid()}"
            open(tmp, "wb").write(gzip.decompress(gz))
            os.replace(tmp, mp)
        return e
    except Exception as ex:                                        # noqa: BLE001
        print(e["emdb"], "failed", repr(ex)[:150], flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="the training data folder (split.json with train_ext, raw/ models)")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    ents = json.load(open(os.path.join(a.data, "split.json")))["train_ext"][:: a.every]
    with ThreadPoolExecutor(a.workers) as ex:
        got = [e for e in ex.map(lambda e: one(e, a.out, a.data), ents) if e]
    json.dump({"train_full": got}, open(os.path.join(a.out, "split.json"), "w"), indent=1)
    print(len(got), "of", len(ents), flush=True)


if __name__ == "__main__":
    main()
