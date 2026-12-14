# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""denoise_bench.py prep arguments of one data set of manifest.json, for a folder holding the entries' files.

    python training/denoise/manifest_args.py training/denoise/manifest.json bgal WORK/movies
prints: --movies 'WORK/movies/bgal/data/*_frameImage.tif' --n 40 --apix 0.885 ... (WORK/movies/<name>/ mirrors the
EMPIAR entry's folders).
"""
import json
import os
import shlex
import sys


def args_of(manifest: str, name: str, root: str) -> str:
    s = json.load(open(manifest))["sets"][name]
    base = os.path.join(root, name)
    out = ["--movies", shlex.quote(os.path.join(base, s["movies"])), "--n", str(s["n"]), "--apix", str(s["apix"]),
           "--dose", str(s["dose"]), "--kv", str(s["kv"]), "--cs", str(s["cs_mm"])]
    if s.get("bin"):
        out += ["--bin", str(s["bin"])]
    if s.get("gain"):
        out += ["--gain", shlex.quote(os.path.join(base, s["gain"]))]
    if s.get("gain_orientation"):
        out += ["--gain-orientation", shlex.quote(s["gain_orientation"])]
    return " ".join(out)


if __name__ == "__main__":
    print(args_of(*sys.argv[1:4]))
