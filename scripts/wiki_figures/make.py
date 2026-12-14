# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Make the wiki's figures (docs/wiki/figures): every registered figure, or those named, in both themes.

    python scripts/wiki_figures/make.py                 # all figures
    python scripts/wiki_figures/make.py ctf-curve fsc-mask-correction
    python scripts/wiki_figures/make.py --group movies  # one module's figures
    python scripts/wiki_figures/make.py --list          # names, pages and sizes
    python scripts/wiki_figures/make.py --check         # make all in a temporary folder, compare with the committed files

Runs on the CPU (CELERIS_DEVICE=cpu) from the repository; needs the package's dependencies and nothing else - no
network, no data outside the repository. Each figure is drawn at a fixed seed, so a run on the same library versions
writes the same files. A file over wiki.FIG_MAX_BYTES is an error.

The figures live in one module per group of wiki pages, so that groups can be worked on independently:
    movies.py   movies, CTF and picking            refine.py  2D, 3D, refinement and FSC
    hetero.py   heterogeneity, helical, symmetry   tomo.py    tomography
    models.py   atomic models
"""
from __future__ import annotations

import argparse
import filecmp
import glob
import importlib
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402

GROUPS = ("movies", "refine", "hetero", "tomo", "models")


def load():
    for g in GROUPS:
        importlib.import_module(g)
    return common.FIGURES


def make(names, out_dir: str) -> list[str]:
    """Draw the named figures into out_dir; returns the problems (missing names, files over budget)."""
    from celeris import wiki
    common.setup()
    figs = load()
    problems = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        f = figs.get(name)
        if f is None:
            problems.append(f"{name}: no such figure")
            continue
        t0 = time.perf_counter()
        f.fn(os.path.join(out_dir, f"{name}.{f.ext}"))
        for j in glob.glob(os.path.join(out_dir, f"{name}*.plot.json")):     # (plotstyle's dashboard data: not here)
            os.remove(j)
        sizes = []
        for p in (f"{name}.{f.ext}", f"{name}.light.{f.ext}"):
            full = os.path.join(out_dir, p)
            if not os.path.isfile(full):
                problems.append(f"{p}: not written")
                continue
            b = os.path.getsize(full)
            sizes.append(f"{b / 1024:.0f} KB")
            if b > wiki.FIG_MAX_BYTES:
                problems.append(f"{p}: {b / 1024:.0f} KB, over {wiki.FIG_MAX_BYTES // 1024} KB")
        print(f"{name:32s} {f.group:7s} {' / '.join(sizes):16s} {time.perf_counter() - t0:5.1f} s")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="figure names (default: all)")
    ap.add_argument("--group", choices=GROUPS, help="only this module's figures")
    ap.add_argument("--list", action="store_true", help="list the figures and stop")
    ap.add_argument("--check", action="store_true", help="make the figures in a temporary folder and compare")
    a = ap.parse_args()
    figs = load()
    names = a.names or sorted(n for n, f in figs.items() if not a.group or f.group == a.group)
    if a.list:
        for n in names:
            f = figs[n]
            print(f"{n:32s} {f.group:7s} pages: {', '.join(f.pages)}")
        return
    if a.check:
        tmp = tempfile.mkdtemp(prefix="wiki_figures_")
        try:
            problems = make(names, tmp)
            for n in names:
                for p in (f"{n}.{figs[n].ext}", f"{n}.light.{figs[n].ext}"):
                    old = os.path.join(common.FIG_DIR, p)
                    if not os.path.isfile(old) or not filecmp.cmp(old, os.path.join(tmp, p), shallow=False):
                        problems.append(f"{p}: differs from the committed file (or is not committed)")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        problems = make(names, common.FIG_DIR)
    for p in problems:
        print("problem:", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
