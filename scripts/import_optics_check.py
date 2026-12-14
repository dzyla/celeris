# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Does ImportParticles read a RELION star's optics (beam tilt, odd / even Zernike, magnification) as RELION does?
The star files of export_optics_check.py (images simulated with Celeris's optics model, the optics written as RELION
columns: the right mapping and wrong-sign / M^-1 / M^T / absent variants), each read twice: by relion_reconstruct and
by Celeris (ImportParticles relion_optics="apply", then Reconstruct at the star's poses). Score: FSC 6-2.6 A of each map
against the map the images were made from. The two programs must agree star by star - the right star best in both, a
wrong one as bad in both - and relion_optics="keep" (optics not applied, the earlier import) is the floor.

    python scripts/import_optics_check.py WORKDIR [--n 3000] [--cases tilt mag all]

Runs export_optics_check.py --make in WORKDIR first when its stars are missing (needs RELION on PATH). Celeris runs
inline on the device CELERIS_DEVICE gives (cpu is fine at this box).
"""
import argparse
import glob
import os
import subprocess
import sys

import mrcfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import celeris as cel                                                                     # noqa: E402
from export_optics_check import band_fsc                                                  # noqa: E402

CASES = ("plain", "tilt", "trefoil", "spherical", "astig4", "tetrafoil", "mag", "all")


def relion_map(star: str) -> np.ndarray:
    out = star[:-5] + ".mrc"
    if not os.path.exists(out):
        subprocess.run(["relion_reconstruct", "--i", star, "--o", out, "--ctf", "--maxres", "2.5"], check=True,
                       stdout=subprocess.DEVNULL, cwd=os.path.dirname(star))      # (the stars name their stacks relative)
    with mrcfile.open(out, permissive=True) as f:
        return np.asarray(f.data, np.float32)


def celeris_map(work: str, star: str, mode: str) -> np.ndarray:
    """ImportParticles (relion_optics=mode) -> Reconstruct at its poses, C1, no mask; the half maps' average."""
    root = os.path.join(work, "prj_" + os.path.basename(star)[:-5] + "_" + mode)
    prj = cel.open(root, create=True)
    done = prj.store.jobs("Reconstruct")
    if len(done) and (done["status"] == "finished").any():
        j = prj.job(int(done[done["status"] == "finished"]["id"].iloc[-1]))
    else:
        imp = prj.import_particles(path=star, project_dir=work, particle_a=80.0, relion_optics=mode, inline=True,
                                   log=False)
        j = prj.reconstruct(particles=imp, poses=imp, sym="C1", mask="none", sharpen=False, pad=2, halves="random",
                            inline=True, log=False)
    h1, h2, _ = j.half_maps()
    return 0.5 * (h1 + h2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    missing = [c for c in a.cases if not glob.glob(os.path.join(work, f"{c}_*.star"))]
    if missing or not os.path.exists(os.path.join(work, "truth.mrc")):   # (the same seeds: the same truth and images)
        subprocess.run([sys.executable, os.path.join(HERE, "export_optics_check.py"), work, "--n", str(a.n), "--make",
                        "--cases", *(missing or a.cases)], check=True)
    with mrcfile.open(os.path.join(work, "truth.mrc"), permissive=True) as f:
        truth = np.asarray(f.data, np.float32)
    bad = 0
    control = None
    print(f"{'star':24s} {'RELION':>8s} {'Celeris':>8s} {'keep':>8s}")
    for c in sorted(a.cases, key=lambda x: x != "plain"):
        rows = []
        for star in sorted(glob.glob(os.path.join(work, f"{c}_*.star"))):
            v = os.path.basename(star)[len(c) + 1:-5]
            r = band_fsc(relion_map(star), truth)
            s = band_fsc(celeris_map(work, star, "apply"), truth)
            k = band_fsc(celeris_map(work, star, "keep"), truth) if v == "right" else float("nan")
            rows.append((v, r, s, k))
            print(f"{c + ' ' + v:24s} {r:8.4f} {s:8.4f} {k:8.4f}", flush=True)
        right = next(x for x in rows if x[0] == "right")
        if c == "plain":                  # images without optics: what each program's reconstruction reaches at all
            control = right
            print(f"    control (no optics in the images): RELION {right[1]:.4f}, Celeris {right[2]:.4f}", flush=True)
            continue
        others_c = max(x[2] for x in rows if x[0] != "right")
        # Celeris on the right star: as good as on images without optics (the control; else RELION on the same star),
        # better than every wrong star and than not applying them
        ref = control[2] if control is not None else right[1]
        ok = right[2] > ref - 0.01 and right[2] > others_c + 0.003 and right[2] > right[3] + 0.003
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {c}: Celeris right {right[2]:.4f} (RELION {right[1]:.4f}; Celeris without optics "
              f"in the images {'-' if control is None else f'{control[2]:.4f}'}), best wrong star {others_c:.4f}, optics "
              f"kept unapplied {right[3]:.4f}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
