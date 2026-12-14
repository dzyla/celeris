# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking sets (pb.py layout) from local copies: micrograph lists, CTF, truth. Read-only on the sources.

    python training/picknet/export_sets.py cryoppp 10005 10017 10081 10345     # from $PICKBENCH/raw/cryoppp/<id> (a full CryoPPP copy)
    python training/picknet/export_sets.py t20s --micrographs DIR               # EMPIAR-10025 micrographs <stem>.mrc
    python training/picknet/export_sets.py bgal --micrographs DIR               # RELION 3 tutorial micrographs <stem>.mrc

t20s / bgal: the micrograph list (stems, pixel size, CTF, real area) and the particle centres (A) are the tables in
training/picknet/data/; DIR holds the motion-corrected micrographs named <stem>.mrc at the table's pixel size (T20S:
EMPIAR-10025 movies through Celeris MotionCtf at 1.315 A/px; bgal: the RELION 3 tutorial's MotionCorr micrographs,
EMPIAR-10204, 0.885 A/px).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pb  # noqa: E402

ROLE = {"10017": "tune", "10005": "tune", "10081": "hold", "10345": "hold"}
HERE = os.path.dirname(os.path.abspath(__file__))
CHECKOUT = os.path.join(os.path.dirname(__file__), "..", "..")


def _write(name, meta, mics: pd.DataFrame, truth: pd.DataFrame, excluded: pd.DataFrame | None = None):
    d = pb.set_dir(name)
    os.makedirs(d, exist_ok=True)
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
    mics.to_csv(f"{d}/mics.csv", index=False)
    truth.to_csv(f"{d}/truth.csv", index=False)
    if excluded is not None:
        excluded.to_csv(f"{d}/excluded.csv", index=False)
    print(name, "micrographs", len(mics), "truth", len(truth), "per mic", round(len(truth) / max(len(mics), 1), 1),
          "excluded", 0 if excluded is None else len(excluded), meta)


def _bounds(path):
    """The real area of a micrograph (padded borders out), full-size px."""
    import mrcfile
    import torch

    from celeris.picking import valid_bounds
    with mrcfile.open(path, permissive=True) as f:
        a = torch.as_tensor(np.asarray(f.data, dtype=np.float32))
    x0, x1, y0, y1 = valid_bounds(a)
    return a.shape[0], a.shape[1], x0, x1, y0, y1


def cryoppp(i):
    root = f"{pb.ROOT}/raw/cryoppp/{i}"
    star = open(f"{root}/ground_truth/empiar-{i}_particles_selected.star").read().splitlines()
    k = star.index("data_optics")
    names, row = [], None
    for ln in star[k + 1:]:
        if ln.startswith("_rln"):
            names.append(ln.split()[0])
        elif ln.strip() and names and not ln.startswith("loop_"):
            row = ln.split()
            break
    o = dict(zip(names, row))
    apix = float(o["_rlnImagePixelSize"])
    if "_rlnMicrographPixelSize" in o:
        apix = float(o["_rlnMicrographPixelSize"])
    sel = pd.read_csv(f"{root}/ground_truth/empiar-{i}_particles_selected.csv")
    exc = pd.read_csv(f"{root}/ground_truth/empiar-{i}_particles_excluded.csv")
    # the micrograph's own pixel size is in its header (the particles may be binned)
    import mrcfile
    files = sorted(glob.glob(f"{root}/micrographs/*.mrc"))
    with mrcfile.open(files[0], permissive=True, header_only=True) as f:
        hp = float(f.voxel_size.x)
    print(i, "star apix", apix, "mrc header apix", hp)
    diam_px = []
    for c in sorted(glob.glob(f"{root}/ground_truth/particle_coordinates/*.csv"))[:20]:
        diam_px += pd.read_csv(c)["Diameter"].tolist()
    stem = lambda s: os.path.splitext(os.path.basename(s))[0]
    sel["stem"] = sel["Micrographs Filename"].map(stem)
    exc["stem"] = exc["Micrographs Filename"].map(stem)
    have = {stem(f): f for f in files}
    # all CryoPPP coordinates are full-size px with y from the other end than the .mrc rows as mrcfile reads them (best
    # blob match: y flipped 0.31 - 0.54 of the truth, as is 0.02 - 0.08); centres = X - origin
    with mrcfile.open(files[0], permissive=True, header_only=True) as f:
        H = int(f.header.ny) * apix
    tr = pd.DataFrame(dict(stem=sel.stem, x_a=sel["X-Coordinate"] * apix - sel["Origin X (Ang)"],
                           y_a=H - (sel["Y-Coordinate"] * apix - sel["Origin Y (Ang)"])))
    ex = pd.DataFrame(dict(stem=exc.stem, x_a=exc["X-Coordinate"] * apix - exc["Origin X (Ang)"],
                           y_a=H - (exc["Y-Coordinate"] * apix - exc["Origin Y (Ang)"])))
    tr, ex = tr[tr.stem.isin(have)], ex[ex.stem.isin(have)]
    rows = []
    g = sel.groupby("stem")
    for s, q in g:
        if s not in have:
            continue
        ny, nx, x0, x1, y0, y1 = _bounds(have[s])
        rows.append(dict(stem=s, path=have[s], apix=apix, ny=ny, nx=nx, du=q["Defocus U"].mean(), dv=q["Defocus V"].mean(),
                         ang=q["Defocus Angle"].iloc[0], split=ROLE[i], x0=x0, x1=x1, y0=y0, y1=y1))
    meta = dict(diameter_a=round(float(np.median(diam_px)) * apix, 1), kv=float(o["_rlnVoltage"]),
                cs_mm=float(o["_rlnSphericalAberration"]), q0=float(o["_rlnAmplitudeContrast"]), dark=True,
                role=ROLE[i], truth="CryoPPP curated")
    _write(f"cryoppp_{i}", meta, pd.DataFrame(rows), tr, ex)


def from_tables(name: str, mic_dir: str, meta: dict):
    """A set from training/picknet/data/<name>_micrographs.csv + <name>_particles.csv.gz and micrographs in mic_dir."""
    m = pd.read_csv(os.path.join(HERE, "data", f"{name}_micrographs.csv"), dtype={"stem": str})
    tr = pd.read_csv(os.path.join(HERE, "data", f"{name}_particles.csv.gz"), dtype={"stem": str})
    m["path"] = [os.path.abspath(os.path.join(mic_dir, f"{s}.mrc")) for s in m.stem]
    missing = [p for p in m.path if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(m)} micrographs missing in {mic_dir}, e.g. {missing[0]}")
    m["split"] = meta["role"]
    cols = ["stem", "path", "apix", "ny", "nx", "du", "dv", "ang", "split", "x0", "x1", "y0", "y1"]
    _write(name, meta, m[cols], tr[tr.stem.isin(set(m.stem))])


def t20s(mic_dir: str):
    from_tables("t20s", mic_dir, dict(diameter_a=120.0, kv=300.0, cs_mm=2.7, q0=0.1, dark=True, role="tune",
                                      truth="particle centres of a 3D refinement of EMPIAR-10025"))


def bgal(mic_dir: str):
    from_tables("bgal", mic_dir, dict(diameter_a=150.0, kv=200.0, cs_mm=1.4, q0=0.1, dark=True, role="hold",
                                      truth="RELION 3 tutorial: 2D-cleaned extraction"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("cryoppp", "t20s", "bgal"))
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--micrographs", default="")
    a = ap.parse_args()
    if a.what == "cryoppp":
        for i in a.ids:
            cryoppp(i)
    else:
        if not a.micrographs:
            raise SystemExit("--micrographs DIR is needed")
        dict(bgal=bgal, t20s=t20s)[a.what](a.micrographs)
