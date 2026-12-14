# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Training sets for the pretrained picker from CryoPPP (Dhakal et al. 2023; public): download one EMPIAR entry, keep the
micrographs Fourier-cropped to <= 4 A/px and the curated coordinates, delete the rest.

    PICKBENCH=WORK python training/picknet/fetch_cryoppp.py 10028 10075 ... [--diameter A] [--apix A]

--diameter sets the set's particle diameter (A) instead of 0.85 x CryoPPP's median "Diameter"; --apix replaces the
star file's pixel size (coordinates and origins are rescaled with it). training/picknet/manifest.json gives both where
the shipped network's sets used them.

Each becomes sets/cryoppp_<id> with role "train" (pb.py); its full-size files are gone afterwards (mics.csv paths dead,
b4/ is what training reads). Pixel size is the one in the star file, checked against the Thon rings when defocus exists.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402

URL = "https://calla.rnet.missouri.edu/cryoppp/{}.tar.gz"
DIAMETER_SCALE = 0.85     # CryoPPP "Diameter" is about 1.0 - 1.33 x the particle (10017 191 / 180, 10005 172 / 150, 10081 200 / 150, 10345 100 / 100)


def thon_corr(a, apix, du, kv, cs):
    lam = 12.2639 / np.sqrt(kv * 1e3 + 0.97845e-6 * (kv * 1e3) ** 2)
    F = np.abs(np.fft.rfft2(a - a.mean())) ** 2
    ny, nx = a.shape
    r = np.sqrt(np.fft.fftfreq(ny)[:, None] ** 2 + np.fft.rfftfreq(nx)[None, :] ** 2)
    b = (r * 2000).astype(int)
    P = (np.bincount(b.ravel(), F.ravel()) / np.maximum(np.bincount(b.ravel()), 1))[:1000]
    f = (np.arange(1000) + 0.5) / 2000
    from scipy.ndimage import uniform_filter1d
    e = np.log(P + 1) - uniform_filter1d(np.log(P + 1), 41)
    s2 = (f / apix) ** 2
    chi = np.pi * lam * du * s2 - 0.5 * np.pi * cs * 1e7 * lam ** 3 * s2 * s2 + 0.1
    m = (f / apix > 1 / 30) & (f / apix < 1 / 6)
    return float(np.corrcoef(np.sin(chi[m]) ** 2, e[m])[0, 1])


def optics(root, i):
    star = open(f"{root}/ground_truth/empiar-{i}_particles_selected.star").read().splitlines()
    k = star.index("data_optics")
    names, row = [], None
    for ln in star[k + 1:]:
        if ln.startswith("_rln"):
            names.append(ln.split()[0])
        elif ln.strip() and names and not ln.startswith("loop_"):
            row = ln.split()
            break
    return dict(zip(names, row))


def one(i, diameter: float = 0.0, apix_override: float = 0.0):
    d = pb.set_dir(f"cryoppp_{i}")
    if os.path.exists(f"{d}/meta.json") and "thon_corr" in json.load(open(f"{d}/meta.json")):
        print(i, "already there", flush=True)
        return
    work = f"{pb.ROOT}/raw/fetch/{i}"
    os.makedirs(work, exist_ok=True)
    tar = f"{work}/{i}.tar.gz"
    root = f"{work}/{i}"
    if not os.path.isdir(f"{root}/micrographs") or os.path.exists(tar):
        subprocess.run(["wget", "-q", "-c", "-O", tar, URL.format(i)], check=True)
        subprocess.run(["tar", "-zxf", tar, "-C", work, "--wildcards", f"{i}/micrographs/*", f"{i}/ground_truth/*particles_*",
                        f"{i}/ground_truth/particle_coordinates/*"], check=True)
        os.remove(tar)
    o = optics(root, i)
    apix = float(o.get("_rlnMicrographPixelSize", o["_rlnImagePixelSize"]))
    scale = 1.0
    if apix_override:
        scale, apix = apix_override / apix, apix_override
    sel = pd.read_csv(f"{root}/ground_truth/empiar-{i}_particles_selected.csv", dtype={"Micrographs Filename": str})
    exc = pd.read_csv(f"{root}/ground_truth/empiar-{i}_particles_excluded.csv")
    files = sorted(glob.glob(f"{root}/micrographs/*.mrc"))
    stem = lambda s: os.path.splitext(os.path.basename(s))[0]
    have = {stem(f): f for f in files}
    sel["stem"], exc["stem"] = sel["Micrographs Filename"].map(stem), exc["Micrographs Filename"].map(stem)
    diam = []
    for c in sorted(glob.glob(f"{root}/ground_truth/particle_coordinates/*.csv"))[:20]:
        diam += pd.read_csv(c)["Diameter"].tolist()
    os.makedirs(d, exist_ok=True)
    import mrcfile
    from celeris.picking import valid_bounds
    rows, corr = [], []
    meta = dict(diameter_a=diameter or round(float(np.median(diam)) * apix * DIAMETER_SCALE, 1), kv=float(o["_rlnVoltage"]),
                cs_mm=float(o["_rlnSphericalAberration"]), q0=float(o["_rlnAmplitudeContrast"]), dark=True, role="train",
                truth="CryoPPP curated", cryoppp_diameter_a=round(float(np.median(diam)) * apix, 1))
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
    for s, q in sel.groupby("stem"):
        if s not in have:
            continue
        a = np.asarray(mrcfile.open(have[s], permissive=True).data, np.float32)
        x0, x1, y0, y1 = valid_bounds(torch.as_tensor(a))
        rows.append(dict(stem=s, path=have[s], apix=apix, ny=a.shape[0], nx=a.shape[1], du=q["Defocus U"].mean(),
                         dv=q["Defocus V"].mean(), ang=q["Defocus Angle"].iloc[0], split="train", x0=x0, x1=x1, y0=y0, y1=y1))
        if len(corr) < 5:
            corr.append(thon_corr(a, apix, rows[-1]["du"], meta["kv"], meta["cs_mm"]))
    m = pd.DataFrame(rows)
    m.to_csv(f"{d}/mics.csv", index=False)
    tr = sel[sel.stem.isin(have)]
    ex = exc[exc.stem.isin(have)]
    H = float(m.ny.iloc[0]) * apix            # y from the other end than the .mrc rows (export_sets.cryoppp)
    pd.DataFrame(dict(stem=tr.stem, x_a=tr["X-Coordinate"] * apix - scale * tr["Origin X (Ang)"], y_a=H - (tr["Y-Coordinate"] * apix - scale * tr["Origin Y (Ang)"]))).to_csv(f"{d}/truth.csv", index=False)
    pd.DataFrame(dict(stem=ex.stem, x_a=ex["X-Coordinate"] * apix - scale * ex["Origin X (Ang)"], y_a=H - (ex["Y-Coordinate"] * apix - scale * ex["Origin Y (Ang)"]))).to_csv(f"{d}/excluded.csv", index=False)
    s = pb.BenchSet(f"cryoppp_{i}")
    for st in s.stems():
        s.load(st, "cpu")
    meta["thon_corr"] = round(float(np.median(corr)), 3)
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
    shutil.rmtree(work)
    print(i, "micrographs", len(m), "truth", len(tr), "excluded", len(ex), "apix", apix, "d", meta["diameter_a"], "thon", meta["thon_corr"], flush=True)


if __name__ == "__main__":
    import argparse
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+", help="EMPIAR ids of CryoPPP entries")
    ap.add_argument("--diameter", type=float, default=0.0)
    ap.add_argument("--apix", type=float, default=0.0)
    a = ap.parse_args()
    for i in a.ids:
        try:
            one(i, a.diameter, a.apix)
        except Exception as e:
            print(i, "FAILED", repr(e), flush=True)
    print("fetch finished", flush=True)
