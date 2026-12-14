# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibration of Find unexplained density (celeris/unexplained.py) on deposited EMDB half maps and PDB models: pieces
of the model are deleted and must come back as the first-ranked reproducible blobs; the unmodified model gives the
false-blob count.

    python scripts/unexplained_eval.py --half1 emd_X_half_map_1.map --half2 emd_X_half_map_2.map --model X.cif \
        --resolution 3.1 --out out/X --delete ligand=A:PTQ:1101 --delete helix=A:100-118 --delete domain=A:220-333 \
        [--lowpass 4.0] [--mask mask.mrc] [settings key=value ...]

Per run, two analyses: "deposited" (the model as deposited) and "deleted" (every --delete piece removed at once, and
the waters within 3 A of them). A piece is found by a blob when at least a third of its heavy atoms lie in the blob's
voxels (or a neighbour voxel); its rank is the blob's rank among the reproducible counted blobs. --lowpass runs at that
resolution instead of the deposited one (the same half maps, low-passed by the analysis). Writes <out>/eval.json and
a table line per piece.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def select(m, spec: str) -> np.ndarray:
    """Atoms of chain:start-end (residue numbers) or chain:name:number."""
    parts = spec.split(":")
    ch = m.chain.astype(str) == parts[0]
    num = np.array([int("".join(c for c in s if c.isdigit() or c == "-") or 0) for s in m.resseq.astype(str)])
    if len(parts) == 2 and "-" in parts[1].lstrip("-"):
        a, b = (int(x) for x in parts[1].split("-") if x)
        return ch & (num >= a) & (num <= b)
    if len(parts) == 3:
        return ch & (m.resname.astype(str) == parts[1]) & (num == int(parts[2]))
    raise ValueError(spec)


def piece_hits(r: dict, xyz: np.ndarray, origin, apix: float) -> dict:
    """{blob id: share of the piece's atoms in it (its voxel or a neighbour)}."""
    lab = r["labels"]
    n = lab.shape[0]
    v = np.round((xyz - np.asarray(origin)[None]) / apix).astype(int)
    v = v[((v >= 1) & (v < n - 1)).all(1)]
    out = {}
    for x, y, z in v:
        ids = set(int(t) for t in np.unique(lab[z - 1:z + 2, y - 1:y + 2, x - 1:x + 2])) - {0}
        for i in ids:
            out[i] = out.get(i, 0) + 1
    return {i: c / max(1, len(xyz)) for i, c in out.items()}


def null_run(a):
    """--null: half maps with no unexplained density and the data's own noise (see the option's help)."""
    import torch
    from celeris import modelval as mv
    from celeris import unexplained as ux
    from celeris.jobspec import coerce
    from celeris.ligandreport import cube_origin, one_conformer
    from celeris.modelfit import lowpass
    from celeris.voltools import _read
    vals = dict(x.split("=", 1) for x in a.set)
    s = ux.UnexplainedSettings(**coerce(ux.UnexplainedSettings, vals)) if vals else ux.UnexplainedSettings()
    os.makedirs(a.out, exist_ok=True)
    h1, apix = _read(a.half1)
    h2, _ = _read(a.half2)
    n = h1.shape[0]
    origin = cube_origin(a.half1, apix, n)
    env = _read(a.mask)[0] if a.mask else None
    lr = _read(a.localres)[0] if a.localres else None
    m = one_conformer(mv.read_model(a.model))
    res = a.lowpass or a.resolution
    dev = ux._dev()
    M = lowpass(mv.model_map(m, n, apix, origin, dev=dev), apix, res)
    W = mv.model_mask(m, n, apix, origin, 3.0, 3.0, dev=dev) > 0.5
    Y = lowpass(torch.as_tensor((h1 + h2) / 2, device=dev), apix, res)
    c = float(Y[W].std() / M[W].std())
    n1 = torch.as_tensor((h1 - h2) / np.sqrt(2.0), device=dev)
    F = torch.fft.rfftn(n1)
    g = torch.Generator(device="cpu").manual_seed(1)
    ph = torch.rand(F.shape, generator=g).to(dev) * 2 * np.pi
    n2 = torch.fft.irfftn(F.abs() * torch.exp(1j * ph), s=n1.shape)
    n2 = n2 * (n1.std() / n2.std())
    base = (c * M).cpu().numpy()
    a1, a2 = base + n1.cpu().numpy(), base + n2.cpu().numpy()
    del M, Y, W, n1, n2, F
    r = ux.analyse(None, a1, a2, m, apix, origin, res, lr, env, s)
    rep = [b for b in r["blobs"] if b["rank"] is not None]
    print(f"== null: {len(r['blobs'])} blobs, {len(rep)} reproducible and counted (all false); scale {c:.4g}", flush=True)
    for b in rep[:10]:
        print(f"   false: rank {b['rank']} {b['class']} {b['volume_a3']:.0f} A^3 {b['mass_kda']} kDa peak {b['peak_z']} "
              f"cv {b['cv_z1']},{b['cv_z2']} {', '.join(b['residues'][:3])}", flush=True)
    with open(os.path.join(a.out, "null.json"), "w") as f:
        json.dump(ux._jsonable(dict(blobs=len(r["blobs"]), reproducible=len(rep), stats=r["stats"],
                                    first=[{k: b[k] for k in ("rank", "class", "volume_a3", "mass_kda", "peak_z",
                                                              "cv_z1", "cv_z2")} for b in rep[:20]])), f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half1", required=True)
    ap.add_argument("--half2", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--resolution", type=float, required=True)
    ap.add_argument("--lowpass", type=float, default=0.0)
    ap.add_argument("--mask")
    ap.add_argument("--out", required=True)
    ap.add_argument("--delete", action="append", default=[])
    ap.add_argument("--skip-deposited", action="store_true")
    ap.add_argument("--null", action="store_true",
                    help="the false-blob rate with the data's own noise: half maps = the model's map (scaled to the "
                         "map's power in the model mask) + noise, half 1's noise (h1 - h2) / sqrt 2, half 2's the same "
                         "phase-randomised (its spectrum, independent); every reproducible blob is false")
    ap.add_argument("--localres")
    ap.add_argument("set", nargs="*")
    a = ap.parse_args()
    if a.null:
        return null_run(a)
    from celeris import modelval as mv
    from celeris import unexplained as ux
    from celeris.jobspec import coerce
    from celeris.ligandreport import cube_origin, one_conformer
    from celeris.voltools import _read
    vals = dict(x.split("=", 1) for x in a.set)
    s = ux.UnexplainedSettings(**coerce(ux.UnexplainedSettings, vals)) if vals else ux.UnexplainedSettings()
    os.makedirs(a.out, exist_ok=True)
    h1, apix = _read(a.half1)
    h2, _ = _read(a.half2)
    origin = cube_origin(a.half1, apix, h1.shape[0])
    env = _read(a.mask)[0] if a.mask else None
    m = one_conformer(mv.read_model(a.model))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    res = a.lowpass or a.resolution
    pieces = {}
    gone = np.zeros(len(m), bool)
    for d in a.delete:
        name, spec = d.split("=", 1)
        sel = select(m, spec)
        if not sel.any():
            raise SystemExit(f"{d}: no atoms")
        pieces[name] = dict(spec=spec, atoms=int(sel.sum()), xyz=m.xyz[sel],
                            mass_kda=round(float(sel.sum()) * 14.5 / 1000, 2))     # ~14.5 Da per heavy atom (+H)
        gone |= sel
    names = list(pieces)
    from scipy.spatial import cKDTree
    for i, a_ in enumerate(names):
        for b_ in names[i + 1:]:
            d_ = cKDTree(pieces[a_]["xyz"]).query(pieces[b_]["xyz"])[0].min()
            print(f"   {a_} - {b_}: {d_:.1f} A apart", flush=True)
    water = np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD"))
    if gone.any():
        from scipy.spatial import cKDTree
        t = cKDTree(m.xyz[gone])
        near = np.array([len(x) > 0 for x in t.query_ball_point(m.xyz, 3.0)])
        gone |= water & near
    out = dict(model=os.path.basename(a.model), resolution_a=res, pieces={k: {x: v for x, v in p.items() if x != "xyz"}
                                                                          for k, p in pieces.items()})
    runs = [("deleted", ~gone)] + ([] if a.skip_deposited else [("deposited", np.ones(len(m), bool))])
    for tag, keep in runs:
        r = ux.analyse(None, h1, h2, mv.subset(m, keep), apix, origin, res, None, env, s)
        rep = [b for b in r["blobs"] if b["rank"] is not None]
        found = {}
        claimed = set()
        if tag == "deleted":
            for name, p in pieces.items():
                hits = piece_hits(r, p["xyz"], origin, apix)
                best = None
                for b in r["blobs"]:
                    if hits.get(b["id"], 0) >= 1 / 3 or (best is None and hits.get(b["id"], 0) > 0):
                        if best is None or (b["rank"] or 1e9) < (best["rank"] or 1e9):
                            best = b
                if best is not None:
                    claimed.update(i for i, f in hits.items() if f > 0.05)
                found[name] = None if best is None else dict(
                    blob=best["id"], rank=best["rank"], cls=best["class"], reproducible=best["reproducible"],
                    share=round(hits.get(best["id"], 0), 2), volume_a3=best["volume_a3"], mass_kda=best["mass_kda"],
                    peak_z=best["peak_z"], cv=(best["cv_z1"], best["cv_z2"]),
                    covered=round(sum(f for i, f in hits.items() if any(b["id"] == i and b["rank"] for b in r["blobs"])), 2))
        false = [b for b in rep if b["id"] not in claimed]
        out[tag] = dict(stats=r["stats"], reproducible=len(rep), false=len(false), found=found,
                        false_blobs=[{k: b[k] for k in ("rank", "class", "volume_a3", "peak_z", "integrated_z", "cv_z1",
                                                        "cv_z2", "residues", "why")} for b in false[:25]],
                        by_class={c: sum(b["class"] == c for b in rep) for c in ux.CLASS_COLOURS},
                        all_blobs=len(r["blobs"]), not_reproducible=sum(b["reproducible"] is False for b in r["blobs"]))
        print(f"== {tag}: {len(rep)} reproducible counted blobs ({len(false)} not on a deleted piece), "
              f"{len(r['blobs'])} blobs in all; scale R^2 {r['stats']['scale_r2']}", flush=True)
        for name, f in found.items():
            print(f"   {name:10s} {pieces[name]['spec']:16s} {pieces[name]['atoms']:5d} atoms ~{pieces[name]['mass_kda']:6.1f} kDa -> "
                  + ("not found" if f is None else
                     f"rank {f['rank']} {f['cls']} share {f['share']} covered {f['covered']} {f['volume_a3']:.0f} A^3 "
                     f"{f['mass_kda']} kDa peak {f['peak_z']} cv {f['cv']}"), flush=True)
        for b in false[:8]:
            print(f"   false: rank {b['rank']} {b['class']} {b['volume_a3']:.0f} A^3 peak {b['peak_z']} int "
                  f"{b['integrated_z']:.0f} cv {b['cv_z1']},{b['cv_z2']} {', '.join(b['residues'][:3])}", flush=True)
        if tag == "deleted":
            ux.write_outputs(os.path.join(a.out), r, apix, origin, mv.subset(m, keep), a.half1, None, s)
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(ux._jsonable(out), f, indent=1)


if __name__ == "__main__":
    main()
