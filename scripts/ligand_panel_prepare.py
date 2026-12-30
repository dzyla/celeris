# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Pocket cases of the LigandRestraints panel (scripts/ligand_panel_select.py): for each chosen entry the deposited model
and its EMDB map are downloaded (public: RCSB, EMDB), the ligand's copy with all its atoms and occupancy of 0.5 or more (the one with most residues about it) is
picked, and a pocket case is cut: every residue with an atom within --pocket-a of the ligand (whole residues, other
ligands, waters and ions dropped) and the map in a cube about them (--margin-a beyond the atoms). Written to
DIR/cases/<case>/: pocket.cif, map.mrc (the cube, its origin in the header), ligand.cif (the CCD entry), case.json (the
ligand's chain / number / atom names, the map's resolution from the EMDB header, the map's size). The full downloads are
deleted after the cut (--keep to keep them).

    python scripts/ligand_panel_prepare.py --panel DIR/panel/panel.json --out DIR/cases [--only LR01,LR02] [--pocket-a 12]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

PDB_URL = "https://files.rcsb.org/download/{id}.cif"
CCD_URL = "https://files.rcsb.org/ligands/download/{id}.cif"
EMDB_MAP = "https://files.wwpdb.org/pub/emdb/structures/EMD-{n}/map/emd_{n}.map.gz"
EMDB_XML = "https://files.wwpdb.org/pub/emdb/structures/EMD-{n}/header/emd-{n}.xml"
MAX_MAP_MB = 700


def fetch(url: str, path: str, max_mb: int = 0, tries: int = 4):
    for k in range(tries):
        try:
            return _fetch(url, path, max_mb)
        except ValueError as e:
            if "incomplete" not in str(e) or k == tries - 1:
                raise
        except OSError:
            if k == tries - 1:
                raise


def _fetch(url: str, path: str, max_mb: int = 0):
    if os.path.exists(path):
        return path
    req = urllib.request.Request(url, headers={"User-Agent": "celeris-eval/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(path + ".part", "wb") as f:
        size = int(r.headers.get("Content-Length") or 0)
        if max_mb and size > max_mb * 1e6:
            raise ValueError(f"{url}: {size / 1e6:.0f} MB")
        shutil.copyfileobj(r, f, 1 << 20)
    if size and os.path.getsize(path + ".part") != size:         # (a download the server cut short)
        os.remove(path + ".part")
        raise ValueError(f"{url}: incomplete download")
    os.replace(path + ".part", path)
    return path


def stereo_smiles(code: str):
    """The component's isomeric SMILES (RCSB's SMILES_stereo descriptor), else None."""
    q = {"query": "query($id:String!){ chem_comp(comp_id:$id){ rcsb_chem_comp_descriptor{ SMILES SMILES_stereo } } }",
         "variables": {"id": code}}
    req = urllib.request.Request("https://data.rcsb.org/graphql", data=json.dumps(q).encode(),
                                 headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=60))["data"]["chem_comp"]["rcsb_chem_comp_descriptor"]
    return d.get("SMILES_stereo") or d.get("SMILES")


def emdb_resolution(xml_path: str):
    t = open(xml_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"<resolution[^>]*>\s*([0-9.]+)\s*</resolution>", t)
    return float(m.group(1)) if m else None


def cut_map(src: str, centre_a, half_a: float, out: str):
    """The cube of side 2 half_a (voxels, whole) about centre_a (A) of an EMDB map (any axis order, cubic voxels); (apix,
    origin, shape)."""
    import mrcfile
    with mrcfile.open(src, permissive=True) as f:
        h = f.header
        vs = np.array([f.voxel_size.x, f.voxel_size.y, f.voxel_size.z], float)
        if abs(vs[0] - vs[1]) > 1e-3 or abs(vs[0] - vs[2]) > 1e-3:
            raise ValueError("anisotropic voxels")
        apix = float(vs[0])
        o = np.array([float(h.origin.x), float(h.origin.y), float(h.origin.z)])
        if not np.any(o):                                # (the starts are in the file's axis order: columns, rows, sections)
            st = {int(h.mapc): float(h.nxstart), int(h.mapr): float(h.nystart), int(h.maps): float(h.nzstart)}
            o = np.array([st[1], st[2], st[3]]) * apix
        order = (int(h.maps), int(h.mapr), int(h.mapc))        # array axis 0, 1, 2 hold these grid axes
        data = np.transpose(f.data, [order.index(3), order.index(2), order.index(1)])    # (z, y, x)
        n = int(round(2 * half_a / apix))
        shape = np.array([data.shape[2], data.shape[1], data.shape[0]])
        if np.any(shape < n):
            raise ValueError("the map is smaller than the pocket cube")
        c = np.round((np.asarray(centre_a) - o) / apix).astype(int)       # voxel of the centre (x, y, z)
        lo = np.clip(c - n // 2, 0, shape - n)
        cube = np.array(data[lo[2]:lo[2] + n, lo[1]:lo[1] + n, lo[0]:lo[0] + n], np.float32)
    org = o + lo * apix
    with mrcfile.new(out, overwrite=True) as m:
        m.set_data(cube)
        m.voxel_size = apix
        m.header.origin.x, m.header.origin.y, m.header.origin.z = (float(x) for x in org)
    return apix, org, cube.shape


def prepare(x: dict, root: str, pocket_a: float, margin_a: float, keep: bool, log=print) -> dict:
    from celeris import ligandreport as lrep
    from celeris import modelval as mv
    from celeris import modelgeom as mg
    case = os.path.join(root, x["case"])
    os.makedirs(case, exist_ok=True)
    dl = os.path.join(root, "_downloads")
    os.makedirs(dl, exist_ok=True)
    n = x["emdb"].split("-")[1]
    cif = fetch(PDB_URL.format(id=x["pdb"]), os.path.join(dl, f"{x['pdb']}.cif"))
    xml = fetch(EMDB_XML.format(n=n), os.path.join(dl, f"emd-{n}.xml"))
    res = emdb_resolution(xml) or x.get("resolution")
    ccd = fetch(CCD_URL.format(id=x["code"]), os.path.join(case, "ligand.cif"))
    m = lrep.one_conformer(mv.read_model(cif))
    ligs = [l for l in lrep.find_ligands(m, x["code"], include_common=True, max_ligands=1000) if l["name"] == x["code"]]
    if not ligs:
        raise ValueError("no ligand residue")
    el = np.char.upper(np.asarray(m.element).astype(str))
    ligs = [l for l in ligs if len(l["atoms"]) == int(x["heavy"]) and float(np.min(m.occ[l["atoms"]])) >= 0.5]
    if not ligs:
        raise ValueError("no ligand copy with all its atoms and occupancy of 0.5 or more")
    best = None
    for l in ligs:                                      # the copy with the most polymer residues about it (a bound one)
        pk = lrep.pocket_residues(m, l, pocket_a)
        if best is None or len(pk) > len(best[1]):
            best = (l, pk)
    lig, pk = best
    r = mg.residues(m)
    keep_atoms = np.zeros(len(m), bool)
    for k in pk:
        keep_atoms[int(r["start"][k]):int(r["end"][k])] = True
    keep_atoms[lig["all"]] = True
    keep_atoms &= ~np.isin(el, ("H", "D"))
    sub = mv.subset(m, keep_atoms)
    lig_mask = np.zeros(len(m), bool)
    lig_mask[lig["all"]] = True
    lig_mask = lig_mask[keep_atoms]
    heavy = ~np.isin(np.char.upper(np.asarray(sub.element).astype(str)), ("H", "D"))
    c = sub.xyz[lig_mask & heavy].mean(0)
    half = float(np.linalg.norm(sub.xyz[heavy] - c, axis=1).max()) + margin_a
    mv.write_cif(os.path.join(case, "pocket.cif"), sub)
    mp = fetch(EMDB_MAP.format(n=n), os.path.join(dl, f"emd_{n}.map.gz"), MAX_MAP_MB)
    raw = os.path.join(dl, f"emd_{n}.map")
    if not os.path.exists(raw):
        try:
            with gzip.open(mp, "rb") as a, open(raw + ".part", "wb") as b:
                shutil.copyfileobj(a, b, 1 << 20)
        except (EOFError, OSError):                      # (a download cut short: fetched again next time)
            os.remove(mp)
            raise
        os.replace(raw + ".part", raw)
    apix, org, shape = cut_map(raw, c, half, os.path.join(case, "map.mrc"))
    names = [str(sub.name[i]).strip() for i in np.flatnonzero(lig_mask)]
    info = dict(case=x["case"], cls=x["cls"], code=x["code"], smiles=stereo_smiles(x["code"]) or x["smiles"], ligand=lig["key"],
                chain=lig["chain"], num=lig["num"], ligand_atoms=names, resolution_a=res, apix=apix,
                origin_a=[float(v) for v in org], box=list(shape), pocket_residues=int(len(pk)),
                atoms=int(len(sub)), copies=len(ligs))
    with open(os.path.join(case, "case.json"), "w") as f:
        json.dump(info, f, indent=1)
    if not keep:
        for p in (cif, raw, mp, xml):
            if os.path.exists(p):
                os.remove(p)
    log(f"{x['case']}: {lig['key']} {len(names)} atoms, {info['pocket_residues']} pocket residues, map {shape[0]}^3 at {apix:.3f} A, res {res}")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--pocket-a", type=float, default=12.0)
    ap.add_argument("--margin-a", type=float, default=6.0)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--fix-smiles", action="store_true", help="only: set the isomeric SMILES in the prepared cases' case.json")
    a = ap.parse_args()
    if a.fix_smiles:
        for c in sorted(os.listdir(a.out)):
            f = os.path.join(a.out, c, "case.json")
            if os.path.exists(f):
                info = json.load(open(f))
                info["smiles"] = stereo_smiles(info["code"]) or info["smiles"]
                json.dump(info, open(f, "w"), indent=1)
        return
    panel = json.load(open(a.panel))
    only = set(s for s in a.only.split(",") if s)
    done, failed = 0, []
    for x in panel:
        if only and x["case"] not in only:
            continue
        if os.path.exists(os.path.join(a.out, x["case"], "case.json")):
            done += 1
            continue
        try:
            prepare(x, a.out, a.pocket_a, a.margin_a, a.keep)
            done += 1
        except Exception as e:                           # noqa: BLE001 - a failed case is counted, not hidden
            failed.append((x["case"], str(e)[:100]))
            print(f"{x['case']}: FAILED {e}")
    json.dump(failed, open(os.path.join(a.out, "prepare_failed.json"), "w"))
    print(done, "prepared,", len(failed), "failed")


if __name__ == "__main__":
    main()
