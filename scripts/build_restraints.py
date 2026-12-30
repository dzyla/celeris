# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Build the restraint library of celeris/restraints.py (celeris/restraint_data/) from its licensed sources.

    git clone https://github.com/phenix-project/geostd        (BSD-style LBNL)
    git clone https://github.com/rlabduke/reference_data      (CC-BY-4.0)
    python scripts/build_restraints.py --geostd geostd --reference reference_data

Writes, into celeris/restraint_data/ (no runtime dependency on either repository, nothing fetched at run time):

    monomers.json.gz   heavy-atom restraints per monomer (bonds, angles, torsions, chiral centres, planes) + the bond
                       length of each hydrogen, for geostd's ligands, sugars, nucleotides and modified residues; Top8000
                       rotamer central values (the amino acids, links and modifications: see below)
    top8000.npz        Ramachandran and rotamer percentile grids, log-quantised to 16 bits
    SOURCES.json       each source's commit, licence and attribution
    LICENSE.geostd.txt, LICENSE.reference_data.txt

Only these public repositories are read: never the Phenix install's chem_data. The standard amino acids, MSE, SEP,
PSU, the RNA nucleotides A / C / G / U, 2MG, AMP, ADP, BCL, the link blocks and the modifications are NOT taken from
geostd (its copies of the amino acids, MSE, PSU and the blocks derive from the CCP4 Monomer Library, LGPL-3.0; the
others carry no source note): they are Celeris's own, measured from PDB entries by scripts/make_monomer_restraints.py, and this
script keeps them from the existing monomers.json.gz (run make_monomer_restraints.py write --write after a fresh build).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shlex
import subprocess
import sys

import numpy as np

AMINO = ("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
         "MSE SEC SEP TPO PTR HYP CSO MLY CME KCX PCA ALY CSD CSX LLP M3L MLZ FME OCS HIC TYS NEP CGU SCY CAS MHS AGM "
         "DAL DLE DVA DPR DPN DSN DTH DAR DLY DGL DGN DAS DSG DHI DTR DTY DIL DCY DAB ABA AIB NLE ORN").split()
TERMINAL = "ACE NH2 NME FOR".split()
NUCLEIC = ("A C G U DA DC DG DT DU I DI N PSU 5MC 5MU 7MG 1MA 2MG M2G OMC OMG OMU H2U 4SU 6MZ 1MG 5BU BRU "
           "A2M MA6 T6A 2MA YG QUO").split()
SUGARS = ("NAG NDG MAN BMA FUC FUL GAL GLA GLC BGC SIA SLB XYL XYS XYP A2G NGA BDP GCU IDS IDR RAM RHA ARA AHR GL0 "
          "FRU GCS LAT MAL TRE SUC").split()
LIGANDS = ("ATP ADP AMP ANP ACP AGS GTP GDP GMP GNP GSP GCP CTP CDP CMP UTP UDP UMP TTP TDP DTP DGT DCP "
           "NAD NAI NAP NDP FAD FMN SAH SAM HEM HEC CLA BCL COA ACO PLP TPP BTN B12 GSH "
           "CLR Y01 CHD POV PEE PCW PC1 LHG LMT LMN PLM OLA OLC MYR STE PSC PTY CDL PGV PLC DGA BOG "
           "GOL EDO PEG PGE PG4 P6G MPD DMS TRS MES EPE ACT FMT CIT BME DTT IMD SO4 PO4 NO3 "
           "GLU ASP ALA").split()
# Top8000's grid files for each residue (validation)
RAMA = {"general": "rama8000-general-noGPIVpreP", "gly": "rama8000-gly-sym", "ileval": "rama8000-ileval-nopreP",
        "prepro": "rama8000-prepro-noGP", "transpro": "rama8000-transpro", "cispro": "rama8000-cispro"}
RAMA_SMOOTH = {"ala": "ala.rama.combined", "gly": "gly.rama.combined", "prepro": "prepro.rama.combined", "pro": "pro.rama.combined"}
ROTA = {"ARG": "arg", "ASN": "asn", "ASP": "asp", "CYS": "cys", "GLN": "gln", "GLU": "glu", "HIS": "his", "ILE": "ile",
        "LEU": "leu", "LYS": "lys", "MET": "met", "PHE": "phetyr", "TYR": "phetyr", "SER": "ser", "THR": "thr",
        "TRP": "trp", "VAL": "val", "PRO": "pro"}


def tokens(text: str):
    """mmCIF tokens: quoted strings, ;text fields, comments out."""
    out, in_text = [], False
    for ln in text.splitlines():
        if in_text:
            if ln.startswith(";"):
                in_text = False
            continue
        if ln.startswith(";"):
            in_text = True
            out.append("?")
            continue
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        for m in re.finditer(r"'(?:[^']|'(?=\S))*'|\"(?:[^\"]|\"(?=\S))*\"|\S+", s):
            t = m.group(0)
            if t.startswith("#"):
                break
            out.append(t[1:-1] if t[0] in "'\"" and len(t) > 1 else t)
    return out


def blocks(text: str) -> dict:
    """{data block name: {loop category: [row dict]}}."""
    toks = tokens(text)
    res, name, i = {}, None, 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("data_"):
            name = t[5:]
            res[name] = {}
            i += 1
        elif t == "loop_":
            i += 1
            cols = []
            while i < len(toks) and toks[i].startswith("_"):
                cols.append(toks[i])
                i += 1
            vals = []
            while i < len(toks) and not toks[i].startswith("_") and toks[i] != "loop_" and not toks[i].startswith("data_"):
                vals.append(toks[i])
                i += 1
            if cols:
                cat = cols[0].split(".")[0]
                names = [c.split(".")[1] for c in cols]
                res.setdefault(name, {})[cat] = [dict(zip(names, vals[k:k + len(names)])) for k in
                                                 range(0, len(vals) - len(names) + 1, len(names))]
        else:
            i += 1
    return res


def fl(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def monomer(path: str, code: str) -> dict | None:
    """One monomer as compact lists: heavy atoms only, except each hydrogen's parent and bond length (the riding model)."""
    b = blocks(open(path, errors="replace").read())
    lst = b.get("comp_list", {}).get("_chem_comp") or [{}]
    comp = b.get(f"comp_{code}") or next((v for k, v in b.items() if k.startswith("comp_") and k != "comp_list"), None)
    if not comp or "_chem_comp_atom" not in comp:
        return None
    el = {a["atom_id"]: a["type_symbol"].upper() for a in comp["_chem_comp_atom"]}
    et = {a["atom_id"]: a.get("type_energy", "") for a in comp["_chem_comp_atom"]}
    heavy = [a for a in el if el[a] not in ("H", "D")]
    ix = {a: i for i, a in enumerate(heavy)}
    bonds, hyd = [], {}
    for r in comp.get("_chem_comp_bond", []):
        a, c = r["atom_id_1"], r["atom_id_2"]
        d, s = fl(r.get("value_dist")), fl(r.get("value_dist_esd"), 0.02)
        if a in ix and c in ix:
            bonds.append([ix[a], ix[c], d, s])
        elif a in ix and c in el:
            hyd.setdefault(a, []).append([c, d])
        elif c in ix and a in el:
            hyd.setdefault(c, []).append([a, d])
    angles = [[ix[r["atom_id_1"]], ix[r["atom_id_2"]], ix[r["atom_id_3"]], fl(r.get("value_angle")), fl(r.get("value_angle_esd"), 3.0)]
              for r in comp.get("_chem_comp_angle", []) if all(r[k] in ix for k in ("atom_id_1", "atom_id_2", "atom_id_3"))]
    tors = []
    for r in comp.get("_chem_comp_tor", []):
        q = [r["atom_id_1"], r["atom_id_2"], r["atom_id_3"], r["atom_id_4"]]
        if not all(x in ix for x in q):
            continue
        s, p = fl(r.get("value_angle_esd"), 0.0), int(fl(r.get("period"), 0))
        if s <= 0 or p >= 72:                # CONST_ rows: rigid in planes already; period 72: "no restraint"
            continue
        tors.append([ix[q[0]], ix[q[1]], ix[q[2]], ix[q[3]], fl(r.get("value_angle")), s, p, r.get("id", "")])
    chir = []
    for r in comp.get("_chem_comp_chir", []):
        q = [r["atom_id_centre"], r["atom_id_1"], r["atom_id_2"], r["atom_id_3"]]
        if all(x in ix for x in q):
            sg = r.get("volume_sign", "")[:3].lower()
            chir.append([ix[q[0]], ix[q[1]], ix[q[2]], ix[q[3]], 1 if sg == "pos" else -1 if sg == "neg" else 0])
    planes = {}
    for r in comp.get("_chem_comp_plane_atom", []):
        if r["atom_id"] in ix:
            p = planes.setdefault(r["plane_id"], [[], fl(r.get("dist_esd"), 0.02)])
            p[0].append(ix[r["atom_id"]])
    planes = [p for p in planes.values() if len(p[0]) >= 4]
    return dict(group=lst[0].get("group", ""), atoms=heavy, el=[el[a] for a in heavy], et=[et[a] for a in heavy],
                bonds=bonds, angles=angles, tors=tors, chir=chir, planes=planes,
                h={a: v for a, v in hyd.items()})


def read_grid(path: str):
    """A Top8000 .data table: (lower, upper, bins per dimension), values as an array."""
    lo, hi, nb, rows = [], [], [], []
    for ln in open(path):
        if ln.startswith("#"):
            m = re.match(r"#\s+x\d+:\s+(\S+)\s+(\S+)\s+(\d+)\s+(\S+)", ln)
            if m:
                lo.append(float(m.group(1)))
                hi.append(float(m.group(2)))
                nb.append(int(m.group(3)))
            continue
        if ln.strip():
            rows.append(ln.split())
    a = np.asarray(rows, float)
    grid = np.zeros(nb, np.float64)
    lo_a, hi_a, nb_a = np.array(lo), np.array(hi), np.array(nb)
    step = (hi_a - lo_a) / nb_a
    idx = np.floor((a[:, :-1] - lo_a) / step + 1e-6).astype(int) % nb_a
    grid[tuple(idx.T)] = a[:, -1]
    return lo, hi, grid


RAMA_BITS = 16       # 8 bits (254 steps over 7 decades: 6.6 % a step) put 28 - 42 cells of a Ramachandran class on the
                     # other side of its outlier contour (1IGT: 46 outliers, MolProbity 48); 16 bits: 0.025 % a step
ROTA_BITS = 16       # the rotamer grids too: at 8 bits 617 of 3.6 M cells sat on the other side of the 0.3 % contour and
                     # 14 of 15,919 residues took another label than phenix.rotalyze 1.21.2 (16 bits: 5, all from the
                     # table version); the library is 3.8 MB (tests/test_restraints.py allows 4.0)


def quant(v: np.ndarray, bits: int = 8) -> np.ndarray:
    """`bits` (8 or 16) per value: 0 = zero, else log10(v) over -7 .. 0 in 2^bits - 2 steps (restraints.grids decodes
    by the array's type)."""
    top = 2 ** bits - 1
    q = np.zeros(v.shape, np.uint8 if bits == 8 else np.uint16)
    m = v > 0
    q[m] = np.clip(np.round((np.log10(np.clip(v[m], 1e-7, 1.0)) + 7) / 7 * (top - 1)) + 1, 1, top).astype(q.dtype)
    return q


def write_top8000(reference: str, out: str, rama_bits: int = RAMA_BITS, rota_bits: int = ROTA_BITS):
    """top8000.npz from reference_data's Top8000 grids."""
    arrays, meta = {}, {}
    t8 = os.path.join(reference, "Top8000")
    for k, f in RAMA.items():
        lo, hi, g = read_grid(os.path.join(t8, "Top8000_ramachandran_pct_contour_grids", f + ".data"))
        arrays[f"rama_{k}"] = quant(g, rama_bits)
        meta[f"rama_{k}"] = (lo, hi)
    for k, f in RAMA_SMOOTH.items():
        # value phi psi per line (no header), 2-degree cell centres; values are a log-like energy surface
        v = np.loadtxt(os.path.join(t8, "Top8000_ramachandran_pct_contour_grids", f + ".data"))
        g = np.zeros((180, 180), np.float32)
        g[((v[:, 1] + 180) // 2).astype(int) % 180, ((v[:, 2] + 180) // 2).astype(int) % 180] = v[:, 0]
        arrays[f"smooth_{k}"] = np.round(g * 50).clip(-32000, 32000).astype(np.int16)   # 0.02 steps
        meta[f"smooth_{k}"] = ([-180.0, -180.0], [180.0, 180.0])
    for f in sorted(set(ROTA.values())):
        lo, hi, g = read_grid(os.path.join(t8, "Top8000_rotamer_pct_contour_grids", f"rota8000-{f}.data"))
        arrays[f"rota_{f}"] = quant(g, rota_bits)
        meta[f"rota_{f}"] = (lo, hi)
    # (an .npz as numpy writes it, at deflate level 9 with fixed member dates: the same bytes from the same tables)
    import io
    import zipfile
    with zipfile.ZipFile(os.path.join(out, "top8000.npz"), "w") as z:
        for k, v in dict(meta=np.asarray(json.dumps(dict(meta, rota_map=ROTA))), **arrays).items():
            buf = io.BytesIO()
            np.save(buf, v, allow_pickle=False)
            z.writestr(zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0)), buf.getvalue(), zipfile.ZIP_DEFLATED, 9)


def commit(repo: str) -> dict:
    h = subprocess.run(["git", "-C", repo, "log", "-1", "--format=%H %cI"], capture_output=True, text=True).stdout.split()
    return dict(commit=h[0] if h else "unknown", date=h[1] if len(h) > 1 else "")


def file_of(geostd: str, code: str) -> str:
    return os.path.join(geostd, code[0].lower(), f"data_{code}.cif")


def central_values(ref: str) -> dict:
    """Top8000 rotamer central values: {residue: [name, frequency, [chi means], [chi esds]]}."""
    d = os.path.join(ref, "Top8000", "Top8000_rotamer_central_values")
    out = {}
    for f in sorted(os.listdir(d)):
        if not f.endswith(".csv"):
            continue
        rows = []
        with open(os.path.join(d, f)) as fh:
            for r in csv.DictReader(fh):
                chi = [k for k in r if re.fullmatch(r"chi\d_mean", k)]
                vals = [fl(r[k], None) for k in sorted(chi)]
                if any(v is None for v in vals):
                    continue
                rows.append([r["rotamer"], fl(r["frequency%"]) / 100.0, vals, [max(fl(r[k.replace("mean", "esd")], 10.0), 1.0) for k in sorted(chi)]])
        out[f[:-4]] = rows
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geostd", help="geostd checkout (not needed with --top8000-only)")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--top8000-only", action="store_true", help="write only top8000.npz from --reference")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "celeris", "restraint_data"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.top8000_only:
        return write_top8000(a.reference, a.out)
    if not a.geostd:
        ap.error("--geostd is required")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_monomer_restraints import OWN, check_library     # Celeris's own entries: never read from geostd
    old = os.path.join(a.out, "monomers.json.gz")
    kept, own_src = {}, {}
    if os.path.exists(old):
        with gzip.open(old, "rt") as f:
            kept = json.load(f)
    if os.path.exists(os.path.join(a.out, "SOURCES.json")):
        own_src = json.load(open(os.path.join(a.out, "SOURCES.json"))).get("celeris_monomers") or {}
    # the own entries are carried over only from a library make_monomer_restraints.py wrote (its SOURCES record names
    # them); anything else stops the build instead of shipping entries of unknown origin or none
    want = (set(OWN), set(own_src.get("links", ())), set(own_src.get("mods", ())))
    if not own_src or set(own_src.get("monomers", ())) != want[0] or not want[0] <= set(kept.get("monomers", {})) \
            or not want[1] or want[1] != set(kept.get("links", {})) \
            or want[2] != set(kept.get("mods", {})):
        raise SystemExit(f"{a.out} holds no complete set of Celeris's own entries: run scripts/make_monomer_restraints.py "
                         f"fetch / measure / write --write --out {a.out} first")
    check_library({c: kept["monomers"][c] for c in OWN}, kept["links"], kept["mods"])
    mons, missing = {}, []
    for code in dict.fromkeys(AMINO + TERMINAL + NUCLEIC + SUGARS + LIGANDS):
        if code in OWN:
            if code in kept.get("monomers", {}):
                mons[code] = kept["monomers"][code]
            continue
        p = file_of(a.geostd, code)
        m = monomer(p, code) if os.path.exists(p) else None
        if m is None:
            missing.append(code)
            continue
        mons[code] = m
    links, mods = kept["links"], kept["mods"]     # Celeris's own (make_monomer_restraints.py)
    lib = dict(monomers=mons, links=links, mods=mods, rotamers=central_values(a.reference))
    with gzip.GzipFile(os.path.join(a.out, "monomers.json.gz"), "wb", mtime=0) as f:
        f.write(json.dumps(lib, separators=(",", ":")).encode())
    write_top8000(a.reference, a.out)
    src = dict(
        geostd=dict(url="https://github.com/phenix-project/geostd", licence="BSD-style (LBNL), see LICENSE.geostd.txt",
                    attribution="geostd, The Regents of the University of California, through Lawrence Berkeley National Laboratory; "
                                "its entries used here are marked as made with eLBOW (DNA and many sugars 'Directly from eLBOW "
                                "using geometry from QM'); geostd's copies of CCP4 Monomer Library entries (the amino acids, MSE, "
                                "PSU), TRP, SEP, its entries without a source note (A, C, G, U, 2MG, AMP, ADP, BCL) and its "
                                "link / modification blocks are not used",
                    **commit(a.geostd)),
        reference_data=dict(url="https://github.com/rlabduke/reference_data", licence="CC-BY-4.0, see LICENSE.reference_data.txt",
                            attribution="Top8000 rotamer and Ramachandran tables, Richardson Laboratory, Duke University; Williams et al. "
                                        "2018 (MolProbity), Hintze et al. 2016. Changes: percentile values log-quantised to 16 bits, arrays reshaped",
                            **commit(a.reference)),
        command=" ".join(shlex.quote(x) for x in ["python", "scripts/build_restraints.py", "--geostd", "geostd", "--reference", "reference_data"]),
        monomers=sorted(c for c in mons if c not in OWN), missing_from_geostd=missing)
    sp = os.path.join(a.out, "SOURCES.json")
    if os.path.exists(sp):                              # entries other builders wrote (scripts/build_cablam.py) stay
        with open(sp) as f:
            src = {**{k: v for k, v in json.load(f).items() if k not in src}, **src}
    with open(sp, "w") as f:
        json.dump(src, f, indent=1)
    with open(os.path.join(a.geostd, "LICENSE.txt")) as fi, open(os.path.join(a.out, "LICENSE.geostd.txt"), "w") as fo:
        fo.write(fi.read())
    with open(os.path.join(a.reference, "LICENSE")) as fi, open(os.path.join(a.out, "LICENSE.reference_data.txt"), "w") as fo:
        fo.write(fi.read())
    sizes = {f: os.path.getsize(os.path.join(a.out, f)) // 1024 for f in os.listdir(a.out)}
    print(f"{len(mons)} monomers, {len(links)} links, {len(mods)} mods (Celeris's own kept); missing {missing}; sizes KB {sizes}")


if __name__ == "__main__":
    sys.exit(main())
