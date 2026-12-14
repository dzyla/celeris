# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel vs phenix.real_space_refine on EMDB map + PDB model pairs drawn at random (docs/model-refine-benchmark.md).

    python scripts/modelrefine_benchmark.py select --list L.json              # the fixed-seed draw (RCSB + EMDB APIs): writes the list
    python scripts/modelrefine_benchmark.py screen --list L.json --data DATA  # the <= 2 A ground-truth set: models screened for outliers
    python scripts/modelrefine_benchmark.py fetch  --list L.json --data DATA [ID ...]
    python scripts/modelrefine_benchmark.py prep   --list L.json --data DATA --out OUT [ID ...]
    python scripts/modelrefine_benchmark.py {ours,phenix,score} ...           # scripts/modelrefine_vs_phenix.py's, with the list's entries
    python scripts/modelrefine_benchmark.py residues --list L.json --data DATA --out OUT TAG/CASE ...   # per-residue tables
    python scripts/modelrefine_benchmark.py table --list L.json --out OUT     # the per-case table, medians and win counts per bin

Cases: <id>_dep, <id>_p1.0 (the full map), <id>_half1_dep (half map 1, half map 2 not used), and for the ground-truth set
<id>_lp_dep, <id>_lp_p1.0, <id>_lp_flip against the low-passed map. Phenix is only ever run, never read.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SEED = 20261102
BINS = {"1.8-2.5": (1.8, 2.5), "2.5-3.2": (2.5, 3.2), "3.2-4.0": (3.2, 4.0), "4.0-4.5": (4.0, 4.5001)}
PER_BIN, MIN_HALF_PER_BIN = 9, 7
ATOMS = (2000, 30000)
MAX_BOX = 400
GT_N, GT_MAX_RES, GT_MIN_OUTLIERS = 10, 2.0, 2
LOWPASS_A = 3.2
USED = ("6cvm", "6kfh", "8s4u", "5vy5", "5u6o", "3j5p", "5k12", "6vxx", "7ez0")     # tuning and held-out cases so far
USED_EMD = (7770, 9973, 19716, 8743, 8511, 5778, 8194, 21452, 31385)


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def _get(url):
    return json.load(urllib.request.urlopen(url, timeout=60))


def search_ids(lo, hi):
    """Every single-particle EM entry in the resolution and atom ranges, sorted (the order the seed permutes)."""
    term = lambda attr, op, val: dict(type="terminal", service="text", parameters=dict(attribute=attr, operator=op, value=val))    # noqa: E731
    rng = lambda attr, a, b: dict(type="terminal", service="text", parameters=dict(attribute=attr, operator="range",    # noqa: E731
                                  value=dict(**{"from": a, "to": b, "include_lower": True, "include_upper": False})))
    q = dict(query=dict(type="group", logical_operator="and", nodes=[
        term("exptl.method", "exact_match", "ELECTRON MICROSCOPY"),
        term("em_experiment.reconstruction_method", "exact_match", "SINGLE PARTICLE"),
        rng("rcsb_entry_info.resolution_combined", lo, hi),
        rng("rcsb_entry_info.deposited_atom_count", ATOMS[0], ATOMS[1] + 1)]),
        return_type="entry", request_options=dict(return_all_hits=True))
    r = _post("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return sorted(x["identifier"].lower() for x in r["result_set"])


GQL = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id struct{title}
 rcsb_entry_container_identifiers{emdb_ids}
 rcsb_entry_info{deposited_atom_count deposited_polymer_monomer_count deposited_model_count resolution_combined
  polymer_entity_count_nucleic_acid branched_entity_count nonpolymer_entity_count}}}"""


def rcsb_meta(ids):
    r = _post("https://data.rcsb.org/graphql", dict(query=GQL, variables=dict(ids=[i.upper() for i in ids])))
    return {e["rcsb_id"].lower(): e for e in r["data"]["entries"]}


def emdb_meta(emd):
    d = _get(f"https://www.ebi.ac.uk/emdb/api/entry/EMD-{emd:04d}")
    dims = d["map"]["dimensions"]
    hl = d.get("interpretation", {}).get("half_map_list") or {}
    files = [h.get("file") for h in hl.get("half_map", [])]
    return dict(box=[int(dims["col"]), int(dims["row"]), int(dims["sec"])], apix=float(d["map"]["pixel_spacing"]["x"]["valueOf_"]),
                half_files=[f for f in files if f])


def qualify(pid, e, seen_emd):
    """Why an entry cannot be used (None: it can); the map's facts."""
    ei = e["rcsb_entry_info"]
    ids = (e["rcsb_entry_container_identifiers"] or {}).get("emdb_ids") or []
    if pid in USED:
        return "used before", None
    if len(ids) != 1:
        return f"{len(ids)} EMDB maps linked", None
    emd = int(ids[0].split("-")[1])
    if emd in USED_EMD or emd in seen_emd:
        return "map used before", None
    if (ei.get("deposited_model_count") or 1) != 1:
        return "several models", None
    if ei["deposited_atom_count"] / max(1, ei.get("deposited_polymer_monomer_count") or 1) < 5:
        return "under 5 atoms per residue (trace only)", None
    try:
        m = emdb_meta(emd)
    except Exception as ex:
        return f"EMDB record unreadable: {ex}", None
    if max(m["box"]) > MAX_BOX:
        return f"box {max(m['box'])} > {MAX_BOX}", None
    res = (ei.get("resolution_combined") or [None])[0]
    return None, dict(pdb=pid, emd=emd, res=res, atoms=ei["deposited_atom_count"], residues=ei.get("deposited_polymer_monomer_count"),
                      box=m["box"], apix=m["apix"], halves=len(m["half_files"]) >= 2, half_files=m["half_files"][:2], title=e["struct"]["title"],
                      na=ei.get("polymer_entity_count_nucleic_acid") or 0, glycan=ei.get("branched_entity_count") or 0,
                      ligand=ei.get("nonpolymer_entity_count") or 0)


def select(a):
    """The rule (docs/model-refine-benchmark.md): each bin's ids sorted, permuted by default_rng(SEED + bin index), taken in that order."""
    rows, skipped, counts = [], [], {}
    seen = set()
    for k, (name, (lo, hi)) in enumerate(BINS.items()):
        ids = search_ids(lo, hi)
        counts[name] = len(ids)
        order = np.random.default_rng(SEED + k).permutation(len(ids))
        n, nh, nn = 0, 0, 0
        for c0 in range(0, len(order), 40):
            if n >= PER_BIN:
                break
            chunk = [ids[i] for i in order[c0:c0 + 40]]
            meta = rcsb_meta(chunk)
            for pid in chunk:
                if n >= PER_BIN:
                    break
                why, row = qualify(pid, meta[pid], seen)
                if row is None:
                    skipped.append(dict(pdb=pid, bin=name, why=why))
                    continue
                if not row["halves"] and nn >= PER_BIN - MIN_HALF_PER_BIN:
                    skipped.append(dict(pdb=pid, bin=name, why="no half maps; the bin's places without them are taken"))
                    continue
                seen.add(row["emd"])
                row["bin"] = name
                rows.append(row)
                n += 1
                nh += row["halves"]
                nn += not row["halves"]
                print(name, pid, row["emd"], row["res"], row["atoms"], row["box"], "halves" if row["halves"] else "no halves", row["title"][:60], flush=True)
    # the ground-truth candidates: <= GT_MAX_RES A, not in the benchmark; `screen` takes the first GT_N with outliers
    ids = search_ids(0.5, GT_MAX_RES + 0.0001)
    order = np.random.default_rng(SEED + 100).permutation(len(ids))
    gt = []
    bench = {r["pdb"] for r in rows}
    for c0 in range(0, min(len(order), 400), 40):
        chunk = [ids[i] for i in order[c0:c0 + 40]]
        meta = rcsb_meta(chunk)
        for pid in chunk:
            if pid in bench:
                continue
            why, row = qualify(pid, meta[pid], seen)
            if row is not None:
                row["bin"] = "gt"
                gt.append(row)
                seen.add(row["emd"])
    with open(a.list, "w") as f:
        json.dump(dict(seed=SEED, date=time.strftime("%Y-%m-%d"), counts=counts, gt_pool=len(ids), entries=rows, skipped=skipped, gt_candidates=gt, gt=[]), f, indent=0)
    print(len(rows), "entries,", len(gt), "ground-truth candidates")


def load_list(a):
    return json.load(open(a.list))


def all_entries(L):
    return L["entries"] + L.get("gt", [])


def install(L):
    """The list's entries as modelrefine_vs_phenix's ENTRIES: every atom but hydrogens (read_model keeps one conformer)."""
    import modelrefine_vs_phenix as vp
    for e in all_entries(L):
        vp.ENTRIES[e["pdb"]] = (e["pdb"], e["emd"], e["res"], "", "all")
        vp.ENTRIES[e["pdb"] + "_lp"] = (e["pdb"], e["emd"] + LP_EMD, LOWPASS_A, "", "all")
    return vp


LP_EMD = 10000000     # the low-passed map's file is emd_<emd + this>.map


def _download(url, path):
    if os.path.exists(path) and os.path.getsize(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        if url.endswith(".gz"):
            with gzip.GzipFile(fileobj=r) as g:
                shutil.copyfileobj(g, f, 1 << 22)
        else:
            shutil.copyfileobj(r, f, 1 << 22)
    os.replace(tmp, path)


def fetch(a):
    L = load_list(a)
    for e in all_entries(L):
        if a.cases and e["pdb"] not in a.cases:
            continue
        emd = e["emd"]
        base = f"https://files.rcsb.org/pub/emdb/structures/EMD-{emd:04d}"
        try:
            _download(f"https://files.rcsb.org/download/{e['pdb']}.cif", f"{a.data}/{e['pdb']}.cif")
            _download(f"{base}/map/emd_{emd:04d}.map.gz", f"{a.data}/emd_{emd}.map")
            if e.get("halves"):
                for i, hf in enumerate(e["half_files"][:2]):
                    _download(f"{base}/other/{hf}", f"{a.data}/emd_{emd}_half_map_{i + 1}.map")
            print(e["pdb"], emd, "ok", flush=True)
        except Exception as ex:
            print(e["pdb"], emd, "FAILED", repr(ex), flush=True)


# ------------------------------------------------------------------------------------------------- ground-truth screening
def screen(a):
    """Models only: the first GT_N candidates (in the seed's order) with >= GT_MIN_OUTLIERS rotamer outliers by the Top8000 table."""
    from celeris import modelval as mv
    from celeris import restraints as rs
    import torch
    L = load_list(a)
    gt, log = [], []
    dev = torch.device("cpu")
    for e in L["gt_candidates"]:
        if len(gt) >= GT_N:
            break
        p = f"{a.data}/{e['pdb']}.cif"
        try:
            _download(f"https://files.rcsb.org/download/{e['pdb']}.cif", p)
            m = mv.read_model(p)
            m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
            T = rs.build(m)
            tt = rs.Tensors(T, dev)
            vals = rs.rotamer_values(tt, torch.as_tensor(T.x0))
            v = torch.cat([q[1] for q in vals.values()]) if vals else torch.zeros(0)
            n = int((v < rs.ROT_OUTLIER).sum())
        except Exception as ex:
            log.append(dict(pdb=e["pdb"], why=f"could not be read: {ex!r}"))
            print(e["pdb"], "unreadable", repr(ex), flush=True)
            continue
        print(e["pdb"], e["res"], e["atoms"], "rotamer outliers", n, flush=True)
        if n < GT_MIN_OUTLIERS:
            log.append(dict(pdb=e["pdb"], why=f"{n} rotamer outliers"))
            continue
        e = dict(e, rot_outliers=n)
        gt.append(e)
    L["gt"], L["gt_skipped"] = gt, log
    with open(a.list, "w") as f:
        json.dump(L, f, indent=0)
    print(len(gt), "ground-truth entries:", [g["pdb"] for g in gt])


# ------------------------------------------------------------------------------------------------- starts and maps
def lowpass_file(src: str, dst: str, res: float, ap: float):
    """src's array low-passed (cosine edge over the last 0.2 A) under its own header: same frame for both programs."""
    import struct
    with open(src, "rb") as f:
        raw = f.read()
    nc, nr, ns, mode = struct.unpack("<4i", raw[:16])
    nsym = struct.unpack("<i", raw[92:96])[0]
    off = 1024 + nsym
    dt = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16}[mode]
    a = np.frombuffer(raw, dt, nc * nr * ns, off).reshape(ns, nr, nc).astype(np.float32)
    F = np.fft.rfftn(a)
    kz, ky = np.fft.fftfreq(ns, ap)[:, None, None], np.fft.fftfreq(nr, ap)[None, :, None]
    kx = np.fft.rfftfreq(nc, ap)[None, None, :]
    k = np.sqrt(kz * kz + ky * ky + kx * kx)
    k1, k0 = 1 / (res + 0.2), 1 / res
    w = np.clip((k0 - k) / (k0 - k1), 0, 1)
    F *= 0.5 - 0.5 * np.cos(np.pi * w)
    b = np.fft.irfftn(F, a.shape).astype(np.float32)
    h = bytearray(raw[:off])
    h[12:16] = struct.pack("<i", 2)
    h[76:88] = struct.pack("<3f", float(b.min()), float(b.max()), float(b.mean()))
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.write(h)
        f.write(b.tobytes())
    os.replace(tmp, dst)


def prep(a):
    L = load_list(a)
    vp = install(L)
    from celeris import modelval as mv
    os.makedirs(f"{a.out}/starts", exist_ok=True)
    gt = {e["pdb"] for e in L.get("gt", [])}
    for e in all_entries(L):
        pid = e["pdb"]
        if a.cases and pid not in a.cases:
            continue
        m = vp.deposited(a.data, pid)
        long_names = np.char.str_len(m.resname.astype(str)) > 3     # 5-letter CCD ids (8RD9, 9I92) cannot be written as PDB: left out for both programs
        if long_names.any():
            print(pid, "left out", int(long_names.sum()), "atoms of", sorted(set(m.resname[long_names].astype(str))), flush=True)
            m = mv.subset(m, ~long_names)
        p0, p1 =f"{a.out}/starts/{pid}_dep.pdb", f"{a.out}/starts/{pid}_p1.0.pdb"
        mv.write_pdb(p0, m)
        y = mv.subset(m, np.arange(len(m)))
        y.xyz = vp.perturb(m.xyz, 1.0).astype(np.float64)
        mv.write_pdb(p1, y)
        back = mv.read_model(p0)
        note = "" if len(back) == len(m) else f" ROUND TRIP {len(back)}"
        if pid in gt:
            lp = f"{a.data}/emd_{e['emd'] + LP_EMD}.map"
            if not os.path.exists(lp):
                lowpass_file(f"{a.data}/emd_{e['emd']}.map", lp, LOWPASS_A, e["apix"])
            shutil.copy(p0, f"{a.out}/starts/{pid}_lp_dep.pdb")
            shutil.copy(p1, f"{a.out}/starts/{pid}_lp_p1.0.pdb")
        print(pid, len(m), "atoms; chains", len(set(m.chain.astype(str))), note, flush=True)


# ------------------------------------------------------------------------------------------------- ours, with what (d) scans
def ours(a):
    L = load_list(a)
    vp = install(L)
    import torch
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    d = list(mr.rotamer_search.__defaults__)
    if a.slack is not None:
        d[2] = a.slack          # (only_outliers, margin, outlier_slack, batch): the scan only; the file's default stands
        mr.rotamer_search.__defaults__ = tuple(d)
    weights = dict(rotamer=a.rot_weight) if a.rot_weight is not None else None
    # the RefineModel job's defaults (refine_model's own keep other callers as they were), then --kw
    S = mr.RefineModelSettings()
    kw = {**dict(cdl=S.cdl, flips=S.peptide_flips, b_max=S.b_max, final_blur=S.final_blur), **_settings(a)}
    tag = a.tag or "celeris"
    os.makedirs(f"{a.out}/{tag}", exist_ok=True)
    for case in a.cases:
        p = f"{a.out}/{tag}/{case}.pdb"
        info = dict(case=case, slack=a.slack, rot_weight=a.rot_weight, host=os.uname().nodename,
                    device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
        try:
            v, ap, o, res, _emd, _half = vp.map_for(a, case)
            m = mv.read_model(vp.start_of(a, case))
            t0 = time.perf_counter()
            kw_ = dict(kw)
            if kw_.pop("cv", False):                   # the other half map ranks the weight trials (half-map cases)
                if not _half:
                    raise ValueError("cv needs a half-map case")
                kw_["free_map"] = vp.load_map(a.data, _emd, 3 - _half)[0]
            r = mr.refine_model(m, v, ap, res, o, weights=weights, log=print, **kw_)
            info.update(settings=dict(set=a.set, kw=a.kw), seconds=round(time.perf_counter() - t0, 1), summary=r["summary"], history=r["history"])
            mv.write_pdb(p, r["model"])
        except Exception as ex:
            import traceback
            info.update(error=repr(ex), trace=traceback.format_exc()[-1500:])
            print(case, "FAILED", repr(ex), flush=True)
        with open(p[:-4] + ".json", "w") as f:
            json.dump(info, f, indent=1, default=str)
        print(case, "seconds", info.get("seconds"), flush=True)


def _value(v: str):
    try:
        return json.loads(v)
    except ValueError:
        return v


def _settings(a) -> dict:
    """--set MOD.NAME=VALUE,... sets module constants of celeris (default module modelrefine) for this process only;
    --kw NAME=VALUE,... are refine_model's keyword arguments. Returns the keyword arguments."""
    import importlib
    for item in filter(None, re.split(r",(?![^\[]*\])", a.set or "")):         # (commas inside [...] belong to a value)
        k, v = item.split("=", 1)
        mod, name = k.rsplit(".", 1) if "." in k else ("modelrefine", k)
        m = importlib.import_module("celeris." + mod)
        if not hasattr(m, name):
            raise SystemExit(f"--set: celeris.{mod} has no {name}")
        setattr(m, name, _value(v))
    return {k: _value(v) for k, v in (it.split("=", 1) for it in filter(None, re.split(r",(?![^\[]*\])", a.kw or "")))}


def phenix(a):
    vp = install(load_list(a))
    vp.phenix(a)


def score(a):
    """TAG/CASE: modelrefine_vs_phenix's evaluation, then the per-residue table."""
    vp = install(load_list(a))
    items = list(a.cases)
    a.cases = [f"{a.out}/{it}.pdb:{it.split('/', 1)[1]}" for it in items]
    vp.score(a)
    a.cases = items
    residues(a)


# ------------------------------------------------------------------------------------------------- per residue
def _resid(s: str) -> str:
    """phenix's ' A  12 LEU' as this module's key 'A:12:LEU'."""
    s = s.rstrip("\n")
    chain, num, ins, name = s[:2].strip(), s[2:6].strip(), s[6:7].strip(), s[8:11].strip()
    return f"{chain}:{num}{ins}:{name}"


def analyze(vp, path, work, kind):
    """phenix.rotalyze / phenix.ramalyze: {key: {class, ...}}."""
    os.makedirs(work, exist_ok=True)
    log = f"{kind}.txt"
    vp.phenix_call(f"phenix.{kind} {path} outliers_only=False", work, log)
    return parse_analysis(f"{work}/{log}", kind)


def parse_analysis(path, kind):
    """rotalyze lines: residue:occ:score:chi1:chi2:chi3:chi4:evaluation:rotamer; ramalyze: residue:score:phi:psi:evaluation:type."""
    out = {}
    for ln in open(path, errors="replace"):
        q = ln.rstrip("\n").split(":")
        if kind == "rotalyze" and len(q) == 9 and len(q[0]) >= 10:
            chis = [float(c) if c.strip() not in ("", "None") else None for c in q[3:7]]
            try:
                out[_resid(q[0])] = dict(pct=float(q[2]), chi=chis, cls=q[7], rot=q[8])
            except ValueError:
                pass
        elif kind == "ramalyze" and len(q) >= 6 and len(q[0]) >= 10:
            try:
                out[_resid(q[0])] = dict(pct=float(q[-5]), phi=float(q[-4]), psi=float(q[-3]), cls=q[-2], type=q[-1])
            except ValueError:
                pass
    return out


def retable(a):
    """Re-read the stored rotalyze / ramalyze outputs into every per-residue table (no Phenix call)."""
    for it in a.cases or sorted(f[:-8] for f in os.listdir(f"{a.out}/residues") if f.endswith(".json.gz")):
        name = it.replace("/", "__")
        p, w = f"{a.out}/residues/{name}.json.gz", f"{a.out}/residues/work_{name}"
        tab = json.load(gzip.open(p, "rt"))
        for k in tab:
            tab[k].pop("rot", None)
            tab[k].pop("ram", None)
        for kind, field in (("rotalyze", "rot"), ("ramalyze", "ram")):
            for k, d in parse_analysis(f"{w}/{kind}.txt", kind).items():
                tab.setdefault(k, {})[field] = d
        with gzip.open(p, "wt") as f:
            json.dump(tab, f)
        print(name, sum(d.get("rot", {}).get("cls") == "OUTLIER" for d in tab.values()), sum(d.get("ram", {}).get("cls") == "OUTLIER" for d in tab.values()), flush=True)


BB = ("N", "CA", "C", "O")


def group_scores(vp, m, emd, res, data):
    """Per residue: side-chain and backbone Q and CC on the full map and each half (model map low-passed at res, voxels within 2 A)."""
    import torch
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    r = mg.residues(m)
    names = m.name.astype(str)
    is_bb = np.isin(names, BB)
    is_sc = ~is_bb & (r["kind"][r["atom_res"]] == "protein")
    out = {k: {} for k in r["key"]}
    for tag, half in (("full", 0), ("h1", 1), ("h2", 2)):
        if half and not os.path.exists(f"{data}/emd_{emd}_half_map_{half}.map"):
            continue
        v, ap, o = vp.load_map(data, emd, half)
        V = torch.as_tensor(v, dtype=torch.float32)
        q = mv.q_scores(V, m, ap, o)
        if tag == "full":
            mm = mv.model_map(m, V.shape[0], ap, o, dev=V.device).cpu().numpy()
            n = mm.shape[0]
            F = np.fft.rfftn(mm)
            kk = np.fft.fftfreq(n, ap)
            k = np.sqrt(kk[:, None, None] ** 2 + kk[None, :, None] ** 2 + np.fft.rfftfreq(n, ap)[None, None, :] ** 2)
            F[k > 1 / res] = 0
            mm = np.fft.irfftn(F, mm.shape).astype(np.float32)
            del F, k
        V = V.numpy()
        x = (np.asarray(m.xyz) - np.asarray(o)[None]) / ap
        rv = 2.0 / ap
        for i, key in enumerate(r["key"]):
            s, e = r["start"][i], r["end"][i]
            for g, sel in (("sc", is_sc[s:e]), ("bb", is_bb[s:e])):
                if not sel.any():
                    continue
                qq = q[s:e][sel]
                out[key][f"q_{g}_{tag}"] = round(float(np.nanmean(qq)), 3) if np.isfinite(qq).any() else None
                xa = x[s:e][sel]                     # (x, y, z) voxels; the arrays are (z, y, x)
                lo = np.maximum(np.floor(xa.min(0) - rv).astype(int), 0)
                hi = np.minimum(np.ceil(xa.max(0) + rv).astype(int) + 1, V.shape[0])
                if (hi <= lo).any():
                    continue
                gx, gy, gz = np.meshgrid(*[np.arange(lo[d], hi[d]) for d in range(3)], indexing="ij")
                d2 = ((gx[..., None] - xa[:, 0]) ** 2 + (gy[..., None] - xa[:, 1]) ** 2 + (gz[..., None] - xa[:, 2]) ** 2).min(-1)
                keep = d2 <= rv * rv
                if keep.sum() < 8:
                    continue
                a1 = V[gz[keep], gy[keep], gx[keep]]
                a2 = mm[gz[keep], gy[keep], gx[keep]]
                sd = a1.std() * a2.std()
                if sd > 0:
                    out[key][f"cc_{g}_{tag}"] = round(float(((a1 - a1.mean()) * (a2 - a2.mean())).mean() / sd), 3)
    return out


def residues(a):
    """TAG/CASE (TAG 'starts': the start file): out/residues/TAG__CASE.json.gz; the map is always the unfiltered one."""
    L = load_list(a)
    vp = install(L)
    from celeris import modelval as mv
    os.makedirs(f"{a.out}/residues", exist_ok=True)
    for it in a.cases:
        tag, case = it.split("/", 1)
        path = f"{a.out}/{tag}/{case}.pdb"
        if not os.path.exists(path):
            print(it, "no model", flush=True)
            continue
        work = f"{a.out}/residues/work_{tag}__{case}"
        rot, ram = analyze(vp, path, work, "rotalyze"), analyze(vp, path, work, "ramalyze")
        tab = {}
        try:
            pid, emd, res, *_ = vp.entry(case)
            if emd >= LP_EMD:
                emd -= LP_EMD
                res = next(e["res"] for e in all_entries(L) if e["pdb"] == pid)
            m = mv.read_model(path)
            m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
            tab = group_scores(vp, m, emd, res, a.data)
        except Exception as ex:
            print(it, "scores failed", repr(ex), flush=True)
            tab = {"_error": {"why": repr(ex)}}
        for k, d in rot.items():
            tab.setdefault(k, {})["rot"] = d
        for k, d in ram.items():
            tab.setdefault(k, {})["ram"] = d
        with gzip.open(f"{a.out}/residues/{tag}__{case}.json.gz", "wt") as f:
            json.dump(tab, f)
        print(it, len(tab), "residues; rotamer outliers", sum(d["cls"] == "OUTLIER" for d in rot.values()), "of", len(rot),
              "Rama outliers", sum(d["cls"] == "OUTLIER" for d in ram.values()), "of", len(ram), flush=True)


def read_table(out, tag, case):
    p = f"{out}/residues/{tag}__{case}.json.gz"
    try:
        return json.load(gzip.open(p, "rt")) if os.path.exists(p) else None
    except (OSError, EOFError, ValueError):           # a table still being written
        return None


# ------------------------------------------------------------------------------------------------- the ground-truth set's real outliers and flips
def _chi_mover(name):
    """[(a, b, c, d, atoms moved)] per chi, from the monomer's bonds."""
    from celeris import modelrefine as mr
    from celeris import restraints as rs
    lib = rs.library()
    mon = lib["monomers"].get(name)
    if mon is None or name not in rs.CHI:
        return None
    bonds = [(mon["atoms"][p], mon["atoms"][q]) for p, q, _, _ in mon["bonds"]]
    atoms = list(mon["atoms"])
    out = []
    for c in rs.CHI[name]:
        p, b, cc, d = c.split()
        out.append((p, b, cc, d, mr._downstream(bonds, atoms, b, cc)))
    return out


def _dihedral(a, b, c, d):
    b0, b1, b2 = a - b, c - b, d - c
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - (b0 @ b1n) * b1n
    w = b2 - (b2 @ b1n) * b1n
    return math.degrees(math.atan2(np.cross(b1n, v) @ w, v @ w))


def _rotate(pts, o, axis, deg):
    u = axis / np.linalg.norm(axis)
    th = math.radians(deg)
    v = pts - o
    return o + v * math.cos(th) + np.cross(u, v) * math.sin(th) + u[None] * (v @ u)[:, None] * (1 - math.cos(th))


def set_chis(xyz, idx, chain_def, target):
    """xyz with the residue's chi angles set (idx: atom name -> index); None when an atom is missing."""
    y = xyz.copy()
    for (p, b, c, d, moved), t in zip(chain_def, target):
        if not all(q in idx for q in (p, b, c, d)):
            return None
        now = _dihedral(y[idx[p]], y[idx[b]], y[idx[c]], y[idx[d]])
        mv_ = [idx[q] for q in moved if q in idx]
        y[mv_] = _rotate(y[mv_], y[idx[b]], y[idx[c]] - y[idx[b]], t - now)
    return y


def gtprep(a):
    """After `residues starts/<id>_dep`: the real outliers (out/gt/<id>.json) and the flip start (starts/<id>_lp_flip.pdb)."""
    L = load_list(a)
    vp = install(L)
    import torch
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    from celeris import restraints as rs
    from scipy.spatial import cKDTree
    os.makedirs(f"{a.out}/gt", exist_ok=True)
    lib = rs.library()
    for e in L["gt"]:
        pid = e["pdb"]
        if a.cases and pid not in a.cases:
            continue
        tab = read_table(a.out, "starts", pid + "_dep")
        m = mv.read_model(f"{a.out}/starts/{pid}_dep.pdb")
        r = mg.residues(m)
        names = m.name.astype(str)
        v, ap, o = vp.load_map(a.data, e["emd"])
        V = torch.as_tensor(v, dtype=torch.float32)
        tree = cKDTree(m.xyz)
        q0 = mv.q_scores(V, m, ap, o)
        real_rot, real_ram, seen_rot, seen_ram = [], [], 0, 0

        def side_q(i, xyz):
            """Mean Q of residue i's side-chain atoms at xyz, with the model's atoms within 10 A of the residue."""
            s, en = r["start"][i], r["end"][i]
            near = np.unique(np.concatenate(tree.query_ball_point(m.xyz[s:en], 10.0)))
            own = np.arange(s, en)
            near = np.union1d(near, own).astype(int)
            sub = mv.subset(m, near)
            sub.xyz = xyz[near]
            q = mv.q_scores(V, sub, ap, o)
            pos = np.searchsorted(near, own)
            sc = ~np.isin(names[s:en], BB)
            return float(np.nanmean(q[pos][sc])) if sc.any() and np.isfinite(q[pos][sc]).any() else float("nan")

        for i, key in enumerate(r["key"]):
            d = tab.get(key, {})
            if d.get("rot", {}).get("cls") == "OUTLIER":
                seen_rot += 1
                name = r["name"][i]
                ch = _chi_mover(name)
                idx = {names[k]: k for k in range(r["start"][i], r["end"][i])}
                rows = lib["rotamers"].get(name, [])
                if ch is None or not rows:
                    continue
                qd = side_q(i, m.xyz)
                alts = []
                for row in rows:
                    y = set_chis(m.xyz, idx, ch, row[2])
                    if y is not None:
                        alts.append(side_q(i, y))
                alt = float(np.nanmax(alts)) if alts else float("nan")
                real = bool(qd >= 0.5 and qd - alt >= 0.1)
                real_rot.append(dict(key=key, q=round(qd, 3), best_alt=round(alt, 3), real=real, chi=d["rot"]["chi"]))
            if d.get("ram", {}).get("cls") == "OUTLIER":
                seen_ram += 1
                s, en = r["start"][i], r["end"][i]
                idx = {names[k]: k for k in range(s, en)}
                if not all(q in idx for q in BB):
                    continue
                qb = float(np.nanmean(q0[[idx[q] for q in BB]]))
                # the oxygens of the two peptides against themselves flipped
                ok = qb >= 0.5
                for j in (i - 1, i):
                    if j < 0 or j + 1 >= len(r["key"]) or r["chain"][j] != r["chain"][j + 1]:
                        continue
                    a0 = {names[k]: k for k in range(r["start"][j], r["end"][j])}
                    a1 = {names[k]: k for k in range(r["start"][j + 1], r["end"][j + 1])}
                    if not all(q in a0 for q in ("CA", "C", "O")) or "CA" not in a1 or "N" not in a1:
                        continue
                    y = m.xyz.copy()
                    pts = [a0["C"], a0["O"], a1["N"]]
                    y[pts] = _rotate(y[pts], y[a0["CA"]], y[a1["CA"]] - y[a0["CA"]], 180.0)
                    s2, e2 = r["start"][j], r["end"][j]
                    near = np.union1d(np.unique(np.concatenate(tree.query_ball_point(m.xyz[s2:e2], 8.0))), np.arange(s2, e2)).astype(int)
                    sub = mv.subset(m, near)
                    sub.xyz = y[near]
                    qf = mv.q_scores(V, sub, ap, o)[np.searchsorted(near, a0["O"])]
                    if not (q0[a0["O"]] - qf >= 0.1):
                        ok = False
                real_ram.append(dict(key=key, q=round(qb, 3), real=bool(ok), phi=d["ram"]["phi"], psi=d["ram"]["psi"]))
        # the flip start
        g = np.random.default_rng(SEED + 200 + e["emd"])
        y = m.xyz.copy()
        turned, flipped, used = [], [], np.zeros(len(r["key"]), bool)

        def free(i, w):
            return not used[max(0, i - w):i + w + 1].any()
        for i in g.permutation(len(r["key"])):
            d = tab.get(r["key"][i], {})
            if len(turned) >= 40 or not free(i, 2):
                continue
            ro = d.get("rot")
            if not ro or ro["cls"] != "Favored" or (d.get("q_sc_full") or 0) < 0.6 or ro["chi"][0] is None:
                continue
            ch = _chi_mover(r["name"][i])
            idx = {names[k]: k for k in range(r["start"][i], r["end"][i])}
            if not ch or not all(q in idx for q in ch[0][:4]):
                continue
            sign = g.choice((-120.0, 120.0))
            p, b, c, dd, moved = ch[0]
            mv_ = [idx[q] for q in moved if q in idx]
            y[mv_] = _rotate(y[mv_], y[idx[b]], y[idx[c]] - y[idx[b]], float(sign))
            turned.append(dict(key=r["key"][i], chi=ro["chi"], cls=ro["cls"], turn=float(sign)))
            used[i] = True
        keys = r["key"]
        for i in g.permutation(len(keys) - 1):
            d = tab.get(keys[i], {})
            if len(flipped) >= 20 or not free(i, 2) or not free(i + 1, 2) or r["chain"][i] != r["chain"][i + 1]:
                continue
            ra = d.get("ram")
            if not ra or ra["cls"] != "Favored" or (d.get("q_bb_full") or 0) < 0.6 or r["name"][i] in ("GLY", "PRO") or r["name"][i + 1] in ("GLY", "PRO"):
                continue
            a0 = {names[k]: k for k in range(r["start"][i], r["end"][i])}
            a1 = {names[k]: k for k in range(r["start"][i + 1], r["end"][i + 1])}
            if not all(q in a0 for q in ("CA", "C", "O")) or "N" not in a1 or "CA" not in a1 or np.linalg.norm(y[a0["C"]] - y[a1["N"]]) > 1.5:
                continue
            pts = [a0["C"], a0["O"], a1["N"]]
            y[pts] = _rotate(y[pts], y[a0["CA"]], y[a1["CA"]] - y[a0["CA"]], 180.0)
            flipped.append(dict(key=keys[i], next=keys[i + 1], phi=ra["phi"], psi=ra["psi"]))
            used[i] = used[i + 1] = True
        fm = mv.subset(m, np.arange(len(m)))
        fm.xyz = y
        mv.write_pdb(f"{a.out}/starts/{pid}_lp_flip.pdb", fm)
        out = dict(pdb=pid, outliers_rot=seen_rot, outliers_ram=seen_ram, rot=real_rot, ram=real_ram, turned=turned, flipped=flipped)
        with open(f"{a.out}/gt/{pid}.json", "w") as f:
            json.dump(out, f, indent=0)
        print(pid, "rotamer outliers", seen_rot, "real", sum(q["real"] for q in real_rot), "; Rama outliers", seen_ram, "real", sum(q["real"] for q in real_ram),
              "; turned", len(turned), "flipped", len(flipped), flush=True)


# ------------------------------------------------------------------------------------------------- tables
METRICS = (("CC_mask", "cc_mask", 3, 1), ("Q", "q", 3, 1), ("CA A", "ca_rmsd", 2, -1), ("Rama fav", "rama_fav", 1, 1), ("Rama out", "rama_out", 2, -1),
           ("Rot out", "rot_out", 2, -1), ("Clash", "clash", 1, -1), ("Bonds", "bond", 4, 0), ("Angles", "angle", 2, 0), ("MolProbity", "molprobity", 2, -1))


def _score(out, tag, case):
    p = f"{out}/scores/{tag}__{case}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def _info(out, tag, case):
    p = f"{out}/{tag}/{case}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def phenix_reason(out, case):
    """The first 'Sorry' / error line of a Phenix log."""
    p = f"{out}/phenix/work_{case}/rsr.log"
    if not os.path.exists(p):
        return "no log"
    lines = open(p, errors="replace").read().splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("Sorry") or "RuntimeError" in ln or "Traceback" in ln:
            return " ".join(lines[i:i + 2])[:200]
    return (lines[-1] if lines else "empty log")[:200]


def compare(rows, suffix):
    """Per metric medians and win counts over the cases with both programs' values."""
    out = []
    for label, k, dg, sign in METRICS:
        pairs = [(o[k], p[k]) for o, p in rows if o and p and o.get(k) is not None and p.get(k) is not None]
        if not pairs:
            continue
        x, y = np.array(pairs).T
        eps = 0.5 * 10 ** -dg
        better = int(((x - y) * sign > eps).sum()) if sign else "-"
        worse = int(((x - y) * sign < -eps).sum()) if sign else "-"
        ratio = f"{100 * np.median(x / np.where(y == 0, np.nan, y)):.1f} %" if sign > 0 else "-"
        out.append(f"| {suffix} | {label} | {len(x)} | {np.median(x):.{dg}f} | {np.median(y):.{dg}f} | {ratio} | {better} | {worse} |")
    return out


def table(a):
    """The per-case table, medians and win counts per bin, half-map runs, wall time per bin: --tag (ours, default
    celeris) against --from-tag (default phenix; another of our tags for before / after)."""
    L = load_list(a)
    tag_o, tag_p = a.tag or "celeris", a.from_tag or "phenix"
    ents = L["entries"]
    fails = []
    print("| Case | Bin | Wall s ours / Phenix | " + " | ".join(m[0] for m in METRICS) + " |")
    print("|---|---|---|" + "---|" * len(METRICS))
    by = {}
    for e in ents:
        for s in ("dep", "p1.0"):
            case = f"{e['pdb']}_{s}"
            o, p = _score(a.out, tag_o, case), _score(a.out, tag_p, case)
            io, ip = _info(a.out, tag_o, case) or {}, _info(a.out, tag_p, case) or {}
            if "error" in io or not os.path.exists(f"{a.out}/{tag_o}/{case}.pdb"):
                fails.append(("ours", case, io.get("error", "no output")))
            if not os.path.exists(f"{a.out}/{tag_p}/{case}.pdb"):
                fails.append(("Phenix", case, phenix_reason(a.out, case)))
            cells = []
            for _, k, dg, sign in METRICS:
                f = lambda v: "-" if v is None else f"{v:.{dg}f}"     # noqa: E731
                x, y = (o or {}).get(k), (p or {}).get(k)
                c = f"{f(x)} / {f(y)}"
                if sign and x is not None and y is not None and (x - y) * sign < -0.5 * 10 ** -dg:
                    c = f"**{c}**"
                cells.append(c)
            print(f"| {case} | {e['bin']} | {io.get('seconds', '-')} / {ip.get('seconds', '-')} | " + " | ".join(cells) + " |")
            by.setdefault(e["bin"], {}).setdefault(s, []).append((o, p))
    print("\nBold: ours worse at the printed precision.\n")
    print("| Set | Metric | Cases | Median ours | Median Phenix | Median ours / Phenix | Ours better | Ours worse |")
    print("|---|---|---|---|---|---|---|---|")
    rows_all = [r for b in by.values() for rr in b.values() for r in rr]
    for s in ("dep", "p1.0"):
        print("\n".join(compare([r for b in by.values() for r in b.get(s, [])], f"all {s}")))
    print("\n".join(compare(rows_all, "all")))
    for b, v in by.items():
        print("\n".join(compare(v.get("dep", []) + v.get("p1.0", []), b)))
    # half maps
    print("\n| Half-1 run | FSC half 2 (not used) ours / Phenix | Work - free ours / Phenix |\n|---|---|---|")
    for e in ents:
        case = f"{e['pdb']}_half1_dep"
        o, p = _score(a.out, tag_o, case), _score(a.out, tag_p, case)
        if not e.get("halves"):
            continue
        if not os.path.exists(f"{a.out}/{tag_p}/{case}.pdb"):
            fails.append(("Phenix", case, phenix_reason(a.out, case)))
        if not os.path.exists(f"{a.out}/{tag_o}/{case}.pdb"):
            fails.append(("ours", case, (_info(a.out, tag_o, case) or {}).get("error", "no output")))
        g = lambda s, k: "-" if not s or s.get(k) is None else f"{s[k]:.4f}"      # noqa: E731
        print(f"| {case} | {g(o, 'fsc_half2')} / {g(p, 'fsc_half2')} | {g(o, 'work_minus_free')} / {g(p, 'work_minus_free')} |")
    # times, machines
    t_o = [(i.get("seconds"), i.get("device")) for i in (_info(a.out, tag_o, f"{e['pdb']}_{s}") or {} for e in ents for s in ("dep", "p1.0")) if i.get("seconds")]
    t_p = [i["seconds"] for i in (_info(a.out, tag_p, f"{e['pdb']}_{s}") or {} for e in ents for s in ("dep", "p1.0")) if i.get("seconds") and i.get("rc", 0) == 0]
    if t_o and t_p:
        print(f"\nWall time: ours median {np.median([t for t, _ in t_o]):.0f} s (max {max(t for t, _ in t_o):.0f}), Phenix median {np.median(t_p):.0f} s (max {max(t_p):.0f}).")
        print("Our cards:", {d: sum(1 for _, x in t_o if x == d) for d in {x for _, x in t_o}})
    print("\n| Bin | Wall s ours: median / max | other: median / max | runs |\n|---|---|---|---|")
    for b in BINS:
        cs = [f"{e['pdb']}_{s}" for e in ents if e["bin"] == b for s in ("dep", "p1.0")]
        to = [(_info(a.out, tag_o, c) or {}).get("seconds") for c in cs]
        tp = [(_info(a.out, tag_p, c) or {}).get("seconds") for c in cs if os.path.exists(f"{a.out}/{tag_p}/{c}.pdb")]
        to, tp = [x for x in to if x], [x for x in tp if x]
        if to and tp:
            print(f"| {b} | {np.median(to):.0f} / {max(to):.0f} | {np.median(tp):.0f} / {max(tp):.0f} | {len(to)} / {len(tp)} |")
    print("\nFailures:")
    for f in fails:
        print("-", *f)


# ------------------------------------------------------------------------------------------------- the outlier questions
MOD180 = {"PHE": 1, "TYR": 1, "ASP": 1, "ASN": 1, "HIS": 1, "GLU": 2, "GLN": 2}


def chi_delta(key, c1, c2):
    """Largest chi difference (deg), the last chi of symmetric or flip-ambiguous groups modulo 180."""
    name = key.rsplit(":", 1)[1]
    m = 0.0
    for i, (a_, b_) in enumerate(zip(c1, c2)):
        if a_ is None or b_ is None:
            continue
        d = (a_ - b_ + 180) % 360 - 180
        if MOD180.get(name) == i:
            d = (d + 90) % 180 - 90
        m = max(m, abs(d))
    return m


def _ang(a_, b_):
    return abs((a_ - b_ + 180) % 360 - 180)


def _bb_delta(t, u):
    return max(_ang(t["phi"], u["phi"]), _ang(t["psi"], u["psi"]))


def _med(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 3) if v else None


def gt_part(a, L, tag_o, tag_p, paired):
    """(b) and the ground-truth half of (c). paired: only runs both programs finished, so the counts compare like with like."""
    gt = {}
    for e in L.get("gt", []):
        pid = e["pdb"]
        p = f"{a.out}/gt/{pid}.json"
        T = read_table(a.out, "starts", pid + "_dep")
        if not os.path.exists(p) or not T:
            continue
        G = json.load(open(p))
        for tg in (tag_o, tag_p):
            for st in ("dep", "p1.0", "flip"):
                U = read_table(a.out, tg, f"{pid}_lp_{st}")
                if not U or (paired and not (read_table(a.out, tag_o, f"{pid}_lp_{st}") and read_table(a.out, tag_p, f"{pid}_lp_{st}"))):
                    continue
                g = gt.setdefault(f"{'ours' if tg == tag_o else 'phenix'}_{st}", dict(real_rot=[0, 0], other_outlier_rot=[0, 0], control_rot=[0, 0], real_ram=[0, 0], control_ram=[0, 0], turned=[0, 0], flipped=[0, 0], real_rot_class=[0, 0], q_real=[], rows=[]))
                keys_real = {q["key"] for q in G["rot"] if q["real"]}
                for q in G["rot"]:
                    u = U.get(q["key"], {}).get("rot")
                    if not u:
                        continue
                    kept = chi_delta(q["key"], q["chi"], u["chi"]) <= 30
                    b = g["real_rot"] if q["real"] else g["other_outlier_rot"]
                    b[0] += kept
                    b[1] += 1
                    if q["real"]:
                        g["real_rot_class"][0] += u["cls"] == "OUTLIER"
                        g["real_rot_class"][1] += 1
                        g["rows"].append(dict(pdb=pid, key=q["key"], kept=bool(kept), cls=u["cls"], q_start=T[q["key"]].get("q_sc_full"), q_after=U[q["key"]].get("q_sc_full")))
                turned = {q["key"] for q in G["turned"]}
                flipped = {q["key"] for q in G["flipped"]} | {q["next"] for q in G["flipped"]}
                for key, d in T.items():
                    if key in keys_real or key.startswith("_"):
                        continue
                    ro, u = d.get("rot"), U.get(key, {}).get("rot")
                    if ro and u and ro["cls"] == "Favored" and (d.get("q_sc_full") or 0) >= 0.6 and key not in turned:
                        g["control_rot"][0] += chi_delta(key, ro["chi"], u["chi"]) <= 30
                        g["control_rot"][1] += 1
                    ra, v = d.get("ram"), U.get(key, {}).get("ram")
                    if ra and v and ra["cls"] == "Favored" and (d.get("q_bb_full") or 0) >= 0.6 and key not in flipped:
                        g["control_ram"][0] += _bb_delta(ra, v) <= 30
                        g["control_ram"][1] += 1
                for q in G["ram"]:
                    if q["real"] and "ram" in U.get(q["key"], {}):
                        g["real_ram"][0] += _bb_delta(q, U[q["key"]]["ram"]) <= 30
                        g["real_ram"][1] += 1
                if st == "flip":
                    for q in G["turned"]:
                        u = U.get(q["key"], {}).get("rot")
                        if u:
                            g["turned"][0] += chi_delta(q["key"], q["chi"], u["chi"]) <= 30
                            g["turned"][1] += 1
                    for q in G["flipped"]:
                        u, n1, n0 = U.get(q["key"], {}).get("ram"), U.get(q["next"], {}).get("ram"), T.get(q["next"], {}).get("ram")
                        if u and n1 and n0:
                            g["flipped"][0] += (_ang(q["psi"], u["psi"]) <= 30 and _ang(n0["phi"], n1["phi"]) <= 30)
                            g["flipped"][1] += 1
    return gt


def outliers(a):
    """(a), (c) on the benchmark, (b), (c) on the ground-truth set: JSON + a readable summary (the analysis of docs/model-refine-benchmark.md)."""
    L = load_list(a)
    tag_o, tag_p = a.tag or "celeris", a.from_tag or "phenix"
    res = {}
    # (a)
    rows = []
    for e in L["entries"]:
        pid = e["pdb"]
        D, O, P = read_table(a.out, "starts", pid + "_dep"), read_table(a.out, tag_o, pid + "_dep"), read_table(a.out, tag_p, pid + "_dep")
        O1, P1 = read_table(a.out, tag_o, pid + "_half1_dep"), read_table(a.out, tag_p, pid + "_half1_dep")
        if not D or not O or not P:
            continue
        for key, d in D.items():
            if d.get("rot", {}).get("cls") != "OUTLIER":
                continue
            o, p = O.get(key, {}), P.get(key, {})
            if "rot" not in o or "rot" not in p:
                continue
            o1, p1 = (O1 or {}).get(key, {}), (P1 or {}).get(key, {})
            dch_o, dch_p = chi_delta(key, d["rot"]["chi"], o["rot"]["chi"]), chi_delta(key, d["rot"]["chi"], p["rot"]["chi"])
            rows.append(dict(pdb=pid, bin=e["bin"], key=key, dch_o=dch_o, dch_p=dch_p, cls_o=o["rot"]["cls"], cls_p=p["rot"]["cls"],
                             ours_moved=bool(dch_o > 30 or o["rot"]["cls"] != "OUTLIER"), phx_kept=bool(dch_p <= 30 and p["rot"]["cls"] == "OUTLIER"),
                             q_d=d.get("q_sc_full"), q_o=o.get("q_sc_full"), q_p=p.get("q_sc_full"), cc_d=d.get("cc_sc_full"), cc_o=o.get("cc_sc_full"), cc_p=p.get("cc_sc_full"),
                             q2_d=d.get("q_sc_h2"), q2_o=o1.get("q_sc_h2"), q2_p=p1.get("q_sc_h2"), cc2_d=d.get("cc_sc_h2"), cc2_o=o1.get("cc_sc_h2"), cc2_p=p1.get("cc_sc_h2")))
    res["a_rows"] = rows
    S = [r for r in rows if r["ours_moved"] and r["phx_kept"]]

    def gain(rs_, k1, k2, thr=0.03):
        pr = [(r[k1], r[k2]) for r in rs_ if r[k1] is not None and r[k2] is not None]
        g = sum(x - y >= thr for x, y in pr)
        l_ = sum(x - y <= -thr for x, y in pr)
        return dict(n=len(pr), gain=g, loss=l_, flat=len(pr) - g - l_, median_delta=_med([x - y for x, y in pr]))
    summ = dict(n_deposited_outliers=len(rows), ours_moved=sum(r["ours_moved"] for r in rows), phx_kept=sum(r["phx_kept"] for r in rows),
                phx_moved=sum(not r["phx_kept"] for r in rows), ours_moved_phx_kept=len(S), both_moved=sum(r["ours_moved"] and not r["phx_kept"] for r in rows),
                ours_still_outlier=sum(r["cls_o"] == "OUTLIER" for r in rows), phx_still_outlier=sum(r["cls_p"] == "OUTLIER" for r in rows))
    for nm, sel in (("S", S), ("all", rows), ("both_moved", [r for r in rows if r["ours_moved"] and not r["phx_kept"]])):
        summ[nm] = dict(q_ours_vs_dep=gain(sel, "q_o", "q_d"), q_phx_vs_dep=gain(sel, "q_p", "q_d"), q_ours_vs_phx=gain(sel, "q_o", "q_p"),
                        cc_ours_vs_dep=gain(sel, "cc_o", "cc_d"), cc_ours_vs_phx=gain(sel, "cc_o", "cc_p"),
                        q_h2_ours_vs_phx=gain(sel, "q2_o", "q2_p"), cc_h2_ours_vs_phx=gain(sel, "cc2_o", "cc2_p"), cc_h2_ours_vs_dep=gain(sel, "cc2_o", "cc2_d"), cc_h2_phx_vs_dep=gain(sel, "cc2_p", "cc2_d"))
    for b in BINS:
        summ["S_" + b] = dict(n=sum(r["bin"] == b for r in S), q_ours_vs_phx=gain([r for r in S if r["bin"] == b], "q_o", "q_p"), cc_h2_ours_vs_phx=gain([r for r in S if r["bin"] == b], "cc2_o", "cc2_p"))
    res["a"] = summ
    # (c) on the benchmark
    rows = []
    for e in L["entries"]:
        pid = e["pdb"]
        D, P1 = read_table(a.out, "starts", pid + "_dep"), read_table(a.out, tag_p, pid + "_half1_dep")
        O1 = read_table(a.out, tag_o, pid + "_half1_dep")
        for s in ("dep", "p1.0"):
            O, P = read_table(a.out, tag_o, f"{pid}_{s}"), read_table(a.out, tag_p, f"{pid}_{s}")
            if not D or not O or not P:
                continue
            for key, o in O.items():
                if o.get("ram", {}).get("cls") != "OUTLIER":
                    continue
                d, p = D.get(key, {}), P.get(key, {})
                if "ram" not in p or "ram" not in d:
                    continue
                o1, p1 = (O1 or {}).get(key, {}), (P1 or {}).get(key, {})
                rows.append(dict(pdb=pid, bin=e["bin"], start=s, key=key, dep_cls=d["ram"]["cls"], phx_cls=p["ram"]["cls"], d_dep=_bb_delta(o["ram"], d["ram"]), d_phx=_bb_delta(o["ram"], p["ram"]),
                                 q_d=d.get("q_bb_full"), q_o=o.get("q_bb_full"), q_p=p.get("q_bb_full"), cc_o=o.get("cc_bb_full"), cc_p=p.get("cc_bb_full"), cc_d=d.get("cc_bb_full"),
                                 cc2_o=o1.get("cc_bb_h2"), cc2_p=p1.get("cc_bb_h2"), q2_o=o1.get("q_bb_h2"), q2_p=p1.get("q_bb_h2")))
    res["c_rows"] = rows
    dd = [r for r in rows if r["start"] == "dep"]
    c = dict(n=len(rows), n_dep=len(dd), inherited=sum(r["dep_cls"] == "OUTLIER" for r in dd), new=sum(r["dep_cls"] != "OUTLIER" for r in dd),
             phx_also_outlier=sum(r["phx_cls"] == "OUTLIER" for r in rows))
    for nm, sel in (("dep", dd), ("p1", [r for r in rows if r["start"] != "dep"]), ("inherited", [r for r in dd if r["dep_cls"] == "OUTLIER"]), ("new", [r for r in dd if r["dep_cls"] != "OUTLIER"])):
        c[nm] = dict(q_ours_vs_phx=gain(sel, "q_o", "q_p"), q_ours_vs_dep=gain(sel, "q_o", "q_d"), cc_ours_vs_phx=gain(sel, "cc_o", "cc_p"), cc_h2_ours_vs_phx=gain(sel, "cc2_o", "cc2_p"), q_h2_ours_vs_phx=gain(sel, "q2_o", "q2_p"))
    res["c"] = c
    # (b) and the ground-truth half of (c)
    gt = gt_part(a, L, tag_o, tag_p, False)
    res["b_paired"] = gt_part(a, L, tag_o, tag_p, True)
    res["b"] = gt
    res["gt_counts"] = {e["pdb"]: (lambda G: dict(rot=G["outliers_rot"], rot_real=sum(q["real"] for q in G["rot"]), ram=G["outliers_ram"], ram_real=sum(q["real"] for q in G["ram"]),
                                                  turned=len(G["turned"]), flipped=len(G["flipped"])))(json.load(open(f"{a.out}/gt/{e['pdb']}.json")))
                        for e in L.get("gt", []) if os.path.exists(f"{a.out}/gt/{e['pdb']}.json")}
    with open(f"{a.out}/outliers_{tag_o}.json", "w") as f:
        json.dump(res, f, indent=0)
    print(json.dumps(dict(a=res["a"], c=res["c"]), indent=1))
    print(json.dumps({k: {m: v[m] for m in v if m not in ("rows", "q_real")} for k, v in gt.items()}, indent=1))
    print(json.dumps({k: {m: v[m] for m in v if m not in ("rows", "q_real")} for k, v in res["b_paired"].items()}))
    print(json.dumps(res["gt_counts"]))


SCAN = {"sc_s1_w1": dict(slack=1.0, w=1.0), "sc_s0.5": dict(slack=0.5, w=1.0), "sc_s0.25": dict(slack=0.25, w=1.0), "sc_s0": dict(slack=0.0, w=1.0),
        "sc_sn": dict(slack=-0.25, w=1.0), "sc_w0.5": dict(slack=1.0, w=0.5), "sc_w0.25": dict(slack=1.0, w=0.25), "sc_w0": dict(slack=1.0, w=0.0),
        "sc_sn_w0.25": dict(slack=-0.25, w=0.25), "sc_sn_w0": dict(slack=-0.25, w=0.0)}
TUNING_CASES = ("aldolase_dep", "hcn1_dep", "trpv1_dep")


def scan(a):
    """(d): outlier_slack and the rotamer weight on the tuning set and the low-passed ground-truth maps; the benchmark is never read."""
    L = load_list(a)
    gt = [e for e in L["gt"] if any(q["real"] for q in json.load(open(f"{a.out}/gt/{e['pdb']}.json"))["rot"])]
    rows = []
    for tag, cfg in SCAN.items():
        r = dict(tag=tag, **cfg)
        moved_q, moved_cc, n_dep, n_moved = [], [], 0, 0
        for c in TUNING_CASES:
            D, O, P = read_table(a.out, "starts", c), read_table(a.out, tag, c), read_table(a.out, "phenix", c)
            if not D or not O:
                continue
            for key, d in D.items():
                if d.get("rot", {}).get("cls") != "OUTLIER" or "rot" not in O.get(key, {}):
                    continue
                n_dep += 1
                o = O[key]
                if chi_delta(key, d["rot"]["chi"], o["rot"]["chi"]) > 30 or o["rot"]["cls"] != "OUTLIER":
                    n_moved += 1
                    if d.get("q_sc_full") is not None and o.get("q_sc_full") is not None:
                        moved_q.append(o["q_sc_full"] - d["q_sc_full"])
                    if d.get("cc_sc_full") is not None and o.get("cc_sc_full") is not None:
                        moved_cc.append(o["cc_sc_full"] - d["cc_sc_full"])
        r["tuning"] = dict(outliers=n_dep, moved=n_moved, q_loss=sum(x <= -0.03 for x in moved_q), q_gain=sum(x >= 0.03 for x in moved_q), q_median=_med(moved_q), cc_median=_med(moved_cc))
        sc = [_score(a.out, tag, c) for c in TUNING_CASES]
        for k in ("rot_out", "rama_out", "clash", "molprobity", "cc_mask", "q"):
            r["tuning"][k] = _med([s.get(k) for s in sc if s])
        real, keepc, turned, ctrl, qr = [0, 0], [0, 0], [0, 0], [0, 0], []
        lp = []
        for e in gt:
            pid = e["pdb"]
            G = json.load(open(f"{a.out}/gt/{pid}.json"))
            T = read_table(a.out, "starts", pid + "_dep")
            U, F = read_table(a.out, tag, pid + "_lp_dep"), read_table(a.out, tag, pid + "_lp_flip")
            s = _score(a.out, tag, pid + "_lp_dep")
            if s:
                lp.append(s)
            if U:
                keys_real = set()
                for q in G["rot"]:
                    u = U.get(q["key"], {}).get("rot")
                    if u and q["real"]:
                        keys_real.add(q["key"])
                        real[0] += chi_delta(q["key"], q["chi"], u["chi"]) <= 30
                        real[1] += 1
                        if U[q["key"]].get("q_sc_full") is not None and T.get(q["key"], {}).get("q_sc_full") is not None:
                            qr.append(U[q["key"]]["q_sc_full"] - T[q["key"]]["q_sc_full"])
                for key, d in T.items():
                    ro, u = d.get("rot"), U.get(key, {}).get("rot")
                    if ro and u and ro["cls"] == "Favored" and (d.get("q_sc_full") or 0) >= 0.6:
                        ctrl[0] += chi_delta(key, ro["chi"], u["chi"]) <= 30
                        ctrl[1] += 1
            if F:
                for q in G["turned"]:
                    u = F.get(q["key"], {}).get("rot")
                    if u:
                        turned[0] += chi_delta(q["key"], q["chi"], u["chi"]) <= 30
                        turned[1] += 1
        r["gt"] = dict(real_survive=real, control_kept=ctrl, turned_restored=turned, q_real_median=_med(qr))
        for k in ("rot_out", "rama_out", "clash", "molprobity", "cc_mask"):
            r["gt"][k] = _med([s.get(k) for s in lp])
        rows.append(r)
        print(json.dumps(r), flush=True)
    with open(f"{a.out}/scan.json", "w") as f:
        json.dump(rows, f, indent=0)


TUNE_CASES = ("aldolase_dep", "aldolase_p1.0", "hcn1_dep", "hcn1_p1.0", "trpv1_dep", "trpv1_p1.0", "bgalA_dep", "bgalA_p1.0")
TUNE_KEYS = ("cc_mask", "q", "ca_rmsd", "molprobity", "clash", "rama_out", "rot_out", "bond", "angle")


def tune(a):
    """TAG ...: the tuning cases and the low-passed ground-truth maps only (never the benchmark's pairs), per tag: each
    tuning case's scores and seconds, then the ground-truth counts (real rotamer outliers kept, good rotamers and
    backbones kept, turned rotamers and flipped peptides restored) and the low-passed maps' medians."""
    L = load_list(a)
    tags = list(a.cases) + ["phenix"]
    print("case".ljust(16) + "".join(t[:22].ljust(24) for t in tags))
    for c in TUNE_CASES:
        for k in TUNE_KEYS + ("seconds",):
            row = []
            for t in tags:
                v = (_info(a.out, t, c) or {}).get("seconds") if k == "seconds" else (_score(a.out, t, c) or {}).get(k)
                row.append("-" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v))
            print(f"{c[:10]:>10} {k[:5]:5}" + "".join(x.ljust(24) for x in row))
    print()
    for t in tags:
        out = {}
        for k in TUNE_KEYS:
            for c0 in ("dep", "p1.0"):
                v = [(_score(a.out, t, c) or {}).get(k) for c in TUNE_CASES if c.endswith(c0)]
                v = [x for x in v if x is not None]
                out[f"{k}_{c0}"] = round(float(np.mean(v)), 4) if v else None
        sec = [(_info(a.out, t, c) or {}).get("seconds") for c in TUNE_CASES]
        out["seconds_mean"] = round(float(np.mean([x for x in sec if x])), 1) if any(sec) else None
        g = gt_part(a, L, t, "__no_tag__", False).get
        o = {st: g(f"ours_{st}") or {} for st in ("dep", "p1.0", "flip")}
        lp = [_score(a.out, t, f"{e['pdb']}_lp_{st}") for e in L.get("gt", []) for st in ("dep", "p1.0", "flip")]
        lp = [x for x in lp if x]
        for k in ("cc_mask", "q", "molprobity", "clash", "rot_out", "rama_out"):
            v = [x.get(k) for x in lp if x.get(k) is not None]
            out[f"gt_{k}"] = round(float(np.mean(v)), 4) if v else None
        out["gt_runs"] = len(lp)
        for k in ("real_rot", "control_rot", "control_ram", "real_ram"):
            out[f"gt_{k}"] = [sum(o[st].get(k, [0, 0])[i] for st in o) for i in (0, 1)]
        out["gt_turned"], out["gt_flipped"] = o["flip"].get("turned"), o["flip"].get("flipped")
        print(t.ljust(24), json.dumps(out), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd")
    p.add_argument("--list", required=True)
    p.add_argument("--data", default="")
    p.add_argument("--out", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--from-tag", dest="from_tag", default="")
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--no-library", dest="no_library", default="")
    p.add_argument("--slack", type=float, default=None, help="ours: rotamer_search's outlier_slack (the scan of docs/model-refine-benchmark.md)")
    p.add_argument("--rot-weight", dest="rot_weight", type=float, default=None, help="ours: WEIGHTS['rotamer'] (the scan)")
    p.add_argument("--set", default="", help="ours: module constants for this process, MOD.NAME=VALUE,... (default module modelrefine)")
    p.add_argument("--kw", default="", help="ours: refine_model keyword arguments NAME=VALUE,...")
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    {"select": select, "fetch": fetch, "screen": screen, "prep": prep, "ours": ours, "phenix": phenix, "score": score,
     "residues": residues, "retable": retable, "gtprep": gtprep, "table": table, "outliers": outliers, "scan": scan,
     "tune": tune}[a.cmd](a)


if __name__ == "__main__":
    main()
