# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""All-atom contacts and hydrogens (celeris/modelh.py) against MolProbity's clashscore and against neutron structures.

    python scripts/hydrogen_check.py select --data DATA [--n 600 --n-na 150 --n-glycan 150 --n-metal 150]
                                            [--n-water 0 --n-ligand 0] [--res-min 0 --res-max 6 --max-atoms 150000]
                                            [--exclude FILE] [--seed 0]
        DATA/em.txt: random released cryo-EM entries (in the resolution range, at most --max-atoms deposited atoms) from
        the RCSB search API, plus entries with nucleic acid, with a glycan (branched entity), with a metal or iron-sulfur
        cluster, with deposited waters, with a ligand; one "ID stratum" per line.
        DATA/neutron.txt: every neutron-diffraction entry (joint X-ray / neutron included).
    phenix.python scripts/hydrogen_check.py phenix --data DATA [--list FILE] [--jobs N] [ID ...]
        (a machine with Phenix) per entry: DATA/ID.cif (from RCSB when missing), DATA/ID_h.pdb (the model with Reduce's
        hydrogens as phenix.molprobity builds it: reduce -oh -his -flip -keep -allalt -pen9999 on the trimmed model) and
        DATA/ID_clash.json (its clashscore, atom count and clash list: mmtbx.validation.clashscore, keep_hydrogens=False)
    python scripts/hydrogen_check.py fetch --data DATA [--list FILE] [ID ...]
        DATA/ID.cif and DATA/ID_validation.xml.gz (the wwPDB validation report) from RCSB.
    python scripts/hydrogen_check.py compare --data DATA [--ccd DIR] [--list FILE] --out RESULT.json [ID ...]
        per model: full - modelh.add_hydrogens at PDB precision as for_report (ligands from DIR/<code>.cif, CCD entries; fetched from RCSB when
        missing) + contacts: clashscore, against the wwPDB report's (MolProbity in the wwPDB pipeline) and, where
        DATA/ID_clash.json exists, Phenix's; rules - modelh.contacts on Reduce's own model against Phenix's clash list,
        pair for pair; hydrogens within 0.8 A of one of Reduce's in the same residue.
    python scripts/hydrogen_check.py neutron --data DATA [--ccd DIR] [--list FILE] --out RESULT.json [ID ...]
        hydrogens placed on neutron structures (their deposited H / D removed) against the deposited ones, for ours
        (as the clashscore places them, and as Write with H: rotor_clearance), and Reduce's (DATA/ID_h.pdb). The
        measures and their definitions follow reduce3's tools/neutron_benchmark.py (Apache-2.0): residues without
        alternates, deposited H at occupancy >= 0.5, D named as H; His protonation where the ring is as deposited;
        Ser / Thr / Tyr hydroxyl dihedral within 30 deg, split by the deposited H's partner (N / O within 2.6 A);
        Cys thiol H on metals and elsewhere; His left with no ring H.
The IDs are recorded as anonymous case IDs (scripts/public_record): the mapping stays with the data.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
import time
import urllib.request

UA = {"User-Agent": "hydrogen-check/1.0"}


def _get(url, path, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            part = "%s.part%d" % (path, os.getpid())
            with open(part, "wb") as f:
                f.write(data)
            os.replace(part, path)
            return True
        except Exception as e:     # noqa: BLE001
            if getattr(e, "code", None) == 404:
                return False
            time.sleep(2 + 3 * k)
    return False


def _ids(a):
    out = list(a.ids)
    strata = {}
    if a.list:
        for ln in open(a.list):
            p = ln.split()
            if p and not p[0].startswith("#"):
                out.append(p[0].upper())
                strata[p[0].upper()] = p[1] if len(p) > 1 else ""
    return [i.upper() for i in out], strata


# ------------------------------------------------------------------------------------------------------- select
def _search(nodes):
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": p} for p in nodes]},
        "return_type": "entry", "request_options": {"return_all_hits": True, "results_verbosity": "compact"}}
    req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(q).encode(),
                                 headers=dict(UA, **{"Content-Type": "application/json"}))
    with urllib.request.urlopen(req, timeout=300) as r:
        return sorted(json.load(r)["result_set"])


def select(a):
    os.makedirs(a.data, exist_ok=True)
    em = [dict(attribute="exptl.method", operator="exact_match", value="ELECTRON MICROSCOPY"),
          dict(attribute="rcsb_entry_info.deposited_atom_count", operator="less_or_equal", value=a.max_atoms),
          dict(attribute="rcsb_entry_info.resolution_combined", operator="less_or_equal", value=a.res_max)]
    if a.res_min > 0:
        em.append(dict(attribute="rcsb_entry_info.resolution_combined", operator="greater_or_equal", value=a.res_min))
    strata = [("random", [], a.n),
              ("na", [dict(attribute="rcsb_entry_info.polymer_entity_count_nucleic_acid", operator="greater",
                           value=0)], a.n_na),
              ("glycan", [dict(attribute="rcsb_entry_info.branched_entity_count", operator="greater", value=0)],
               a.n_glycan),
              ("metal", [dict(attribute="rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", operator="in",
                              value=["ZN", "FE", "FE2", "CU", "MN", "NI", "CO", "SF4", "FES", "F3S", "HEM", "MG",
                                     "CA"])], a.n_metal),
              ("water", [dict(attribute="rcsb_entry_info.deposited_solvent_atom_count", operator="greater",
                              value=0)], a.n_water),
              ("ligand", [dict(attribute="rcsb_entry_info.nonpolymer_entity_count", operator="greater", value=0)],
               a.n_ligand)]
    skip = {ln.split()[0].upper() for ln in open(a.exclude) if ln.strip()} if a.exclude else set()
    rng = random.Random(a.seed)
    chosen = {}
    for name, extra, n in strata:
        pool = [i for i in _search(em + extra) if i not in skip and i not in chosen]
        print(name, "pool", len(pool), flush=True)
        for i in rng.sample(pool, min(n, len(pool))):
            chosen[i] = name
    with open(os.path.join(a.data, "em.txt"), "w") as f:
        f.writelines(f"{i} {s}\n" for i, s in chosen.items())
    neu = _search([dict(attribute="exptl.method", operator="exact_match", value="NEUTRON DIFFRACTION")])
    with open(os.path.join(a.data, "neutron.txt"), "w") as f:
        f.writelines(f"{i} neutron\n" for i in neu)
    print(len(chosen), "cryo-EM entries,", len(neu), "neutron entries")


# ------------------------------------------------------------------------------------------------------- fetch
def fetch(a):
    ids, _ = _ids(a)
    os.makedirs(a.data, exist_ok=True)
    for k, pid in enumerate(ids):
        cif = os.path.join(a.data, pid + ".cif")
        if not os.path.exists(cif):
            _get("https://files.rcsb.org/download/%s.cif" % pid, cif)
        xml = os.path.join(a.data, pid + "_validation.xml.gz")
        if not os.path.exists(xml):
            lo = pid.lower()
            _get("https://files.rcsb.org/pub/pdb/validation_reports/%s/%s/%s_validation.xml.gz" % (lo[1:3], lo, lo), xml)
        if k % 50 == 0:
            print("fetched", k + 1, "of", len(ids), flush=True)


def wwpdb_report(path):
    """The wwPDB validation report's clashscore, Reduce's hydrogen count and its MolProbity version (None: no file)."""
    if not os.path.exists(path):
        return None
    try:
        t = gzip.open(path, "rt", errors="replace").read()
    except (OSError, EOFError):
        return None
    ent = re.search(r"<Entry\s[^>]*>", t)
    if not ent:
        return None
    at = dict(re.findall(r'([\w-]+)="([^"]*)"', ent.group(0)))
    ver = re.search(r'<program name="molprobity" version="([^"]*)"', t)

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    return dict(clashscore=num(at.get("clashscore")), hydrogens=num(at.get("num-H-reduce")),
                molprobity=ver.group(1) if ver else None, created=at.get("XMLcreationDate"))


# ------------------------------------------------------------------------------------------------------- phenix
def _phenix_one(job):
    data, pid = job
    import iotbx.pdb
    from mmtbx.validation.clashscore import clashscore
    cif = os.path.join(data, pid + ".cif")
    res = os.path.join(data, pid + "_clash.json")
    if os.path.exists(res):
        return pid, "done"
    try:
        if not os.path.exists(cif) and not _get("https://files.rcsb.org/download/%s.cif" % pid, cif):
            return pid, "no file"
        h = iotbx.pdb.input(file_name=cif).construct_hierarchy()
        t0 = time.time()
        cs = clashscore(pdb_hierarchy=h, keep_hydrogens=False, save_modified_hierarchy=False, verbose=False)
        m = cs.probe_clashscore_manager
        with open(os.path.join(data, pid + "_h.pdb"), "w") as f:
            f.write(m.h_pdb_string)

        def ident(a):
            return [a.chain_id.strip(), a.resseq.strip(), a.icode.strip(), a.resname.strip(), a.name.strip(),
                    a.altloc.strip()]
        cl = [dict(a=ident(r.atoms_info[0]), b=ident(r.atoms_info[1]), overlap=r.overlap) for r in cs.results]
        with open(res + ".part", "w") as f:
            json.dump(dict(clashscore=cs.get_clashscore(), n_atoms=m.n_atoms, n_clashes=m.n_clashes,
                           seconds=time.time() - t0, clashes=cl), f)
        os.replace(res + ".part", res)
        return pid, "%.2f %d %.0fs" % (cs.get_clashscore(), m.n_atoms, time.time() - t0)
    except Exception as e:      # noqa: BLE001 - one model's failure is reported, the rest go on
        return pid, "FAILED " + repr(e)[:300]


def run_phenix(a):
    from multiprocessing import Pool
    ids, _ = _ids(a)
    os.makedirs(a.data, exist_ok=True)
    jobs = [(a.data, pid) for pid in ids]
    with Pool(a.jobs, maxtasksperchild=20) as pool:
        for k, (pid, msg) in enumerate(pool.imap_unordered(_phenix_one, jobs)):
            print(k + 1, pid, msg, flush=True)


# ------------------------------------------------------------------------------------------------------- compare
def _ccd_lookup(d):
    def ccd(name):
        if not d:
            return None
        p = os.path.join(d, name + ".cif")
        if not os.path.exists(p):
            os.makedirs(d, exist_ok=True)
            if not os.path.exists(p + ".missing") and not _get(
                    "https://files.rcsb.org/ligands/download/%s.cif" % name, p):
                open(p + ".missing", "w").close()
        return p if os.path.exists(p) else None
    return ccd


def _stats(x):
    import numpy as np
    x = np.asarray(x, float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=round(float(x.mean()), 3), sd=round(float(x.std()), 3),
                median=round(float(np.median(x)), 3), max_abs=round(float(np.abs(x).max()), 2),
                within_0_5=round(float((np.abs(x) <= 0.5).mean()), 3),
                within_1=round(float((np.abs(x) <= 1.0).mean()), 3))


def _compare_one(job):
    """One model's row (compare mode); runs in a worker process."""
    import numpy as np
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from celeris import modelh, modelval as mv
    k, pid, stratum, data, ccd_dir, prefix = job

    def akey(m, i):
        return "%s|%s|%s|%s" % (str(m.chain[i]).strip(), str(m.resseq[i]).strip(), str(m.name[i]).strip(),
                                str(m.alternate_ids()[i]).strip())

    def pkey(x):
        return "%s|%s%s|%s|%s" % (x[0], x[1], x[2], x[4], x[5])
    ccd = _ccd_lookup(ccd_dir)
    row = dict(case="case_%s%03d" % (prefix, k + 1), stratum=stratum)
    try:
        m0 = mv.read_model(os.path.join(data, pid + ".cif"))
        row["atoms_heavy"] = int((modelh._el(m0) != "H").sum())
        t0 = time.perf_counter()
        mo = modelh.pdb_precision(modelh.add_hydrogens(modelh.pdb_precision(m0), ccd=ccd))   # (as for_report)
        row["place_seconds"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        cf = modelh.contacts(mo)
        row.update(full_clashscore=round(cf["clashscore"], 2), full_atoms=cf["n_atoms"],
                   contact_seconds=round(time.perf_counter() - t0, 2),
                   hydrogens_ours=int((modelh._el(mo) == "H").sum()))
    except Exception as e:     # noqa: BLE001
        row["error"] = repr(e)[:200]
        return row
    w = wwpdb_report(os.path.join(data, pid + "_validation.xml.gz"))
    if w and w["clashscore"] is not None:
        row.update(wwpdb_clashscore=w["clashscore"], wwpdb_hydrogens=w["hydrogens"], wwpdb_molprobity=w["molprobity"])
    ref_p = os.path.join(data, pid + "_clash.json")
    if os.path.exists(ref_p) and os.path.exists(os.path.join(data, pid + "_h.pdb")):
        try:
            ref = json.load(open(ref_p))
            ph = {tuple(sorted((pkey(c["a"]), pkey(c["b"])))) for c in ref["clashes"]}
            mh = mv.read_model(os.path.join(data, pid + "_h.pdb"))
            c = modelh.contacts(mh)
            ours = {tuple(sorted((akey(mh, int(i)), akey(mh, int(j))))) for i, j, _ in c["clashes"]}
            ih, jh = np.flatnonzero(modelh._el(mo) == "H"), np.flatnonzero(modelh._el(mh) == "H")
            d, q = cKDTree(mh.xyz[jh]).query(mo.xyz[ih], distance_upper_bound=0.8)
            rk = lambda m, i: (str(m.chain[i]).strip(), str(m.resseq[i]).strip())     # noqa: E731
            ok = np.array([np.isfinite(dd) and rk(mo, i) == rk(mh, jh[qq]) for i, dd, qq in
                           zip(ih, d, np.minimum(q, len(jh) - 1))], bool)
            row.update(phenix_clashscore=round(ref["clashscore"], 2), phenix_atoms=ref["n_atoms"],
                       phenix_clashes=len(ph), rules_clashscore=round(c["clashscore"], 2), rules_atoms=c["n_atoms"],
                       rules_pairs_both=len(ours & ph), rules_pairs_only_ours=len(ours - ph),
                       rules_pairs_only_phenix=len(ph - ours), hydrogens_reduce=int(len(jh)),
                       hydrogens_matched=int(ok.sum()))
        except Exception as e:     # noqa: BLE001
            row["rules_error"] = repr(e)[:200]
    return row


def compare(a):
    import numpy as np
    from multiprocessing import Pool
    from public_record import public_arguments
    ids, strata = _ids(a)
    jobs = [(k, pid, strata.get(pid, ""), a.data, a.ccd, a.prefix) for k, pid in enumerate(ids)]
    rows = []
    with Pool(a.jobs, maxtasksperchild=20) as pool:
        for row in pool.imap(_compare_one, jobs):
            rows.append(row)
            print(json.dumps(row), flush=True)
    good = [r for r in rows if "error" not in r]
    ph = [r for r in good if "phenix_clashscore" in r]
    ww = [r for r in good if "wwpdb_clashscore" in r]

    def corr(r, a_, b_):
        x, y = np.array([q[a_] for q in r]), np.array([q[b_] for q in r])
        return round(float(np.corrcoef(x, y)[0, 1]), 5) if len(r) > 2 else None
    summary = dict(models=len(rows), failed=len(rows) - len(good),
                   place_seconds_median=round(float(np.median([r["place_seconds"] for r in good])), 2) if good else None,
                   place_seconds_max=max((r["place_seconds"] for r in good), default=None),
                   atoms_heavy_max=max((r["atoms_heavy"] for r in good), default=None))
    if ph:
        summary["vs_phenix"] = dict(
            r=corr(ph, "phenix_clashscore", "full_clashscore"),
            diff=_stats([r["full_clashscore"] - r["phenix_clashscore"] for r in ph]),
            rules_diff=_stats([r["rules_clashscore"] - r["phenix_clashscore"] for r in ph]),
            rules_pairs_both=sum(r["rules_pairs_both"] for r in ph),
            rules_pairs_only_ours=sum(r["rules_pairs_only_ours"] for r in ph),
            rules_pairs_only_phenix=sum(r["rules_pairs_only_phenix"] for r in ph),
            atoms_equal=sum(r["rules_atoms"] == r["phenix_atoms"] for r in ph),
            hydrogens_matched_pct=round(100.0 * sum(r["hydrogens_matched"] for r in ph)
                                        / max(1, sum(r["hydrogens_reduce"] for r in ph)), 2),
            by_stratum={s: _stats([r["full_clashscore"] - r["phenix_clashscore"] for r in ph if r["stratum"] == s])
                        for s in sorted({r["stratum"] for r in ph})})
    if ww:
        summary["vs_wwpdb"] = dict(
            r=corr(ww, "wwpdb_clashscore", "full_clashscore"),
            diff=_stats([r["full_clashscore"] - r["wwpdb_clashscore"] for r in ww]),
            molprobity_versions={v: sum(str(r["wwpdb_molprobity"]) == v for r in ww)
                                 for v in sorted({str(r["wwpdb_molprobity"]) for r in ww})},
            by_stratum={s: _stats([r["full_clashscore"] - r["wwpdb_clashscore"] for r in ww if r["stratum"] == s])
                        for s in sorted({r["stratum"] for r in ww})})
        both = [r for r in ww if "phenix_clashscore" in r]
        if both:
            summary["phenix_vs_wwpdb"] = dict(diff=_stats([r["phenix_clashscore"] - r["wwpdb_clashscore"] for r in both]))
    print(json.dumps(summary, indent=1))
    if a.out:
        rec = dict(what="modelh (all-atom contacts, hydrogens) vs MolProbity's clashscore: phenix.molprobity 2.1 and "
                        "the wwPDB validation reports",
                   date=time.strftime("%Y-%m-%d"),
                   arguments=public_arguments(dict(vars(a), ids=["<private>"], list="<private>")),
                   summary=summary, models=rows)
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=1)


# ------------------------------------------------------------------------------------------------------- neutron
METALS = set("LI BE NA MG AL K CA SC TI V CR MN FE CO NI CU ZN GA RB SR Y ZR NB MO TC RU RH PD AG CD IN SN CS BA LA CE "
             "PR ND PM SM EU GD TB DY HO ER TM YB LU HF TA W RE OS IR PT AU HG TL PB BI PO FR RA AC TH PA U NP PU "
             "AM CM".split())
HYDROXYL = {"SER": ("CA", "CB", "OG", "HG"), "THR": ("CA", "CB", "OG1", "HG1"), "TYR": ("CE1", "CZ", "OH", "HH")}
WATERS = ("HOH", "DOD", "WAT")


def _residues(m):
    """(chain, number) -> (resname, {atom name: (xyz, occ)}) for residues without alternates, D named as H, the fuller
    of an H / D pair on one site kept."""
    import numpy as np
    el = np.char.upper(np.char.strip(np.asarray(m.element).astype(str)))
    nm = np.char.strip(np.asarray(m.name).astype(str))
    ch = np.char.strip(np.asarray(m.chain).astype(str))
    rs = np.char.strip(np.asarray(m.resseq).astype(str))
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    alt = np.char.strip(np.asarray(m.alternate_ids()).astype(str))
    occ = np.asarray(m.occ, float)
    out, bad = {}, set()
    for i in range(len(m)):
        key = (ch[i], rs[i])
        if alt[i]:
            bad.add(key)
        n = nm[i]
        if el[i] in ("H", "D") and n.startswith("D"):
            n = "H" + n[1:]
        r = out.setdefault(key, (rn[i], {}))
        if n not in r[1] or occ[i] > r[1][n][1]:
            r[1][n] = (np.asarray(m.xyz[i], float), occ[i])
    return {k: v for k, v in out.items() if k not in bad}


def _dihedral(p0, p1, p2, p3):
    import numpy as np
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))


def neutron_measures(dep_m, out_m):
    """reduce3's neutron_benchmark.compare on our models: counters and hydroxyl errors."""
    import collections

    import numpy as np
    from scipy.spatial import cKDTree
    c, errors = collections.Counter(), collections.defaultdict(list)
    dep, out = _residues(dep_m), _residues(out_m)
    del_ = np.char.upper(np.char.strip(np.asarray(dep_m.element).astype(str)))
    dch = np.char.strip(np.asarray(dep_m.chain).astype(str))
    drs = np.char.strip(np.asarray(dep_m.resseq).astype(str))
    drn = np.char.strip(np.asarray(dep_m.resname).astype(str))
    dtree = cKDTree(np.asarray(dep_m.xyz, float))

    def present(atoms, name):
        return name in atoms and atoms[name][1] >= 0.5
    for key, (rn, d) in dep.items():
        if key not in out or out[key][0] != rn:
            continue
        o = out[key][1]
        if rn == "HIS" and {"ND1", "NE2"} <= set(d) and {"ND1", "NE2"} <= set(o):
            deposited = (present(d, "HD1"), present(d, "HE2"))
            if deposited != (False, False):
                c["his"] += 1
                if np.linalg.norm(o["ND1"][0] - d["ND1"][0]) <= 0.6:
                    c["his ring"] += 1
                    c["his state"] += ("HD1" in o, "HE2" in o) == deposited
        if rn in HYDROXYL:
            names = HYDROXYL[rn]
            if all(x in d and x in o for x in names) and present(d, names[3]):
                e = abs((_dihedral(*(d[x][0] for x in names)) - _dihedral(*(o[x][0] for x in names)) + 180) % 360 - 180)
                errors[rn].append(e)
                c[rn.lower()] += 1
                c[rn.lower() + " within 30"] += e <= 30
                partner, best = "none", 2.6
                for q in dtree.query_ball_point(d[names[3]][0], 2.6):
                    same = dch[q] == key[0] and drs[q] == key[1]
                    if del_[q] in ("N", "O") and not same:
                        dist = float(np.linalg.norm(dep_m.xyz[q] - d[names[3]][0]))
                        if dist < best:
                            best, partner = dist, "water" if drn[q] in WATERS else "protein"
                c["hydroxyl " + partner] += 1
                c["hydroxyl " + partner + " within 30"] += e <= 30
        if rn == "CYS" and "SG" in d and "SG" in o:
            on = any(del_[q] in METALS for q in dtree.query_ball_point(d["SG"][0], 2.9))
            group = "cys metal" if on else "cys other"
            c[group] += 1
            c[group + " agrees"] += present(d, "HG") == ("HG" in o)
    # His left with no ring hydrogen, over the whole output (not on a metal)
    oel = np.char.upper(np.char.strip(np.asarray(out_m.element).astype(str)))
    otree = cKDTree(np.asarray(out_m.xyz, float))
    och = np.char.strip(np.asarray(out_m.chain).astype(str))
    ors = np.char.strip(np.asarray(out_m.resseq).astype(str))
    orn = np.char.strip(np.asarray(out_m.resname).astype(str))
    onm = np.char.strip(np.asarray(out_m.name).astype(str))
    groups: dict = {}
    for i in np.flatnonzero(orn == "HIS"):
        groups.setdefault((och[i], ors[i]), {}).setdefault(onm[i], i)
    for at in groups.values():
        if "ND1" not in at or "NE2" not in at:
            continue
        if any(oel[q] in METALS for n in ("ND1", "NE2") for q in otree.query_ball_point(out_m.xyz[at[n]], 2.6)):
            continue
        c["his no metal"] += 1
        c["his bare"] += not ("HD1" in at or "HE2" in at)
    return c, errors


def neutron(a):
    import collections

    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from celeris import modelh, modelval as mv
    from public_record import public_arguments
    ids, _ = _ids(a)
    ccd = _ccd_lookup(a.ccd)
    configs = ("ours", "ours_write_h", "reduce")
    tot = {k: collections.Counter() for k in configs}
    err = {k: collections.defaultdict(list) for k in configs}
    per = []
    for k, pid in enumerate(ids):
        p = os.path.join(a.data, pid + ".cif")
        if not os.path.exists(p):
            continue
        try:
            dep = mv.read_model(p)
            if not (modelh._el(dep) == "H").any():
                continue
            outs = dict(ours=modelh.add_hydrogens(dep, ccd=ccd),
                        ours_write_h=modelh.add_hydrogens(dep, ccd=ccd, rotor_clearance=modelh.ROTOR_CLEARANCE,
                                                       his_both=True))
            rp = os.path.join(a.data, pid + "_h.pdb")
            if os.path.exists(rp):
                outs["reduce"] = mv.read_model(rp)
            row = dict(case="case_n%03d" % (k + 1))
            for name, om in outs.items():
                c, e = neutron_measures(dep, om)
                tot[name].update(c)
                for rn, v in e.items():
                    err[name][rn] += v
                row[name] = {k_: int(v_) for k_, v_ in c.items()}
            per.append(row)
            print(row["case"], {n: sum(v.values()) for n, v in row.items() if n != "case"}, flush=True)
        except Exception as e:     # noqa: BLE001
            print(pid, "FAILED", repr(e)[:200], flush=True)

    def pct(cfg, num, den):
        n, d = tot[cfg][num], tot[cfg][den]
        return dict(pct=round(100.0 * n / d, 1), of=int(d)) if d else None
    table = {}
    for cfg in configs:
        t = dict(entries=sum(1 for r in per if cfg in r),
                 his_protonation=pct(cfg, "his state", "his ring"), his_ring_as_deposited=pct(cfg, "his ring", "his"),
                 his_no_ring_h=pct(cfg, "his bare", "his no metal"))
        for rn in HYDROXYL:
            e = sorted(err[cfg][rn])
            t[rn.lower() + "_within_30"] = pct(cfg, rn.lower() + " within 30", rn.lower())
            t[rn.lower() + "_median_error_deg"] = round(float(e[len(e) // 2]), 1) if e else None
        for partner in ("protein", "water", "none"):
            t["hydroxyl_partner_" + partner + "_within_30"] = pct(cfg, f"hydroxyl {partner} within 30", f"hydroxyl {partner}")
        t["cys_metal_agrees"] = pct(cfg, "cys metal agrees", "cys metal")
        t["cys_other_agrees"] = pct(cfg, "cys other agrees", "cys other")
        table[cfg] = t
    print(json.dumps(table, indent=1))
    if a.out:
        rec = dict(what="hydrogens placed on neutron structures (deposited H / D removed) vs the deposited ones: modelh as "
                        "the clashscore places them, as Write with H places them (rotor_clearance, his_both), and Reduce in "
                        "phenix.molprobity 2.1; measures as reduce3's neutron benchmark",
                   date=time.strftime("%Y-%m-%d"),
                   arguments=public_arguments(dict(vars(a), ids=["<private>"], list="<private>")),
                   summary=table, entries=per)
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["select", "fetch", "phenix", "compare", "neutron"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--ccd", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--list", default="")
    ap.add_argument("--prefix", default="h", help="case ID prefix in the record")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n-na", type=int, default=150)
    ap.add_argument("--n-glycan", type=int, default=150)
    ap.add_argument("--n-metal", type=int, default=150)
    ap.add_argument("--n-water", type=int, default=0, help="select: entries with deposited waters")
    ap.add_argument("--n-ligand", type=int, default=0, help="select: entries with a non-polymer entity")
    ap.add_argument("--res-min", type=float, default=0.0, help="select: resolution range (A)")
    ap.add_argument("--res-max", type=float, default=6.0)
    ap.add_argument("--max-atoms", type=int, default=150000, help="select: deposited atoms at most")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args()
    {"select": select, "fetch": fetch, "phenix": run_phenix, "compare": compare, "neutron": neutron}[a.mode](a)


if __name__ == "__main__":
    main()
