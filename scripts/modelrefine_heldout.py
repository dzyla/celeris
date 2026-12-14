# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Held-out RefineModel vs phenix.real_space_refine (records/benchmarks/model-refine-heldout.md): new EMDB / PDB pairs,
Celeris frozen, every model scored by the same external validators (Phenix's molprobity, map_correlations, mtriage, and
cctbx's Q-score).

    python scripts/modelrefine_heldout.py select  --list L.json                      # the fixed-seed draw (RCSB + EMDB APIs)
    python scripts/modelrefine_heldout.py fetch   --list L.json --data DATA          # maps, half maps, models, AlphaFold DB models
    python scripts/modelrefine_benchmark.py prep  --list L.json --data DATA --out OUT  # <id>_dep / <id>_p1.0 starts
    python scripts/modelrefine_heldout.py afstart --list L.json --data DATA --out OUT  # <id>_af starts (AlphaFold DB, per chain)
    python scripts/modelrefine_benchmark.py ours  --list L.json --data DATA --out OUT CASE ...   # GPU (RefineModel job defaults)
    python scripts/modelrefine_heldout.py phenix  --list L.json --data DATA --out OUT CASE ...   # env PHENIX = the install
    python scripts/modelrefine_heldout.py score   --list L.json --data DATA --out OUT TAG/CASE ...
    python scripts/modelrefine_heldout.py analyze --list L.json --out OUT --record R.json [--markdown M.md]

Cases: <id>_dep, <id>_p1.0 (full map); <id>_half1_dep, <id>_half1_p1.0, <id>_half1_af (half map 1; half map 2 only scores).
Phenix is only ever run, never read.
"""
from __future__ import annotations

import argparse
import difflib
import glob
import json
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
import modelrefine_benchmark as bm  # noqa: E402

SEED = 20261117
RELEASED = ("2026-09-01", "2026-11-17")
PER_BIN = 9
HELD_OUT_CHECKS = ("9b2z", "9bi6", "9itb", "9j51")            # docs/model-refine-benchmark.md "Held-out checks"
USED_EMD_MORE = (64329, 82349)                                 # Exemplar building evaluations
AF_MIN_PLDDT, AF_MIN_COVER, AF_B, AF_FIT_CUT, AF_MIN_PAIRS = 50.0, 0.5, 60.0, 3.0, 20
PHENIX_TIMEOUT_S = 6 * 3600
STARTS_FULL, STARTS_HALF = ("dep", "p1.0"), ("half1_dep", "half1_p1.0", "half1_af")
BOOT, BOOT_SEED = 10000, 20261117
CELERIS_COMMIT = "2397d412e8e2aecb1e2609449b3dcfe88eff49af"


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def search_ids(lo, hi):
    """Single-particle EM entries in the resolution, atom and release ranges, sorted (the order the seed permutes)."""
    term = lambda attr, op, val: dict(type="terminal", service="text", parameters=dict(attribute=attr, operator=op, value=val))    # noqa: E731
    rng = lambda attr, a, b, iu=False: dict(type="terminal", service="text", parameters=dict(attribute=attr, operator="range",    # noqa: E731
                                            value={"from": a, "to": b, "include_lower": True, "include_upper": iu}))
    q = dict(query=dict(type="group", logical_operator="and", nodes=[
        term("exptl.method", "exact_match", "ELECTRON MICROSCOPY"),
        term("em_experiment.reconstruction_method", "exact_match", "SINGLE PARTICLE"),
        rng("rcsb_entry_info.resolution_combined", lo, hi),
        rng("rcsb_entry_info.deposited_atom_count", bm.ATOMS[0], bm.ATOMS[1] + 1),
        rng("rcsb_accession_info.initial_release_date", RELEASED[0], RELEASED[1], True)]),
        return_type="entry", request_options=dict(return_all_hits=True))
    r = _post("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return sorted(x["identifier"].lower() for x in r["result_set"])


GQL = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id struct{title}
 rcsb_accession_info{initial_release_date}
 pdbx_deposit_group{group_id}
 rcsb_primary_citation{pdbx_database_id_DOI pdbx_database_id_PubMed title}
 audit_author{name}
 rcsb_entry_container_identifiers{emdb_ids}
 rcsb_entry_info{deposited_atom_count deposited_polymer_monomer_count deposited_model_count resolution_combined
  polymer_entity_count_nucleic_acid branched_entity_count nonpolymer_entity_count}
 polymer_entities{entity_poly{rcsb_entity_polymer_type}
  rcsb_polymer_entity_container_identifiers{auth_asym_ids uniprot_ids}
  rcsb_cluster_membership{cluster_id identity}}}}"""


def meta(ids):
    out = {}
    for c0 in range(0, len(ids), 50):
        r = _post("https://data.rcsb.org/graphql", dict(query=GQL, variables=dict(ids=[i.upper() for i in ids[c0:c0 + 50]])))
        out.update({e["rcsb_id"].lower(): e for e in r["data"]["entries"] if e})
    return out


def relation_keys(e) -> dict:
    """What makes two entries one study: deposition group, primary citation (DOI, PubMed, or title when neither), and
    (as a pair) a 95 % sequence cluster or a UniProt accession with a shared author."""
    groups = {f"g:{g['group_id']}" for g in (e.get("pdbx_deposit_group") or []) if g.get("group_id")}
    c = e.get("rcsb_primary_citation") or {}
    cites = set()
    if c.get("pdbx_database_id_DOI"):
        cites.add("doi:" + c["pdbx_database_id_DOI"].lower())
    if c.get("pdbx_database_id_PubMed"):
        cites.add(f"pm:{c['pdbx_database_id_PubMed']}")
    if not cites and c.get("title") and c["title"].strip().lower() not in ("to be published", "?"):
        cites.add("t:" + re.sub(r"\W+", " ", c["title"].lower()).strip())
    clusters = set()
    for pe in e.get("polymer_entities") or []:
        for m in pe.get("rcsb_cluster_membership") or []:
            if m.get("identity") == 95:
                clusters.add(f"c{m['cluster_id']}")
        for u in (pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or []:
            clusters.add(f"u:{u}")         # (recent entries have no cluster membership yet: the UniProt accession too)
    authors = {a["name"].strip().lower() for a in (e.get("audit_author") or []) if a.get("name")}
    return dict(ids=groups | cites, clusters=clusters, authors=authors)


def related(k, others) -> str | None:
    for pid, o in others.items():
        if k["ids"] & o["ids"]:
            return f"same deposition group or citation as {pid.upper()}"
        if k["clusters"] & o["clusters"] and k["authors"] & o["authors"]:
            return f"same protein (95 % cluster or UniProt) and an author shared with {pid.upper()}"
    return None


def chain_uniprot(e) -> dict:
    out = {}
    for pe in e.get("polymer_entities") or []:
        if (pe.get("entity_poly") or {}).get("rcsb_entity_polymer_type") != "Protein":
            continue
        ci = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        for ch in ci.get("auth_asym_ids") or []:
            out[ch] = ci.get("uniprot_ids") or []
    return out


def select(a):
    """The rule (records/benchmarks/model-refine-heldout.md): each bin's ids sorted, permuted by default_rng(SEED + bin
    index), taken in that order; entries used before, related to them or to an earlier pick are passed over."""
    old = json.load(open(a.old))
    used = {e["pdb"] for e in old["entries"] + old.get("gt", [])} | {g["pdb"] for g in old.get("gt_skipped", [])}
    used |= set(bm.USED) | set(HELD_OUT_CHECKS)
    used_ids_only = {x.strip().lower() for x in open(a.used_ids).read().split()} if a.used_ids else set()
    um = meta(sorted(used))
    used_keys = {p: relation_keys(e) for p, e in um.items()}
    used_emd = set(bm.USED_EMD) | set(USED_EMD_MORE) | {e["emd"] for e in old["entries"] + old.get("gt", [])}
    rows, skipped, counts, picked = [], [], {}, {}
    seen = set(used_emd)
    for k, (name, (lo, hi)) in enumerate(bm.BINS.items()):
        ids = search_ids(lo, hi)
        counts[name] = len(ids)
        order = np.random.default_rng(SEED + k).permutation(len(ids))
        n = 0
        for c0 in range(0, len(order), 40):
            if n >= PER_BIN:
                break
            chunk = [ids[i] for i in order[c0:c0 + 40]]
            md = meta(chunk)
            for pid in chunk:
                if n >= PER_BIN:
                    break
                e = md.get(pid)
                if e is None:
                    skipped.append(dict(pdb=pid, bin=name, why="no RCSB record"))
                    continue
                if pid in used or pid in used_ids_only:
                    skipped.append(dict(pdb=pid, bin=name, why="used before"))
                    continue
                why, row = bm.qualify(pid, e, seen)
                if row is None:
                    skipped.append(dict(pdb=pid, bin=name, why=why))
                    continue
                if not row["halves"]:
                    skipped.append(dict(pdb=pid, bin=name, why="no half maps"))
                    continue
                kk = relation_keys(e)
                rel = related(kk, used_keys)
                if rel is None:
                    rel = related(kk, picked)
                    rel = rel and rel.replace("as ", "as this draw's ").replace("with ", "with this draw's ")
                if rel:
                    skipped.append(dict(pdb=pid, bin=name, why=rel))
                    continue
                seen.add(row["emd"])
                picked[pid] = kk
                row.update(bin=name, released=e["rcsb_accession_info"]["initial_release_date"][:10], chains_uniprot=chain_uniprot(e))
                rows.append(row)
                n += 1
                print(name, pid, row["emd"], row["res"], row["atoms"], row["box"], row["title"][:60], flush=True)
    with open(a.list, "w") as f:
        json.dump(dict(seed=SEED, released=RELEASED, date=time.strftime("%Y-%m-%d"), counts=counts, entries=rows, skipped=skipped,
                       gt=[]), f, indent=0)
    print(len(rows), "entries,", len(skipped), "passed over")


# ------------------------------------------------------------------------------------------------- data
def _download(url, path):
    bm._download(url, path)


def fetch(a):
    L = bm.load_list(a)
    for e in L["entries"]:
        if a.cases and e["pdb"] not in a.cases:
            continue
        emd = e["emd"]
        base = f"https://files.wwpdb.org/pub/emdb/structures/EMD-{emd:04d}"
        try:
            _download(f"https://files.rcsb.org/download/{e['pdb']}.cif", f"{a.data}/{e['pdb']}.cif")
            _download(f"{base}/map/emd_{emd:04d}.map.gz", f"{a.data}/emd_{emd}.map")
            for i, hf in enumerate(e["half_files"][:2]):
                _download(f"{base}/other/{hf}", f"{a.data}/emd_{emd}_half_map_{i + 1}.map")
            if not a.no_af:
                for acc in sorted({u for us in e.get("chains_uniprot", {}).values() if len(us) == 1 for u in us}):
                    p = f"{a.data}/AF_{acc}.pdb"
                    if os.path.exists(p) or os.path.exists(p + ".none"):
                        continue
                    try:
                        info = json.load(urllib.request.urlopen(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=60))
                        f1 = [x for x in info if x.get("entryId", "").endswith("-F1")] or info
                        _download(f1[0]["pdbUrl"], p)
                        with open(p + ".json", "w") as f:
                            json.dump({k: f1[0].get(k) for k in ("entryId", "latestVersion", "modelCreatedDate", "uniprotStart", "uniprotEnd",
                                                                 "pdbUrl")}, f)
                    except Exception as ex:
                        open(p + ".none", "w").write(repr(ex))
            print(e["pdb"], emd, "ok", flush=True)
        except Exception as ex:
            print(e["pdb"], emd, "FAILED", repr(ex), flush=True)


# ------------------------------------------------------------------------------------------------- starts
def first_conformer(m):
    """The first alternate conformer (by label) plus the shared atoms, labels cleared, occupancy 1 where it was split."""
    from celeris import modelval as mv
    alt = m.alternate_ids().astype(str)
    labs = sorted(set(alt) - {""})
    if not labs:
        return m
    k = mv.subset(m, (alt == "") | (alt == labs[0]))
    split = k.altloc.astype(str) != ""
    k.occ = np.where(split, 1.0, k.occ)
    k.altloc = np.full(len(k), "", dtype="U1")
    return k


def prep(a):
    """modelrefine_benchmark.prep with the deposited model at its first conformer (the readers now keep every alternate
    location; RefineModel refuses several positions per atom, and the protocol's start is the first conformer)."""
    L = bm.load_list(a)
    vp = bm.install(L)
    dep0 = vp.deposited
    vp.deposited = lambda data, name: first_conformer(dep0(data, name))
    bm.install = lambda L_: vp
    bm.prep(a)


# ------------------------------------------------------------------------------------------------- AlphaFold DB start
def _kabsch(P, Q):
    """R, t with R @ P_i + t ~ Q_i."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def afstart(a):
    """<id>_af: per protein chain with one UniProt accession and an AlphaFold DB model, the model's residues that align to
    the deposited chain's residues with the same name and CA pLDDT >= AF_MIN_PLDDT, superposed on the deposited CAs
    (Kabsch, refitted on pairs within AF_FIT_CUT A, 10 rounds), renamed to the deposited chain and numbers, B = AF_B.
    Ligands, nucleic acids, glycans and chains without a model are left out; no start when it covers under AF_MIN_COVER of
    the deposited protein residues."""
    L = bm.load_list(a)
    vp = bm.install(L)
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    os.makedirs(f"{a.out}/starts", exist_ok=True)
    log = {}
    for e in L["entries"]:
        pid = e["pdb"]
        if a.cases and pid not in a.cases:
            continue
        dep = vp.deposited(a.data, pid)
        rd = mg.residues(dep)
        prot = rd["kind"] == "protein"
        n_prot = int(prot.sum())
        ca_d = mg._atoms(dep, rd, ("CA",))["CA"]
        parts, info = [], dict(chains={}, protein_residues=n_prot)
        for ch, accs in sorted(e.get("chains_uniprot", {}).items()):
            sel = np.flatnonzero((rd["chain"] == ch) & prot & (ca_d >= 0))
            if len(sel) == 0:
                continue
            if len(accs) != 1 or not os.path.exists(f"{a.data}/AF_{accs[0]}.pdb"):
                info["chains"][ch] = "no single AlphaFold DB model"
                continue
            af = mv.read_model(f"{a.data}/AF_{accs[0]}.pdb")
            af = mv.subset(af, ~np.isin(af.element.astype(str), ("H", "D")))
            ra = mg.residues(af)
            ca_a = mg._atoms(af, ra, ("CA",))["CA"]
            okA = np.flatnonzero((ra["kind"] == "protein") & (ca_a >= 0))
            one = lambda names: "".join(mg.ONE.get(mg.AA_EXTRA.get(x, x), "X") for x in names)    # noqa: E731
            sd, sa = one(rd["name"][sel]), one(ra["name"][okA])
            pairs = []
            for b in difflib.SequenceMatcher(None, sd, sa, autojunk=False).get_matching_blocks():
                for t in range(b.size):
                    i, j = sel[b.a + t], okA[b.b + t]
                    if rd["name"][i] == ra["name"][j] and af.b[ca_a[j]] >= AF_MIN_PLDDT:
                        pairs.append((i, j))
            if len(pairs) < AF_MIN_PAIRS:
                info["chains"][ch] = f"{len(pairs)} aligned residues"
                continue
            I, J = np.array(pairs).T
            P, Q = af.xyz[ca_a[J]].astype(np.float64), dep.xyz[ca_d[I]].astype(np.float64)
            use = np.ones(len(I), bool)
            for _ in range(10):
                R, t = _kabsch(P[use], Q[use])
                d = np.linalg.norm(P @ R.T + t - Q, axis=1)
                nu = d < AF_FIT_CUT
                if nu.sum() < AF_MIN_PAIRS or (nu == use).all():
                    break
                use = nu
            R, t = _kabsch(P[use], Q[use])
            d = np.linalg.norm(P @ R.T + t - Q, axis=1)
            idx = np.concatenate([np.arange(ra["start"][j], ra["end"][j]) for j in J])
            res_of = np.concatenate([np.full(ra["end"][j] - ra["start"][j], i) for i, j in zip(I, J)])
            part = mv.subset(af, idx)
            part.xyz = (af.xyz[idx].astype(np.float64) @ R.T + t)
            part.chain = np.array([ch] * len(idx))
            part.resseq = np.asarray(rd["num"][res_of])
            part.b = np.full(len(idx), AF_B)
            part.occ = np.ones(len(idx))
            part.het = np.zeros(len(idx), bool)
            parts.append(part)
            info["chains"][ch] = dict(acc=accs[0], residues=len(I), fit_pairs=int(use.sum()), ca_rmsd=round(float(np.sqrt((d ** 2).mean())), 2))
        cover = sum(v["residues"] for v in info["chains"].values() if isinstance(v, dict))
        info["cover"] = round(cover / max(1, n_prot), 3)
        if parts and info["cover"] >= AF_MIN_COVER:
            m = _concat(parts)
            mv.write_pdb(f"{a.out}/starts/{pid}_af.pdb", m)
            rms = vp.ca_rmsd(m, dep)
            info.update(start=True, atoms=len(m), **{f"start_{k}": v for k, v in rms.items()})
        else:
            info["start"] = False
        log[pid] = info
        print(pid, json.dumps(info), flush=True)
    p = f"{a.out}/starts/af_starts.json"
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(log)
    json.dump(old, open(p, "w"), indent=1)


def _concat(parts):
    from celeris import modelval as mv
    import dataclasses
    f = {}
    for fld in dataclasses.fields(parts[0]):
        v = [getattr(p, fld.name) for p in parts]
        if isinstance(v[0], np.ndarray):
            f[fld.name] = np.concatenate(v)
        else:
            f[fld.name] = None
    return mv.Model(**f)


# ------------------------------------------------------------------------------------------------- Phenix
def _phenix_env():
    return os.environ.get("PHENIX", "/programs/phenix")


def pcall(cmd: str, cwd: str, log: str, timeout=None) -> int:
    full = f"source {_phenix_env()}/phenix_env.sh; cd {cwd}; {cmd} > {log} 2>&1"
    try:
        return subprocess.run(["bash", "-c", full], timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return -9


def _map_path(a, e, case):
    m = re.search(r"_half([12])", case)
    return f"{a.data}/emd_{e['emd']}.map" if not m else f"{a.data}/emd_{e['emd']}_half_map_{m.group(1)}.map"


def _entry(L, case):
    pid = case.split("_")[0]
    return next(e for e in L["entries"] if e["pdb"] == pid)


def phenix(a):
    """phenix.real_space_refine at its defaults (resolution = the entry's, nproc = --nproc) on the start file."""
    L = bm.load_list(a)
    vp = bm.install(L)
    tag = a.tag or "phenix"
    os.makedirs(f"{a.out}/{tag}", exist_ok=True)
    for case in a.cases:
        e = _entry(L, case)
        src = os.path.abspath(vp.start_of(a, case))
        mp = os.path.abspath(_map_path(a, e, case))
        d = os.path.abspath(f"{a.out}/{tag}/work_{case}")
        if os.path.exists(f"{a.out}/{tag}/{case}.json") and not a.force:
            continue
        os.makedirs(d, exist_ok=True)
        info = dict(case=case, cmd=f"phenix.real_space_refine <model> <map> resolution={e['res']} nproc={a.nproc} output.prefix={case}",
                    nproc=a.nproc, host_cpus=os.cpu_count())
        if not os.path.exists(src):
            info.update(rc=None, error="no start file")
        else:
            t0 = time.perf_counter()
            rc = pcall(f"phenix.real_space_refine {src} {mp} resolution={e['res']} nproc={a.nproc} output.prefix={case}", d, "rsr.log",
                       PHENIX_TIMEOUT_S)
            info.update(rc=rc, seconds=round(time.perf_counter() - t0, 1))
            outs = sorted(f for f in os.listdir(d) if "real_space_refined" in f and f.endswith((".pdb", ".cif")))
            pdbs = [f for f in outs if f.endswith(".pdb")] or outs
            if rc == 0 and pdbs:
                ext = pdbs[-1].rsplit(".", 1)[1]
                shutil.copy(f"{d}/{pdbs[-1]}", f"{a.out}/{tag}/{case}.{ext}")
                info["model"] = f"{case}.{ext}"
            else:
                info["error"] = _phenix_error(f"{d}/rsr.log", rc)
        with open(f"{a.out}/{tag}/{case}.json", "w") as f:
            json.dump(info, f, indent=1)
        print(case, json.dumps(info), flush=True)


def _phenix_error(log, rc):
    if rc == -9:
        return f"timeout after {PHENIX_TIMEOUT_S} s"
    if not os.path.exists(log):
        return f"exit {rc}, no log"
    txt = open(log, errors="replace").read()
    for pat in (r"Sorry: (.+(?:\n  .+)?)", r"RuntimeError: (.+)", r"(\w+Error: .+)"):
        m = re.findall(pat, txt)
        if m:
            return re.sub(r"\s+", " ", m[-1]).strip()[:300]
    return f"exit {rc}, no message in the log"


# ------------------------------------------------------------------------------------------------- external scoring
QSCORE_PY = r'''
import sys, json, numpy as np
from iotbx.data_manager import DataManager
from cctbx.maptbx.qscore import calc_qscore
model_f, map_f, out = sys.argv[1:4]
dm = DataManager()
dm.process_model_file(model_f); dm.process_real_map_file(map_f)
mmm = dm.get_map_model_manager(model_file=model_f, map_files=map_f)
model = mmm.model(); model.add_crystal_symmetry_if_necessary(); model = model.remove_hydrogens()
mmm.set_model(model, overwrite=True)
shells = list(np.linspace(0.1, 2.0, 20, endpoint=True))      # the program's defaults (mmtbx.development.qscore)
r = calc_qscore(mmm, selection=None, n_probes=32, rtol=0.9, shells=shells, nproc=int(sys.argv[4]))
q = r["qscore_per_atom"]
mc = model.selection("protein and (name C or name N or name CA or name O or name CB)")
from cctbx.array_family import flex
res = dict(q=float(flex.mean(q)), q_mc=float(flex.mean(q.select(mc))) if mc.count(True) else None,
           q_sc=float(flex.mean(q.select(~mc))) if (~mc).count(True) else None, n=len(q))
json.dump(res, open(out, "w"))
'''


def _mtriage_fsc(d, res):
    """Mean of the masked FSC(model map, map) of phenix.mtriage over 1 / (2 d) <= s <= 1 / d."""
    p = f"{d}/fsc_model.masked.mtriage.log"
    if not os.path.exists(p):
        return None
    c = np.loadtxt(p)
    s = (c[:, 0] >= 1 / (2 * res)) & (c[:, 0] <= 1 / res)
    return round(float(c[s, 1].mean()), 4) if s.any() else None


def _cc(txt):
    out = {}
    for k in ("CC_mask", "CC_volume", "CC_peaks", "CC_box"):
        m = re.search(k + r"\s*:\s*(-?[\d.]+)", txt)
        out[k.lower()] = float(m.group(1)) if m else None
    return out


def _map_cc(path, mp, res, d, lab) -> dict:
    """phenix.map_correlations; a model whose CRYST1 is another map's box (a half map boxed differently from the full
    map) stops it on a symmetry conflict: then again with ignore_symmetry_conflicts=True (recorded)."""
    rc = pcall(f"phenix.map_correlations {path} {mp} resolution={res}", d, f"cc_{lab}.log")
    t = open(f"{d}/cc_{lab}.log", errors="replace").read() if os.path.exists(f"{d}/cc_{lab}.log") else ""
    out = {}
    if rc != 0 and "symmetry conflicts" in t:
        rc = pcall(f"phenix.map_correlations {path} {mp} resolution={res} ignore_symmetry_conflicts=True", d, f"cc_{lab}.log")
        t = open(f"{d}/cc_{lab}.log", errors="replace").read() if os.path.exists(f"{d}/cc_{lab}.log") else ""
        out[f"cc_ignore_symmetry_{lab}"] = True
    out.update({f"{k}_{lab}": v for k, v in _cc(t).items()})
    out[f"cc_rc_{lab}"] = rc
    return out


def rescore_cc(a):
    """TAG/CASE: map_correlations again where a stored score has none (the symmetry-conflict retry of _map_cc)."""
    L = bm.load_list(a)
    for item in a.cases:
        tag, case = item.split("/", 1)
        sp = f"{a.out}/scores/{tag}__{case}.json"
        s = json.load(open(sp))
        e = _entry(L, case)
        path = next(os.path.abspath(p) for p in (f"{a.out}/{tag}/{case}.pdb", f"{a.out}/{tag}/{case}.cif") if os.path.exists(p))
        d = os.path.abspath(f"{a.out}/scores/work_{tag}__{case}")
        maps = dict(full=f"{a.data}/emd_{e['emd']}.map", h1=f"{a.data}/emd_{e['emd']}_half_map_1.map", h2=f"{a.data}/emd_{e['emd']}_half_map_2.map")
        for lab, mp in maps.items():
            if s.get(f"cc_mask_{lab}") is None:
                s.update(_map_cc(path, os.path.abspath(mp), e["res"], d, lab))
        if s.get("cc_mask_h1") is not None and s.get("cc_mask_h2") is not None:
            s["cc_work_minus_free"] = round(s["cc_mask_h1"] - s["cc_mask_h2"], 4)
        json.dump(s, open(sp, "w"), indent=1)
        print(item, {k: v for k, v in s.items() if k.startswith("cc_")}, flush=True)


def parse_molprobity(text: str) -> dict:
    out = {}
    pats = dict(rama_out=r"Ramachandran outliers\s*=\s*([\d.]+)", rama_fav=r"favored\s*=\s*([\d.]+)",
                rot_out=r"Rotamer outliers\s*=\s*([\d.]+)", cbeta=r"C-beta deviations\s*=\s*(\d+)", clash=r"Clashscore\s*=\s*([\d.]+)",
                bond=r"RMS\(bonds\)\s*=\s*([\d.]+)", angle=r"RMS\(angles\)\s*=\s*([\d.]+)", molprobity=r"MolProbity score\s*=\s*([\d.]+)",
                cablam_out=r"CaBLAM outliers\s*=\s*([\d.]+)", rama_z=r"whole:\s*(-?[\d.]+)")
    for k, p in pats.items():
        m = re.search(p, text)
        if m:
            out[k] = float(m.group(1))
    return out


def score(a):
    """TAG/CASE: phenix.molprobity; phenix.map_correlations against the full map and both halves; cctbx Q-score against the
    full map (and half 2 for half-map runs); phenix.mtriage FSC against both halves (half-map runs); C-alpha RMSD to deposited."""
    L = bm.load_list(a)
    vp = bm.install(L)
    dep0 = vp.deposited
    vp.deposited = lambda data, name: first_conformer(dep0(data, name))
    from celeris import modelval as mv
    os.makedirs(f"{a.out}/scores", exist_ok=True)
    qpy = os.path.abspath(f"{a.out}/scores/qscore_cctbx.py")
    open(qpy, "w").write(QSCORE_PY)
    for item in a.cases:
        tag, case = item.split("/", 1)
        name = f"{tag}__{case}"
        sp = f"{a.out}/scores/{name}.json"
        if os.path.exists(sp) and not a.force:
            continue
        e = _entry(L, case)
        cands = [f"{a.out}/{tag}/{case}.{x}" for x in ("pdb", "cif")]
        path = next((os.path.abspath(p) for p in cands if os.path.exists(p)), None)
        s = dict(tag=tag, case=case)
        if path is None:
            s["error"] = "no model"
            json.dump(s, open(sp, "w"), indent=1)
            continue
        d = os.path.abspath(f"{a.out}/scores/work_{name}")
        os.makedirs(d, exist_ok=True)
        res = e["res"]
        full = os.path.abspath(f"{a.data}/emd_{e['emd']}.map")
        h = [os.path.abspath(f"{a.data}/emd_{e['emd']}_half_map_{i}.map") for i in (1, 2)]
        half_run = "_half1" in case
        t0 = time.perf_counter()
        s["mp_rc"] = pcall(f"phenix.molprobity {path} keep_hydrogens=False outliers_only=True output.prefix=mp coot=False probe_dots=False",
                           d, "mp.log")
        txt = "".join(open(f"{d}/{f}", errors="replace").read() for f in ("mp.out", "mp.log") if os.path.exists(f"{d}/{f}"))
        s.update(parse_molprobity(txt))
        for lab, mp in (("full", full), ("h1", h[0]), ("h2", h[1])):
            s.update(_map_cc(path, mp, res, d, lab))
        for lab, mp in [("full", full)] + ([("h2", h[1])] if half_run else []):
            rc = pcall(f"phenix.python {qpy} {path} {mp} {d}/q_{lab}.json {a.nproc}", d, f"q_{lab}.log")
            if os.path.exists(f"{d}/q_{lab}.json"):
                s.update({f"{k}_{lab}": v for k, v in json.load(open(f"{d}/q_{lab}.json")).items() if k != "n"})
            s[f"q_rc_{lab}"] = rc
        if half_run:
            for lab, mp in (("h1", h[0]), ("h2", h[1])):
                w = f"{d}/mt_{lab}"
                os.makedirs(w, exist_ok=True)
                s[f"mt_rc_{lab}"] = pcall(f"phenix.mtriage {mp} {path} resolution={res}", w, "mt.log")
                s[f"fsc_{lab}"] = _mtriage_fsc(w, res)
            if s.get("fsc_h1") is not None and s.get("fsc_h2") is not None:
                s["fsc_work_minus_free"] = round(s["fsc_h1"] - s["fsc_h2"], 4)
            if s.get("cc_mask_h1") is not None and s.get("cc_mask_h2") is not None:
                s["cc_work_minus_free"] = round(s["cc_mask_h1"] - s["cc_mask_h2"], 4)
        try:
            md = mv.read_model(path)
            md = mv.subset(md, ~np.isin(md.element.astype(str), ("H", "D")))
            s.update(vp.ca_rmsd(md, vp.deposited(a.data, e["pdb"])))
            s["atoms"] = len(md)
        except Exception as ex:
            s["ca_error"] = repr(ex)
        s["score_seconds"] = round(time.perf_counter() - t0, 1)
        json.dump(s, open(sp, "w"), indent=1)
        print(name, json.dumps(s), flush=True)


# ------------------------------------------------------------------------------------------------- analysis
METRICS = [  # key, label, higher is better (None: no direction), sets it is read on
    ("fsc_h2", "Free FSC (half 2)", True), ("cc_mask_h2", "Free CC_mask (half 2)", True), ("q_h2", "Free Q (half 2)", True),
    ("fsc_work_minus_free", "FSC work - free", False), ("cc_mask_full", "CC_mask (full map)", True), ("q_full", "Q (full map)", True),
    ("molprobity", "MolProbity score", False), ("clash", "Clashscore", False), ("rama_out", "Rama outliers %", False),
    ("rama_fav", "Rama favoured %", True), ("rot_out", "Rotamer outliers %", False),
    ("rama_z", "Rama-Z (whole)", None), ("bond", "RMS bonds (A)", None), ("angle", "RMS angles (deg)", None),
    ("ca_rmsd", "CA RMSD to deposited (A)", None), ("seconds", "Wall time (s)", False)]
FREE_ONLY = ("fsc_h2", "cc_mask_h2", "q_h2", "fsc_work_minus_free")
SETS = {"A: half 1, AlphaFold DB start": ("half1_af",), "B: half 1, deposited / perturbed": ("half1_dep", "half1_p1.0"),
        "C: full map, deposited / perturbed": ("dep", "p1.0")}


def _boot_median(d: np.ndarray, cl: np.ndarray, rng) -> tuple:
    """Median of paired differences; 95 % percentile interval resampling entries (clusters) with replacement."""
    u = np.unique(cl)
    groups = [d[cl == c] for c in u]
    meds = np.empty(BOOT)
    for b in range(BOOT):
        pick = rng.integers(0, len(u), len(u))
        meds[b] = np.median(np.concatenate([groups[i] for i in pick]))
    return float(np.median(d)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def _load(out, tag, case):
    p = f"{out}/scores/{tag}__{case}.json"
    s = json.load(open(p)) if os.path.exists(p) else None
    j = f"{out}/{tag}/{case}.json"
    r = json.load(open(j)) if os.path.exists(j) else None
    return s, r


def analyze(a):
    from public_record import public_arguments
    L = bm.load_list(a)
    af = json.load(open(f"{a.out}/starts/af_starts.json")) if os.path.exists(f"{a.out}/starts/af_starts.json") else {}
    flow, runs = [], []
    for e in L["entries"]:
        for st in STARTS_FULL + STARTS_HALF:
            case = f"{e['pdb']}_{st}"
            row = dict(entry=e["pdb"], bin=e["bin"], start=st, case=case)
            if st == "half1_af" and not af.get(e["pdb"], {}).get("start"):
                row["not_attempted"] = "no AlphaFold DB start (" + (f"cover {af[e['pdb']]['cover']}" if e["pdb"] in af else "not built") + ")"
                flow.append(row)
                continue
            for tag, lab in ((a.tag or "celeris", "ours"), (a.from_tag or "phenix", "phenix")):
                s, r = _load(a.out, tag, case)
                ok = r is not None and not r.get("error") and (r.get("rc", 0) == 0)
                row[f"{lab}_completed"] = ok
                err = None if ok else (r or {}).get("error", "not run")
                wl = f"{a.out}/{tag}/work_{case}/rsr.log"
                if not ok and lab == "phenix" and os.path.exists(wl):
                    err = _phenix_error(wl, (r or {}).get("rc"))
                row[f"{lab}_error"] = err
                if ok and r.get("seconds") is not None:
                    row[f"{lab}_seconds"] = r["seconds"]
                    row[f"{lab}_device"] = r.get("device")
                sc = ok and s is not None and s.get("molprobity") is not None and s.get("cc_mask_full") is not None
                row[f"{lab}_scored"] = bool(sc)
                if sc:
                    row[lab] = {k: s.get(k) for k, _l, _h in METRICS if k != "seconds"}
                    row[lab]["seconds"] = r.get("seconds")
            flow.append(row)
    rng = np.random.default_rng(BOOT_SEED)
    summary = {}
    for sname, starts in SETS.items():
        rows = [r for r in flow if r["start"] in starts and r.get("ours_scored") and r.get("phenix_scored")]
        summary[sname] = dict(runs=len(rows), entries=len({r["entry"] for r in rows}), metrics={})
        for k, lab, hb in METRICS:
            if starts == ("dep", "p1.0") and k in FREE_ONLY:          # (a full-map run has seen both halves)
                continue
            pr = [(r["ours"].get(k), r["phenix"].get(k), r["entry"]) for r in rows]
            pr = [p for p in pr if p[0] is not None and p[1] is not None]
            if len(pr) < 3:
                continue
            o, p, cl = np.array([x[0] for x in pr], float), np.array([x[1] for x in pr], float), np.array([x[2] for x in pr])
            d = o - p
            med, lo, hi = _boot_median(d, cl, rng)
            better = None if hb is None else int(((d > 0) if hb else (d < 0)).sum())
            worse = None if hb is None else int(((d < 0) if hb else (d > 0)).sum())
            summary[sname]["metrics"][k] = dict(label=lab, n=len(d), entries=len(set(cl)), median_ours=float(np.median(o)),
                                                median_phenix=float(np.median(p)), median_diff=med, ci95=[lo, hi], ours_better=better,
                                                ours_worse=worse)
    by_bin = {}
    for b in bm.BINS:
        for sname, starts in SETS.items():
            rows = [r for r in flow if r["bin"] == b and r["start"] in starts and r.get("ours_scored") and r.get("phenix_scored")]
            for k in ("fsc_h2", "cc_mask_full", "q_full", "molprobity"):
                if starts == ("dep", "p1.0") and k in FREE_ONLY:
                    continue
                pr = [(r["ours"].get(k), r["phenix"].get(k), r["entry"]) for r in rows if r["ours"].get(k) is not None and r["phenix"].get(k) is not None]
                if len(pr) < 3:
                    continue
                d = np.array([x[0] - x[1] for x in pr])
                med, lo, hi = _boot_median(d, np.array([x[2] for x in pr]), rng)
                by_bin.setdefault(b, {}).setdefault(sname, {})[k] = dict(n=len(d), median_ours=float(np.median([x[0] for x in pr])),
                                                                       median_phenix=float(np.median([x[1] for x in pr])),
                                                                       median_diff=med, ci95=[lo, hi])
    import hashlib
    rec = dict(record="model-refine-heldout", date=time.strftime("%Y-%m-%d"), arguments=public_arguments(a), seed=SEED,
               celeris_commit=CELERIS_COMMIT, phenix="2.1-6048",
               script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
               released=RELEASED, entries=[{k: e[k] for k in ("pdb", "emd", "res", "atoms", "bin", "released")} for e in L["entries"]],
               passed_over=len(L["skipped"]), af_starts=af, flow=flow, summary=summary, by_bin=by_bin, bootstrap=dict(n=BOOT, seed=BOOT_SEED))
    json.dump(rec, open(a.record, "w"), indent=1, default=str)
    if a.markdown:
        open(a.markdown, "w").write(markdown(rec))


def _f(v, k):
    if v is None:
        return "-"
    if k in ("seconds",):
        return f"{v:.0f}"
    if k in ("bond",):
        return f"{v:.4f}"
    if k in ("clash", "rama_z", "rama_out", "rama_fav", "rot_out", "angle", "ca_rmsd", "molprobity"):
        return f"{v:.2f}"
    return f"{v:.3f}"


def markdown(rec) -> str:
    out = []
    fl = rec["flow"]
    out.append("### Flow\n\n| Set | Starts | Runs planned | Not attempted | Celeris completed | Phenix completed | Celeris scored | Phenix scored | Analysed (both) |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for sname, starts in SETS.items():
        rows = [r for r in fl if r["start"] in starts]
        na = sum(1 for r in rows if r.get("not_attempted"))
        att = [r for r in rows if not r.get("not_attempted")]
        c = lambda k: sum(1 for r in att if r.get(k))    # noqa: E731
        both = sum(1 for r in att if r.get("ours_scored") and r.get("phenix_scored"))
        out.append(f"| {sname.split(':')[0]} | {', '.join(starts)} | {len(rows)} | {na} | {c('ours_completed')} | {c('phenix_completed')} | "
                   f"{c('ours_scored')} | {c('phenix_scored')} | {both} ({len({r['entry'] for r in att if r.get('ours_scored') and r.get('phenix_scored')})} entries) |")
    out.append("\nFailures:\n\n| Run | Program | Reason |\n|---|---|---|")
    for r in fl:
        if r.get("not_attempted"):
            out.append(f"| {r['case']} | both | {r['not_attempted']} |")
            continue
        for lab, name in (("ours", "Celeris"), ("phenix", "Phenix")):
            if not r.get(f"{lab}_completed"):
                out.append(f"| {r['case']} | {name} | {str(r.get(f'{lab}_error'))[:160]} |")
            elif not r.get(f"{lab}_scored"):
                out.append(f"| {r['case']} | {name} | completed, not scored |")
    for sname, S in rec["summary"].items():
        out.append(f"\n### {sname}: {S['runs']} runs on {S['entries']} entries\n")
        out.append("| Metric | Runs | Median Celeris | Median Phenix | Median paired difference (C - P) | 95 % CI (entries resampled) | Celeris better / worse |")
        out.append("|---|---|---|---|---|---|---|")
        for k, m in S["metrics"].items():
            bw = "-" if m["ours_better"] is None else f"{m['ours_better']} / {m['ours_worse']}"
            out.append(f"| {m['label']} | {m['n']} | {_f(m['median_ours'], k)} | {_f(m['median_phenix'], k)} | {_f(m['median_diff'], k)} | "
                       f"{_f(m['ci95'][0], k)} to {_f(m['ci95'][1], k)} | {bw} |")
    out.append("\n### By bin (median Celeris / Phenix, paired difference and 95 % CI)\n")
    out.append("| Bin | Set | Metric | Runs | Celeris / Phenix | Difference | 95 % CI |\n|---|---|---|---|---|---|---|")
    for b, D in rec["by_bin"].items():
        for sname, M in D.items():
            for k, m in M.items():
                out.append(f"| {b} | {sname.split(':')[0]} | {k} | {m['n']} | {_f(m['median_ours'], k)} / {_f(m['median_phenix'], k)} | "
                           f"{_f(m['median_diff'], k)} | {_f(m['ci95'][0], k)} to {_f(m['ci95'][1], k)} |")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("select", "fetch", "prep", "afstart", "phenix", "score", "rescore_cc", "analyze"))
    p.add_argument("--list", required=True)
    p.add_argument("--old", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "modelrefine_benchmark.json"))
    p.add_argument("--used-ids", dest="used_ids", default="", help="select: a file of further PDB ids to pass over (ids only)")
    p.add_argument("--data", default="")
    p.add_argument("--out", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--from-tag", dest="from_tag", default="")
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--no-af", dest="no_af", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--record", default="")
    p.add_argument("--markdown", default="")
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    {"select": select, "fetch": fetch, "prep": prep, "afstart": afstart, "phenix": phenix, "score": score, "rescore_cc": rescore_cc, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
