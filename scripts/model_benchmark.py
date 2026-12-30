# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Atomic-model job types on 20 EMDB entries of six kinds (records/benchmarks/model-benchmark.md, protocol
and results): RefineModel against phenix.real_space_refine, FitModel placement in both hands, ModelFromSequence
placement, ModelValidate's numbers against Phenix's, and FitModel / ModelFromSequence on DensityModify maps of the
symmetric entries.

    python scripts/model_benchmark.py select  --list L.json --used-ids IDS.txt       # the fixed-seed draw (RCSB, EMDB APIs)
    python scripts/model_benchmark.py fetch   --list L.json --data DATA              # maps, half maps, models, AFDB, FASTA, XML
    python scripts/model_benchmark.py prep    --list L.json --data DATA --out OUT    # starts: <id>_dep / _p1.0 / _af
    python scripts/model_benchmark.py project --list L.json --data DATA --out OUT ID ...   # project + ImportMap jobs
    python scripts/model_benchmark.py refine  --list L.json --data DATA --out OUT ID ...   # RefineModel jobs (GPU queue)
    python scripts/model_benchmark.py fit     --list L.json --data DATA --out OUT ID ...   # FitModel jobs + scoring
    python scripts/model_benchmark.py seq     --list L.json --data DATA --out OUT ID ...   # seqmodel_eval (GPU ledger)
    python scripts/model_benchmark.py sym     --list L.json --data DATA --out OUT ID ...   # DensityModify + FitModel +
                                                                                           # ModelFromSequence jobs
    python scripts/model_benchmark.py pairs   --list L.json --pairs P.csv            # validation_benchmark.py's pair list
    python scripts/modelrefine_heldout.py phenix / score ...                          # Phenix runs, external scoring
    python scripts/model_benchmark.py analyze --list L.json --out OUT --val VALOUT --record R.json [--markdown M.md]

Jobs run in one project per entry (OUT/projects/<id>) through the project queue (api.Project.run, wait=True): each in
its own process, its GPU from the machine's ledger. Results are copied where modelrefine_heldout.py's scorer reads
them: OUT/celeris/<case>.pdb + <case>.json (and OUT/start/<case>.pdb, the start of each half-map run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import modelrefine_benchmark as bm  # noqa: E402
import modelrefine_heldout as hm  # noqa: E402

SEED = 20261121
RELEASED = ("2026-05-01", "2026-08-31")
ATOMS = (2000, 40000)
BINS = {"fine": (2.0, 3.2, False), "coarse": (3.2, 4.5, True)}     # (lower, upper, upper included); lower included
SYM_HIGH = ["C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14", "D2", "D3", "D4", "D5", "D6", "D7",
            "D8", "T", "O"]
O_SCAN = 300                       # glycoproteins whose mmCIF is read for an O-linked sugar before the slot is given up
SUGAR_C1 = ("C1",)
STARTS = ("half1_af", "half1_p1.0", "p1.0")
FIT_MAX_ENTITIES, FIT_MIN_PROT, FIT_MIN_NA, FIT_OK_A = 4, 50, 20, 2.0
FSC_TOL, MP_TOL, RAMA_TOL, CC_TOL = 0.005, 0.10, 0.5, 0.005     # the per-entry rule of arm A (protocol)
DROP_WARN = 0.01                   # arm A warning bar: free FSC below the start's by more than this needs a warning


def _T(attr, op, val, neg=False):
    return dict(type="terminal", service="text", parameters=dict(attribute=attr, operator=op, value=val, negation=neg))


def _R(attr, lo, hi, iu=True):
    return dict(type="terminal", service="text", parameters=dict(attribute=attr, operator="range",
                                                                 value={"from": lo, "to": hi, "include_lower": True, "include_upper": iu}))


PROTEIN_ONLY = _T("rcsb_entry_info.selected_polymer_entity_types", "exact_match", "Protein (only)")
CATS = [  # name, slots [(pool, bin)], RCSB nodes per pool
    ("symmetric", [("c3", "fine"), ("high", "coarse"), ("high", "fine")],
     dict(c3=[_T("em_single_particle_entity.point_symmetry", "exact_match", "C3")],
          high=[_T("em_single_particle_entity.point_symmetry", "in", SYM_HIGH)])),
    ("protein-DNA", [("any", "fine"), ("any", "coarse")],
     dict(any=[_T("rcsb_entry_info.polymer_entity_count_DNA", "greater_or_equal", 1),
               _T("rcsb_entry_info.polymer_entity_count_protein", "greater_or_equal", 1)])),
    ("protein-RNA", [("any", "fine"), ("any", "coarse")],
     dict(any=[_T("rcsb_entry_info.polymer_entity_count_RNA", "greater_or_equal", 1),
               _T("rcsb_entry_info.polymer_entity_count_protein", "greater_or_equal", 1),
               _T("rcsb_entry_info.polymer_entity_count_DNA", "equals", 0)])),
    ("glycoprotein", [("olink", "fine"), ("any", "coarse"), ("any", "fine")],
     dict(olink=[_T("rcsb_entry_info.branched_entity_count", "greater_or_equal", 1)],
          any=[_T("rcsb_entry_info.branched_entity_count", "greater_or_equal", 1)])),
    ("modified residue + ligand", [("any", "fine"), ("any", "coarse")],
     dict(any=[_T("rcsb_polymer_entity_feature_summary.type", "exact_match", "non_standard_monomer"),
               _T("rcsb_entry_info.nonpolymer_entity_count", "greater_or_equal", 1)])),
    ("membrane", [("any", "fine"), ("any", "coarse"), ("any", "fine"), ("any", "coarse")],
     dict(any=[_T("struct_keywords.pdbx_keywords", "contains_phrase", "MEMBRANE PROTEIN"), PROTEIN_ONLY])),
    ("soluble", [("any", "fine"), ("any", "coarse"), ("any", "fine"), ("any", "coarse")],
     dict(any=[PROTEIN_ONLY, _T("struct_keywords.pdbx_keywords", "contains_phrase", "MEMBRANE PROTEIN", True),
               _T("rcsb_entry_info.branched_entity_count", "equals", 0)])),
]

GQL = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id struct{title} struct_keywords{pdbx_keywords}
 rcsb_accession_info{initial_release_date}
 pdbx_deposit_group{group_id}
 rcsb_primary_citation{pdbx_database_id_DOI pdbx_database_id_PubMed title}
 audit_author{name}
 rcsb_entry_container_identifiers{emdb_ids}
 em_single_particle_entity{point_symmetry}
 rcsb_entry_info{deposited_atom_count deposited_polymer_monomer_count deposited_model_count resolution_combined
  polymer_entity_count_nucleic_acid polymer_entity_count_DNA polymer_entity_count_RNA branched_entity_count nonpolymer_entity_count}
 polymer_entities{rcsb_id entity_poly{rcsb_entity_polymer_type nstd_monomer pdbx_seq_one_letter_code}
  rcsb_polymer_entity_container_identifiers{auth_asym_ids uniprot_ids}
  rcsb_cluster_membership{cluster_id identity}}}}"""


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                txt = r.read()
            return json.loads(txt) if txt else {}
        except Exception:                                   # noqa: BLE001
            if k == 3:
                raise
            time.sleep(10 * (k + 1))


def search(nodes, lo, hi, iu) -> list:
    q = dict(query=dict(type="group", logical_operator="and", nodes=[
        _T("exptl.method", "exact_match", "ELECTRON MICROSCOPY"),
        _T("em_experiment.reconstruction_method", "exact_match", "SINGLE PARTICLE"),
        _R("rcsb_entry_info.resolution_combined", lo, hi, iu),
        _R("rcsb_entry_info.deposited_atom_count", ATOMS[0], ATOMS[1]),
        _R("rcsb_accession_info.initial_release_date", RELEASED[0], RELEASED[1])] + nodes),
        return_type="entry", request_options=dict(return_all_hits=True))
    r = _post("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return sorted(x["identifier"].lower() for x in (r.get("result_set") or []))


def meta(ids) -> dict:
    out = {}
    for c0 in range(0, len(ids), 50):
        r = _post("https://data.rcsb.org/graphql", dict(query=GQL, variables=dict(ids=[i.upper() for i in ids[c0:c0 + 50]])))
        out.update({e["rcsb_id"].lower(): e for e in (r.get("data") or {}).get("entries") or [] if e})
    return out


# ------------------------------------------------------------------------------------------------- used before
ID_RE = re.compile(r"(?<![a-z0-9])([1-9][a-z0-9]{3})(?![a-z0-9])")
EMD_RE = re.compile(r"emd[-_ ]?(\d{4,5})(?!\d)|\"emd\"\s*:\s*(\d{4,5})")
SCAN = ("docs", "scripts", "tests", "celeris")   # (--scan-extra adds folders: the recorded draw also scanned
                                                # our own records, which are not distributed)
RELATION_FILES = ("tests/data/modelrefine_benchmark.json", "records/data/model-refine-heldout.json",
                  "records/data/sidechain-heldout.json", "records/benchmarks/denmod-vs-phenix.md",
                  "docs/model-from-sequence.md", "docs/validation-agreement.md", "scripts/data/validation_pairs.csv")


def repo_ids(root=ROOT, extra=()) -> tuple:
    """Every PDB-id-like token and EMDB id named in the repository's docs, records, scripts, tests and package (an
    over-count: any 4-character token starting with a digit; harmless, it only passes more candidates over)."""
    pdb, emd = set(), set()
    for top in (*SCAN, *extra):
        if not os.path.isdir(os.path.join(root, top)):
            sys.exit(f"--scan-extra {top}: no such folder under {root}")
        for dp, _dn, fn in os.walk(os.path.join(root, top)):
            if "__pycache__" in dp or "/node_modules" in dp:
                continue
            for f in fn:
                if not f.endswith((".md", ".json", ".csv", ".txt", ".py", ".tex", ".js", ".html", ".yaml")):
                    continue
                if os.path.basename(f) == os.path.basename(__file__) or "model-benchmark-2026-11" in f:
                    continue                              # (this benchmark's own files)
                try:
                    t = open(os.path.join(dp, f), errors="replace").read().lower()
                except OSError:
                    continue
                pdb |= set(ID_RE.findall(t))
                for a_, b_ in EMD_RE.findall(t):
                    emd.add(int(a_ or b_))
    return pdb, emd


def relation_ids(root=ROOT) -> set:
    out = set(bm.USED) | set(hm.HELD_OUT_CHECKS)
    for f in RELATION_FILES:
        p = os.path.join(root, f)
        if os.path.exists(p):
            out |= {x for x in ID_RE.findall(open(p, errors="replace").read().lower()) if re.search(r"[a-z]", x)}
    return out


# ------------------------------------------------------------------------------------------------- select
STD = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR",
       "TRP", "TYR", "VAL", "A", "C", "G", "U", "DA", "DC", "DG", "DT", "HOH"}


def cif_loop(cif_text: str, cat: str) -> list:
    """The rows of one mmCIF category as dicts (loop form; the single-row form gives one row)."""
    lines = cif_text.splitlines()
    rows = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].startswith(f"_{cat}."):
            cols, i = [], i + 1
            while i < len(lines) and lines[i].startswith(f"_{cat}."):
                cols.append(lines[i].split(".", 1)[1].strip())
                i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith(("#", "_", "loop_")):
                if lines[i].startswith(";"):                   # a multi-line text field
                    txt, i = [lines[i][1:]], i + 1
                    while i < len(lines) and not lines[i].startswith(";"):
                        txt.append(lines[i])
                        i += 1
                    buf.append(" ".join(txt))
                elif lines[i].strip():
                    buf += shlex.split(lines[i], posix=True)
                while len(buf) >= len(cols):
                    rows.append(dict(zip(cols, buf[:len(cols)])))
                    buf = buf[len(cols):]
                i += 1
            return rows
        if lines[i].startswith(f"_{cat}."):                  # single-row form
            row = {}
            while i < len(lines) and lines[i].startswith(f"_{cat}."):
                k, _, v = lines[i].partition(" ")
                row[k.split(".", 1)[1]] = " ".join(shlex.split(v)) if v.strip() else ""
                i += 1
            return [row]
        i += 1
    return rows


def o_glycans(cif_text: str) -> list:
    """Covalent links from Ser OG / Thr OG1 to C1 of a saccharide (its _chem_comp.type names a saccharide)."""
    sugar = {r.get("id") for r in cif_loop(cif_text, "chem_comp") if "saccharide" in str(r.get("type", "")).lower()}
    out = []
    for r in cif_loop(cif_text, "struct_conn"):
        if r.get("conn_type_id") != "covale":
            continue
        p = [(r.get("ptnr1_label_comp_id"), r.get("ptnr1_label_atom_id")), (r.get("ptnr2_label_comp_id"), r.get("ptnr2_label_atom_id"))]
        for (ca, aa), (cb, ab) in (p, p[::-1]):
            if (ca, aa) in (("SER", "OG"), ("THR", "OG1")) and ab in SUGAR_C1 and cb in sugar:
                out.append(f"{ca}-{cb}")
    return out


def modified(e) -> list:
    """The non-standard monomers named in the polymer sequences (parenthesised CCD codes), UNK left out."""
    out = set()
    for pe in e.get("polymer_entities") or []:
        ep = pe.get("entity_poly") or {}
        if ep.get("nstd_monomer") == "yes":
            out |= set(re.findall(r"\(([A-Z0-9]{1,5})\)", ep.get("pdbx_seq_one_letter_code") or "")) - {"UNK", "DN", "N"}
    return sorted(out)


def entities(e) -> list:
    out = []
    for pe in e.get("polymer_entities") or []:
        ci = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        ep = pe.get("entity_poly") or {}
        out.append(dict(entity=pe.get("rcsb_id"), type=ep.get("rcsb_entity_polymer_type"), chains=ci.get("auth_asym_ids") or [],
                        uniprot=ci.get("uniprot_ids") or [], length=len(re.sub(r"\([A-Z0-9]+\)", "X", ep.get("pdbx_seq_one_letter_code") or ""))))
    return out


def select(a):
    """The protocol's draw: per category and slot, the pool's ids sorted, permuted by default_rng(SEED + 100 x category
    + 10 x pool + bin), taken in that order; everything passed over is recorded with its reason."""
    used_pdb, used_emd = repo_ids(extra=a.scan_extra)
    used_only = {x.strip().lower() for x in open(a.used_ids).read().split()} if a.used_ids else set()
    rel = sorted(relation_ids())
    rm = hm.meta(rel)
    used_keys = {p: hm.relation_keys(e) for p, e in rm.items()}
    rows, skipped, counts, picked = [], [], {}, {}
    seen_emd = set(used_emd)
    pools = {}
    for ci, (cat, slots, nodes) in enumerate(CATS):
        for si, (pool, bname) in enumerate(slots):
            key = (cat, pool, bname)
            if key not in pools:
                lo, hi, iu = BINS[bname]
                ids = search(nodes[pool], lo, hi, iu)
                pi = list(nodes).index(pool)
                bi = list(BINS).index(bname)
                order = np.random.default_rng(SEED + 100 * ci + 10 * pi + bi).permutation(len(ids))
                pools[key] = dict(ids=[ids[i] for i in order], pos=0, scanned_o=0)
                counts[f"{cat} / {pool} / {bname}"] = len(ids)
            P = pools[key]
            got = None
            while got is None and P["pos"] < len(P["ids"]):
                chunk = P["ids"][P["pos"]:P["pos"] + 40]
                md = meta(chunk)
                for pid in chunk:
                    P["pos"] += 1
                    why = None
                    e = md.get(pid)
                    if e is None:
                        why = "no RCSB record"
                    elif pid in picked:
                        why = "picked earlier in this draw"
                    elif pid in used_pdb or pid in used_only:
                        why = "used before (named in the repository or the ids-only list)"
                    if why is None:
                        why, row = bm.qualify(pid, e, seen_emd)
                        if row is not None and not row["halves"]:
                            why, row = "no half maps", None
                        if row is not None:
                            kk = hm.relation_keys(e)
                            r_ = hm.related(kk, used_keys)
                            if r_ is None:
                                r_ = hm.related(kk, picked)
                                r_ = r_ and "this draw: " + r_
                            if r_:
                                why, row = r_, None
                        if row is not None and pool == "olink":
                            if P["scanned_o"] >= O_SCAN:
                                why, row = f"O-glycan scan limit ({O_SCAN}) reached", None
                            else:
                                P["scanned_o"] += 1
                                try:
                                    txt = urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.cif", timeout=120).read().decode(errors="replace")
                                    og = o_glycans(txt)
                                except Exception as ex:             # noqa: BLE001
                                    og, why = [], f"mmCIF unreadable: {ex}"
                                if og:
                                    row["o_glycans"] = og
                                elif why is None:
                                    why, row = "no O-linked sugar in the deposited model", None
                        if row is not None and cat == "modified residue + ligand":
                            mods = modified(e)
                            if not mods:
                                why, row = "no modified residue in the polymer sequence (UNK only)", None
                            else:
                                row["modified"] = mods
                    if why is not None:
                        if why not in ("picked earlier in this draw",):
                            skipped.append(dict(pdb=pid, category=cat, pool=pool, bin=bname, why=why))
                        continue
                    sym = sorted({x.get("point_symmetry") for x in e.get("em_single_particle_entity") or [] if x.get("point_symmetry")})
                    row.update(category=cat, slot=si + 1, pool=pool, bin=bname, sym=(sym[0] if len(sym) == 1 else (sym or ["C1"])[0]),
                               released=e["rcsb_accession_info"]["initial_release_date"][:10],
                               keywords=(e.get("struct_keywords") or {}).get("pdbx_keywords"),
                               chains_uniprot=hm.chain_uniprot(e), entities=entities(e),
                               dna=(e["rcsb_entry_info"].get("polymer_entity_count_DNA") or 0),
                               rna=(e["rcsb_entry_info"].get("polymer_entity_count_RNA") or 0))
                    seen_emd.add(row["emd"])
                    picked[pid] = hm.relation_keys(e)
                    rows.append(row)
                    got = row
                    print(cat, si + 1, pid, row["emd"], row["res"], row["sym"], row["atoms"], row["box"], row["title"][:60], flush=True)
                    break
            if got is None:
                skipped.append(dict(category=cat, slot=si + 1, pool=pool, bin=bname, why="pool exhausted: slot left empty"))
                print(cat, si + 1, "EMPTY", flush=True)
    with open(a.list, "w") as f:
        json.dump(dict(seed=SEED, released=RELEASED, atoms=ATOMS, date=time.strftime("%Y-%m-%d"), counts=counts, entries=rows,
                       skipped=skipped, gt=[], used_named=len(used_pdb), used_ids_only=len(used_only)), f, indent=0)
    print(len(rows), "entries,", len(skipped), "passed over")


# ------------------------------------------------------------------------------------------------- data
def fetch(a):
    """modelrefine_heldout.fetch (model, map, half maps, AFDB models), then the RCSB FASTA and the wwPDB validation XML."""
    hm.fetch(a)
    L = bm.load_list(a)
    for e in L["entries"]:
        if a.cases and e["pdb"] not in a.cases:
            continue
        p = e["pdb"]
        for url, dst in ((f"https://www.rcsb.org/fasta/entry/{p.upper()}", f"{a.data}/{p}.fasta"),):
            if not os.path.exists(dst):
                try:
                    bm._download(url, dst)
                except Exception as ex:                      # noqa: BLE001
                    print(p, url, "FAILED", ex, flush=True)


def prep(a):
    hm.prep(a)
    hm.afstart(a)


# ------------------------------------------------------------------------------------------------- projects and jobs
def _entry(L, pid):
    return next(e for e in L["entries"] if e["pdb"] == pid)


def _open(a, pid):
    import celeris as cel
    return cel.open(os.path.abspath(f"{a.out}/projects/{pid}"), create=True)


def _imports(a, L, pid) -> dict:
    """The entry's ImportMap jobs (made once): 'map' as deposited (half maps, the deposited point group, the reported
    resolution) and 'mirror' (the same, flip_hand)."""
    e = _entry(L, pid)
    prj = _open(a, pid)
    ids_p = f"{a.out}/projects/{pid}/benchmark_jobs.json"
    ids = json.load(open(ids_p)) if os.path.exists(ids_p) else {}
    for lab, flip in (("map", False), ("mirror", True)):
        if lab in ids:
            continue
        d = os.path.abspath(a.data)
        j = prj.run("ImportMap", settings=dict(path=f"{d}/emd_{e['emd']}.map", half1=f"{d}/emd_{e['emd']}_half_map_1.map",
                                                half2=f"{d}/emd_{e['emd']}_half_map_2.map", sym=e.get("sym") or "C1",
                                                resolution_a=float(e["res"]), flip_hand=flip, link=not flip),
                    label=lab, log=False)
        ids[lab] = j.id
        json.dump(ids, open(ids_p, "w"), indent=1)
    return ids


def _jobs(a, pid) -> dict:
    p = f"{a.out}/projects/{pid}/benchmark_jobs.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def _note_job(a, pid, key, jid):
    p = f"{a.out}/projects/{pid}/benchmark_jobs.json"
    d = _jobs(a, pid)
    d[key] = jid
    json.dump(d, open(p, "w"), indent=1)


def _run(prj, a, pid, key, jtype, inputs, settings):
    """A job through the project's queue (its own process, its GPU from the ledger), made once per key; (JobResult,
    error or None)."""
    from celeris import api
    jid = _jobs(a, pid).get(key)
    if jid is not None:
        r = prj.job(jid)
        if r.status == "finished":
            return r, None
        if r.status == "failed" and not a.force:
            return r, (r.log(tail=3) or "failed")
    try:
        r = prj.run(jtype, inputs=inputs, settings=settings, label=key, log=False, timeout=a.timeout or None,
                    gpus=a.gpus or None)
        _note_job(a, pid, key, r.id)
        return r, None
    except (api.JobFailed, Exception) as ex:                # noqa: BLE001 - a failure is a result
        last = prj.jobs()
        jid = int(last["id"].max()) if len(last) else None
        if jid is not None:
            _note_job(a, pid, key, jid)
        return (prj.job(jid) if jid is not None else None), f"{type(ex).__name__}: {ex}"[:600]


def project(a):
    L = bm.load_list(a)
    for pid in a.cases:
        print(pid, _imports(a, L, pid), flush=True)


def refine(a):
    """Arm A: a RefineModel job (its defaults) per start; the model and a run record where the external scorer reads them."""
    L = bm.load_list(a)
    os.makedirs(f"{a.out}/celeris", exist_ok=True)
    os.makedirs(f"{a.out}/start", exist_ok=True)
    for pid in a.cases:
        e = _entry(L, pid)
        ids = _imports(a, L, pid)
        prj = _open(a, pid)
        for st in a.starts.split(","):
            case = f"{pid}_{st}"
            rec_p = f"{a.out}/celeris/{case}.json"
            if os.path.exists(rec_p) and not a.force:
                continue
            src = os.path.abspath(f"{a.out}/starts/{pid}_{st.replace('half1_', '')}.pdb")
            info = dict(case=case, start=st)
            if not os.path.exists(src):
                info["error"] = "no start file"
                json.dump(info, open(rec_p, "w"), indent=1)
                continue
            if st.startswith("half1_"):
                shutil.copy(src, f"{a.out}/start/{case}.pdb")
            t0 = time.time()
            r, err = _run(prj, a, pid, f"refine_{st}", "RefineModel", dict(map=ids["map"]),
                          dict(model=src, use_half=1 if st.startswith("half1_") else 0, resolution_a=float(e["res"])))
            info["wall_seconds"] = round(time.time() - t0, 1)
            if err or r is None or r.status != "finished":
                info.update(error=err or f"status {getattr(r, 'status', None)}", rc=1)
            else:
                s = r.summary or {}
                fp = r.file("fitted.pdb")
                shutil.copy(fp, f"{a.out}/celeris/{case}.pdb")
                info.update(rc=0, seconds=s.get("seconds") or info["wall_seconds"], refine_seconds=s.get("refine_seconds"),
                            warnings=s.get("warnings") or [], summary={k: s.get(k) for k in (
                                "cc_mask", "q_mean", "work_minus_free_mean", "morph", "side_chains", "b_bound", "map_weight",
                                "self_restrained", "rama_outliers_pct", "rotamer_outliers_pct", "clashscore", "atoms", "residues",
                                "free_half_used", "chain_support", "stalled_levels") if k in s})
                if "stalled_levels" not in info["summary"]:   # (a job whose summary predates the field: its history's flags)
                    try:
                        hist = json.load(open(r.file("refinement.json"), encoding="utf-8")).get("history") or []
                        info["summary"]["stalled_levels"] = [h["res"] for h in hist if h.get("stalled")]
                    except Exception:                                   # noqa: BLE001 - no record: nothing known
                        pass
            json.dump(info, open(rec_p, "w"), indent=1, default=str)
            print(case, info.get("error") or f"{info.get('seconds')} s, {len(info.get('warnings') or [])} warning(s)", flush=True)


# ------------------------------------------------------------------------------------------------- FitModel
def _rand_move(m, seed):
    """The model turned by a uniform random rotation about its centroid and shifted by up to 10 A (seeded)."""
    from scipy.spatial.transform import Rotation
    from celeris import modelval as mv
    rng = np.random.default_rng(seed)
    R = Rotation.random(random_state=int(rng.integers(1 << 31))).as_matrix()
    c = m.xyz.mean(0)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = (m.xyz - c) @ R.T + c + rng.uniform(-10, 10, 3)
    return y


def _trace(m) -> dict:
    """{chain: {residue number (with its insertion code): xyz}} of CA (protein) / P (nucleic acid) atoms."""
    nm = m.name.astype(str)
    sel = np.flatnonzero(np.isin(nm, ("CA", "P")) & ~m.het.astype(bool))
    out = {}
    for i in sel:                                   # (resseq is a string: an insertion code stays part of it)
        out.setdefault(str(m.chain[i]), {}).setdefault(str(m.resseq[i]).strip(), m.xyz[i].astype(np.float64))
    return out


def _rmsd(tA, tB, min_frac=0.5):
    ks = [k for k in tA if k in tB]
    if len(ks) < max(5, min_frac * len(tA)):
        return None
    d = np.array([tA[k] - tB[k] for k in ks])
    return float(np.sqrt((d ** 2).sum(1).mean()))


def place_score(fitted, dep, chains) -> dict:
    """Placed chains of `fitted` against the deposited chains `chains` (one entity): RMSD matrix on matched residues,
    Hungarian assignment; correct <= FIT_OK_A."""
    from scipy.optimize import linear_sum_assignment
    tf, td = _trace(fitted), _trace(dep)
    pl = sorted(tf)
    dc = [c for c in chains if c in td]
    D = np.full((len(pl), max(1, len(dc))), 99.0)
    for i, c in enumerate(pl):
        for j, c2 in enumerate(dc):
            r = _rmsd(tf[c], td[c2])
            if r is not None:
                D[i, j] = r
    ri, cj = linear_sum_assignment(D) if len(pl) else ([], [])
    best = {int(i): (float(D[i, j]), dc[j] if dc else "") for i, j in zip(ri, cj)}
    rows = [dict(placed=c, deposited=best.get(i, (99.0, ""))[1], rmsd=round(best.get(i, (99.0, ""))[0], 2),
                 correct=best.get(i, (99.0, ""))[0] <= FIT_OK_A) for i, c in enumerate(pl)]
    return dict(rows=rows, placed=len(pl), correct=sum(r["correct"] for r in rows), wrong=sum(not r["correct"] for r in rows),
                deposited=len(dc))


def whole_rmsd(fitted, dep) -> float | None:
    """CA / P RMSD of a whole-model placement: chains matched by id first; else (a symmetry-equivalent placement) each
    placed chain to its best deposited chain of the same residue numbering, Hungarian."""
    from scipy.optimize import linear_sum_assignment
    tf, td = _trace(fitted), _trace(dep)
    pl, dc = sorted(tf), sorted(td)
    D = np.full((len(pl), len(dc)), 1e3)
    n = np.zeros((len(pl), len(dc)))
    for i, c in enumerate(pl):
        for j, c2 in enumerate(dc):
            ks = [k for k in tf[c] if k in td[c2]]
            if len(ks) >= max(5, 0.8 * len(tf[c])):
                D[i, j] = float(((np.array([tf[c][k] - td[c2][k] for k in ks])) ** 2).sum(1).sum())
                n[i, j] = len(ks)
    ri, cj = linear_sum_assignment(D)
    tot, cnt = sum(D[i, j] for i, j in zip(ri, cj) if n[i, j]), sum(n[i, j] for i, j in zip(ri, cj))
    return float(np.sqrt(tot / cnt)) if cnt else None


def _fit_probes(e, dep) -> list:
    """Arm B's chain probes: polymer entities with >= FIT_MIN_PROT residues (protein) or FIT_MIN_NA nucleotides
    modelled in their first chain, the FIT_MAX_ENTITIES largest."""
    td = _trace(dep)
    out = []
    for en in e.get("entities") or []:
        na = "DNA" in str(en["type"]) or "RNA" in str(en["type"])
        chs = [c for c in en["chains"] if c in td]
        if not chs:
            continue
        n = len(td[chs[0]])
        if n >= (FIT_MIN_NA if na else FIT_MIN_PROT):
            out.append(dict(entity=en["entity"], chains=chs, probe=chs[0], residues=n, kind="NA" if na else "protein"))
    return sorted(out, key=lambda x: -x["residues"])[:FIT_MAX_ENTITIES]


def fit(a):
    """Arm B: FitModel (global search, check_hand, sym auto) of the whole deposited model, moved, into the map and into
    the mirrored map (copies 1), and of each probe chain alone (copies auto)."""
    from celeris import modelval as mv
    L = bm.load_list(a)
    os.makedirs(f"{a.out}/fit", exist_ok=True)
    for pid in a.cases:
        e = _entry(L, pid)
        rp = f"{a.out}/fit/{pid}.json"
        res = json.load(open(rp)) if os.path.exists(rp) and not a.force else {}
        ids = _imports(a, L, pid)
        prj = _open(a, pid)
        dep = hm.first_conformer(mv.read_model(f"{a.data}/{pid}.cif"))
        dep = mv.subset(dep, ~np.isin(dep.element.astype(str), ("H", "D")))
        os.makedirs(f"{a.out}/fit/starts", exist_ok=True)
        start_dep = f"{a.out}/starts/{pid}_dep.pdb"
        sd = mv.read_model(start_dep)
        runs = [("whole", "map", None), ("whole_mirror", "mirror", None)] + [(f"chain_{p['probe']}", "map", p) for p in _fit_probes(e, dep)]
        for key, imp, probe in runs:
            if key in res and not a.force:
                continue
            seed = int(hashlib.sha256(f"{SEED}:{pid}:{key}".encode()).hexdigest()[:8], 16)
            m = sd if probe is None else mv.subset(sd, sd.chain.astype(str) == probe["probe"])
            mm = _rand_move(m, seed)
            fp = os.path.abspath(f"{a.out}/fit/starts/{pid}_{key}.pdb")
            mv.write_pdb(fp, mm)
            t0 = time.time()
            r, err = _run(prj, a, pid, f"fit_{key}", "FitModel", dict(map=ids[imp]),
                          dict(model=fp, copies="1" if probe is None else "auto", resolution_a=float(e["res"])))
            row = dict(key=key, map=imp, probe=probe, wall_seconds=round(time.time() - t0, 1))
            if err or r is None or r.status != "finished":
                row["error"] = err or f"status {getattr(r, 'status', None)}"
            else:
                s = r.summary or {}
                fitted = mv.read_model(r.file("fitted.cif"))
                row.update(warnings=s.get("warnings") or [], hand_flipped=s.get("hand_flipped"), sym=s.get("sym"),
                           cc=s.get("cc"), cc_other_hand=s.get("cc_other_hand"), confidence=s.get("confidence"),
                           hand_z=s.get("hand_z"), copies=s.get("copies"), seconds=s.get("seconds"))
                if probe is None:
                    rm = whole_rmsd(fitted, dep)
                    row.update(rmsd=None if rm is None else round(rm, 2), correct=rm is not None and rm <= FIT_OK_A,
                               hand_correct=bool(s.get("hand_flipped")) == (imp == "mirror"))
                else:
                    row.update(place_score(fitted, dep, probe["chains"]))
            res[key] = row
            json.dump(res, open(rp, "w"), indent=1, default=str)
            print(pid, key, row.get("error") or {k: row.get(k) for k in ("rmsd", "correct", "hand_correct", "placed", "deposited", "wrong")},
                  flush=True)


# ------------------------------------------------------------------------------------------------- ModelFromSequence
def seq(a):
    """Arm C: scripts/seqmodel_eval.py (order joint = the job's default, morph on) on the deposited full map with the
    deposited protein entities as the FASTA and the deposited point group (--sym), on a GPU from the ledger."""
    from eval_gpu import held_gpu
    import seqmodel_eval as se
    L = bm.load_list(a)
    for pid in a.cases:
        e = _entry(L, pid)
        od = f"{a.out}/seq/{pid}"
        if os.path.exists(f"{od}/result.json") and not a.force:
            r = json.load(open(f"{od}/result.json"))
            if "joint" in r.get("orders", {}):
                continue
        os.makedirs(od, exist_ok=True)
        argv = ["seqmodel_eval.py", "--map", f"{a.data}/emd_{e['emd']}.map", "--truth", f"{a.data}/{pid}.cif", "--fasta",
                f"{a.data}/{pid}.fasta", "--res", str(e["res"]), "--orders", "joint", "--sym", e.get("sym") or "C1",
                "--meta", f"{a.out}/seq_meta", "--out", od]
        t0 = time.time()
        old = sys.argv
        try:
            with held_gpu(f"model benchmark: ModelFromSequence {pid}", gpus=a.gpus or None):
                sys.argv = argv
                se.main()
        except Exception as ex:                             # noqa: BLE001
            json.dump(dict(error=f"{type(ex).__name__}: {ex}"[:600]), open(f"{od}/error.json", "w"))
            print(pid, "FAILED", ex, flush=True)
        finally:
            sys.argv = old
        print(pid, "seq", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------------------------------------- symmetric maps
def symarm(a):
    """Arm E (symmetric entries): DensityModify on the ImportMap job (half maps, the stated point group); FitModel of
    each probe chain (copies auto, sym auto) and a ModelFromSequence job (the FASTA, structures found) on that map.
    Recorded: the point group each job read, placements against the deposited chains."""
    from celeris import modelval as mv
    import seqmodel_eval as se
    from celeris import sample as sm
    L = bm.load_list(a)
    os.makedirs(f"{a.out}/sym", exist_ok=True)
    for pid in a.cases:
        e = _entry(L, pid)
        rp = f"{a.out}/sym/{pid}.json"
        res = json.load(open(rp)) if os.path.exists(rp) and not a.force else {}
        ids = _imports(a, L, pid)
        prj = _open(a, pid)
        dm, err = _run(prj, a, pid, "denmod", "DensityModify", dict(maps=ids["map"]), {})
        res["denmod"] = dict(error=err) if err else dict(job_sym=(dm.summary or {}).get("sym"))
        if err:
            json.dump(res, open(rp, "w"), indent=1, default=str)
            continue
        from celeris import voltools
        res["denmod"]["map_symmetry"] = voltools.map_symmetry(prj.store, prj.store.job(dm.id))
        dep = hm.first_conformer(mv.read_model(f"{a.data}/{pid}.cif"))
        dep = mv.subset(dep, ~np.isin(dep.element.astype(str), ("H", "D")))
        sd = mv.read_model(f"{a.out}/starts/{pid}_dep.pdb")
        for p in _fit_probes(e, dep):
            key = f"dm_chain_{p['probe']}"
            if key in res and not a.force:
                continue
            fp = f"{a.out}/fit/starts/{pid}_chain_{p['probe']}.pdb"
            if not os.path.exists(fp):
                seed = int(hashlib.sha256(f"{SEED}:{pid}:chain_{p['probe']}".encode()).hexdigest()[:8], 16)
                mv.write_pdb(fp, _rand_move(mv.subset(sd, sd.chain.astype(str) == p["probe"]), seed))
            r, err = _run(prj, a, pid, f"fit_{key}", "FitModel", dict(map=dm.id), dict(model=os.path.abspath(fp), copies="auto"))
            row = dict(key=key, probe=p)
            if err:
                row["error"] = err
            else:
                s = r.summary or {}
                row.update(place_score(mv.read_model(r.file("fitted.cif")), dep, p["chains"]), sym=s.get("sym"),
                           warnings=s.get("warnings") or [])
            res[key] = row
            json.dump(res, open(rp, "w"), indent=1, default=str)
        if "dm_seq" not in res or a.force:
            r, err = _run(prj, a, pid, "seq_dm", "ModelFromSequence", dict(map=dm.id),
                          dict(fasta=os.path.abspath(f"{a.data}/{pid}.fasta"), refine=False))
            row = dict()
            if err:
                row["error"] = err
            else:
                s = r.summary or {}
                comps = [c for c in sm.components_from_fasta(open(f"{a.data}/{pid}.fasta").read()) if c.get("kind") == "protein"]
                dep_ca = se.deposited(mv.read_model(f"{a.data}/{pid}.cif"), comps)
                fr = json.load(open(r.file("fragments.json")))
                # the job's summary names no point group: the one its placement tested, from its log ("does not hold
                # X"), else the one its map input states (voltools.map_symmetry, the path job_maps takes)
                lg = r.log(tail=100000) or ""
                lg = "\n".join(lg) if isinstance(lg, list) else str(lg)
                m_ = re.search(r"the map does not hold (\S+) about the box centre", lg)
                row["sym_source"] = "log: the point group tested" if m_ else "map input (voltools.map_symmetry)"
                row.update(sym=m_.group(1) if m_ else res["denmod"].get("map_symmetry") if s.get("sym") is None else s.get("sym"),
                           warnings=s.get("warnings") or [], fragments=fr if isinstance(fr, list) else fr.get("fragments"),
                           summary={k: s.get(k) for k in ("placements", "placements_wanted", "fragments", "placed_share", "hand_flipped") if k in s})
                row["chains"] = _seq_chains(mv.read_model(r.file("fitted.cif")), comps, dep_ca)
            res["dm_seq"] = row
            json.dump(res, open(rp, "w"), indent=1, default=str)
        print(pid, json.dumps({k: (v.get("error") or {x: v.get(x) for x in ("sym", "correct", "placed", "deposited", "job_sym", "map_symmetry")})
                               for k, v in res.items()}, default=str), flush=True)


def _seq_chains(model, comps, dep_ca) -> dict:
    """A ModelFromSequence job's model: residues within 3 A and deposited chains placed (seqmodel_eval.score_model),
    each model chain assigned to the component whose sequence it aligns to best."""
    import seqmodel_eval as se
    from celeris import fragments as fg
    from celeris import seqfind as sf
    cc = {}
    by = {}
    for r in fg.residues(model):
        by.setdefault(r["chain"], []).append(r["letter"])
    for ch, letters in by.items():
        s = "".join(letters)
        best = max(range(len(comps)), key=lambda i: len(sf.align(comps[i]["sequence"], s)["qi"])) if comps else None
        if best is not None:
            cc[ch] = best
    return se.score_model(model, cc, dep_ca)


# ------------------------------------------------------------------------------------------------- ModelValidate pairs
def pairs(a):
    """validation_benchmark.py's pair list for the entries (EMDB primary contour from the EMDB API)."""
    import csv
    from celeris.importmap import emdb_contour
    L = bm.load_list(a)
    rows = []
    for e in L["entries"]:
        rows.append(dict(pair=f"{e['pdb']}_{e['emd']}", pdb=e["pdb"].upper(), emdb=f"EMD-{e['emd']}", resolution=e["res"],
                         contour=emdb_contour(e["emd"]), atoms=e["atoms"], box=max(e["box"]), bin=e["bin"], tags=e["category"]))
    with open(a.pairs, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "pairs ->", a.pairs)


# ------------------------------------------------------------------------------------------------- analysis
VAL_PRIMARY = ("cc_mask", "q_mean", "rama_favoured", "rama_outliers", "rotamer_outliers", "clashscore")


def _score(out, tag, case):
    p = f"{out}/scores/{tag}__{case}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def _rec(out, tag, case):
    p = f"{out}/{tag}/{case}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def arm_a(a, L) -> dict:
    rows, per = [], []
    for e in L["entries"]:
        pid = e["pdb"]
        for st in STARTS:
            case = f"{pid}_{st}"
            row = dict(entry=pid, category=e["category"], start=st, case=case)
            for tag, lab in (("celeris", "ours"), ("phenix", "phenix"), ("start", "start")):
                r, s = _rec(a.out, tag, case), _score(a.out, tag, case)
                if tag == "start":
                    row["start_score"] = None if s is None else {k: s.get(k) for k in ("fsc_h2", "cc_mask_h2", "molprobity", "rama_out", "ca_rmsd")}
                    continue
                ok = r is not None and not r.get("error") and r.get("rc", 0) == 0
                row[f"{lab}_completed"] = ok
                if not ok:
                    err = (r or {}).get("error", "not run")
                    wl = f"{a.out}/{tag}/work_{case}/rsr.log"
                    if lab == "phenix" and os.path.exists(wl):
                        err = hm._phenix_error(wl, (r or {}).get("rc"))
                    row[f"{lab}_error"] = str(err)[:300]
                sc = ok and s is not None and s.get("molprobity") is not None and s.get("cc_mask_full") is not None
                row[f"{lab}_scored"] = bool(sc)
                if sc:
                    row[lab] = {k: s.get(k) for k, _l, _h in hm.METRICS if k != "seconds"}
                    row[lab]["seconds"] = r.get("seconds")
                if lab == "ours" and r is not None:
                    row["ours_warnings"] = r.get("warnings") or []
                    # the job's own record of blur levels whose optimisation could not move the atoms (summary
                    # stalled_levels): such a run is the unrefined start at those levels, listed in `stalled`
                    row["ours_stalled"] = list((r.get("summary") or {}).get("stalled_levels") or [])
            rows.append(row)
    for e in L["entries"]:
        pid = e["pdb"]
        rr = {r["start"]: r for r in rows if r["entry"] == pid}
        prim = "half1_af" if os.path.exists(f"{a.out}/starts/{pid}_af.pdb") else "half1_p1.0"
        out = dict(entry=pid, category=e["category"], primary=prim)
        for st in STARTS:
            r = rr[st]
            free = st.startswith("half1_")
            k = "fsc_h2" if free else "cc_mask_full"
            tol = FSC_TOL if free else CC_TOL
            if st == "half1_af" and prim != "half1_af":
                v = dict(verdict="excluded", why="no AlphaFold DB start")
            elif not r.get("ours_scored"):
                v = dict(verdict="fail", why="RefineModel: " + str(r.get("ours_error") or "not scored"))
            elif not r.get("phenix_scored"):
                v = dict(verdict="excluded", why="Phenix: " + str(r.get("phenix_error") or "not scored"))
            else:
                o, p = r["ours"], r["phenix"]
                checks = dict(map=(o.get(k) is not None and p.get(k) is not None and o[k] >= p[k] - tol),
                              molprobity=(o.get("molprobity") is not None and o["molprobity"] <= p["molprobity"] + MP_TOL),
                              rama=((o.get("rama_out") or 0) <= (p.get("rama_out") or 0) + RAMA_TOL))
                v = dict(verdict="pass" if all(checks.values()) else "fail", checks=checks,
                         ours={x: o.get(x) for x in (k, "molprobity", "rama_out", "clash", "rot_out")},
                         phenix={x: p.get(x) for x in (k, "molprobity", "rama_out", "clash", "rot_out")})
            if free and r.get("ours_scored") and r.get("start_score"):
                d0 = (r["start_score"] or {}).get("fsc_h2")
                d1 = r["ours"].get("fsc_h2")
                v["free_fsc_start"] = d0
                if d0 is not None and d1 is not None and d1 < d0 - DROP_WARN:
                    v["worse_than_start"] = True
                    v["warned"] = bool(r.get("ours_warnings"))
            if r.get("ours_stalled"):
                v["stalled"] = r["ours_stalled"]
            out[st] = v
        per.append(out)
    den = [p for p in per if p[p["primary"]]["verdict"] != "excluded"]
    npass = sum(p[p["primary"]]["verdict"] == "pass" for p in den)
    summ = {}
    for st in STARTS:
        d = [p for p in per if p[st]["verdict"] != "excluded"]
        summ[st] = dict(passed=sum(p[st]["verdict"] == "pass" for p in d), of=len(d))
    hm.STARTS_FULL, hm.STARTS_HALF = ("p1.0",), ("half1_p1.0", "half1_af")
    return dict(runs=rows, per_entry=per, primary=dict(passed=npass, of=len(den), rule="pass on >= 2/3",
                                                        met=bool(den) and npass >= 2 * len(den) / 3), by_start=summ,
                silent=[dict(entry=p["entry"], start=st) for p in per for st in STARTS if p[st].get("worse_than_start") and not p[st].get("warned")],
                stalled=[dict(entry=p["entry"], start=st, levels=p[st]["stalled"]) for p in per for st in STARTS if p[st].get("stalled")],
                paired=_paired(rows))


def _paired(rows) -> dict:
    rng = np.random.default_rng(hm.BOOT_SEED)
    out = {}
    for st in STARTS:
        rs = [r for r in rows if r["start"] == st and r.get("ours_scored") and r.get("phenix_scored")]
        out[st] = {}
        for k, lab, hb in hm.METRICS:
            if st == "p1.0" and k in hm.FREE_ONLY:
                continue
            pr = [(r["ours"].get(k), r["phenix"].get(k), r["entry"]) for r in rs]
            pr = [p for p in pr if p[0] is not None and p[1] is not None]
            if len(pr) < 3:
                continue
            cl = np.array([x[2] for x in pr])
            o, p = np.array([x[0] for x in pr], float), np.array([x[1] for x in pr], float)
            med, lo, hi = hm._boot_median(o - p, cl, rng)
            d = o - p
            out[st][k] = dict(label=lab, n=len(d), median_ours=float(np.median(o)), median_phenix=float(np.median(p)),
                              median_diff=med, ci95=[lo, hi],
                              ours_better=None if hb is None else int(((d > 0) if hb else (d < 0)).sum()),
                              ours_worse=None if hb is None else int(((d < 0) if hb else (d > 0)).sum()))
    return out


def arm_b(a, L) -> dict:
    per, whole_ok, hand_ok, tot_dep, tot_ok, silent, n_whole = [], 0, 0, 0, 0, [], 0
    for e in L["entries"]:
        p = f"{a.out}/fit/{e['pdb']}.json"
        r = json.load(open(p)) if os.path.exists(p) else {}
        row = dict(entry=e["pdb"], category=e["category"], runs=r)
        for k in ("whole", "whole_mirror"):
            n_whole += 1
            x = r.get(k) or {}
            whole_ok += bool(x.get("correct"))
            hand_ok += bool(x.get("hand_correct"))
            if x and not x.get("error") and not x.get("correct") and not x.get("warnings"):
                silent.append(f"{e['pdb']} {k}")
        for k, x in r.items():
            if k.startswith("chain_"):
                tot_dep += x.get("deposited") or 0
                tot_ok += x.get("correct") or 0
                if (x.get("wrong") or 0) and not x.get("warnings"):
                    silent.append(f"{e['pdb']} {k}")
        per.append(row)
    share = tot_ok / tot_dep if tot_dep else None
    return dict(per_entry=per, whole_correct=whole_ok, whole_runs=n_whole, hand_correct=hand_ok, chains_deposited=tot_dep,
                chains_correct=tot_ok, chains_share=share, silent_wrong=silent,
                met=whole_ok == n_whole and hand_ok == n_whole and share is not None and share >= 0.9 and not silent)


def arm_c(a, L) -> dict:
    per, C, W, A = [], 0, 0, 0
    for e in L["entries"]:
        od = f"{a.out}/seq/{e['pdb']}"
        r = json.load(open(f"{od}/result.json")) if os.path.exists(f"{od}/result.json") else None
        err = json.load(open(f"{od}/error.json")).get("error") if os.path.exists(f"{od}/error.json") else None
        j = (r or {}).get("orders", {}).get("joint")
        row = dict(entry=e["pdb"], category=e["category"], error=err if j is None else None)
        if j:
            row.update(correct=j["correct"], wrong=j["wrong"], placed=j["correct"] + j["wrong"], asked=j["placeable"],
                       fragments=r.get("fragments"), rows=j.get("rows"), residues_within_3a=(j.get("morphed") or j.get("rigid") or {}).get("residues_within_3a"),
                       chains_placed=(j.get("morphed") or j.get("rigid") or {}).get("chains_placed"), chains=(j.get("rigid") or {}).get("chains"),
                       hand_flipped=j.get("hand_flipped"), seconds=j.get("seconds"),
                       found=[dict(component=f["component"][:60], hit=(f["hits"][0]["id"] if f.get("hits") else None),
                                   identity=(f["hits"][0].get("identity") if f.get("hits") else None)) for f in r.get("found") or []])
            C, W, A = C + j["correct"], W + j["wrong"], A + j["placeable"]
        per.append(row)
    prec = C / (C + W) if (C + W) else None
    return dict(per_entry=per, correct=C, wrong=W, placed=C + W, asked=A, precision=prec, recall=C / A if A else None,
                met=prec is not None and prec >= 0.9)


def arm_d(a, L) -> dict:
    """validation_benchmark.py's per-pair numbers (ours vs Phenix 2.1 / wwPDB) from its output folder."""
    import validation_benchmark as vb
    per, agree = [], {}
    for e in L["entries"]:
        pair = f"{e['pdb']}_{e['emd']}"
        o = os.path.join(a.val, "ours", pair + ".json")
        rf = os.path.join(a.val, "reference", pair + ".json")
        ours = json.load(open(o)) if os.path.exists(o) else None
        ref = json.load(open(rf)) if os.path.exists(rf) else None
        row = dict(entry=e["pdb"], category=e["category"], ok=bool(ours and ours.get("ok")), ref=bool(ref), metrics={})
        if ours and ours.get("ok") and ref:
            for name, label, ok_, f_ref, tol, unit, src in vb.METRICS + [VAL_CLASH]:
                x = ok_(ours) if callable(ok_) else ours["summary"].get(ok_)
                y = f_ref(ref)
                if x is None or y is None:
                    continue
                row["metrics"][name] = dict(ours=x, reference=y, tol=tol, within=None if tol is None else abs(x - y) <= tol + 1e-9)
        else:
            row["error"] = (ours or {}).get("error") or ("no reference" if not ref else "not run")
        per.append(row)
    for name, label, _o, _r, tol, unit, src in vb.METRICS + [VAL_CLASH]:
        xs = [r["metrics"][name] for r in per if name in r["metrics"]]
        if not xs:
            continue
        d = np.array([x["ours"] - x["reference"] for x in xs], float)
        agree[name] = dict(label=label, source=src, n=len(xs), tol=tol, within=None if tol is None else int(sum(x["within"] for x in xs)),
                           share=None if tol is None else float(np.mean([x["within"] for x in xs])),
                           mean_diff=float(d.mean()), sd_diff=float(d.std(ddof=1)) if len(d) > 1 else None,
                           max_abs_diff=float(np.abs(d).max()))
    met = all(agree.get(k, {}).get("share") is not None and agree[k]["share"] >= 0.9 for k in VAL_PRIMARY)
    return dict(per_entry=per, agreement=agree, primary=list(VAL_PRIMARY), met=met)


VAL_CLASH = ("clashscore", "clashscore (MolProbity's definition)", "clashscore", lambda ref: ref["phenix"].get("clashscore"), 0.5, "",
             "phenix.molprobity")


def arm_e(a, L) -> dict:
    per = []
    for e in L["entries"]:
        if e["category"] != "symmetric":
            continue
        p = f"{a.out}/sym/{e['pdb']}.json"
        r = json.load(open(p)) if os.path.exists(p) else {}
        fb = json.load(open(f"{a.out}/fit/{e['pdb']}.json")) if os.path.exists(f"{a.out}/fit/{e['pdb']}.json") else {}
        sq = json.load(open(f"{a.out}/seq/{e['pdb']}/result.json")) if os.path.exists(f"{a.out}/seq/{e['pdb']}/result.json") else {}
        row = dict(entry=e["pdb"], stated=e["sym"], denmod=r.get("denmod"), fits=[], seq=r.get("dm_seq"))
        for k, x in r.items():
            if k.startswith("dm_chain_"):
                b = fb.get(k[3:]) or {}
                row["fits"].append(dict(probe=k[9:], sym=x.get("sym"), correct=x.get("correct"), deposited=x.get("deposited"),
                                        wrong=x.get("wrong"), on_map=dict(correct=b.get("correct"), sym=b.get("sym")), error=x.get("error")))
        j = (sq.get("orders") or {}).get("joint") or {}
        row["seq_on_map"] = dict(chains_placed=(j.get("morphed") or j.get("rigid") or {}).get("chains_placed"), correct=j.get("correct"))
        ok_sym = all(str(f.get("sym") or "").upper() == e["sym"].upper() for f in row["fits"]) and \
            str((row["seq"] or {}).get("sym") or "").upper() == e["sym"].upper()
        ok_place = all((f.get("correct") or 0) >= (f["on_map"].get("correct") or 0) for f in row["fits"])
        row.update(sym_read=ok_sym, placements_kept=ok_place)
        per.append(row)
    return dict(per_entry=per, met=bool(per) and all(r["sym_read"] and r["placements_kept"] for r in per))


def _n(v, f="{:.3f}"):
    return "-" if v is None else (f.format(v) if isinstance(v, (int, float)) else str(v))


def markdown(rec) -> str:
    """The record's tables for the note (records/benchmarks/model-benchmark.md)."""
    E = {e["pdb"]: e for e in rec["entries"]}
    A, B, C, D, S = rec["refine"], rec["fit"], rec["sequence"], rec["validate"] or {}, rec["symmetric"]
    out = ["### Per entry\n",
           "| Entry | Category | Res (A) | PG | A: start | A: free FSC C / P | A: MolProbity C / P | A: Rama out % C / P | A | "
           "B: whole / mirror RMSD (A) | B: copies correct / deposited | C: correct / placed / asked | D: primary within tol |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    bpe = {r["entry"]: r for r in B["per_entry"]}
    cpe = {r["entry"]: r for r in C["per_entry"]}
    dpe = {r["entry"]: r for r in D.get("per_entry", [])}
    for p in A["per_entry"]:
        e = E[p["entry"]]
        v = p[p["primary"]]
        o, ph = v.get("ours") or {}, v.get("phenix") or {}
        fr = bpe.get(p["entry"], {}).get("runs", {})
        w, wm = fr.get("whole") or {}, fr.get("whole_mirror") or {}
        ch = [x for k, x in fr.items() if k.startswith("chain_")]
        c = cpe.get(p["entry"], {})
        d = dpe.get(p["entry"], {})
        dm = d.get("metrics", {})
        dw = [dm[k]["within"] for k in VAL_PRIMARY if k in dm]
        verdict = v["verdict"] + ("" if v["verdict"] != "fail" or "checks" not in v else
                                  " (" + ", ".join(k for k, ok in v["checks"].items() if not ok) + ")")
        out.append(f"| {p['entry'].upper()} | {e['category']} | {e['res']} | {e['sym']} | {p['primary']} | "
                   f"{_n(o.get('fsc_h2'))} / {_n(ph.get('fsc_h2'))} | {_n(o.get('molprobity'), '{:.2f}')} / {_n(ph.get('molprobity'), '{:.2f}')} | "
                   f"{_n(o.get('rama_out'), '{:.2f}')} / {_n(ph.get('rama_out'), '{:.2f}')} | {verdict if 'checks' in v or v['verdict'] == 'pass' else v['verdict'] + ': ' + v.get('why', '')[:80]} | "
                   f"{_n(w.get('rmsd'), '{:.2f}') if not w.get('error') else 'failed'} / {_n(wm.get('rmsd'), '{:.2f}') if not wm.get('error') else 'failed'}"
                   f"{'' if wm.get('hand_correct') or not wm else ' (hand missed)'} | "
                   f"{sum(x.get('correct') or 0 for x in ch)} / {sum(x.get('deposited') or 0 for x in ch)} | "
                   f"{_n(c.get('correct'), '{}')} / {_n(c.get('placed'), '{}')} / {_n(c.get('asked'), '{}')} | "
                   f"{sum(bool(x) for x in dw)} / {len(dw)} |")
    out.append(f"\n### A. RefineModel vs Phenix\n\nPrimary: {A['primary']['passed']} of {A['primary']['of']} entries pass "
               f"(rule: >= 2/3; met: {A['primary']['met']}). By start: " +
               "; ".join(f"{k} {v['passed']} / {v['of']}" for k, v in A["by_start"].items()) +
               f". Runs worse than their start without a warning: {len(A['silent'])}" +
               (" (" + ", ".join(f"{x['entry'].upper()} {x['start']}" for x in A["silent"]) + ")" if A["silent"] else "") +
               f". Runs whose refinement could not move the atoms at a level (stalled): {len(A.get('stalled') or [])}" +
               (" (" + ", ".join(f"{x['entry'].upper()} {x['start']}" for x in A["stalled"]) + ")" if A.get("stalled") else "") + ".\n")
    out.append("| Run | Program | Reason |\n|---|---|---|")
    for r in A["runs"]:
        for lab, nm in (("ours", "Celeris"), ("phenix", "Phenix")):
            if not r.get(f"{lab}_completed"):
                out.append(f"| {r['case']} | {nm} | {str(r.get(lab + '_error'))[:160]} |")
            elif not r.get(f"{lab}_scored"):
                out.append(f"| {r['case']} | {nm} | completed, not scored |")
    for st, M in A["paired"].items():
        out.append(f"\n{st}: paired medians (Celeris - Phenix), 95 % CI over entries\n")
        out.append("| Metric | Runs | Median Celeris | Median Phenix | Difference | 95 % CI | Celeris better / worse |\n|---|---|---|---|---|---|---|")
        for k, m in M.items():
            bw = "-" if m["ours_better"] is None else f"{m['ours_better']} / {m['ours_worse']}"
            out.append(f"| {m['label']} | {m['n']} | {hm._f(m['median_ours'], k)} | {hm._f(m['median_phenix'], k)} | {hm._f(m['median_diff'], k)} | "
                       f"{hm._f(m['ci95'][0], k)} to {hm._f(m['ci95'][1], k)} | {bw} |")
    out.append(f"\n### B. FitModel\n\nWhole model correct {B['whole_correct']} / {B['whole_runs']} runs, hand called correctly "
               f"{B['hand_correct']} / {B['whole_runs']}; probe copies correct {B['chains_correct']} / {B['chains_deposited']} "
               f"({_n(B['chains_share'])}); jobs with a wrong placement and no warning: {len(B['silent_wrong'])} "
               f"({', '.join(B['silent_wrong']) or 'none'}). Rule met: {B['met']}.\n")
    out.append("| Entry | Run | Probe (residues) | Placed | Correct | Deposited | Wrong | RMSD (A) | cc / other hand | Hand flipped | Confidence | Warnings |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in B["per_entry"]:
        for k, x in r["runs"].items():
            pr = x.get("probe") or {}
            rm = x.get("rmsd") if "rmsd" in x else (", ".join(str(y["rmsd"]) for y in x.get("rows") or []) or "-")
            out.append(f"| {r['entry'].upper()} | {k} | {pr.get('probe', 'all')} ({pr.get('residues', '-')}) | {_n(x.get('placed', 1 if 'rmsd' in x else None), '{}')} | "
                       f"{_n(x.get('correct'), '{}')} | {_n(x.get('deposited'), '{}')} | {_n(x.get('wrong'), '{}')} | {rm} | "
                       f"{_n(x.get('cc'))} / {_n(x.get('cc_other_hand'))} | {x.get('hand_flipped')} | {x.get('confidence')} | "
                       f"{'error: ' + str(x['error'])[:80] if x.get('error') else len(x.get('warnings') or [])} |")
    out.append(f"\n### C. ModelFromSequence\n\nCorrect {C['correct']}, placed {C['placed']}, asked {C['asked']}: precision "
               f"{_n(C['precision'])}, recall {_n(C['recall'])} (rule: precision >= 0.90; met: {C['met']}).\n")
    out.append("| Entry | Structures found | Fragments | Asked | Placed | Correct | Wrong | Residues within 3 A | Chains placed | Error |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in C["per_entry"]:
        f = "; ".join(f"{x['hit'] or 'none'}" for x in r.get("found") or [])
        out.append(f"| {r['entry'].upper()} | {f or '-'} | {_n(r.get('fragments'), '{}')} | {_n(r.get('asked'), '{}')} | {_n(r.get('placed'), '{}')} | "
                   f"{_n(r.get('correct'), '{}')} | {_n(r.get('wrong'), '{}')} | {_n(r.get('residues_within_3a'))} | "
                   f"{_n(r.get('chains_placed'), '{}')} / {_n(r.get('chains'), '{}')} | {str(r.get('error') or '')[:100]} |")
    if D:
        out.append(f"\n### D. ModelValidate vs Phenix 2.1 / wwPDB\n\nRule (primary metrics each within tolerance on >= 90 % of entries): met {D['met']}.\n")
        out.append("| Metric | Reference | n | Within tol | Share | Tol | Mean diff | SD diff | Max abs diff |\n|---|---|---|---|---|---|---|---|---|")
        for k, m in D["agreement"].items():
            out.append(f"| {m['label']}{' (primary)' if k in VAL_PRIMARY else ''} | {m['source']} | {m['n']} | {_n(m['within'], '{}')} | {_n(m['share'], '{:.2f}')} | "
                       f"{_n(m['tol'], '{}')} | {_n(m['mean_diff'])} | {_n(m['sd_diff'])} | {_n(m['max_abs_diff'])} |")
    out.append(f"\n### E. Symmetric maps through DensityModify\n\nRule met: {S['met']}.\n")
    out.append("| Entry | Stated | DM map's point group | FitModel on DM: sym, correct / deposited (on the map) | ModelFromSequence on DM: sym, chains placed (on the map) |\n|---|---|---|---|---|")
    for r in S["per_entry"]:
        fits = "; ".join(f"{f['probe']}: {f.get('sym')}, {_n(f.get('correct'), '{}')} / {_n(f.get('deposited'), '{}')} ({_n(f['on_map'].get('correct'), '{}')})"
                         for f in r["fits"])
        sq = r.get("seq") or {}
        out.append(f"| {r['entry'].upper()} | {r['stated']} | {(r.get('denmod') or {}).get('map_symmetry')} | {fits or '-'} | "
                   f"{sq.get('sym')}, {_n((sq.get('chains') or {}).get('chains_placed'), '{}')} / {_n((sq.get('chains') or {}).get('chains'), '{}')} "
                   f"({_n(r['seq_on_map'].get('chains_placed'), '{}')}) |")
    return "\n".join(out) + "\n"


_PATH_RE = re.compile(r"(?:[A-Za-z]:)?(?:/[\w.\-+]+){2,}/?")


def _scrub(o):
    """No paths in the record (error messages and tracebacks name the workstations' folders): each path-like run of a
    string becomes <path>; a string that would still read as a path (public_record.pathlike) keeps only its last part."""
    from public_record import pathlike
    if isinstance(o, dict):
        return {k: _scrub(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub(v) for v in o]
    if isinstance(o, str):
        t = _PATH_RE.sub("<path>", o)
        if pathlike(t):
            t = re.sub(r"[/\\]", " ", t)
            if pathlike(t):
                t = re.sub(r"\.(\w+)$", r" (\1)", t)
        return t
    return o


def analyze(a):
    from public_record import public_arguments
    L = bm.load_list(a)
    rec = dict(record="model-benchmark-2026-11", date=time.strftime("%Y-%m-%d"), arguments=public_arguments(a), seed=SEED,
               released=RELEASED, celeris_commit=a.commit, phenix="2.1-6048",
               script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
               entries=[{k: e.get(k) for k in ("pdb", "emd", "res", "atoms", "bin", "category", "sym", "released", "o_glycans", "modified",
                                                "dna", "rna", "glycan", "ligand")} for e in L["entries"]],
               passed_over=len(L["skipped"]), pools=L["counts"])
    rec["refine"] = arm_a(a, L)
    rec["fit"] = arm_b(a, L)
    rec["sequence"] = arm_c(a, L)
    rec["validate"] = arm_d(a, L) if a.val else None
    rec["symmetric"] = arm_e(a, L)
    for r in rec["symmetric"]["per_entry"]:                # (the job's fragment table names files: counts only)
        if isinstance(r.get("seq"), dict):
            r["seq"].pop("fragments", None)
    rec = _scrub(json.loads(json.dumps(rec, default=str)))
    json.dump(rec, open(a.record, "w"), indent=1)
    if a.markdown:
        open(a.markdown, "w").write(markdown(json.load(open(a.record))))
    print(json.dumps({k: (v.get("met") if isinstance(v, dict) else None) for k, v in rec.items() if k in ("refine", "fit", "sequence", "validate", "symmetric")}))
    print("refine primary", rec["refine"]["primary"], "by start", rec["refine"]["by_start"])
    print("fit", {k: rec["fit"][k] for k in ("whole_correct", "whole_runs", "hand_correct", "chains_correct", "chains_deposited", "silent_wrong")})
    print("seq", {k: rec["sequence"][k] for k in ("correct", "wrong", "asked", "precision", "recall")})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("select", "fetch", "prep", "project", "refine", "fit", "seq", "sym", "pairs", "analyze"))
    p.add_argument("--list", required=True)
    p.add_argument("--used-ids", dest="used_ids", default="")
    p.add_argument("--scan-extra", dest="scan_extra", action="append", default=[],
                   help="select: another folder (relative to the repository) whose PDB / EMDB ids count as used")
    p.add_argument("--data", default="")
    p.add_argument("--out", default="")
    p.add_argument("--val", default="", help="analyze: validation_benchmark.py's output folder")
    p.add_argument("--pairs", default="")
    p.add_argument("--starts", default=",".join(STARTS))
    p.add_argument("--timeout", type=float, default=4 * 3600)
    p.add_argument("--commit", default="")
    p.add_argument("--gpus", default="", help="jobs and seq: this GPU (nvidia-smi number); default: the queue's choice")
    p.add_argument("--no-af", dest="no_af", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--record", default="")
    p.add_argument("--markdown", default="")
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    {"select": select, "fetch": fetch, "prep": prep, "project": project, "refine": refine, "fit": fit, "seq": seq, "sym": symarm,
     "pairs": pairs, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
