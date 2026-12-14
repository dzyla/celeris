# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModelValidate (celeris/modelval.py) against Phenix 1.21.2 and the wwPDB EM validation reports on public EMDB map /
PDB model pairs, metric by metric (docs/validation-agreement.md has the results).

    python scripts/validation_benchmark.py select  [--seed 20261107] [--per-bin 25] [--out scripts/data/validation_pairs.csv]
    python scripts/validation_benchmark.py fetch   --pairs CSV --data DATA          # map, model, wwPDB XML per pair
    python scripts/validation_benchmark.py phenix  --pairs CSV --data DATA --out OUT --phenix-env ENV [--jobs 8] [--part i/n]
    python scripts/validation_benchmark.py ours    --pairs CSV --data DATA --out OUT [--part i/n] [--tag TAG]
    python scripts/validation_benchmark.py parse   --pairs CSV --data DATA --out OUT
    python scripts/validation_benchmark.py analyse --pairs CSV --out OUT [--tag TAG] [--docs-figs DIR]

select: RCSB search (EM, single particle or helical, released 2016-2025) per resolution bin (1.5-2.5, 2.5-3.0, 3.0-3.5,
3.5-4.0, 4.0-5.0, 5.0-7.0 A), shuffled with the seed; a candidate needs exactly one EMDB entry, that EMDB entry
exactly one fitted model (this one), a primary contour level, a wwPDB report with a Q-score, a map of at most
MAX_BOX voxels a side, and is not one of the pairs the metrics were tuned on (TUNING; those form the "tuning" rows).
Each bin takes its quota of large (> 100,000 atoms), nucleic-acid-rich (>= 20 % of polymer residues), helical and
hydrogen-carrying models first, then alternate-conformer models (1.5-3.0 A bins; found by reading the mmCIF), then
any. The list is written as CSV with the facts used (resolution, box, contour, atoms, tags).

fetch: emd_<id>.map (EMDB, decompressed), <pdb>.cif (RCSB), <pdb>_validation.xml (wwPDB) into DATA/<pair>/;
resumable, one request at a time with a pause.

phenix: per pair in OUT/phenix/<pair>/: phenix.map_model_cc (resolution = the EMDB's), phenix.molprobity
(keep_hydrogens=False: reduce adds H, as the wwPDB pipeline), phenix.rama_z, phenix.emringer, phenix.cablam_validate
(text + oneline), phenix.mtriage (map + model, resolution); each command's wall time and exit code in timing.json.

ours: modelval.report on the deposited map (importmap._header: axis order and origin from the header; non-cubic maps
padded to a cube as ImportMap does) with res_a = the EMDB resolution and contour = the EMDB primary contour; per pair
OUT/ours[_TAG]/<pair>.json (summary, per-residue Q / CC / Ramachandran class / CaBLAM level, seconds).

parse: Phenix logs and the wwPDB XML -> OUT/reference/<pair>.json (summary numbers + per-residue Q, Ramachandran
classes and outlier lists).

analyse: per metric n, Pearson r, mean and sd of ours - reference, slope / intercept (reference on x), the share
within a tolerance, overall and per resolution bin; one scatter plot per metric (plotstyle, light theme); the five
largest differences per metric; failures with their reasons. Writes OUT/analysis/*.csv, agreement.md and figures.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

BINS = [(1.5, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 5.0), (5.0, 7.0)]
MAX_BOX = 640                      # voxels a side; larger maps left out (memory of the reference programs)
TUNING = {                         # pairs a metric was tuned or checked on (docs/wiki/modelvalidate.md)
    "3j5p_5778": "EMRinger (TRPV1)", "3j9j_5778": "EMRinger, CaBLAM", "3j9i_5623": "EMRinger, CaBLAM",
    "6cvm_7770": "Q, EMRinger, CaBLAM, CC", "6ywe_10965": "EMRinger, CaBLAM", "6kfh_9973": "Q",
    "6sae_10129": "Q", "5u6o_8511": "RefineModel", "5vy5": "CaBLAM (no map)", "1ubq": "CaBLAM (X-ray)",
}
TUNING_PDB = {"3J5P", "3J9J", "3J9I", "6CVM", "6YWE", "6KFH", "6SAE", "5U6O", "5VY5", "1UBQ", "5K12", "6VXX",
              "7EZ0", "8S4U",
              # docs/model-refine-benchmark.md (RefineModel's pairs)
              "26CW", "5LK7", "6LPB", "6NR4", "6NSK", "6PW6", "6WTI", "7O43", "7OZK", "7PF4", "7TD0", "7UZE", "7WVQ",
              "7X22", "7XFI", "8A2Z", "8RD9", "8TPQ", "8XVM", "8YBY", "9BVO", "9BZM", "9CBW", "9EBT", "9FML", "9GV5",
              "9I92", "9MYS", "9N1Q", "9N65", "9NB5", "9OE8", "9OGL", "9RIR", "9UUQ", "9W23"}
UA = {"User-Agent": "celeris-validation-benchmark/1.0"}
PAUSE_S = 0.3


# ----------------------------------------------------------------------------------------------------------- select
def _http(url, data=None, timeout=120, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={**UA, **({"Content-Type": "application/json"}
                                                                           if data else {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:                                   # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(2 + 4 * k)


def _search(lo, hi, method):
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match",
                                                               "value": "ELECTRON MICROSCOPY"}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.resolution_combined", "operator": "range",
            "value": {"from": lo, "to": hi, "include_lower": True, "include_upper": hi >= 7.0}}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "em_experiment.reconstruction_method",
                                                               "operator": "exact_match", "value": method}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_accession_info.initial_release_date", "operator": "range",
            "value": {"from": "2016-01-01", "to": "2025-12-31", "include_lower": True, "include_upper": True}}}]},
        "return_type": "entry", "request_options": {"return_all_hits": True,
                                                    "results_content_type": ["experimental"]}}
    r = json.loads(_http("https://search.rcsb.org/rcsbsearch/v2/query", json.dumps(q).encode()))
    return sorted(x["identifier"] for x in r.get("result_set", []))


GQL = """{entries(entry_ids:[%s]){rcsb_id rcsb_entry_info{deposited_atom_count deposited_hydrogen_atom_count
polymer_composition nonpolymer_entity_count branched_entity_count resolution_combined deposited_model_count}
rcsb_entry_container_identifiers{emdb_ids} rcsb_accession_info{initial_release_date}
em_experiment{reconstruction_method} pdbx_vrpt_summary_em{Q_score contour_level_primary_map}
polymer_entities{entity_poly{rcsb_entity_polymer_type rcsb_sample_sequence_length}
rcsb_polymer_entity_container_identifiers{asym_ids}}}}"""


def _meta(ids):
    out = {}
    for i in range(0, len(ids), 100):
        q = GQL % ",".join(f'"{x}"' for x in ids[i:i + 100])
        d = json.loads(_http("https://data.rcsb.org/graphql", json.dumps({"query": q}).encode()))
        for e in d["data"]["entries"] or []:
            out[e["rcsb_id"]] = e
        time.sleep(PAUSE_S)
    return out


def _na_fraction(e):
    na = tot = 0
    for p in e.get("polymer_entities") or []:
        n = (p["entity_poly"]["rcsb_sample_sequence_length"] or 0) * len(
            p["rcsb_polymer_entity_container_identifiers"]["asym_ids"] or [])
        tot += n
        if p["entity_poly"]["rcsb_entity_polymer_type"] in ("DNA", "RNA", "NA-hybrid"):
            na += n
    return na / tot if tot else 0.0


def _emdb(emd):
    d = json.loads(_http(f"https://www.ebi.ac.uk/emdb/api/entry/{emd}"))
    m = d["map"]
    dims = [int(m["dimensions"][k]) for k in ("col", "row", "sec")]
    pdbs = [x["pdb_id"].upper() for x in (d.get("crossreferences", {}).get("pdb_list") or {}).get("pdb_reference", [])]
    cont = [c for c in (m.get("contour_list") or {}).get("contour", []) if c.get("primary")]
    apix = float(m["pixel_spacing"]["x"]["valueOf_"])
    res = None
    for s in d.get("structure_determination_list", {}).get("structure_determination", []):
        for ip in s.get("image_processing", []):
            fr = ip.get("final_reconstruction") or {}
            if fr.get("resolution"):
                res = float(fr["resolution"]["valueOf_"])
    return dict(dims=dims, pdbs=pdbs, contour=float(cont[0]["level"]) if cont else None, apix=apix, res=res)


def _altlocs(pdb):
    """Residues with alternate conformers in the deposited mmCIF (atom_site label_alt_id not '.')."""
    raw = gzip.decompress(_http(f"https://files.rcsb.org/download/{pdb}.cif.gz", timeout=300)).decode(errors="replace")
    cols, n, seen = [], 0, set()
    for ln in raw.splitlines():
        if ln.startswith("_atom_site."):
            cols.append(ln.split()[0][11:])
        elif cols and (ln.startswith("ATOM") or ln.startswith("HETATM")):
            n += 1
            t = ln.split()
            if t[cols.index("label_alt_id")] not in (".", "?"):
                seen.add((t[cols.index("auth_asym_id")], t[cols.index("auth_seq_id")]))
        elif n and ln.startswith("#"):
            break
    return len(seen)


def select(a):
    rng = np.random.default_rng(a.seed)
    rows, log = [], []
    quotas = dict(large=2, na=3, helical=2, hydrogens=1, altloc=2)
    for lo, hi in BINS:
        ids_sp, ids_hx = _search(lo, hi, "SINGLE PARTICLE"), _search(lo, hi, "HELICAL")
        ids_sp = [x for x in ids_sp if x not in TUNING_PDB]
        ids_hx = [x for x in ids_hx if x not in TUNING_PDB]
        rng.shuffle(ids_sp)
        rng.shuffle(ids_hx)
        cand = ids_sp[:a.sample] + ids_hx[:max(40, a.sample // 6)]
        meta = _meta(cand)
        log.append(f"{lo}-{hi} A: {len(ids_sp)} single-particle, {len(ids_hx)} helical entries; {len(cand)} read")
        chosen, tags_of, checked = [], {}, {}

        def ok(pid):                                       # the cheap checks, then the EMDB entry (cached)
            e = meta.get(pid)
            if e is None:
                return None
            emd = e["rcsb_entry_container_identifiers"].get("emdb_ids") or []
            v = e.get("pdbx_vrpt_summary_em") or []
            info = e["rcsb_entry_info"]
            if len(emd) != 1 or not v or v[0].get("Q_score") is None or (info.get("deposited_model_count") or 1) != 1:
                return None
            if pid in checked:
                return checked[pid]
            try:
                em = _emdb(emd[0])
                time.sleep(PAUSE_S)
            except Exception as ex:                        # noqa: BLE001
                log.append(f"  {pid} {emd[0]}: EMDB entry unreadable ({ex})")
                checked[pid] = None
                return None
            res = em["res"] or info["resolution_combined"][0]
            good = (em["pdbs"] == [pid] and em["contour"] is not None and max(em["dims"]) <= MAX_BOX
                    and lo <= res < hi + (1e-6 if hi >= 7 else 0))
            checked[pid] = dict(emd=emd[0], **em, resolution=res) if good else None
            return checked[pid]

        def tags(pid):
            e = meta[pid]
            info = e["rcsb_entry_info"]
            t = []
            if (info.get("deposited_atom_count") or 0) > 100000:
                t.append("large")
            if _na_fraction(e) >= 0.2:
                t.append("na")
            if (e.get("em_experiment") or {}).get("reconstruction_method") == "HELICAL":
                t.append("helical")
            if (info.get("deposited_hydrogen_atom_count") or 0) > 0:
                t.append("hydrogens")
            if (info.get("nonpolymer_entity_count") or 0) > 0:
                t.append("ligand")
            if (info.get("branched_entity_count") or 0) > 0:
                t.append("glycan")
            return t

        order = [x for x in cand if x in meta]
        for pid in order:
            tags_of[pid] = tags(pid)
        n_alt_checked = 0
        for q, k in quotas.items():
            if q == "altloc":
                if lo >= 3.0:
                    continue
                got = 0
                for pid in order:
                    if got >= k or n_alt_checked >= 40:
                        break
                    if pid in chosen or ok(pid) is None:
                        continue
                    n_alt_checked += 1
                    try:
                        na = _altlocs(pid)
                    except Exception:                      # noqa: BLE001
                        continue
                    time.sleep(PAUSE_S)
                    if na > 0:
                        tags_of[pid].append("altloc")
                        chosen.append(pid)
                        got += 1
                continue
            got = sum(q in tags_of[p] for p in chosen)
            for pid in order:
                if got >= k:
                    break
                if pid not in chosen and q in tags_of[pid] and ok(pid) is not None:
                    chosen.append(pid)
                    got += 1
        for pid in order:
            if len(chosen) >= a.per_bin:
                break
            if pid not in chosen and ok(pid) is not None:
                chosen.append(pid)
        for pid in chosen:
            c = checked[pid]
            e = meta[pid]
            info = e["rcsb_entry_info"]
            rows.append(dict(pair=f"{pid.lower()}_{c['emd'][4:]}", pdb=pid, emdb=c["emd"], set="main",
                             bin=f"{lo}-{hi}", resolution=c["resolution"],
                             method=(e.get("em_experiment") or {}).get("reconstruction_method", ""),
                             released=e["rcsb_accession_info"]["initial_release_date"][:10],
                             atoms=info.get("deposited_atom_count"), hydrogens=info.get("deposited_hydrogen_atom_count"),
                             na_fraction=round(_na_fraction(e), 3), composition=info.get("polymer_composition"),
                             box="x".join(map(str, c["dims"])), apix=c["apix"], contour=c["contour"],
                             tags=";".join(tags_of[pid])))
        log.append(f"  chosen {len(chosen)}: " + " ".join(chosen))
        print(log[-2] if len(log) > 1 else "", log[-1], flush=True)
    # the tuning set: the pairs the metrics were tuned or checked on that have a map
    tun = {"3J5P": "EMD-5778", "3J9J": "EMD-5778", "3J9I": "EMD-5623", "6CVM": "EMD-7770", "6YWE": "EMD-10965",
           "6KFH": "EMD-9973", "6SAE": "EMD-10129", "5U6O": "EMD-8511"}
    meta = _meta(list(tun))
    for pid, emd in tun.items():
        em = _emdb(emd)
        e = meta[pid]
        info = e["rcsb_entry_info"]
        res = em["res"] or info["resolution_combined"][0]
        b = next((f"{lo}-{hi}" for lo, hi in BINS if lo <= res < hi), "")
        rows.append(dict(pair=f"{pid.lower()}_{emd[4:]}", pdb=pid, emdb=emd, set="tuning", bin=b, resolution=res,
                         method=(e.get("em_experiment") or {}).get("reconstruction_method", ""),
                         released=e["rcsb_accession_info"]["initial_release_date"][:10],
                         atoms=info.get("deposited_atom_count"), hydrogens=info.get("deposited_hydrogen_atom_count"),
                         na_fraction=round(_na_fraction(e), 3), composition=info.get("polymer_composition"),
                         box="x".join(map(str, em["dims"])), apix=em["apix"], contour=em["contour"],
                         tags=TUNING.get(f"{pid.lower()}_{emd[4:]}", "")))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        f.write(f"# validation_benchmark.py select --seed {a.seed} --per-bin {a.per_bin} --sample {a.sample}; "
                f"{time.strftime('%Y-%m-%d')}\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(a.out + ".log", "w") as f:
        f.write("\n".join(log) + "\n")
    print(f"{len(rows)} pairs -> {a.out}")


def read_pairs(path, part=None):
    with open(path) as f:
        rows = list(csv.DictReader(ln for ln in f if not ln.startswith("#")))
    for r in rows:
        r["resolution"] = float(r["resolution"])
        r["contour"] = float(r["contour"]) if r["contour"] not in ("", "None") else None
    if part:
        i, n = map(int, part.split("/"))
        rows = rows[i - 1::n]
    return rows


# ------------------------------------------------------------------------------------------------------------ fetch
def _files(r, data):
    d = os.path.join(data, r["pair"])
    return d, os.path.join(d, f"emd_{r['emdb'][4:]}.map"), os.path.join(d, f"{r['pdb'].lower()}.cif"), \
        os.path.join(d, f"{r['pdb'].lower()}_validation.xml")


def _download_gz(url, dest):
    tmp = dest + ".part.gz"
    subprocess.run(["curl", "-sfL", "--retry", "4", "--retry-delay", "10", "-A", UA["User-Agent"], "-o", tmp, url],
                   check=True)
    with gzip.open(tmp, "rb") as fi, open(dest + ".part", "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 24)
    os.replace(dest + ".part", dest)
    os.remove(tmp)


def fetch(a):
    for r in read_pairs(a.pairs, a.part):
        d, mp, cif, xml = _files(r, a.data)
        os.makedirs(d, exist_ok=True)
        e, p = r["emdb"][4:], r["pdb"].lower()
        todo = [(mp, f"https://files.wwpdb.org/pub/emdb/structures/EMD-{e}/map/emd_{e}.map.gz"),
                (cif, f"https://files.rcsb.org/download/{p}.cif.gz"),
                (xml, f"https://files.rcsb.org/pub/pdb/validation_reports/{p[1:3]}/{p}/{p}_validation.xml.gz")]
        for dest, url in todo:
            if os.path.exists(dest):
                continue
            t = time.time()
            try:
                _download_gz(url, dest)
                print(f"{r['pair']}: {os.path.basename(dest)} {os.path.getsize(dest) / 1e6:.0f} MB "
                      f"{time.time() - t:.0f} s", flush=True)
            except Exception as ex:                        # noqa: BLE001
                print(f"{r['pair']}: {url} failed: {ex}", flush=True)
                with open(os.path.join(d, "fetch_failed.txt"), "a") as f:
                    f.write(f"{url}\t{ex}\n")
            time.sleep(1.0)


# ----------------------------------------------------------------------------------------------------------- phenix
def _phenix_cmds(r, mp, cif):
    res = r["resolution"]
    force = " --force" if MMCC_FORCE else ""            # Phenix 2.x: map_model_cc runs only with --force (same output)
    return [("map_model_cc", f"phenix.map_model_cc {cif} {mp} resolution={res}{force}", "mmcc.log"),
            ("molprobity", f"phenix.molprobity {cif} keep_hydrogens=False outliers_only=False output.prefix=mp "
                           f"coot=False probe_dots=False", "mp.log"),
            ("rama_z", f"phenix.rama_z {cif}", "ramaz.log"),
            ("emringer", f"phenix.emringer {cif} {mp}", "emringer.log"),
            ("cablam", f"phenix.cablam_validate {cif} output=text", "cablam.txt"),
            ("cablam_oneline", f"phenix.cablam_validate {cif} output=oneline", "cablam_oneline.txt"),
            ("mtriage", f"phenix.mtriage {mp} {cif} resolution={res}", "mtriage.log")]


MMCC_FORCE = False                 # phenix --mmcc-force (Phenix 2.x)
RETRY = ("scattering table", "Bad sense in SHEET", "SHEET", "HELIX")


def clean_cif(src, dst):
    """A copy of an mmCIF for the reference programs' retries: formal charges cleared (phenix.map_model_cc refuses
    "O1-" / "N1+": not in its electron scattering table) and the secondary-structure records dropped (phenix.molprobity
    refused a SHEET record's sense). Coordinates, elements, B and occupancies are unchanged."""
    out, skip, cols, col, in_loop = [], False, [], None, False
    with open(src, errors="replace") as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("loop_"):
            j = i + 1
            names = []
            while j < len(lines) and lines[j].startswith("_"):
                names.append(lines[j].split()[0])
                j += 1
            if names and names[0].startswith(("_struct_sheet", "_struct_conf", "_pdbx_struct_sheet")):
                while j < len(lines) and not lines[j].startswith(("loop_", "#", "_")):
                    j += 1
                i = j
                continue
            out.extend(lines[i:j])
            col = names.index("_atom_site.pdbx_formal_charge") if names and names[0].startswith("_atom_site.") \
                and "_atom_site.pdbx_formal_charge" in names else None
            i = j
            while i < len(lines) and not lines[i].startswith(("loop_", "#", "_", "data_")):
                ln = lines[i]
                if col is not None and ln.startswith(("ATOM", "HETATM")):
                    t = ln.split()
                    if len(t) == len(names):
                        t[col] = "?"
                        ln = " ".join(t)
                out.append(ln)
                i += 1
            continue
        if ln.startswith(("_struct_sheet", "_struct_conf", "_pdbx_struct_sheet")):
            i += 1
            continue
        out.append(ln)
        i += 1
    with open(dst, "w") as f:
        f.write("\n".join(out) + "\n")


def _phenix_pair(r, a):
    d, mp, cif, _ = _files(r, a.data)
    w = os.path.join(a.out, "phenix", r["pair"])
    os.makedirs(w, exist_ok=True)
    tf = os.path.join(w, "timing.json")
    tim = json.load(open(tf)) if os.path.exists(tf) else {}
    if not (os.path.exists(mp) and os.path.exists(cif)):
        tim["missing_input"] = True
        json.dump(tim, open(tf, "w"), indent=1)
        return r["pair"], tim
    for name, cmd, logf in _phenix_cmds(r, mp, cif):
        if name in a.skip.split(","):
            continue
        prev = tim.get(name, {})
        if prev.get("rc") == 0 and not (name == "mtriage" and a.retry and (
                _mtriage(_read(os.path.join(w, logf))) or {}).get("empty")):
            continue
        if prev and (not a.retry or prev.get("clean")):
            continue                                       # failed before: retried once, on the clean copy
        use_clean = bool(prev) and a.retry
        if use_clean:
            err = _read(os.path.join(w, f"{name}.err")) + _read(os.path.join(w, logf))[-5000:]
            if name != "mtriage" and not any(k in err for k in RETRY):
                continue
            ccif = os.path.join(w, "model_clean.cif")
            if not os.path.exists(ccif):
                clean_cif(cif, ccif)
            cmd = cmd.replace(cif, ccif)
        t = time.time()
        p = subprocess.run(["bash", "-c", f"source {a.phenix_env} >/dev/null 2>&1; cd {w}; "
                                          f"timeout {a.timeout} {cmd} > {logf} 2> {name}.err"])
        tim[name] = dict(rc=p.returncode, seconds=round(time.time() - t, 1), **({"clean": True} if use_clean else {}))
        json.dump(tim, open(tf, "w"), indent=1)
    _tidy(w)
    return r["pair"], tim


def _tidy(w):
    """The reference programs' big side files (mtriage's mask, EMRinger's pickles / tables / plots)."""
    for f in os.listdir(w):
        p = os.path.join(w, f)
        if f == "mask.ccp4" or f.endswith("_emringer.pkl") or f.endswith("_emringer.csv"):
            os.remove(p)
        elif f.endswith("_emringer_plots") and os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)


def phenix(a):
    from concurrent.futures import ThreadPoolExecutor
    global MMCC_FORCE
    MMCC_FORCE = bool(getattr(a, "mmcc_force", False))
    if not a.phenix_env:
        raise SystemExit("give --phenix-env (or set PHENIX_ENV): phenix_env.sh of the Phenix install")
    rows = read_pairs(a.pairs, a.part)
    rows.sort(key=lambda r: -int(r["atoms"] or 0))          # the largest first: they set the job's length
    with ThreadPoolExecutor(a.jobs) as ex:
        for pair, tim in ex.map(lambda r: _phenix_pair(r, a), rows):
            print(pair, json.dumps(tim), flush=True)


# ------------------------------------------------------------------------------------------------------------- ours
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def ours(a):
    import torch
    from celeris import modelval as mv
    from celeris.importmap import _cube, _header
    try:
        commit = subprocess.run(["git", "-C", os.path.join(HERE, ".."), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:                                      # noqa: BLE001
        commit = ""
    commit = commit or os.environ.get("CELERIS_COMMIT", "")
    odir = os.path.join(a.out, "ours" + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(odir, exist_ok=True)
    for r in read_pairs(a.pairs, a.part):
        dst = os.path.join(odir, r["pair"] + ".json")
        if os.path.exists(dst) and not a.redo:
            continue
        d, mp, cif, _ = _files(r, a.data)
        out = dict(pair=r["pair"], commit=commit, device=str(mv._dev()), threads=torch.get_num_threads())
        try:
            t0 = time.perf_counter()
            v, apix, o = _header(mp)
            shape = list(v.shape)
            v, o, padded = _cube(v, o, apix)
            m = mv.read_model(cif)
            t1 = time.perf_counter()
            rep = mv.report(v, m, apix, o, res_a=r["resolution"], contour=r["contour"], log=lambda *x: None)
            t2 = time.perf_counter()
            t = rep["residues"]
            out.update(ok=True, summary=rep["summary"], shape=shape, padded=bool(padded), apix=apix,
                       n_atoms=int(len(m)), n_h=int(np.isin(m.element.astype(str), ("H", "D")).sum()),
                       read_s=round(t1 - t0, 2), report_s=round(t2 - t1, 2),
                       residues={k: t[k] for k in ("key", "q", "cc", "rama", "cablam", "rotamer", "cbeta_dev") if k in t},
                       emringer={k: rep["emringer"].get(k) for k in ("score", "residues_scanned", "threshold")})
            print(f"{r['pair']}: {len(m):,} atoms, {t2 - t1:.1f} s, CC_mask {rep['summary']['cc_mask']}, "
                  f"Q {rep['summary'].get('q_mean')}", flush=True)
        except Exception as ex:                            # noqa: BLE001
            import traceback
            out.update(ok=False, error=f"{type(ex).__name__}: {ex}", traceback=traceback.format_exc()[-3000:])
            print(f"{r['pair']}: FAILED {ex}", flush=True)
        with open(dst + ".tmp", "w") as f:
            json.dump(_jsonable(out), f)
        os.replace(dst + ".tmp", dst)
        del out
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


# --------------------------------------------------------------------------------------------------------- diagnose
VDW = {"H": 1.20, "D": 1.20, "C": 1.775, "N": 1.50, "O": 1.45, "F": 1.47, "NA": 2.27, "MG": 1.73, "P": 1.90,
       "S": 1.80, "CL": 1.75, "K": 2.75, "CA": 1.95, "MN": 1.19, "FE": 1.26, "CO": 1.13, "NI": 1.63, "CU": 1.40,
       "ZN": 1.39, "SE": 1.90, "BR": 1.85, "I": 1.98, "B": 1.75}       # cctbx eltbx.van_der_waals_radii (Phenix 1.21.2)


def phenix_mask(m, n, apix, origin, solvent_radius=1.1, shrink=0.9):
    """phenix.map_model_cc's CC_mask region (mmtbx.masks.mask_from_xray_structure, defaults): voxels within
    r_vdW + solvent_radius of an atom, eroded by the shrink-truncation radius. Flat indices into the n^3 cube."""
    import torch
    from scipy.ndimage import distance_transform_edt
    from celeris import modelval as mv
    xyz = (m.xyz - np.asarray(origin)[None]) / apix
    lo = np.clip(np.floor(xyz.min(0) - 8 / apix).astype(int), 0, n - 1)
    hi = np.clip(np.ceil(xyz.max(0) + 8 / apix).astype(int) + 1, 1, n)
    sub = hi - lo                                          # x, y, z
    el = np.char.upper(m.element.astype(str))
    rad = np.array([VDW.get(e, 1.8) for e in el]) + solvent_radius
    ex = np.zeros(sub[::-1], bool)                          # z, y, x
    nb = int(sub.max())
    for r in np.unique(rad):
        sel = rad == r
        p = torch.as_tensor(xyz[sel] - lo[None], dtype=torch.float32)
        lin = mv._near_atoms(p, nb, r / apix).cpu().numpy()  # (indices into an nb^3 cube; x fastest)
        z, rem = np.divmod(lin, nb * nb)
        y, x = np.divmod(rem, nb)
        ok = (x < sub[0]) & (y < sub[1]) & (z < sub[2])
        ex[z[ok], y[ok], x[ok]] = True
    inside = distance_transform_edt(ex) * apix > shrink
    z, y, x = np.nonzero(inside)
    return ((z + lo[2]) * n + (y + lo[1])) * n + (x + lo[0])


def diagnose(a):
    """Where ModelValidate's CC_mask / CC_volume / CC_peaks / CC_box and atom inclusion part from the references':
    per pair, the CCs with phenix.map_model_cc's definitions emulated (model map = the structure factors cut at d_min,
    no blur; region = the bulk-solvent atom mask) and with one of the two changed at a time; atom inclusion with the
    backbone / all atoms counted with and without hydrogens. Writes OUT/diagnose/<pair>.json."""
    import torch
    from celeris import modelval as mv
    from celeris.importmap import _cube, _header
    from celeris.maputil import kgrid3
    from celeris.modelfit import lowpass
    od = os.path.join(a.out, "diagnose")
    os.makedirs(od, exist_ok=True)
    for r in read_pairs(a.pairs, a.part):
        dst = os.path.join(od, r["pair"] + ".json")
        if os.path.exists(dst) and not a.redo:
            continue
        d, mp, cif, _ = _files(r, a.data)
        out = dict(pair=r["pair"])
        try:
            t0 = time.perf_counter()
            v0, apix, o0 = _header(mp)
            shp = v0.shape
            v, o, padded = _cube(v0, o0, apix)
            n = v.shape[0]
            off = [n // 2 - k // 2 for k in shp] if padded else [0, 0, 0]
            box = np.zeros((n, n, n), bool)
            box[tuple(slice(q, q + k) for q, k in zip(off, shp))] = True
            m = mv.read_model(cif)
            # map_model_cc boxes the map around the model first (box_all_maps_around_model_and_shift_origin,
            # box_cushion 5 A): CC_box / CC_volume / CC_peaks are over that box
            xv = (m.xyz - np.asarray(o)[None]) / apix
            lo_ = np.clip(np.floor(xv.min(0) - 5.0 / apix).astype(int), 0, n)
            hi_ = np.clip(np.ceil(xv.max(0) + 5.0 / apix).astype(int) + 1, 0, n)
            near = np.zeros_like(box)
            near[lo_[2]:hi_[2], lo_[1]:hi_[1], lo_[0]:hi_[0]] = True
            boxi = torch.as_tensor(np.flatnonzero((box & near).reshape(-1)))
            boxall = torch.as_tensor(np.flatnonzero(box.reshape(-1)))
            res = max(r["resolution"], 2 * apix)
            vt = torch.as_tensor(v)
            b0 = 10.0 * apix * apix
            mm_raw = mv.model_map(m, n, apix, o, b_add=b0, dev=torch.device("cpu"))
            k = kgrid3(n, mm_raw.device) / (n * apix)
            F = torch.fft.rfftn(mm_raw) * torch.exp(b0 * k * k / 4) * (k < 1.0 / res)
            mm_phx = torch.fft.irfftn(F, s=mm_raw.shape)       # no blur, cut at d_min (structure_factor_box_from_map)
            del F
            mm_cel = lowpass(mm_raw, apix, res)                # what ModelValidate correlates (b_add kept)
            vf, pf, cf = vt.reshape(-1), mm_phx.reshape(-1), mm_cel.reshape(-1)
            pm = torch.as_tensor(phenix_mask(m, n, apix, o))
            mc = mv.one_conformer(m)
            xyz_vox = torch.as_tensor((mc.xyz - np.asarray(o)[None]) / apix, dtype=torch.float32)
            ra = mv.atom_radius(res, float(np.mean(mc.b)) if len(mc) else 30.0)
            cm = mv._near_atoms(xyz_vox, n, ra / apix).cpu()
            P = mv._pearson
            N = len(pm)
            vb, pb = vf[boxi], pf[boxi]
            top_p = torch.topk(pb, N).indices
            top_v = torch.topk(vb, N).indices
            u = torch.unique(torch.cat([top_p, top_v]))
            out["phenix_def"] = dict(cc_mask=P(vf[pm], pf[pm]), cc_volume=P(vb[top_p], pb[top_p]),
                                     cc_peaks=P(vb[u], pb[u]), cc_box=P(vb, pb), mask_voxels=N)
            out["phenix_def"]["cc_box_whole_map"] = P(vf[boxall], pf[boxall])
            out["ours_map_phenix_mask"] = dict(cc_mask=P(vf[pm], cf[pm]), cc_box_model_box=P(vf[boxi], cf[boxi]),
                                               cc_box_whole_map=P(vf[boxall], cf[boxall]))
            out["phenix_map_ours_mask"] = dict(cc_mask=P(vf[cm], pf[cm]), mask_voxels=int(len(cm)), atom_radius_a=ra)
            # atom inclusion variants (the contour as given to ModelValidate)
            lev = r["contour"]
            if lev is not None:
                xa = torch.as_tensor((m.xyz - np.asarray(o)[None]) / apix, dtype=torch.float32)
                vals = mv.sample_at(vt, xa)
                inb = ((xa >= 0) & (xa <= n - 1)).all(1).numpy()
                inc = (vals >= lev) & inb
                nm = m.name.astype(str)
                el = np.char.upper(m.element.astype(str))
                h = np.isin(el, ("H", "D"))
                wat = np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD"))
                bbh = np.isin(nm, ("N", "CA", "C", "O"))
                bbH = bbh | np.isin(nm, ("H", "HA", "HA2", "HA3", "H1", "H2", "H3"))
                mc_ = mv.one_conformer(m)
                out["inclusion"] = dict(
                    all_heavy=float(inc[~h & ~wat].mean()), all_with_h=float(inc[~wat].mean()),
                    backbone_heavy=float(inc[bbh & ~wat].mean()), backbone_with_h=float(inc[bbH & ~wat].mean()),
                    n_h=int(h.sum()), n_atoms=int(len(m)), n_atoms_one_conformer=int(len(mc_)))
            out["seconds"] = round(time.perf_counter() - t0, 1)
            out["ok"] = True
            print(r["pair"], json.dumps({k: out[k] for k in ("phenix_def", "ours_map_phenix_mask")}), flush=True)
        except Exception as ex:                            # noqa: BLE001
            import traceback
            out.update(ok=False, error=f"{type(ex).__name__}: {ex}", traceback=traceback.format_exc()[-2000:])
            print(r["pair"], "FAILED", ex, flush=True)
        with open(dst, "w") as f:
            json.dump(_jsonable(out), f)


# ------------------------------------------------------------------------------------------------------------ parse
def _num(pat, text, cast=float, last=True):
    m = re.findall(pat, text, re.M)
    if not m:
        return None
    x = m[-1] if last else m[0]
    try:
        return cast(x)
    except ValueError:
        return None


def _read(p):
    try:
        with open(p, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def parse_phenix(w):
    out, why = {}, {}
    t = _read(os.path.join(w, "mmcc.log"))
    for k in ("CC_mask", "CC_volume", "CC_peaks", "CC_box"):
        out[k.lower()] = _num(rf"^\s*{k}\s*:\s*(-?[\d.]+)", t)
    if out["cc_mask"] is None:
        why["map_model_cc"] = _tail(w, "map_model_cc")
    t = _read(os.path.join(w, "mp.log"))
    pats = dict(rama_outliers_pct=r"Ramachandran outliers\s*=\s*([\d.]+)\s*%", rama_favoured_pct=r"favored\s*=\s*([\d.]+)\s*%",
                rotamer_outliers_pct=r"Rotamer outliers\s*=\s*([\d.]+)\s*%", cbeta_deviations=r"C-beta deviations\s*=\s*(\d+)",
                clashscore=r"Clashscore\s*=\s*([\d.]+)", bond_rmsd=r"RMS\(bonds\)\s*=\s*([\d.]+)",
                angle_rmsd=r"RMS\(angles\)\s*=\s*([\d.]+)", molprobity_score=r"MolProbity score\s*=\s*([\d.]+)")
    for k, p in pats.items():
        out[k] = _num(p, t)
    if out["rama_favoured_pct"] is None:
        why["molprobity"] = _tail(w, "molprobity")
    t = _read(os.path.join(w, "ramaz.log"))
    for part, key in (("whole", "rama_z"), ("helix", "rama_z_helix"), ("sheet", "rama_z_sheet"), ("loop", "rama_z_loop")):
        m = re.findall(rf"{part}\s*:\s*([-\d.]+)\s*\(\s*([-\d.]+)\),\s*residues:\s*(\d+)", t)
        out[key], out[key + "_sd"], out[key + "_n"] = (float(m[-1][0]), float(m[-1][1]), int(m[-1][2])) if m else \
            (None, None, None)
    if out["rama_z"] is None:
        why["rama_z"] = _tail(w, "rama_z")
    t = _read(os.path.join(w, "emringer.log"))
    out["emringer"] = _num(r"EMRinger Score:\s*([-0-9.]+)", t)
    if out["emringer"] is None:
        why["emringer"] = _tail(w, "emringer")
    t = _read(os.path.join(w, "cablam_oneline.txt"))
    m = re.findall(r"^[^:\n]+:(\d+):([\d.]+):([\d.]+):([\d.]+)\s*$", t, re.M)
    if m:
        n, dis, outl, ca = m[-1]
        out.update(cablam_residues=int(n), cablam_disfavored_pct=float(dis), cablam_outliers_pct=float(outl),
                   cablam_ca_outliers_pct=float(ca))
    else:
        why["cablam"] = _tail(w, "cablam_oneline")
    t = _read(os.path.join(w, "mtriage.log"))
    out["mtriage"] = _mtriage(t)
    if not out["mtriage"] or out["mtriage"].get("empty"):
        why["mtriage"] = _tail(w, "mtriage")
    tim = os.path.join(w, "timing.json")
    out["timing"] = json.load(open(tim)) if os.path.exists(tim) else {}
    out["failed"] = why
    return out


def _tail(w, name, n=400):
    t = _read(os.path.join(w, f"{name}.err")).strip()
    tim = os.path.join(w, "timing.json")
    rc = json.load(open(tim)).get(name, {}).get("rc") if os.path.exists(tim) else None
    s = [ln for ln in t.splitlines() if ln.strip() and "Warning" not in ln][-3:]
    return f"rc {rc}: " + " | ".join(s)[-n:] if (rc is not None or s) else "not run"


def _mtriage(t):
    """mtriage's resolution table ("masked unmasked" columns): d_model, d99 and the map-model FSC crossings."""
    rows = {"d_model": r"comparing with model \(d_model\)", "d99": r"using map alone \(d99\)",
            "d_fsc_model_0": r"FSC\(map,model map\)=0 ", "d_fsc_model_0143": r"FSC\(map,model map\)=0\.143",
            "d_fsc_model_05": r"FSC\(map,model map\)=0\.5"}
    out = {}
    f = (lambda x: None if x == "None" else float(x))
    for k, p in rows.items():
        m = re.search(p + r"\s*:\s*([-\d.]+|None)\s+([-\d.]+|None)", t)
        if m:
            out[k] = dict(masked=f(m.group(1)), unmasked=f(m.group(2)))
    return out if any(v["masked"] is not None for v in out.values() if v) and \
        (out.get("d_fsc_model_05") or {}).get("masked") is not None else ({} if not out else dict(out, empty=True))


def parse_xml(path):
    try:
        root = ET.parse(path).getroot()
    except Exception as ex:                                # noqa: BLE001
        return dict(error=str(ex))
    e = root.find("Entry").attrib
    f = (lambda k: float(e[k]) if e.get(k) not in (None, "", "NotAvailable") else None)
    q, rama, rota = {}, {}, {}
    for g in root.iter("ModelledSubgroup"):
        x = g.attrib
        if x.get("model", "1") != "1":
            continue
        k = f"{x['chain']}:{x['resnum']}{x.get('icode', '').strip()}:{x['resname']}"
        if "Q_score" in x:
            q[k] = float(x["Q_score"])
        if "rama" in x:
            rama[k] = x["rama"]
        if "rota" in x:
            rota[k] = x["rota"]
    return dict(q_score=f("Q_score"), atom_inclusion_all=f("atom_inclusion_all_atoms"),
                atom_inclusion_backbone=f("atom_inclusion_backbone"), contour=f("contour_level_primary_map"),
                clashscore=f("clashscore"), rama_outliers_pct=f("percent-rama-outliers"),
                rotamer_outliers_pct=f("percent-rota-outliers"), bonds_rmsz=f("bonds_rmsz"),
                angles_rmsz=f("angles_rmsz"), fsc05=f("calculated_fsc_resolution_by_cutoff_0.5"),
                program_versions={k: e.get(k) for k in e if k.endswith("version")},
                per_residue_q=q, per_residue_rama=rama, per_residue_rota=rota)


def parse(a):
    od = os.path.join(a.out, "reference")
    os.makedirs(od, exist_ok=True)
    for r in read_pairs(a.pairs, a.part):
        _, _, _, xml = _files(r, a.data)
        w = os.path.join(a.out, "phenix", r["pair"])
        if os.path.isdir(w):
            _tidy(w)
        ref = dict(pair=r["pair"], phenix=parse_phenix(w),
                   wwpdb=parse_xml(xml) if os.path.exists(xml) else dict(error="no validation XML"))
        with open(os.path.join(od, r["pair"] + ".json"), "w") as f:
            json.dump(ref, f)
        p = ref["phenix"]
        print(r["pair"], {k: p.get(k) for k in ("cc_mask", "rama_favoured_pct", "emringer", "rama_z",
                                                "cablam_outliers_pct")}, "failed:", list(p["failed"]), flush=True)


# ---------------------------------------------------------------------------------------------------------- analyse
# name, label, ours (summary key or callable), reference (callable on the reference json), tolerance, unit
def _p(k):
    return lambda ref: ref["phenix"].get(k)


def _w(k):
    return lambda ref: ref["wwpdb"].get(k)


def _mtr(k, which):
    def f(ref):
        m = ref["phenix"].get("mtriage") or {}
        return (m.get(k) or {}).get(which)
    return f


METRICS = [
    ("cc_mask", "CC_mask", "cc_mask", _p("cc_mask"), 0.02, "", "phenix.map_model_cc"),
    ("cc_volume", "CC_volume", "cc_volume", _p("cc_volume"), 0.02, "", "phenix.map_model_cc"),
    ("cc_peaks", "CC_peaks", "cc_peaks", _p("cc_peaks"), 0.02, "", "phenix.map_model_cc"),
    ("cc_box", "CC_box", "cc_box", _p("cc_box"), 0.02, "", "phenix.map_model_cc"),
    ("q_mean", "mean Q-score", "q_mean", _w("q_score"), 0.02, "", "wwPDB report (MapQ)"),
    ("atom_inclusion", "atom inclusion, all atoms", "atom_inclusion", _w("atom_inclusion_all"), 0.02, "",
     "wwPDB report"),
    ("backbone_inclusion", "atom inclusion, backbone", "backbone_inclusion", _w("atom_inclusion_backbone"), 0.02, "",
     "wwPDB report"),
    # the wwPDB report's backbone inclusion of a model with hydrogens equals its all-atom inclusion (the diagnose
    # step's variants: not backbone atoms with their hydrogens), so the backbone comparison holds for models without H
    ("backbone_inclusion_noH", "atom inclusion, backbone (models without H)",
     lambda o: None if o.get("n_h") else o["summary"].get("backbone_inclusion"), _w("atom_inclusion_backbone"), 0.02, "",
     "wwPDB report"),
    ("emringer", "EMRinger score", "emringer_score", _p("emringer"), 0.05, "", "phenix.emringer"),
    ("rama_favoured", "Ramachandran favoured", "rama_favoured_pct", _p("rama_favoured_pct"), 0.5, "%",
     "phenix.molprobity"),
    ("rama_outliers", "Ramachandran outliers", "rama_outliers_pct", _p("rama_outliers_pct"), 0.5, "%",
     "phenix.molprobity"),
    ("rama_outliers_wwpdb", "Ramachandran outliers (wwPDB)", "rama_outliers_pct", _w("rama_outliers_pct"), 0.5, "%",
     "wwPDB report (MolProbity)"),
    ("rama_z", "Rama-Z, whole model", "rama_z_whole", _p("rama_z"), 0.5, "", "phenix.rama_z"),
    ("rama_z_helix", "Rama-Z, helix", "rama_z_helix", _p("rama_z_helix"), 0.5, "", "phenix.rama_z"),
    ("rama_z_sheet", "Rama-Z, sheet", "rama_z_sheet", _p("rama_z_sheet"), 0.5, "", "phenix.rama_z"),
    ("rama_z_loop", "Rama-Z, loop", "rama_z_loop", _p("rama_z_loop"), 0.5, "", "phenix.rama_z"),
    ("rotamer_outliers", "rotamer outliers", "rotamer_outliers_pct", _p("rotamer_outliers_pct"), 0.5, "%",
     "phenix.molprobity"),
    ("rotamer_outliers_wwpdb", "rotamer outliers (wwPDB)", "rotamer_outliers_pct", _w("rotamer_outliers_pct"), 0.5,
     "%", "wwPDB report (MolProbity)"),
    ("cbeta", "C-beta deviations (count)", "cbeta_outliers", _p("cbeta_deviations"), 0.5, "count", "phenix.molprobity"),
    ("cablam_outliers", "CaBLAM outliers", "cablam_outliers_pct", _p("cablam_outliers_pct"), 0.5, "%",
     "phenix.cablam_validate"),
    ("cablam_disfavored", "CaBLAM disfavoured", "cablam_disfavored_pct", _p("cablam_disfavored_pct"), 0.5, "%",
     "phenix.cablam_validate"),
    ("cablam_ca", "CaBLAM C-alpha outliers", "cablam_ca_outliers_pct", _p("cablam_ca_outliers_pct"), 0.5, "%",
     "phenix.cablam_validate"),
    ("fsc05_masked", "map-model FSC 0.5, masked", "map_model_masked_0.5_a", _mtr("d_fsc_model_05", "masked"), 0.2,
     "A", "phenix.mtriage"),
    ("fsc05_unmasked", "map-model FSC 0.5, unmasked", "map_model_0.5_a", _mtr("d_fsc_model_05", "unmasked"), 0.2,
     "A", "phenix.mtriage"),
    # side tables: not the same definition (labelled as such in the document)
    ("clash_side", "clashscore: ours heavy-atom vs MolProbity all-atom", "clash_score", _p("clashscore"), None, "",
     "phenix.molprobity (all-atom)"),
    ("bond_side", "bond rmsd: ours backbone + C-beta vs all bonds", "bond_rmsd_bb", _p("bond_rmsd"), None, "A",
     "phenix.molprobity"),
    ("angle_side", "angle rmsd: ours backbone + C-beta vs all angles", "angle_rmsd_bb", _p("angle_rmsd"), None, "deg",
     "phenix.molprobity"),
]


def _stats(x, y, tol):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n == 0:
        return dict(n=0)
    d = x - y
    out = dict(n=n, ref_mean=float(np.mean(y)), ours_mean=float(np.mean(x)), mean_diff=float(np.mean(d)),
               sd_diff=float(np.std(d, ddof=1)) if n > 1 else 0.0, mean_abs_diff=float(np.mean(np.abs(d))),
               max_abs_diff=float(np.max(np.abs(d))))
    if n > 2 and np.std(x) > 0 and np.std(y) > 0:
        out["r"] = float(np.corrcoef(x, y)[0, 1])
        sl, ic = np.polyfit(y, x, 1)
        out.update(slope=float(sl), intercept=float(ic))
    if tol is not None:
        out["within_tol"] = float(np.mean(np.abs(d) <= tol + 1e-9))
        out["tol"] = tol
    return out


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def analyse(a):
    import matplotlib
    matplotlib.use("Agg")
    rows = read_pairs(a.pairs)
    odir = os.path.join(a.out, "analysis" + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(odir, exist_ok=True)
    oursd = os.path.join(a.out, "ours" + (f"_{a.tag}" if a.tag else ""))
    data, fails = [], []
    for r in rows:
        o = _load(os.path.join(oursd, r["pair"] + ".json"))
        ref = _load(os.path.join(a.out, "reference", r["pair"] + ".json"))
        if o is None or not o.get("ok"):
            fails.append((r["pair"], "Celeris", "not run" if o is None else o.get("error", "")[:200]))
        if ref is None:
            fails.append((r["pair"], "reference", "not parsed"))
        else:
            for k, v in ref["phenix"].get("failed", {}).items():
                fails.append((r["pair"], f"phenix.{k}", v))
            if ref["wwpdb"].get("error"):
                fails.append((r["pair"], "wwPDB XML", ref["wwpdb"]["error"]))
        data.append((r, o if o and o.get("ok") else None, ref))
    table, per_pair = [], []
    for name, label, ok_, rf, tol, unit, src in METRICS:
        for r, o, ref in data:
            if o is None or ref is None:
                continue
            x = o["summary"].get(ok_) if isinstance(ok_, str) else ok_(o)
            y = rf(ref)
            if x is None or y is None:
                continue
            per_pair.append(dict(metric=name, pair=r["pair"], set=r["set"], bin=r["bin"], resolution=r["resolution"],
                                 ours=float(x), reference=float(y), diff=float(x) - float(y), tags=r["tags"]))
    with open(os.path.join(odir, "per_pair.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_pair[0]))
        w.writeheader()
        w.writerows(per_pair)
    bins = [f"{lo}-{hi}" for lo, hi in BINS]
    for name, label, ok_, rf, tol, unit, src in METRICS:
        for st in ("main", "tuning"):
            pp = [p for p in per_pair if p["metric"] == name and p["set"] == st]
            groups = [("all", pp)] + ([(b, [p for p in pp if p["bin"] == b]) for b in bins] if st == "main" else [])
            for g, sel in groups:
                s = _stats([p["ours"] for p in sel], [p["reference"] for p in sel], tol)
                table.append(dict(metric=name, label=label, reference=src, set=st, group=g, unit=unit, **s))
    with open(os.path.join(odir, "agreement.csv"), "w", newline="") as f:
        keys = ["metric", "label", "reference", "set", "group", "unit", "n", "r", "mean_diff", "sd_diff",
                "mean_abs_diff", "max_abs_diff", "slope", "intercept", "within_tol", "tol", "ref_mean", "ours_mean"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    # worst five per metric (main set)
    worst = {}
    for name, *_ in METRICS:
        pp = sorted([p for p in per_pair if p["metric"] == name and p["set"] == "main"], key=lambda p: -abs(p["diff"]))
        worst[name] = pp[:5]
    # per-residue Q and Ramachandran class agreement
    resq, resrama = [], []
    for r, o, ref in data:
        if o is None or ref is None:
            continue
        t = o["residues"]
        wq = ref["wwpdb"].get("per_residue_q") or {}
        keys = [(k, q) for k, q in zip(t["key"], t["q"]) if q is not None and k in wq]
        if len(keys) > 10:
            x = np.array([q for _, q in keys])
            y = np.array([wq[k] for k, _ in keys])
            resq.append(dict(pair=r["pair"], set=r["set"], bin=r["bin"], residues=len(keys),
                             matched_share=round(len(keys) / max(1, len(wq)), 4),
                             r=round(float(np.corrcoef(x, y)[0, 1]), 4) if np.std(x) > 0 and np.std(y) > 0 else None,
                             mean_diff=round(float(np.mean(x - y)), 4), mad=round(float(np.mean(np.abs(x - y))), 4)))
        code = {"Favored": 2, "Allowed": 1, "OUTLIER": 0}
        mr = ref["wwpdb"].get("per_residue_rama") or {}      # MolProbity's classes, per residue, in the wwPDB report
        both = [(int(c), code[mr[k]]) for k, c in zip(t["key"], t["rama"]) if c is not None and c >= 0 and k in mr]
        if both:
            b = np.array(both)
            resrama.append(dict(pair=r["pair"], set=r["set"], residues=len(b), same=round(float(np.mean(b[:, 0] == b[:, 1])), 4),
                                ours_out=int((b[:, 0] == 0).sum()), mp_out=int((b[:, 1] == 0).sum()),
                                both_out=int(((b[:, 0] == 0) & (b[:, 1] == 0)).sum())))
    for nm, rr in (("per_residue_q.csv", resq), ("per_residue_rama.csv", resrama)):
        if rr:
            with open(os.path.join(odir, nm), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)
    # timing
    tims = []
    for r, o, ref in data:
        if o is None or ref is None:
            continue
        tm = ref["phenix"].get("timing", {})
        tims.append(dict(pair=r["pair"], atoms=o["n_atoms"], box=max(o["shape"]), celeris_s=o["report_s"],
                         celeris_read_s=o["read_s"],
                         **{f"{k}_s": (tm.get(k) or {}).get("seconds") for k in
                            ("map_model_cc", "molprobity", "rama_z", "emringer", "cablam", "mtriage")}))
    if tims:
        with open(os.path.join(odir, "timing.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tims[0]))
            w.writeheader()
            w.writerows(tims)
    with open(os.path.join(odir, "failures.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "program", "reason"])
        w.writerows(fails)
    with open(os.path.join(odir, "worst.json"), "w") as f:
        json.dump(worst, f, indent=1)
    _diagnosed(a, data, odir)
    _figures(per_pair, odir, a.docs_figs)
    _markdown(table, worst, resq, resrama, tims, fails, data, odir)
    print(f"analysis -> {odir}")


def _diagnosed(a, data, odir):
    """The diagnose step's results against the references: Phenix's CCs vs their emulation (phenix_def) and vs the two
    half-way variants; the wwPDB backbone inclusion vs our backbone counted with / without hydrogens and vs all atoms.
    Writes diagnose.csv (one row per pair) and diagnose.md (statistics)."""
    dd = os.path.join(a.out, "diagnose")
    rows = []
    for r, o, ref in data:
        g = _load(os.path.join(dd, r["pair"] + ".json"))
        if g is None or not g.get("ok") or ref is None:
            continue
        ph, ww, inc = ref["phenix"], ref["wwpdb"], g.get("inclusion") or {}
        row = dict(pair=r["pair"], set=r["set"], bin=r["bin"], n_h=inc.get("n_h"))
        for k in ("cc_mask", "cc_volume", "cc_peaks", "cc_box"):
            row[f"phenix_{k}"] = ph.get(k)
            row[f"emulated_{k}"] = g["phenix_def"].get(k)
        row["emulated_cc_box_whole_map"] = g["phenix_def"].get("cc_box_whole_map")
        row["ours_map_phenix_mask_cc_mask"] = g["ours_map_phenix_mask"].get("cc_mask")
        row["phenix_map_ours_mask_cc_mask"] = g["phenix_map_ours_mask"].get("cc_mask")
        row["wwpdb_backbone"], row["wwpdb_all"] = ww.get("atom_inclusion_backbone"), ww.get("atom_inclusion_all")
        for k in ("backbone_heavy", "backbone_with_h", "all_heavy", "all_with_h"):
            row[k] = inc.get(k)
        rows.append(row)
    if not rows:
        return
    with open(os.path.join(odir, "diagnose.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L = ["| comparison | subset | n | r | mean diff | sd diff | within 0.02 |", "|---|---|---|---|---|---|---|"]

    def line(label, sub, xs, ys):
        s_ = _stats(xs, ys, 0.02)
        if s_.get("n"):
            L.append(f"| {label} | {sub} | {s_['n']} | {_fmt(s_.get('r'))} | {_fmt(s_.get('mean_diff'))} | "
                     f"{_fmt(s_.get('sd_diff'))} | {_fmt(s_.get('within_tol'), 2)} |")
    main = [x for x in rows if x["set"] == "main"]
    for k in ("cc_mask", "cc_volume", "cc_peaks", "cc_box"):
        sel = [x for x in main if x[f"phenix_{k}"] is not None and x[f"emulated_{k}"] is not None]
        line(f"{k}: emulated - Phenix", "main", [x[f"emulated_{k}"] for x in sel], [x[f"phenix_{k}"] for x in sel])
    for key, lab in (("ours_map_phenix_mask_cc_mask", "CC_mask, ModelValidate's model map in Phenix's mask"),
                     ("phenix_map_ours_mask_cc_mask", "CC_mask, Phenix's model map in the atom-radius mask")):
        sel = [x for x in main if x[key] is not None and x["phenix_cc_mask"] is not None]
        line(f"{lab} - Phenix", "main", [x[key] for x in sel], [x["phenix_cc_mask"] for x in sel])
    for hs, nm in ((False, "models without H"), (True, "models with H")):
        sel = [x for x in main if x["wwpdb_backbone"] is not None and x["backbone_heavy"] is not None
               and bool(x["n_h"]) == hs]
        for k in ("backbone_heavy", "backbone_with_h", "all_heavy"):
            line(f"{k} - wwPDB backbone inclusion", nm, [x[k] for x in sel], [x["wwpdb_backbone"] for x in sel])
        line("wwPDB backbone - wwPDB all-atom inclusion", nm, [x["wwpdb_backbone"] for x in sel],
             [x["wwpdb_all"] for x in sel])
    with open(os.path.join(odir, "diagnose.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def _figures(per_pair, odir, docs_figs):
    """Per metric: Celeris vs the reference (identity line, tolerance band) and the difference against resolution;
    light theme (plotstyle), small PNGs."""
    import matplotlib.pyplot as plt
    from celeris import plotstyle
    plotstyle.apply("light")
    T = plotstyle.T
    fdir = docs_figs or os.path.join(odir, "figures")
    os.makedirs(fdir, exist_ok=True)
    for name, label, ok_, rf, tol, unit, src in METRICS:
        pp = [p for p in per_pair if p["metric"] == name]
        if not pp:
            continue
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.3))
        for st, kw in (("main", dict(s=13, color=T.series[0], alpha=0.8, edgecolors="none", label="main set")),
                       ("tuning", dict(s=24, marker="x", color=T.series[1], linewidths=1.2, label="tuning set"))):
            s = [p for p in pp if p["set"] == st]
            if s:
                ax.scatter([p["reference"] for p in s], [p["ours"] for p in s], **kw)
                bx.scatter([p["resolution"] for p in s], [p["diff"] for p in s], **kw)
        v = [p["reference"] for p in pp] + [p["ours"] for p in pp]
        lo, hi = min(v), max(v)
        pad = 0.05 * (hi - lo or 1)
        xs = [lo - pad, hi + pad]
        ax.plot(xs, xs, lw=0.8, color=T.ink3, zorder=0)
        if tol:
            ax.fill_between(xs, [x - tol for x in xs], [x + tol for x in xs], color=T.ink3, alpha=0.12, lw=0, zorder=0)
            bx.axhspan(-tol, tol, color=T.ink3, alpha=0.12, lw=0, zorder=0)
        bx.axhline(0, lw=0.8, color=T.ink3, zorder=0)
        ax.set_xlim(*xs)
        ax.set_ylim(*xs)
        u = f" ({unit})" if unit and unit != "count" else ""
        ax.set_xlabel(f"{src}{u}")
        ax.set_ylabel(f"Celeris{u}")
        bx.set_xlabel("map resolution (\u00c5)")
        bx.set_ylabel(f"Celeris - reference{u}")
        ax.set_title(label)
        ax.legend(loc="upper left", fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, f"{name}.png"), dpi=100)
        plt.close(fig)


def _fmt(x, k=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{k}f}" if isinstance(x, float) else str(x))


def _markdown(table, worst, resq, resrama, tims, fails, data, odir):
    L = ["| metric | reference | set | bins | n | r | mean diff | sd diff | slope | intercept | within tol | tol |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        if t.get("n", 0) == 0:
            continue
        L.append(f"| {t['label']} | {t['reference']} | {t['set']} | {t['group']} | {t['n']} | {_fmt(t.get('r'))} | "
                 f"{_fmt(t.get('mean_diff'))} | {_fmt(t.get('sd_diff'))} | {_fmt(t.get('slope'))} | "
                 f"{_fmt(t.get('intercept'))} | {_fmt(t.get('within_tol'), 2)} | {_fmt(t.get('tol'))} |")
    L += ["", "## Worst five per metric", ""]
    for k, pp in worst.items():
        L.append(f"- {k}: " + "; ".join(f"{p['pair']} ({p['bin']}, {p['tags']}) ours {p['ours']:.3f} ref "
                                        f"{p['reference']:.3f}" for p in pp))
    if resq:
        rs = np.array([x["r"] for x in resq if x["r"] is not None and x["set"] == "main"])
        L += ["", f"Per-residue Q vs wwPDB MapQ (main set): {len(rs)} pairs, median r {np.median(rs):.3f}, "
              f"10th percentile {np.percentile(rs, 10):.3f}, minimum {rs.min():.3f}"]
    if resrama:
        sm = np.array([x["same"] for x in resrama if x["set"] == "main"])
        L.append(f"Per-residue Ramachandran class vs MolProbity: median share the same {np.median(sm):.4f}, min {sm.min():.4f}")
    if tims:
        c = np.array([t["celeris_s"] for t in tims], float)
        L.append(f"Celeris report: median {np.median(c):.1f} s, max {c.max():.1f} s")
        for k in ("map_model_cc", "molprobity", "rama_z", "emringer", "cablam", "mtriage"):
            v = np.array([t[f"{k}_s"] for t in tims if t.get(f"{k}_s") is not None], float)
            if len(v):
                L.append(f"phenix.{k}: median {np.median(v):.1f} s, max {v.max():.1f} s")
    L += ["", f"Failures: {len(fails)}", ""] + [f"- {p} {prog}: {why}" for p, prog, why in fails]
    with open(os.path.join(odir, "agreement.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--seed", type=int, default=20261107)
    s.add_argument("--per-bin", type=int, default=25)
    s.add_argument("--sample", type=int, default=300, help="single-particle entries read per bin")
    s.add_argument("--out", default=os.path.join(HERE, "data", "validation_pairs.csv"))
    for c in ("fetch", "phenix", "ours", "diagnose", "parse", "analyse"):
        p = sub.add_parser(c)
        p.add_argument("--pairs", default=os.path.join(HERE, "data", "validation_pairs.csv"))
        p.add_argument("--data", default="")
        p.add_argument("--out", default="")
        p.add_argument("--part", default="")
        p.add_argument("--tag", default="")
        p.add_argument("--jobs", type=int, default=4)
        p.add_argument("--phenix-env", default=os.environ.get("PHENIX_ENV", ""),
                       help="phenix_env.sh of the Phenix install (default $PHENIX_ENV)")
        p.add_argument("--timeout", default="4h")
        p.add_argument("--skip", default="")
        p.add_argument("--mmcc-force", dest="mmcc_force", action="store_true", help="phenix: Phenix 2.x needs --force for "
                       "phenix.map_model_cc (replaced by map_correlations; same output)")
        p.add_argument("--redo", action="store_true")
        p.add_argument("--retry", action="store_true", help="phenix: rerun failed commands once on clean_cif's copy")
        p.add_argument("--docs-figs", default="")
    a = ap.parse_args()
    dict(select=select, fetch=fetch, phenix=phenix, ours=ours, diagnose=diagnose, parse=parse, analyse=analyse)[a.cmd](a)


if __name__ == "__main__":
    main()
