# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel `prior` (a structure prediction as a prior) against the current defaults, on public EMDB maps at 4 - 8 A
with deposited models released after the AlphaFold DB model of every chain.

    python scripts/modelprior_eval.py select --list L.json --data DATA          # the fixed-seed draw: dev, then held-out
    python scripts/modelprior_eval.py fetch  --list L.json --data DATA          # maps
    python scripts/modelprior_eval.py starts --list L.json --data DATA --out OUT  # P01_af.pdb ... (AFDB models placed)
    python scripts/modelprior_eval.py run    --list L.json --data DATA --out OUT --arm prior [--tag T] [--set ..] CASE ...
    python scripts/modelprior_eval.py score  --list L.json --data DATA --out OUT --tag T CASE ...
    python scripts/modelprior_eval.py analyze --list L.json --out OUT --tags a,b,c --split held --record R.json

Draw: RCSB single-particle EM entries at 4.0 - 8.0 A released from RELEASED[0], one model, no nucleic acids, 1 - 3
protein entities and at most MAX_CHAINS protein chains each with one UniProt accession, >= MIN_RES modelled residues,
box <= 400; ids sorted and permuted by default_rng(SEED); taken in that order when every protein chain has an AlphaFold
DB model created before the entry's release, the models cover >= MIN_COVER of the deposited protein residues and
differ from them by >= MIN_START_RMSD A C-alpha rms after a per-chain core superposition (there is something to
refine), and no accession was taken before. The first N_DEV are the dev set (weights, cutoffs tuned there), the next
N_HELD the held-out set (reported). Cases are named P01, P02, ... in that order; the mapping to entries stays in
the list file (private). A case whose deposited model fits its map as read with CC_mask under MIN_DEPOSITED_CC is
left out of the analysis (a model and a map file in different frames; checked for every case before any held-out run).

Start (`starts`): per protein chain the AlphaFold DB model's residues aligned to the deposited chain's (same residue
name), superposed on the deposited C-alphas (Kabsch, refitted on pairs within 3 A, 10 rounds: the chain placed as a
rigid fit would place it), numbered as in the prediction (so the PAE rows are the residue numbers), chain id of the
deposited chain, B = pLDDT, written with an ALPHAFOLD remark (RefineModel recognises the prediction). The PAE file of
each chain is copied beside it (P01_af_pae_A.json).

Arms (`run`): default = refine_model with the RefineModel job's defaults; prior = the same + the prediction prior
(modelprior: rigid domain stage + PAE / pLDDT distance restraints); rigid = the same + the rigid domain stage alone.
Scores (`score`): modelval.report against the full map at the entry's resolution (masked map-model FSC 0.5, CC_mask,
Q-score, Ramachandran, rotamers, all-atom clashscore), C-alpha RMSD to the deposited model in the map's frame (global)
and after superposing each PAE domain on its own (per domain), over the residues aligned in the start.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SEED = 20261123
RELEASED = ("2023-01-01", "2026-11-20")
RES = (4.0, 8.0)
ATOMS = (800, 20000)
MAX_CHAINS, MAX_ENTITIES, MIN_RES = 4, 3, 100
MIN_COVER, MIN_START_RMSD = 0.7, 1.0
MIN_DEPOSITED_CC = 0.4          # the deposited model in its map as read (score --tag deposited): under this the case is left out
N_DEV, N_HELD = 8, 14
AF_FIT_CUT, AF_MIN_PAIRS = 3.0, 20
BOOT, BOOT_SEED = 10000, 20261123
AFDB = "https://alphafold.ebi.ac.uk/api/prediction/{acc}"


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "celeris-eval"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def _download(url, path):
    import modelrefine_benchmark as bm
    bm._download(url, path)


def search_ids():
    term = lambda attr, op, val: dict(type="terminal", service="text", parameters=dict(attribute=attr, operator=op, value=val))    # noqa: E731
    rng = lambda attr, a, b, iu=False: dict(type="terminal", service="text", parameters=dict(attribute=attr, operator="range",    # noqa: E731
                                            value={"from": a, "to": b, "include_lower": True, "include_upper": iu}))
    q = dict(query=dict(type="group", logical_operator="and", nodes=[
        term("exptl.method", "exact_match", "ELECTRON MICROSCOPY"),
        term("em_experiment.reconstruction_method", "exact_match", "SINGLE PARTICLE"),
        rng("rcsb_entry_info.resolution_combined", RES[0], RES[1], True),
        rng("rcsb_entry_info.deposited_atom_count", ATOMS[0], ATOMS[1], True),
        rng("rcsb_accession_info.initial_release_date", RELEASED[0], RELEASED[1], True)]),
        return_type="entry", request_options=dict(return_all_hits=True))
    import modelrefine_benchmark as bm
    r = bm._post("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return sorted(x["identifier"].lower() for x in r["result_set"])


def _protein_chains(e) -> dict:
    out = {}
    for pe in e.get("polymer_entities") or []:
        if (pe.get("entity_poly") or {}).get("rcsb_entity_polymer_type") != "Protein":
            continue
        ci = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        for ch in ci.get("auth_asym_ids") or []:
            out[ch] = ci.get("uniprot_ids") or []
    return out


def afdb_entry(acc: str, data: str) -> dict:
    """The accession's AlphaFold DB record (F1), model (.pdb) and PAE (.json) in data/: {acc, created, pdb, pae} or
    {error}. Cached (af_<acc>.json)."""
    rec = f"{data}/af_{acc}.json"
    if os.path.exists(rec):
        return json.load(open(rec))
    try:
        info = _get(AFDB.format(acc=acc))
        f1 = [x for x in info if str(x.get("entryId", "")).endswith("-F1")] or info
        h = f1[0]
        out = dict(acc=acc, entry=h.get("entryId"), created=str(h.get("modelCreatedDate") or "")[:10],
                   version=h.get("latestVersion"), start=h.get("uniprotStart"), end=h.get("uniprotEnd"))
        _download(h["pdbUrl"], f"{data}/AF_{acc}.pdb")
        out["pdb"] = f"AF_{acc}.pdb"
        if h.get("paeDocUrl"):
            _download(h["paeDocUrl"], f"{data}/AF_{acc}_pae.json")
            out["pae"] = f"AF_{acc}_pae.json"
    except Exception as ex:                             # noqa: BLE001
        out = dict(acc=acc, error=repr(ex)[:200])
    json.dump(out, open(rec, "w"))
    return out


def _kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def place_chain(dep, ch: str, af):
    """The AlphaFold model's residues aligned to deposited chain ch (same residue name), superposed on its C-alphas
    (refitted on pairs within AF_FIT_CUT). Returns (model part or None, info)."""
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    rd = mg.residues(dep)
    ca_d = mg._atoms(dep, rd, ("CA",))["CA"]
    sel = np.flatnonzero((rd["chain"] == ch) & (rd["kind"] == "protein") & (ca_d >= 0))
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
            if rd["name"][i] == ra["name"][j]:
                pairs.append((i, j))
    if len(pairs) < AF_MIN_PAIRS:
        return None, dict(residues=len(pairs), deposited=len(sel))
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
    part = mv.subset(af, idx)
    part.xyz = af.xyz[idx].astype(np.float64) @ R.T + t
    part.chain = np.array([ch] * len(idx))
    part.occ = np.ones(len(idx))
    part.het = np.zeros(len(idx), bool)
    pl = np.asarray(af.b, float)[ca_a[J]]
    info = dict(residues=len(I), deposited=len(sel), fit_pairs=int(use.sum()), ca_rmsd=round(float(np.sqrt((d ** 2).mean())), 2),
                plddt_mean=round(float(pl.mean()), 1), pairs=[[str(rd["num"][i]), str(ra["num"][j])] for i, j in zip(I, J)])
    return part, info


def _initial_model(cif: str) -> str:
    """The deposited entry's _pdbx_initial_refinement_model source names (e.g. AlphaFold), lower case, joined."""
    try:
        txt = open(cif, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""
    k = txt.find("_pdbx_initial_refinement_model")
    if k < 0:
        return ""
    block = txt[k:k + 4000].split("\n#")[0].lower()
    return ",".join(sorted({w for w in ("alphafold", "colabfold", "rosettafold", "esmfold", "swiss", "in silico", "other")
                            if w in block}))


# the coarse-map test (pre-registered before any
# run): its own draw at 5.5 - 8 A, no entry, map or UniProt accession of the first draw (--exclude its list), a pool of
# COARSE_POOL in draw order; the first COARSE_N whose deposited model fits its map as read (MIN_DEPOSITED_CC) are the set
DRAWS = dict(first=dict(seed=SEED, res=RES, want=N_DEV + N_HELD, prefix="P", max_chains=MAX_CHAINS, max_entities=MAX_ENTITIES),
             coarse=dict(seed=20261124, res=(5.5, 8.0), want=24, prefix="C", max_chains=8, max_entities=5, traces=True))
# (coarse amendment, before any arm ran: with the first draw's <= 4 chains / <= 3 entities only 6 of 249 entries
# qualified - 96 were passed over for their chain / entity count - so the coarse draw allows <= 8 chains, <= 5 entities;
# then 7 of 249: deposited C-alpha / backbone traces are taken too (traces), the RMSD and the deposited model's fit check
# need its C-alphas only)
COARSE_N = 14
PREREG = dict(min_cases=12, cc_q_noise=0.005)      # the coarse test's rule (prereg record): see analyze's prereg_rule


def _use_draw(name: str):
    global SEED, RES, MAX_CHAINS, MAX_ENTITIES
    d = DRAWS[name]
    SEED, RES = d["seed"], d["res"]
    MAX_CHAINS, MAX_ENTITIES = d.get("max_chains", MAX_CHAINS), d.get("max_entities", MAX_ENTITIES)
    return d


def select(a):
    import modelrefine_benchmark as bm
    import modelrefine_heldout as ho
    from celeris import modelval as mv
    os.makedirs(a.data, exist_ok=True)
    draw = _use_draw(a.draw)
    ids = search_ids()
    print(len(ids), "entries in the ranges", flush=True)
    order = np.random.default_rng(SEED).permutation(len(ids))
    rows, skipped, accs_used, seen_emd = [], [], set(), set()
    excl_pdb = set()
    for f in filter(None, (x.strip() for x in (a.exclude or "").split(","))):
        for e in json.load(open(f))["entries"]:
            excl_pdb.add(e["pdb"])
            seen_emd.add(e["emd"])
            accs_used |= {c["acc"] for c in e["chains"].values() if c.get("acc")}
    want = draw["want"]
    for c0 in range(0, len(order), 40):
        if len(rows) >= want:
            break
        chunk = [ids[i] for i in order[c0:c0 + 40]]
        md = ho.meta(chunk)
        for pid in chunk:
            if len(rows) >= want:
                break
            e = md.get(pid)
            if pid in excl_pdb:
                skipped.append(dict(pdb=pid, why="in the first draw"))
                continue

            def skip(why):
                skipped.append(dict(pdb=pid, why=why))
            if e is None:
                skip("no RCSB record")
                continue
            ei = e["rcsb_entry_info"]
            if (ei.get("polymer_entity_count_nucleic_acid") or 0) > 0:
                skip("nucleic acids")
                continue
            chains = _protein_chains(e)
            ents = [pe for pe in e.get("polymer_entities") or [] if (pe.get("entity_poly") or {}).get("rcsb_entity_polymer_type") == "Protein"]
            if not chains or len(ents) > MAX_ENTITIES or len(chains) > MAX_CHAINS:
                skip(f"{len(ents)} protein entities, {len(chains)} chains")
                continue
            if any(len(u) != 1 for u in chains.values()):
                skip("a chain without exactly one UniProt accession")
                continue
            if (ei.get("deposited_polymer_monomer_count") or 0) < MIN_RES:
                skip("under MIN_RES residues")
                continue
            accs = sorted({u[0] for u in chains.values()})
            if set(accs) & accs_used:
                skip("an accession taken before")
                continue
            if draw.get("traces"):                  # (a C-alpha / backbone deposited model: the metrics need its C-alphas only)
                import copy
                e = copy.deepcopy(e)
                ei_ = e["rcsb_entry_info"]
                ei_["deposited_atom_count"] = max(ei_["deposited_atom_count"], 5 * (ei_.get("deposited_polymer_monomer_count") or 1))
            why, row = bm.qualify(pid, e, seen_emd)
            if row is None:
                skip(why)
                continue
            released = e["rcsb_accession_info"]["initial_release_date"][:10]
            af = {acc: afdb_entry(acc, a.data) for acc in accs}
            bad = [acc for acc, r in af.items() if r.get("error") or not r.get("created") or r["created"] >= released]
            if bad:
                skip("no AlphaFold DB model created before the release: " + ",".join(
                    f"{acc} {af[acc].get('created') or af[acc].get('error', '')[:40]}" for acc in bad))
                continue
            try:
                _download(f"https://files.rcsb.org/download/{pid}.cif", f"{a.data}/{pid}.cif")
                dep = mv.read_model(f"{a.data}/{pid}.cif")
                dep = mv.subset(dep, ~np.isin(dep.element.astype(str), ("H", "D")))
                info, n_al, n_dep, sq = {}, 0, 0, []
                for ch, u in sorted(chains.items()):
                    part, ci = place_chain(dep, ch, mv.read_model(f"{a.data}/AF_{u[0]}.pdb"))
                    n_dep += ci["deposited"]
                    if part is None:
                        info[ch] = dict(acc=u[0], **ci)
                        continue
                    n_al += ci["residues"]
                    sq.append(ci["ca_rmsd"] ** 2 * ci["residues"])
                    info[ch] = dict(acc=u[0], **{k: v for k, v in ci.items() if k != "pairs"})
            except Exception as ex:                     # noqa: BLE001
                skip(f"deposited model / placement failed: {ex!r}"[:200])
                continue
            cover = n_al / max(1, n_dep)
            rms = float(np.sqrt(sum(sq) / max(1, n_al))) if sq else None
            if cover < MIN_COVER:
                skip(f"AlphaFold DB models cover {cover:.2f} of the deposited residues")
                continue
            if rms is None or rms < MIN_START_RMSD:
                skip(f"start C-alpha rmsd {rms} A under {MIN_START_RMSD}")
                continue
            seen_emd.add(row["emd"])
            accs_used |= set(accs)
            case = f"{draw['prefix']}{len(rows) + 1:02d}"
            split = a.draw if a.draw != "first" else ("dev" if len(rows) < N_DEV else "held")
            row.update(case=case, split=split, released=released, chains=info,
                       cover=round(cover, 3), start_rmsd=round(rms, 2), initial_model=_initial_model(f"{a.data}/{pid}.cif"),
                       af={acc: {k: v for k, v in r.items() if k in ("entry", "created", "version", "pae")} for acc, r in af.items()})
            rows.append(row)
            print(case, row["split"], pid, row["emd"], row["res"], row["atoms"], row["start_rmsd"], row["initial_model"], flush=True)
            json.dump(dict(seed=SEED, released=RELEASED, res=RES, date=time.strftime("%Y-%m-%d"), entries=rows, skipped=skipped),
                      open(a.list, "w"), indent=0)
    json.dump(dict(seed=SEED, released=RELEASED, res=RES, date=time.strftime("%Y-%m-%d"), entries=rows, skipped=skipped),
              open(a.list, "w"), indent=0)
    print(len(rows), "cases,", len(skipped), "passed over", flush=True)


def load(a):
    return json.load(open(a.list))


def entry(L, case):
    return next(e for e in L["entries"] if e["case"] == case)


def fetch(a):
    L = load(a)
    for e in L["entries"]:
        if a.cases and e["case"] not in a.cases:
            continue
        emd = e["emd"]
        try:
            _download(f"https://files.wwpdb.org/pub/emdb/structures/EMD-{emd:04d}/map/emd_{emd:04d}.map.gz", f"{a.data}/emd_{emd}.map")
            print(e["case"], "ok", flush=True)
        except Exception as ex:                         # noqa: BLE001
            print(e["case"], "FAILED", repr(ex), flush=True)


ALPHAFOLD_REMARK = "REMARK   1 ALPHAFOLD DB MODEL PLACED IN THE MAP (EVALUATION START)\n"


def starts(a):
    """Every case's start: the chains placed (place_chain), AlphaFold numbering, B = pLDDT; PAE per chain beside it."""
    import modelrefine_heldout as ho
    from celeris import modelval as mv
    L = load(a)
    os.makedirs(f"{a.out}/starts", exist_ok=True)
    for e in L["entries"]:
        if a.cases and e["case"] not in a.cases:
            continue
        dep = mv.read_model(f"{a.data}/{e['pdb']}.cif")
        dep = ho.first_conformer(mv.subset(dep, ~np.isin(dep.element.astype(str), ("H", "D"))))
        parts, rec = [], {}
        for ch, ci in sorted(e["chains"].items()):
            acc = ci["acc"]
            part, info = place_chain(dep, ch, mv.read_model(f"{a.data}/AF_{acc}.pdb"))
            if part is None:
                continue
            sc = ch
            if len(ch) > 1:                         # (PDB files hold one-letter chain ids: a free letter, recorded)
                used = set(e["chains"]) | {r_["start_chain"] for r_ in rec.values()}
                sc = next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789" if c not in used)
                part.chain = np.array([sc] * len(part))
            parts.append(part)
            rec[ch] = dict(acc=acc, pairs=info["pairs"], ca_rmsd=info["ca_rmsd"], start_chain=sc)
            if os.path.exists(f"{a.data}/AF_{acc}_pae.json"):
                shutil.copy(f"{a.data}/AF_{acc}_pae.json", f"{a.out}/starts/{e['case']}_af_pae_{sc}.json")
        m = ho._concat(parts)
        p = f"{a.out}/starts/{e['case']}_af.pdb"
        mv.write_pdb(p + ".tmp", m)
        with open(p, "w") as f:
            f.write(ALPHAFOLD_REMARK + open(p + ".tmp").read())
        os.remove(p + ".tmp")
        start = mv.read_model(p)
        prior = prior_of(a, e["case"], start)
        lab = domain_labels(prior["model"], prior)
        json.dump(dict(chains=rec, domains=lab), open(f"{a.out}/starts/{e['case']}_af.json", "w"))
        print(e["case"], len(m), "atoms", {c: r["ca_rmsd"] for c, r in rec.items()}, len(set(lab.values())), "domains", flush=True)


def prior_of(a, case: str, model) -> dict:
    """refine_model's prior for a case's start (as RefineModel's job reads it: pLDDT from the recognised prediction,
    B turned into the pLDDT-derived B), PAE per chain. {model (B converted), plddt, pae, ...}."""
    from celeris import modelval as mv
    p = f"{a.out}/starts/{case}_af.pdb"
    m, info = mv.plddt_as_b(p, model)
    plddt = mv.residue_plddt(model, info)
    pae = [(ch, f"{a.out}/starts/{case}_af_pae_{ch}.json") for ch in sorted(set(model.chain.astype(str)))
           if os.path.exists(f"{a.out}/starts/{case}_af_pae_{ch}.json")]
    return dict(model=m, plddt=plddt, pae=pae, source=(info or {}).get("source", ""), mode="prediction", weight=1.0, rigid=True)


def domain_labels(model, prior) -> dict:
    """{"chain:number": domain} of the start (modelprior.domains: PAE domains per chain)."""
    from celeris import modelprior as mp
    from celeris import restraints as rs
    T = rs.build(model, log=lambda *x: None)
    conf = mp.confidence(T, prior["plddt"], prior["pae"])
    lab, _method = mp.domains(conf, T.x0)
    r = conf.res
    return {f"{c}:{n}": int(v) for c, n, v, p in zip(r["chain"], r["num"], lab, r["protein"]) if p}


def run(a):
    """refine_model with the RefineModel job's defaults (morph auto), + the prior (arm prior / rigid)."""
    import torch
    import modelrefine_benchmark as bm
    import modelrefine_vs_phenix as vp
    from eval_gpu import held_gpu
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    L = load(a)
    bm._settings(a)                                 # --set MOD.NAME=VALUE (modelprior constants while tuning)
    S = mr.RefineModelSettings()
    tag = a.tag or a.arm
    os.makedirs(f"{a.out}/{tag}", exist_ok=True)
    with held_gpu(f"model prior eval {tag}", gpus=a.gpus or None) as dev:
        for case in a.cases:
            p = f"{a.out}/{tag}/{case}.pdb"
            if os.path.exists(p[:-4] + ".json") and not a.force:
                continue
            e = entry(L, case)
            info = dict(case=case, arm=a.arm, set=a.set, device=str(torch.cuda.get_device_name(dev)) if torch.cuda.is_available() else "cpu")
            try:
                v, ap, o = vp.load_map(a.data, e["emd"])
                start = mv.read_model(f"{a.out}/starts/{case}_af.pdb")
                pr = prior_of(a, case, start)
                prior = None
                if a.arm != "default":
                    prior = {k: pr[k] for k in ("plddt", "pae", "source", "weight", "rigid")}
                    prior["mode"] = "rigid" if a.arm == "rigid" else "prediction"
                t0 = time.perf_counter()
                r = mr.refine_model(pr["model"], v, ap, e["res"], o, morph=S.morph, morph_res=S.morph_resolution_a,
                                    morph_domains=S.morph_domains, cdl=S.cdl, flips=S.peptide_flips, b_max=S.b_max,
                                    final_blur=S.final_blur, disulfides=S.disulfides, prior=prior, device=dev, log=print)
                info.update(seconds=round(time.perf_counter() - t0, 1), summary=r["summary"], history=r["history"])
                mv.write_pdb(p, r["model"])
            except Exception as ex:                     # noqa: BLE001
                import traceback
                info.update(error=repr(ex), trace=traceback.format_exc()[-2000:])
                print(case, "FAILED", repr(ex), flush=True)
            with open(p[:-4] + ".json", "w") as f:
                json.dump(info, f, indent=1, default=str)
            print(case, tag, "seconds", info.get("seconds"), flush=True)


def _ca_by_key(m) -> dict:
    sel = m.name.astype(str) == "CA"
    return {f"{c}:{n}": x for c, n, x in zip(m.chain.astype(str)[sel], np.asarray(m.resseq).astype(str)[sel],
                                            np.asarray(m.xyz, float)[sel])}


def rmsd_to_deposited(model, dep, starts_json: dict) -> dict:
    """C-alpha RMSD to the deposited model over the start's aligned residues: global (the map's frame) and per domain
    (each domain superposed on its own; the residue-weighted rms over domains of >= 10 residues)."""
    from celeris.modelmorph import kabsch
    A, D = _ca_by_key(model), _ca_by_key(dep)
    P, Q, lab = [], [], []
    for ch, r in starts_json["chains"].items():
        for dn, an in r["pairs"]:
            ka, kd = f"{r.get('start_chain', ch)}:{an}", f"{ch}:{dn}"
            if ka in A and kd in D:
                P.append(A[ka])
                Q.append(D[kd])
                lab.append(starts_json["domains"].get(ka, -1))
    P, Q, lab = np.array(P), np.array(Q), np.array(lab)
    d = np.linalg.norm(P - Q, axis=1)
    sq, n = 0.0, 0
    per = {}
    for k in sorted(set(lab.tolist())):
        m = lab == k
        if m.sum() < 10:
            continue
        R, t = kabsch(P[m], Q[m])
        dd = np.linalg.norm(P[m] @ R.T + t - Q[m], axis=1)
        per[str(k)] = round(float(np.sqrt((dd ** 2).mean())), 3)
        sq += float((dd ** 2).sum())
        n += int(m.sum())
    return dict(ca_rmsd=round(float(np.sqrt((d ** 2).mean())), 3), ca_rmsd_domains=round(float(np.sqrt(sq / max(1, n))), 3),
                per_domain=per, residues=int(len(d)), within_1a=round(float((d < 1.0).mean()), 3),
                within_3a=round(float((d < 3.0).mean()), 3))


SCORE_KEYS = ("map_model_masked_0.5_a", "cc_mask", "q_mean", "rama_favoured_pct", "rama_outliers_pct", "rotamer_outliers_pct",
              "clashscore", "clash_score", "molprobity_score", "bond_rmsd", "angle_rmsd", "cablam_outliers_pct", "atom_inclusion")


def score(a):
    """Each model of tag (or "start": the starts) against the full map (modelval.report) and the deposited model."""
    import modelrefine_heldout as ho
    import modelrefine_vs_phenix as vp
    from eval_gpu import held_gpu
    from celeris import modelval as mv
    L = load(a)
    tag = a.tag
    os.makedirs(f"{a.out}/scores", exist_ok=True)
    with held_gpu(f"model prior eval score {tag}", gpus=a.gpus or None):
        for case in a.cases:
            out = f"{a.out}/scores/{tag}_{case}.json"
            if os.path.exists(out) and not a.force:
                continue
            e = entry(L, case)
            src = (f"{a.out}/starts/{case}_af.pdb" if tag == "start" else f"{a.data}/{e['pdb']}.cif" if tag == "deposited"
                   else f"{a.out}/{tag}/{case}.pdb")
            if not os.path.exists(src):
                print(case, tag, "no model", flush=True)
                continue
            v, ap, o = vp.load_map(a.data, e["emd"])
            m = mv.read_model(src)
            if tag == "start":
                m = mv.plddt_as_b(src, m)[0]
            if tag == "deposited":
                m = ho.first_conformer(mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D"))))
            dep = mv.read_model(f"{a.data}/{e['pdb']}.cif")
            dep = ho.first_conformer(mv.subset(dep, ~np.isin(dep.element.astype(str), ("H", "D"))))
            rep = mv.report(v, m, ap, o, None, None, e["res"], 0, 3.0, tag != "deposited", None, None, tag != "deposited",
                            log=lambda *x: None)        # (the deposited model: its fit only - it may be a trace)
            sj = json.load(open(f"{a.out}/starts/{case}_af.json"))
            rec = dict(case=case, tag=tag, **{k: rep["summary"].get(k) for k in SCORE_KEYS}, **rmsd_to_deposited(m, dep, sj))
            json.dump(rec, open(out, "w"), indent=1)
            print(case, tag, {k: rec[k] for k in ("map_model_masked_0.5_a", "cc_mask", "q_mean", "ca_rmsd", "ca_rmsd_domains")}, flush=True)


METRICS = (("ca_rmsd", -1), ("ca_rmsd_domains", -1), ("within_3a", 1), ("map_model_masked_0.5_a", -1), ("cc_mask", 1),
           ("q_mean", 1), ("rama_outliers_pct", -1), ("rama_favoured_pct", 1), ("rotamer_outliers_pct", -1),
           ("clashscore", -1), ("molprobity_score", -1))


def _boot_median(d, seed=BOOT_SEED):
    d = np.asarray(d, float)
    if len(d) == 0:
        return None, None
    g = np.random.default_rng(seed)
    meds = np.median(d[g.integers(0, len(d), (BOOT, len(d)))], axis=1)
    return round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)


def fsc_noise(e, at: float | None = None) -> float:
    """One Fourier shell (A) at the FSC 0.5 crossing `at` (else the map's resolution): at^2 / box_a - a crossing moving
    less is noise. (Measured at the crossing: the shells are wider there than at the map's resolution.)"""
    box_a = float(max(e["box"])) * float(e["apix"])
    return float(at or e["res"]) ** 2 / box_a


def analyze(a):
    """Per case and arm the scores; per metric the paired change against the first tag (median, bootstrap 95 % CI of the
    median); the default rule on the split: the second tag never worse than the first on a case's map-model FSC 0.5 by
    more than one shell, and better in median C-alpha RMSD (global)."""
    from public_record import public_arguments
    L = load(a)
    tags = [t for t in a.tags.split(",") if t]
    cases, excluded = [], []
    for e in L["entries"]:
        if a.split not in ("all", e["split"]):
            continue
        f = f"{a.out}/scores/deposited_{e['case']}.json"
        cc = json.load(open(f)).get("cc_mask") if os.path.exists(f) else None
        if cc is None:
            print(f"{e['case']}: no deposited score (score --tag deposited): left out", flush=True)
        if cc is None or cc < MIN_DEPOSITED_CC:
            excluded.append(dict(case=e["case"], deposited_cc_mask=cc))
            continue
        cases.append(e)
    if a.split == "coarse":                         # the pre-registered set: the first COARSE_N passing, in draw order
        cases = cases[:COARSE_N]
    rows = []
    for e in cases:
        r = dict(case=e["case"], split=e["split"], res=e["res"], start_rmsd=e["start_rmsd"], chains=len(e["chains"]),
                 af_started=bool(e.get("initial_model")), fsc_noise_a=round(fsc_noise(e), 3))
        for t in tags + ["start"]:
            f = f"{a.out}/scores/{t}_{e['case']}.json"
            if os.path.exists(f):
                sc = json.load(open(f))
                r[t] = {k: sc.get(k) for k, _d in METRICS}
                rj = f"{a.out}/{t}/{e['case']}.json"
                if os.path.exists(rj):
                    info = json.load(open(rj))
                    r[t]["seconds"] = info.get("seconds")
                    pr = (info.get("summary") or {}).get("prior") or {}
                    if pr:
                        r[t]["prior"] = {k: pr.get(k) for k in ("domains", "restraints", "moved_over_1a", "moved_median_a")}
                        r[t]["prior"]["rigid_kept"] = bool(pr.get("rigid") and not pr["rigid"].get("undone")
                                                           and any(x.get("kept") for x in pr["rigid"].get("levels", [])))
        if tags[0] in r and r[tags[0]].get("map_model_masked_0.5_a"):
            r["fsc_noise_a"] = round(fsc_noise(e, r[tags[0]]["map_model_masked_0.5_a"]), 3)
        rows.append(r)
    base = tags[0]
    summary = {}
    for t in tags[1:] + ["start"]:
        comp = {}
        pairs = [r for r in rows if base in r and t in r]
        for k, d in METRICS:
            dd = [r[t][k] - r[base][k] for r in pairs if r[t].get(k) is not None and r[base].get(k) is not None]
            if not dd:
                continue
            lo, hi = _boot_median(dd)
            comp[k] = dict(n=len(dd), median_delta=round(float(np.median(dd)), 4), ci95=[lo, hi], direction=d,
                           better=int(sum(1 for x in dd if x * d > 0)), worse=int(sum(1 for x in dd if x * d < 0)))
        worse_fsc = [r["case"] for r in pairs if r[t].get("map_model_masked_0.5_a") is not None and r[base].get("map_model_masked_0.5_a") is not None
                     and r[t]["map_model_masked_0.5_a"] - r[base]["map_model_masked_0.5_a"] > r["fsc_noise_a"] + 1e-9]
        comp["fsc_worse_beyond_noise"] = worse_fsc
        if t != "start" and a.split == "coarse":
            g, c_, q_ = comp.get("ca_rmsd", {}), comp.get("cc_mask", {}), comp.get("q_mean", {})
            comp["prereg_rule"] = dict(
                n_ok=len(pairs) >= PREREG["min_cases"],
                rmsd_lower=bool(g and g["median_delta"] < 0 and g["ci95"][1] is not None and g["ci95"][1] < 0),
                no_fsc_loss=not worse_fsc,
                cc_mask_not_worse=bool(c_ and c_["median_delta"] >= -PREREG["cc_q_noise"]),
                q_not_worse=bool(q_ and q_["median_delta"] >= -PREREG["cc_q_noise"]))
            comp["prereg_rule"]["passes"] = all(comp["prereg_rule"].values())
        if t != "start":
            g = comp.get("ca_rmsd", {})
            comp["default_rule"] = dict(no_fsc_loss=not worse_fsc, rmsd_better_in_median=bool(g and g["median_delta"] < 0),
                                        passes=bool(not worse_fsc and g and g["median_delta"] < 0))
        summary[f"{t} - {base}"] = comp
    for t in tags + ["start"]:
        med = {}
        for k, _d in METRICS:
            v = [r[t][k] for r in rows if t in r and r[t].get(k) is not None]
            if v:
                med[k] = round(float(np.median(v)), 4)
        summary[f"median {t}"] = med
    if a.split in DRAWS:                             # (the protocol recorded is the draw's)
        _use_draw(a.split)
    rec = dict(script="scripts/modelprior_eval.py", command="analyze", date=time.strftime("%Y-%m-%d"), arguments=public_arguments(a),
               protocol=dict(seed=SEED, released=list(RELEASED), resolution=list(RES), n_dev=N_DEV, n_held=N_HELD,
                             min_start_rmsd=MIN_START_RMSD, min_cover=MIN_COVER, max_chains=MAX_CHAINS,
                             max_entities=MAX_ENTITIES, **(dict(n_set=COARSE_N, pool=DRAWS["coarse"]["want"])
                                                           if a.split == "coarse" else {})),
               split=a.split, tags=tags, excluded=excluded, cases=rows, summary=summary)
    if a.record:
        json.dump(rec, open(a.record, "w"), indent=1)
    for k, v in summary.items():
        print(k, json.dumps(v))
    for r in rows:
        print(r["case"], r["res"], r["start_rmsd"], " | ".join(
            f"{t}: rmsd {r[t]['ca_rmsd']} dom {r[t]['ca_rmsd_domains']} fsc {r[t]['map_model_masked_0.5_a']} cc {r[t]['cc_mask']} "
            f"q {r[t]['q_mean']}" for t in tags + ["start"] if t in r))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("select", "fetch", "starts", "run", "score", "analyze"))
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--list", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--arm", default="default", choices=("default", "prior", "rigid"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--tags", default="")
    ap.add_argument("--split", default="held")
    ap.add_argument("--set", default="", help="MOD.NAME=VALUE,... module constants of celeris for this process")
    ap.add_argument("--record", default="")
    ap.add_argument("--gpus", default="")
    ap.add_argument("--kw", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--draw", default="first", choices=tuple(DRAWS))
    ap.add_argument("--exclude", default="", help="list files of earlier draws: their entries, maps and accessions left out")
    ap.add_argument("--markdown", default="")
    a = ap.parse_args(argv)
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
