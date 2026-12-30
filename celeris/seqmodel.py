# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Model from sequence (job ModelFromSequence): an atomic model of a complex built from its sequences and a map -
predicted structures found for each sequence, cut into their confident rigid domains, placed in the map one by one,
refined together, morphed, then handed to RefineModel.

    r = build(comps, vol, apix, res_a, origin)          # comps: [{name, sequence, copies, cif, pae, chain, ...}]
    r["model"], r["table"], r["placement"]              # the assembled model (map frame), per-fragment rows

Steps (docs/wiki/modelfromsequence.md):
  1. components: the sample's (Project > Sample: a FASTA file adds them, sample.add_fasta) or the job's own FASTA;
     protein components with a sequence;
  2. a structure per component: the one chosen in the sample (its "Find structures" hits, seqfind.find_structures), the
     job's `structures` override, or - find on - the best hit of a search now (AlphaFold DB first; a network call the
     user started with the job); AlphaFold DB models come with their PAE matrix (seqfind.afdb_files);
  3. fragments (fragments.py): the model put on the component's sequence (renumbered, mismatches mutated), residues
     under plddt_min removed, the rest split into domains by their PAE (structural domains without one), domains of
     fewer than min_residues residues left out;
  4. placement (fragfit.place_fragments, order joint by default: matching pursuit over all fragments, links between
     sequence neighbours, link-restricted searches, joint rigid refinement); unplaced fragments are listed, never
     forced in;
  5. the placed domains joined into chains (component copies) numbered as the sequence, B factors from the pLDDT
     (fragments.plddt_to_b), optionally morphed into the map (modelfit.morph_into_map: rigid bodies and a smooth shift
     field, the geometry relaxed);
  6. outputs as a Fit model job's (fitted.cif / .pdb in the map's frame, map_fitted_into.mrc, the model-vs-map report,
     model_trace.json) plus fragments.json / fragments.csv (placed or not, z, gap, confidence, residues, chain) and
     fragments.png; refine on: a RefineModel job queued on the model.
AlphaFold DB models are CC-BY 4.0: the model files and the report say so (seqfind.LICENSE_NOTE).
"""
from __future__ import annotations

import csv
import json
import os
import re
import string
import time
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from . import pathmap
from . import fragfit as ff
from . import fragments as fg
from . import modelfit as mf
from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged

ORDERS = ("assign", "joint", "pursuit", "sequential")


@dataclass
class ModelFromSequenceSettings:
    source: str = "predicted"       # predicted: predicted / deposited structures (AlphaFold DB, the PDB) docked into the
                                    # map (below); structor: traced in the map by Structor's networks (structor.py) with
                                    # these sequences threaded on - the structure, fragment, placement and morph
                                    # settings are then not used, and the model is refined in the job
    components: str = ""            # the sample's components to build (names, comma-separated); empty: every protein
                                    # component with a sequence (Project > Sample)
    fasta: str = ""                 # a FASTA text or file (absolute, or relative to the project) instead of the sample's
                                    # components: one component per entry, copies from 'copies=N' in a header (else 1)
    structures: str = ""            # the structure of a component, over the sample's choice: "name=AF-P00722-F1; Fab=PDB
                                    # 1ABC.H; name2=models/mine.cif" (AlphaFold DB id, PDB entry.chain or a model file)
    find: bool = True               # components without a chosen structure: look one up now (AlphaFold DB by sequence,
                                    # the RCSB sequence search; a network call) and take the best hit
    email: str = ""                 # your e-mail address: also search the whole AlphaFold DB by BLAST at the EBI (its
                                    # terms ask for one); the BLAST search runs whenever an address is given
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    map_path: str = ""              # an .mrc file instead of the map input (absolute, or relative to the project)
    resolution_a: float = 0.0       # the map's resolution (A); 0: the map job's (else 4 A)
    plddt_min: float = 70.0         # residues of a prediction below this pLDDT are left out (loops, termini, disorder)
    pae_cutoff: float = 5.0         # domains: residues whose predicted aligned error is below this (A) are linked
    min_residues: int = 25          # domains smaller than this (residues) are left out: too small to place alone
    order: str = "joint"            # assign (EXPERIMENTAL): candidates scored by search z + registration (the density follows
                                    # the sequence: fragassign.py), one set chosen for all fragments (no overlaps,
                                    # sequence neighbours within reach), then joint's link searches and refinement;
                                    # joint: best placement of any fragment first (matching pursuit), then sequence links,
                                    # link-restricted searches and a joint refinement; pursuit: without that last step;
                                    # sequential: largest fragment first, in a fixed order
    z_min: float = 5.0              # a placement is accepted at this z (sigmas above the search's noise) ...
    gap_min: float = 1.0            # ... and this many sigmas above the fragment's best other placement
    z_link: float = 3.0             # joint: the z a fragment needs where its placed sequence neighbour lets it lie
    search_res_a: float = 0.0       # resolution of the searches; 0: 1.5 x the map's, within 5 - 8 A (never finer than
                                    # the map; fragfit.search_resolution)
    check_hand: bool = True         # also search the mirrored map (the largest fragments decide the hand)
    region: str = ""                # place fragments inside this mask only (a Create mask job or .mrc)
    morph: str = "morph"            # after placing: "morph" = rigid bodies and a smooth shift field into the map, the
                                    # geometry relaxed (modelfit's morph); "off": the placed domains as they are
    morph_resolution_a: float = 0.0  # the morph's resolution (A); 0: max(8, 2 x the map's resolution)
    refine: bool = True             # queue a Refine model in map job on the assembled model
    validate: bool = True           # the full model-vs-map report (FSC, CCs, Q-scores, geometry)
    q_scores: bool = True           # report: Q-scores per atom and residue


# ------------------------------------------------------------------------------------------------- components
def components_of(project, s) -> list:
    """The components to build: the job's FASTA (text or file) or the sample's components (the names given, else every
    protein component with a sequence). [{name, sequence, copies, chains, uniprot, structure, hits}]."""
    from . import sample as sm
    if str(s.fasta).strip():
        txt = str(s.fasta)
        if "\n" not in txt and not txt.lstrip().startswith(">"):
            p = project.abs(txt.strip()) if project is not None else txt.strip()
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    txt = f.read()
            elif re.search(r"[/\\.~]", txt):            # a path (no sequence has these): never read as residues
                raise ValueError(f"fasta {txt.strip()!r}: no such file (give a FASTA text or an existing file)")
        comps = sm.components_from_fasta(txt)
    else:
        smp = sm.read(project)
        comps = list(smp["components"])
        if str(s.components).strip():
            comps = sm.components_of(smp, str(s.components))
    comps = [c for c in comps if c and c.get("sequence") and c.get("kind", "protein") == "protein"]
    if not comps:
        raise ValueError("Model from sequence: no protein component with a sequence (Project > Sample: add a FASTA "
                         "file; or give fasta)")
    return comps


def _overrides(text: str) -> dict:
    out = {}
    for part in str(text or "").replace("\n", ";").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


def structure_files(project, comp: dict, choice: str, log=print) -> dict:
    """The files of a component's structure: {id, kind, cif, pae, chain, record}. choice: AF-<acc>-F<n> (the AlphaFold
    DB: model and PAE), "PDB 6CVM.A" (a deposited chain), or a model file (a PAE JSON beside it as <stem>_pae.json is
    read too)."""
    from . import modelval as mv
    from . import seqfind as sf
    from .sample import _cache_dir
    c = str(choice).strip()
    cache = _cache_dir(project)
    if sf.af_id(c) and (c.upper().startswith("AF") or re.fullmatch(r"(?:[A-Z0-9]{6}|[A-Z0-9]{10})(?:-\d+)?", c.upper())):
        folder = os.path.join(cache, "afdb") if cache else "afdb"
        d = sf.afdb_files(c, folder, cache=cache, log=log)
        return dict(id=d["id"], kind="alphafold", cif=d["cif"], pae=d["pae"], chain="", record=d["record"])
    if c.upper().startswith("PDB"):
        ent = c[3:].strip()
        entry, _, ch = ent.partition(".")
        return dict(id=f"PDB {entry.upper()}.{ch}", kind="pdb", cif=mv.model_source(project, entry.strip(), log=log),
                    pae=None, chain=ch.strip(), record={})
    p = c if os.path.isabs(c) else (project.abs(c) if project is not None else c)
    if not os.path.isfile(p):
        raise ValueError(f"structure {c!r}: not an AlphaFold DB id, 'PDB <entry>.<chain>' or a model file")
    stem = os.path.splitext(p)[0]
    pae = next((x for x in (stem + "_pae.json", stem + ".pae.json") if os.path.isfile(x)), None)
    return dict(id=os.path.basename(p), kind="file", cif=p, pae=pae, chain="", record={})


def choose_structures(project, comps: list, s, log=print) -> list:
    """Each component with the files of its structure (the override, the sample's choice, else a search now when
    find): comps with 'source' {id, kind, cif, pae, chain, how}; components without one keep source None."""
    from . import seqfind as sf
    from .sample import _cache_dir
    ov = _overrides(s.structures)
    out = []
    for c in comps:
        c = dict(c)
        choice = ov.get(str(c.get("name", "")).lower()) or c.get("structure") or ""
        how = "given (structures)" if str(c.get("name", "")).lower() in ov else "chosen in the sample" if choice else ""
        tries = [(choice, how)] if choice else []
        if not choice and s.find:
            try:
                r = sf.find_structures(c["sequence"], c.get("uniprot", ""), email=s.email, cache=_cache_dir(project),
                                       log=log, organism=c.get("organism", ""))
            except ValueError as e:                     # a peptide under 10 residues (a ligand, a histone tail): no
                r = dict(hits=[], errors=[f"not looked up: {e}"], steps=[])     # lookup; the other components go on
                c["source_error"] = f"not looked up: {e}"
            c["hits"] = r["hits"]
            for e in r["errors"]:
                log(f"[model from sequence] {c['name']}: {e}")
            tries = [(h["id"], f"found now ({h['source']}: identity {h['identity']:.2f}, coverage {h['coverage']:.2f})")
                     for h in r["hits"]]                # a hit whose files fail: the next one
        c["source"] = None
        for k, (choice, how) in enumerate(tries):
            try:
                c["source"] = dict(structure_files(project, c, choice, log=log), how=how)
                c.pop("source_error", None)
                break
            except Exception as e:                      # noqa: BLE001 - one component without a model: the rest go on
                log(f"[model from sequence] {c['name']}: {choice}: {e}"
                    + (f" - trying {tries[k + 1][0]}" if k + 1 < len(tries) else ""))
                c.setdefault("source_error", f"{choice}: {e}")
        out.append(c)
    return out


def fragments_of(comps: list, s, log=print) -> tuple:
    """Fragments of every component with a structure: (frags for fragfit, per-component records)."""
    from . import modelval as mv
    frags, recs = [], []
    for ci, c in enumerate(comps):
        src = c.get("source")
        rec = dict(component=c.get("name") or f"component {ci + 1}", copies=int(c.get("copies") or 1),
                   length=len(c["sequence"]), structure=None if not src else src["id"], how=None if not src else src["how"])
        if not src:
            rec["error"] = c.get("source_error") or "no structure"
            recs.append(rec)
            continue
        try:                                            # one component's structure unusable: the rest go on, as
            m = mv.read_model(src["cif"])               # choose_structures does (its error is a warning of the job)
            m = m if not src.get("chain") else mv.select_chains(m, src["chain"])
            qm, info = fg.to_query(m, c["sequence"])
            pae = fg.read_pae(src["pae"]) if src.get("pae") else None
            pl = info["plddt"] if src["kind"] == "alphafold" or src.get("pae") else None
            pred_why = mv.predicted_model(src["cif"], m) if pl is None and s.plddt_min > 0 else None
            pae_index, labels = None, fg.pae_tokens(src["pae"]) if pae is not None else None
            n_poly = len(fg.residues(m))
            if pae is not None and (n_poly != len(pae) or labels is not None):   # rows of ligands, ions, nucleotides
                index = fg.prediction_index(m, len(pae), labels)                 # (AlphaFold 3, Boltz): by token
                key = [f"{str(info['chain']).strip()}:{str(n).strip()}" for n in info["model_numbers"]]
                pae_index = None if index is None else [index.get(k, -1) for k in key]
                if (index is None and len(pae) > n_poly) or min(pae_index or [0]) < 0:
                    log(f"[model from sequence] {rec['component']}: the rows of its PAE file cannot be matched to the "
                        f"model's residues (the file may lack some of the predicted molecules): domains from the "
                        f"structure")
                    pae, pae_index = None, None
            r = fg.make_fragments(qm, info, pae=pae, pae_index=pae_index, plddt=pl, plddt_min=s.plddt_min,
                                  pae_cutoff=s.pae_cutoff, min_residues=s.min_residues, name=rec["component"])
        except (ValueError, OSError, KeyError, IndexError) as e:
            log(f"[model from sequence] {rec['component']}: {src['id']}: {e}")
            rec["error"] = f"{src['id']}: {e}"
            recs.append(rec)
            continue
        rec.update(identity=info["identity"], coverage=info["coverage"], aligned=info["aligned"],
                   mutated=[f"{a}{p}{THREE_1(b)}" for p, a, b in info["changed"]][:200], n_mutated=len(info["changed"]),
                   removed_low_plddt=r["removed_low"], n_removed_low=r["n_removed_low"], dropped=r["dropped"],
                   domains=r["method"], fragments=[f["name"] for f in r["fragments"]])
        if pred_why:                                    # (a prediction's pLDDT is read only with its PAE file: said)
            rec["plddt_note"] = (f"{rec['component']}: {src['id']} looks like a structure prediction ({pred_why}) but "
                                 f"has no PAE file beside it ({os.path.splitext(os.path.basename(src['cif']))[0]}"
                                 f"_pae.json): its pLDDT was not used, so plddt_min {s.plddt_min:g} removed nothing")
            log(f"[model from sequence] {rec['plddt_note']}")
        log(f"[model from sequence] {rec['component']}: {src['id']} (identity {info['identity']:.2f}, coverage "
            f"{info['coverage']:.2f}, {len(info['changed'])} mutated); {r['n_removed_low']} residues under pLDDT "
            f"{s.plddt_min:g} left out; {len(r['fragments'])} fragments by {r['method']}: "
            + ", ".join(f"{f['ranges']} ({f['n_res']})" for f in r["fragments"])
            + (f"; too small: {', '.join(d['ranges'] for d in r['dropped'])}" if r["dropped"] else ""))
        for f in r["fragments"]:
            f.update(key=f["name"], comp=ci, copies=rec["copies"], confidence=f["plddt_mean"])
            frags.append(f)
        recs.append(rec)
    return frags, recs


def THREE_1(three: str) -> str:
    from .sample import RESIDUE_1
    return RESIDUE_1.get(three, "X")


# ------------------------------------------------------------------------------------------------- assembling
def _chain_ids(comps: list, used_per_comp: dict) -> dict:
    """{(component, chain number): chain id}: the component's own chain ids in order (as many as it names), the rest
    free letters (A-Z, a-z, 0-9, then two letters) that no component names as its own - a component without a placed
    copy keeps its ids free, so a chain of another one never takes them (the model's chain C is then never another
    subunit than the sample's C)."""
    from .sample import chain_list
    reserved = {c for x in comps for c in chain_list(x.get("chains") or "")}
    taken, out = set(), {}
    for ci, n in sorted(used_per_comp.items()):
        own = [c for c in chain_list(comps[ci].get("chains") or "") if c not in taken]
        for k in range(min(n, len(own))):
            out[(ci, k)] = own[k]
            taken.add(own[k])
    pool = [c for c in string.ascii_uppercase + string.ascii_lowercase + string.digits] + \
        [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]
    for ci, n in sorted(used_per_comp.items()):
        for k in range(n):
            if (ci, k) not in out:
                cid = next(c for c in pool if c not in taken and c not in reserved)
                out[(ci, k)] = cid
                taken.add(cid)
    return out


def copy_labels(r: dict, comps: list) -> tuple:
    """The copy of its component each placement belongs to (0-based): fragfit's chains (placements linked along the
    sequence), and a chain beyond the component's copies - pieces whose placements the links do not join - put into
    the copy holding none of its fragments, largest chains first: a component of one copy is one chain. (labels per
    placement, notes on the pieces put together without a link: their places disagree with the sequence.)"""
    frs, pls = r["frags"], r["placements"]
    labels, notes = [0] * len(pls), []
    by_comp = {}
    for i, p in enumerate(pls):
        by_comp.setdefault(p["comp"], {}).setdefault(p["chain"], []).append(i)
    for ci, groups in by_comp.items():
        copies = max(1, int(comps[ci].get("copies") or 1))
        order = sorted(groups.values(), key=lambda g: (-sum(frs[pls[i]["frag"]]["n_res"] for i in g), min(g)))
        held = []                                       # per copy: its placements
        for g in order:
            fr = {pls[i]["frag"] for i in g}
            k = len(held) if len(held) < copies else next(
                (j for j, h in enumerate(held) if not fr & {pls[i]["frag"] for i in h}), len(held))
            if k == len(held):
                held.append([])
            elif held[k]:
                name = comps[ci].get("name") or f"component {ci + 1}"
                notes.append(f"{name}: {', '.join(frs[pls[i]['frag']]['key'] for i in g)} not linked along the sequence "
                             f"to {', '.join(frs[pls[i]['frag']]['key'] for i in held[k])} (their ends lie farther apart "
                             "than the residues between them reach): written in the same chain - check their places")
            held[k] += g
            for i in g:
                labels[i] = k
    return labels, notes


def assemble(r: dict, comps: list, origin) -> tuple:
    """The placed fragments as one model in the map's frame: chains = component copies (fragfit's chains), residues in
    sequence order. (model, chain id per placement, {chain id: component name})."""
    frs = r["frags"]
    centre = np.asarray(origin, np.float64) + (r["n"] // 2) * r["apix"]
    labels, r["chain_notes"] = copy_labels(r, comps)
    used = {}
    for p, k in zip(r["placements"], labels):
        used[p["comp"]] = max(used.get(p["comp"], 0), k + 1)
    ids = _chain_ids(comps, used)
    parts, cids, names = [], [], {}
    for p, k in sorted(zip(r["placements"], labels), key=lambda q: (q[0]["comp"], q[1], frs[q[0]["frag"]]["first"])):
        m = frs[p["frag"]]["model"]
        cid = ids[(p["comp"], k)]
        parts.append(replace(m, xyz=np.asarray(p["xyz"]) + centre, chain=np.array([cid] * len(m))))
        names[cid] = comps[p["comp"]].get("name", "")
    for p, k in zip(r["placements"], labels):
        cids.append(ids[(p["comp"], k)])
    if not parts:
        return None, cids, names
    model = mf._concat(parts)
    order = np.lexsort((mf._resnum(model), np.array([list(names).index(c) for c in np.asarray(model.chain).astype(str)])))
    from . import modelval as mv
    return mv.subset(model, order), cids, names


def _r2(x):
    """x rounded to 2 decimals; None for None / NaN."""
    return None if x is None or not np.isfinite(x) else round(float(x), 2)


def unplaced_message(unplaced: list, z_min: float, gap_min: float, sym) -> str:
    """The error of a run that placed nothing: both tests a placement passes (fragfit._ok) and, when a fragment cleared
    z_min, that it failed the gap - another site fits it about as well, as the copies of a symmetric map do."""
    msg = (f"Model from sequence: no fragment was placed (a placement needs z >= z_min {z_min:g} and a gap >= gap_min "
           f"{gap_min:g} over the fragment's best other site); the best: "
           + ", ".join(f"{u['key']} z {u['best_z']}" for u in unplaced[:6]))
    if any(u.get("best_z") is not None and u["best_z"] >= z_min for u in unplaced):
        msg += (". The fragments with z over z_min failed the gap: another site fits them about as well. If the map "
                "holds several copies, give each component its number of copies"
                + ("" if str(sym or "").upper().strip() not in ("", "C1", "NONE", "AUTO") else
                   ", or refine the map with its symmetry: the map job states none, so symmetry mates count as rival "
                   "sites"))
    return msg


def table_rows(r: dict, comps: list, cids: list, z_min: float, gap_min: float) -> list:
    """One row per fragment: component, residues, pLDDT, PAE, copies, placed, per copy z / gap / cc / chain / how."""
    rows = []
    frs = r["frags"]
    for f in frs:
        inst = [(p, c) for p, c in zip(r["placements"], cids) if p["frag"] == f["idx"]]
        un = next((u for u in r["unplaced"] if u["frag"] == f["idx"]), None)
        st = "placed" if len(inst) >= f["copies"] else ("partly placed" if inst else "not placed")
        why = ""
        if un and un.get("small"):
            why = f"under {ff.MIN_FREE} residues: placed only next to a placed sequence neighbour (order joint)"
        elif un:
            bz = un.get("best_z")
            why = ("no candidate left" if bz is None else f"best remaining z {bz:.1f}" +
                   (f" < {z_min:g}" if bz < z_min else f" (gap under {gap_min:g})"))
        rows.append(dict(fragment=f["key"], component=comps[f["comp"]].get("name", ""), residues=f.get("ranges", ""),
                         n_res=f["n_res"], plddt=f.get("plddt_mean"), pae=f.get("pae_mean"), copies=f["copies"],
                         placed=len(inst), status=st, why=why,
                         copies_placed=[dict(chain=c, z=round(p["z"], 2), gap=None if p.get("gap") is None else round(p["gap"], 2),
                                             cc=round(p["cc"], 4), cc_final=None if p.get("cc_final") is None else round(p["cc_final"], 4),
                                             z_reg=_r2(p.get("z_reg")), source=p.get("source", "search")) for p, c in inst]))
    return rows


def build(comps: list, vol, apix: float, res_a: float, origin, s=None, frags=None, recs=None, sym=None,
          log=print) -> dict:
    """Steps 3-5 on components that carry their structure files (comps[i]["source"]): fragments, placement, assembly,
    morph. Returns {model, rigid (before the morph), placement (fragfit's result), table, components, morph, frags}."""
    s = s or ModelFromSequenceSettings()
    t0 = time.perf_counter()
    if frags is None:
        frags, recs = fragments_of(comps, s, log=log)
    if not frags:
        raise ValueError("Model from sequence: no fragment to place (no structure found, or nothing confident)")
    region = getattr(s, "_region", None)
    r = ff.place_fragments(frags, vol, apix, res_a, order=s.order, z_min=s.z_min, gap_min=s.gap_min, z_link=s.z_link,
                           search_res_a=s.search_res_a, check_hand=s.check_hand, region=region, sym=sym, log=log)
    r["apix"] = apix
    model, cids, names = assemble(r, comps, origin)
    rows = table_rows(r, comps, cids, s.z_min, s.gap_min)
    morph = None
    rigid = model
    if model is not None and str(s.morph).lower() not in ("off", "", "false", "none"):
        from .voltools import flip_hand
        v = np.asarray(vol, np.float32)
        if r["hand_flipped"]:
            v = mf._np(flip_hand(mf.torch.as_tensor(v)))
        ns = SimpleNamespace(morph="morph", morph_resolution_a=s.morph_resolution_a, morph_domains="auto")
        try:
            model, morph, w = mf.morph_into_map(model, v, apix, origin, res_a or r["res_a"], ns, log=log)
            morph["warnings"] = w
            # the morph rewrites the atoms without hydrogens, in the same order: B factors and chains carried
        except Exception as e:                          # noqa: BLE001 - a morph failure keeps the placed domains
            log(f"[model from sequence] morph failed ({e}): the placed domains are kept")
            morph = dict(error=str(e))
            model = rigid
    return dict(model=model, rigid=rigid, placement=r, table=rows, components=recs, morph=morph, names=names,
                chain_of=cids, seconds=round(time.perf_counter() - t0, 1))


# ------------------------------------------------------------------------------------------------- the job
SOURCES = ("predicted", "structor")


def model_from_sequence_job(project: Project, map_in, s: ModelFromSequenceSettings, label: str = "") -> Job:
    if s.source not in SOURCES:
        raise ValueError(f"source {s.source!r}: {', '.join(SOURCES)}")
    if s.order not in ORDERS:
        raise ValueError(f"order {s.order!r}: {', '.join(ORDERS)}")
    if str(s.morph).lower() not in ("off", "morph"):
        raise ValueError(f"morph {s.morph!r}: morph or off")
    if not 0 <= s.plddt_min <= 100:
        raise ValueError("plddt_min: 0 - 100")
    ins, params = [], dict(params_of(s))
    if map_in in (None, "", 0):
        if not s.map_path:
            raise ValueError("Model from sequence: give a map input or map_path")
    else:
        from .jobinputs import need
        mj = need(project, map_in, who="ModelFromSequence")
        ins.append(mj)
        params["map"] = mj.id
    if s.source == "structor":                          # (Structor's build needs the resolution: refused now)
        from .jobinputs import need_resolution
        need_resolution(project, map_in, s.resolution_a, s.cls, s.map_path)
    from .jobs import mask_jobs
    ins += [j for j in mask_jobs(project, s.region) if j.id not in [x.id for x in ins]]
    components_of(project, s)                           # (refused now when there is nothing to build)
    return project.new_job("ModelFromSequence", params, ins,
                           label or ("sequence" + (f"_in{params['map']:03d}" if "map" in params else "")))


def _with_license(path: str, kind: str):
    """The AlphaFold DB licence note at the top of a written model file."""
    from .seqfind import LICENSE_NOTE
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    head = f"# {LICENSE_NOTE}\n" if kind == "cif" else "".join(
        f"REMARK 250 {LICENSE_NOTE[i:i + 68]}\n" for i in range(0, len(LICENSE_NOTE), 68))
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + txt)


def write_model(path_cif: str, model, name: str, names: dict, uses_afdb: bool):
    from . import modelval as mv
    mv.write_cif(path_cif, model, name=name, names=names)
    mv.write_pdb(path_cif[:-4] + ".pdb", model)
    if uses_afdb:
        _with_license(path_cif, "cif")
        _with_license(path_cif[:-4] + ".pdb", "pdb")


def _figure_draw(path, rows, z_min, title_):
    from .plotstyle import T, grid_y, plt, title, top
    labels, z, col = [], [], []
    for r in rows:
        if r["copies_placed"]:
            for c in r["copies_placed"]:
                labels.append(f"{r['fragment']} {c['chain']}")
                z.append(c["z"])
                col.append(T.series[0] if c["source"] == "search" or c["source"].startswith("search") else T.series[2])
        else:
            labels.append(f"{r['fragment']} -")
            z.append(0.0)
            col.append(T.ink3)
    k = max(1, len(labels))
    fig, ax = plt.subplots(figsize=(max(6.0, min(16.0, 0.32 * k + 2)), 3.8))
    fig.subplots_adjust(left=0.08, right=0.98, top=top(fig, 0.78), bottom=0.32)
    ax.bar(np.arange(len(z)), z, color=col)
    ax.axhline(z_min, color=T.ink3, lw=1, ls=(0, (3, 3)))
    ax.set_xticks(np.arange(len(z)))
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    ax.set_ylabel("z (search noise sigmas)")
    grid_y(ax)
    title(fig, "Fragments placed", title_)
    fig.savefig(path)
    plt.close(fig)


def fragments_figure(path, rows, z_min, title_):
    from .plotstyle import themed
    return themed(_figure_draw)(path, rows, z_min, title_)


def _write_table(job, rows, comps):
    with open(job.out("fragments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fragment", "component", "residues", "n_res", "plddt", "pae", "copies", "placed", "status",
                    "chain", "z", "gap", "cc", "registration_z", "how", "why"])
        for r in rows:
            for c in r["copies_placed"] or [None]:
                w.writerow([r["fragment"], r["component"], r["residues"], r["n_res"], r["plddt"], r["pae"], r["copies"],
                            r["placed"], r["status"], c and c["chain"], c and c["z"], c and c["gap"], c and c["cc"],
                            c and c.get("z_reg"), c and c["source"], r["why"]])


@logged
def run_model_from_sequence(project: Project, job, log=print) -> dict:
    from . import modelval as mv
    from .modelfit import FITTED_INTO, _link_or_copy, _np, _target, _write_with_origin, lowpass
    from .seqfind import LICENSE_NOTE
    from .voltools import flip_hand
    job = project.job(job)
    s = settings_of(job, ModelFromSequenceSettings)
    if s.source == "structor":                          # traced in the map, not docked: Structor's build into this job
        from . import structor
        log("[model from sequence] source structor: the chains traced in the map (Structor), these sequences threaded on")
        return structor.run_into(project, job, structor.from_sequence_settings(s), comps=components_of(project, s),
                                 log=log)
    t0 = time.time()
    tg = _target(project, job, s)
    apix, n = tg["apix"], tg["map"].shape[0]
    res = s.resolution_a or tg["res"] or 4.0
    if s.region:
        from .jobs import load_mask
        s._region = load_mask(project, s.region, n, apix, like=tg.get("source") or job.params.get("map"))
    comps = components_of(project, s)
    log(f"[model from sequence] {len(comps)} component(s): "
        + ", ".join(f"{c['name']} ({len(c['sequence'])} residues x {c.get('copies', 1)})" for c in comps)
        + f"; map {tg['name']} ({n} px at {apix:.4f} A/px, resolution {res} A)")
    comps = choose_structures(project, comps, s, log=log)
    frags, recs = fragments_of(comps, s, log=log)
    r = build(comps, tg["map"], apix, res, tg["origin"], s, frags=frags, recs=recs, sym=tg["sym"], log=log)
    pl = r["placement"]
    if r["model"] is None:
        raise ValueError(unplaced_message(pl["unplaced"], s.z_min, s.gap_min, tg["sym"]))
    uses_afdb = any((c.get("source") or {}).get("kind") == "alphafold" for c in comps)
    warnings = []
    morphed = r["morph"] is not None and "error" not in r["morph"]
    if morphed:
        write_model(job.out("fitted_rigid.cif"), r["rigid"], job.name + "_rigid", r["names"], uses_afdb)
        warnings += r["morph"].get("warnings") or []
    elif r["morph"] is not None:                    # the morph was asked for and failed: said, not only in the log
        warnings.append(f"the morph into the map failed ({r['morph']['error']}): the model is the placed domains as "
                        "rigid bodies, not morphed")    # (a queued refinement is said by its own entry below)
    fitted = r["model"]
    write_model(job.out("fitted.cif"), fitted, job.name, r["names"], uses_afdb)
    vol, src, h1, h2, lr = tg["map"], tg["source"], tg["half1"], tg["half2"], tg["localres"]
    if pl["hand_flipped"]:
        zs = pl["hand_z"]
        warnings.append(f"the fragments fit the MIRRORED map better (sum of the largest fragments' z {zs.get(True, 0):.1f} vs "
                        f"{zs.get(False, 0):.1f}): the map is the mirror image of the model's hand - flip the map (Map "
                        f"tools, flip hand) so that both have the same hand. The model is placed in the mirrored map "
                        f"({FITTED_INTO})")
        vol = _np(flip_hand(mf.torch.as_tensor(vol)))
        h1, h2, lr = (None if x is None else _np(flip_hand(mf.torch.as_tensor(x))) for x in (h1, h2, lr))
        src = job.out(FITTED_INTO)
        _write_with_origin(src, vol, apix, tg["origin"])
    elif tg["padded"]:
        src = job.out(FITTED_INTO)
        _write_with_origin(src, vol, apix, tg["origin"])
    else:
        try:
            _link_or_copy(src, job.out(FITTED_INTO))
        except OSError as e:
            log(f"[model from sequence] could not put the map beside the model ({e}): it is {src}")
    rows = r["table"]
    n_frag = len(rows)
    n_inst = sum(x["copies"] for x in rows)
    n_placed = sum(x["placed"] for x in rows)
    seq_res = sum(len(c["sequence"]) * int(c.get("copies") or 1) for c in comps)
    placed_res = sum(x["n_res"] * x["placed"] for x in rows)
    warnings += (pl.get("chain_notes") or []) + (pl.get("sym_notes") or [])
    for c in recs:
        if c.get("error"):
            warnings.append(f"{c['component']}: {c['error']} - not built")
        elif c.get("plddt_note"):
            warnings.append(c["plddt_note"])
    for x in rows:
        if x["status"] != "placed":
            warnings.append(f"fragment {x['fragment']} ({x['residues']}, {x['n_res']} residues): {x['status']}"
                            + (f" ({x['why']})" if x["why"] else ""))
    with open(job.out("fragments.json"), "w", encoding="utf-8") as f:
        json.dump(mv._jsonable(dict(fragments=rows, components=recs, order=s.order, z_min=s.z_min, gap_min=s.gap_min,
                                    z_link=s.z_link, hand_flipped=pl["hand_flipped"], hand_z={str(k): v for k, v in pl["hand_z"].items()},
                                    license=LICENSE_NOTE if uses_afdb else "")), f, indent=1)
    _write_table(job, rows, comps)
    fragments_figure(job.out("fragments.png"), rows, s.z_min, job.name)
    rel = (lambda p: pathmap.rel(p, project.root) if str(p).startswith(str(project.root)) else p)
    summ = dict(map=rel(src), atoms=int(len(fitted)), chains=int(len(np.unique(fitted.chain.astype(str)))),
                components=len(comps), fragments=n_frag, placements=n_placed, placements_wanted=n_inst,
                placed_residues=int(placed_res), sequence_residues=int(seq_res),
                placed_share=round(placed_res / seq_res, 4) if seq_res else None, order=s.order,
                hand_flipped=pl["hand_flipped"], hand_z={str(k): round(v, 2) for k, v in pl["hand_z"].items()},
                sym=pl.get("sym") or "C1", sym_stated=pl.get("sym_stated") or tg["sym"] or "C1",
                searches=pl["searches"], rescued=pl["rescued"], fit_resolution_a=round(pl["res_a"], 2),
                search_res_a=round(pl["search_res_a"], 2), placement_seconds=pl["seconds"], assignment=pl.get("assignment"),
                structures={c["component"]: c.get("structure") for c in recs}, morph=r["morph"],
                origin_a=[float(x) for x in tg["origin"]], box=n, apix=round(apix, 5),
                license=LICENSE_NOTE if uses_afdb else "")
    if s.validate:
        # (the report grades on a known resolution only: res falls back to 4 A for the fits when the map has none)
        rep = mv.report(vol, fitted, apix, tg["origin"], h1, h2, float(s.resolution_a or tg["res"] or 0.0), 0, 3.0,
                        s.q_scores, lr, tg["contour"], True, log=log, ccd=mv.project_ccd(project, log))
        rs = rep["summary"]
        summ.update({k: v for k, v in rs.items() if k not in summ and k != "seconds"})
        summ["report_seconds"] = rs.get("seconds")
        warnings += [w for w in mv.warnings_for(rs) if "Fit model" not in w]
        rep["fragments"] = rows
        if uses_afdb:
            rep["license"] = LICENSE_NOTE
        mv.write_report(project, job, rep, job.out("fitted.cif"), src, apix, tg["origin"], f"{job.name} · from sequence")
        mv.write_trace(job.out("model_trace.json"), fitted, apix, tg["origin"], rel(src), rep)
    else:
        mm = mv.model_map(fitted, n, apix, tg["origin"])
        from .maputil import write_mrc
        write_mrc(job.out(mv.MODEL_MAP_FILE), lowpass(mm, apix, res), apix, origin_a=tg["origin"])
        mv.write_trace(job.out("model_trace.json"), fitted, apix, tg["origin"], rel(src), None)
    summ["cc"] = summ.get("cc_mask")
    if s.refine and getattr(project, "remote", False):
        warnings.append("refine: a Refine model in map job cannot be queued from a cluster node - make it on the "
                        "dashboard (Next: Refine model in map)")
    elif s.refine and not (s.resolution_a or tg["res"]):
        warnings.append("refine: the map has no resolution and none was given (resolution_a): no Refine model in map "
                        "job was queued - make one with the map's resolution (Next: Refine model in map)")
    elif s.refine:
        try:
            from .scheduler import queue_job
            ins = {"model_job": job.id}
            if job.params.get("map") not in (None, "", 0):
                ins["map"] = job.params["map"]
            sett = {k: getattr(s, k) for k in ("cls", "map_path") if getattr(s, k)}
            sett["resolution_a"] = float(s.resolution_a or tg["res"])   # (never the 4 A this job assumed without one)
            nj = queue_job(project, "RefineModel", ins, sett, f"{job.name.split('_', 1)[-1]}_refined")
            summ["refine_job"] = nj.id
            log(f"[model from sequence] queued {nj.name} (Refine model in map) on the assembled model")
        except Exception as e:                          # noqa: BLE001 - the model stands; the refinement is a click away
            warnings.append(f"the Refine model in map job could not be queued: {e}")
    summ["warnings"] = warnings
    summ["seconds"] = round(time.time() - t0, 1)
    for w in warnings:
        log(f"[model from sequence] warning: {w}")
    project.set_status(job, "finished", mv._jsonable(summ))
    return summ


def key(s: dict) -> str:
    if s.get("residues_built") is not None:             # source structor: traced in the map
        from .structor import key as structor_key
        return structor_key(s)
    if not s.get("placements_wanted"):
        return ""
    out = f"{s['placements']} / {s['placements_wanted']} fragments placed"
    if s.get("placed_share") is not None:
        out += f" · {100 * s['placed_share']:.0f} % of the sequence"
    if s.get("cc_mask") is not None:
        out += f" · CC_mask {s['cc_mask']:.2f}"
    if s.get("hand_flipped"):
        out += " · mirrored map"
    return out + warn_mark(s)


def spec():
    """The ModelFromSequence entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("ModelFromSequence", "an atomic model from the sample's sequences: AlphaFold DB predictions found "
                   "per sequence, cut into confident rigid domains (pLDDT, PAE), placed in the map one at a time "
                   "(best placement first), joined into chains, refined together and morphed; then Refine model in "
                   "map", ModelFromSequenceSettings,
                   (Input("map", (), optional=True, kind="map", doc="the map the model is built into (or map_path)"),),
                   model_from_sequence_job, run_model_from_sequence, key=key,
                   figures=("fragments.png", "model_fsc.png", "residue_scores.png", "ramachandran.png"),
                   holds=("model",))
