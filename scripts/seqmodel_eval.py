# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Model from sequence on a deposited map and model: the deposited entities' sequences as the FASTA, AlphaFold DB
models found for them (seqfind), fragments (fragments.py), placed with each order (fragfit: sequential, pursuit,
joint), then the joint model morphed (and optionally refined); every model compared with the deposited one.

    python scripts/seqmodel_eval.py --emdb 5995 --pdb 3J7H --out runs/bgal [--res 3.2] [--orders sequential,pursuit,joint]
                                    [--refine] [--baseline] [--z-min 5] [--search-cache DIR]
    python scripts/seqmodel_eval.py --map map.mrc --truth model.cif --fasta seq.fasta --res 3.6 --out runs/x
                                    [--structures find_structures.json] [--meta DIR] ...

The second form takes a local map, a reference model in that map (the truth) and a FASTA (RCSB-style headers name each
entity's chains in the reference); structures: a JSON list of {component, hit} (the first hit of seqfind otherwise).
--search-cache keeps every global search (modelfit.global_search, keyed by the fragment, the map's values and the
search's settings) on disk: runs of other orders or scores on the same map repeat no search.

Downloads (once, into OUT/data): the EMDB map, the PDB model and its RCSB entity records, the AlphaFold DB models and
PAE matrices. Measures per order:
  fragments placed correctly: placements whose C-alphas lie within 3 A RMSD of the same residues of a deposited chain
      of that entity (each deposited chain used once per fragment: Hungarian), over the placeable instances (fragment
      copies whose residues the deposited model has, >= 50 %);
  wrong: placements matching no deposited chain within 3 A;
  residues within 3 A: the share of the deposited model's C-alphas with the model's C-alpha of the same entity
      position (any chain of that entity) within 3 A;
  chains placed: deposited chains with >= 50 % of their C-alphas within 3 A;
  CC_mask, Q (modelmorph.fit_quality at the map's resolution), seconds.
Writes OUT/result.json and prints a table.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from celeris import fragments as fg  # noqa: E402
from celeris import modelfit as mf  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris import sample as sm  # noqa: E402
from celeris import seqfind as sf  # noqa: E402
from celeris import seqmodel as sq  # noqa: E402


def download_map(emdb: str, folder: str) -> str:
    d = "".join(c for c in str(emdb) if c.isdigit())
    p = os.path.join(folder, f"emd_{d}.map")
    if not os.path.exists(p):
        url = f"https://files.rcsb.org/pub/emdb/structures/EMD-{d}/map/emd_{d}.map.gz"
        data = gzip.decompress(sf.get_bytes(url, timeout=600))
        with open(p + ".part", "wb") as f:
            f.write(data)
        os.replace(p + ".part", p)
    return p


def _legacy_key(V, apix, model, res_a, step_deg, region, per_rot, point_ops):
    """The key of the first version of the cache (.pt files): read only with --legacy-cache."""
    import hashlib
    h = hashlib.sha1()
    Vd = V.double()
    for x in (Vd.sum(), (Vd * Vd).sum(), Vd[::7, ::5, ::3].sum(), Vd[1::3, ::4, 2::5].sum()):
        h.update(f"{float(x):.10e}".encode())
    h.update(str(tuple(V.shape)).encode())
    xyz = np.asarray(model.xyz, np.float64)
    h.update(f"{len(xyz)} {xyz.sum():.6f} {(xyz ** 2).sum():.4f} {apix:.6f} {res_a:.4f} {step_deg} {per_rot}".encode())
    if region is not None:
        r = region.double()
        h.update(f"{float(r.sum()):.6e} {float(r[::3, ::5, ::7].sum()):.6e}".encode())
    h.update(str(bool(point_ops)).encode())
    return h.hexdigest()[:24]


def cache_searches(folder: str, legacy: str = ""):
    """modelfit.global_search kept on disk (module docstring): the same fragment in the same map with the same settings
    is searched once over all runs. Stored as .npz (no pickle: loaded with allow_pickle=False), written under a name
    with the process id and then renamed (concurrent runs); the key holds global_search's own source, the map's values
    (sums weighted along each axis: a map and its mirror differ), the model's coordinates and elements, the settings
    and the point group's operators."""
    import hashlib
    import inspect
    import torch
    os.makedirs(folder, exist_ok=True)
    real = mf.global_search
    code = hashlib.sha1(inspect.getsource(real).encode()).hexdigest()[:12]
    stats = dict(hit=0, miss=0)

    def key(V, apix, model, res_a, step_deg, region, per_rot, point_ops):
        h = hashlib.sha1(code.encode())
        Vd = V.double()
        n = V.shape[0]
        w = torch.arange(n, device=V.device, dtype=torch.float64)
        for x in (Vd.sum(), (Vd * Vd).sum(), (w[:, None, None] * Vd).sum(), (w[None, :, None] * Vd).sum(),
                  (w[None, None, :] * Vd).sum(), Vd[::7, ::5, ::3].sum()):
            h.update(f"{float(x):.10e}".encode())
        h.update(str(tuple(V.shape)).encode())
        h.update(np.ascontiguousarray(np.asarray(model.xyz, np.float32)).tobytes())
        h.update("".join(np.asarray(model.element).astype(str)).encode())
        h.update(f"{apix:.6f} {res_a:.4f} {step_deg} {per_rot}".encode())
        if region is not None:
            r = region.double()
            h.update(f"{float(r.sum()):.6e} {float((w[:, None, None] * r).sum()):.6e}".encode())
        for op in point_ops or []:
            h.update(np.ascontiguousarray(np.asarray(op[0] if isinstance(op, (tuple, list)) else op,
                                                     np.float64)).round(6).tobytes())
        return h.hexdigest()[:24]

    def wrapped(V, apix, model, res_a, step_deg=0.0, region=None, per_rot=3, point_ops=None, log=print):
        p = os.path.join(folder, key(V, apix, model, res_a, step_deg, region, per_rot, point_ops) + ".npz")
        if os.path.exists(p):
            try:
                with np.load(p, allow_pickle=False) as z:
                    g = {k: z[k] for k in z.files}
                for k in list(g):
                    if g[k].ndim == 0:
                        g[k] = g[k].item()
                g["R"] = torch.as_tensor(g["R"])
                stats["hit"] += 1
                return g
            except Exception:                           # noqa: BLE001 - an unreadable file: searched again
                pass
        old = os.path.join(legacy, _legacy_key(V, apix, model, res_a, step_deg, region, per_rot, point_ops) + ".pt") \
            if legacy else ""
        if old and os.path.exists(old) and int(np.asarray(model.xyz).shape[0]) > 0:
            g = torch.load(old, weights_only=False)     # (pickle: only the user's own folder, by --legacy-cache)
            stats["legacy"] = stats.get("legacy", 0) + 1
        else:
            g = real(V, apix, model, res_a, step_deg, region, per_rot, point_ops, log)
            stats["miss"] += 1
        tmp = f"{p}.tmp{os.getpid()}.npz"
        np.savez(tmp, **{k: (v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in g.items()})
        os.replace(tmp, p)
        return g
    mf.global_search = wrapped
    return stats


def local_inputs(a, log=print):
    """--map / --truth / --fasta: (map, apix, origin, reference model, resolution, components with their structures)."""
    from celeris.importmap import _cube, _header
    v, apix, origin = _header(a.map)
    v, origin, _ = _cube(v, np.asarray(origin, float), apix)
    dep = mv.read_model(a.truth)
    with open(a.fasta) as f:
        comps = [c for c in sm.components_from_fasta(f.read()) if c.get("kind") == "protein"]
    chosen = {}
    if a.structures:
        with open(a.structures) as f:
            for row in json.load(f):
                if row.get("hit"):
                    chosen[str(row["component"]).lower()] = row["hit"]
    return v, apix, origin, dep, float(a.res or 4.0), comps, chosen


def deposited(dep, comps) -> dict:
    """{component: [(chain, {entity position: CA xyz})]} of the deposited model (chains aligned to the entity)."""
    out = {}
    for ci, c in enumerate(comps):
        for ch in sm.chain_list(c.get("chains", "")):
            res = [r for r in fg.residues(dep) if r["chain"] == ch]
            if len(res) < 5:
                continue
            a = sf.align(c["sequence"], "".join(r["letter"] for r in res))
            out.setdefault(ci, []).append((ch, {int(q) + 1: dep.xyz[res[int(t)]["ca"]] for q, t in zip(a["qi"], a["ti"])}))
    return out


def unmirror(xyz, r):
    """Coordinates about the centre voxel placed in the mirrored map (r["hand_flipped"]) put back in the deposited
    map's hand: voltools.flip_hand mirrors z about the centre voxel."""
    xyz = np.array(xyz, np.float64)
    if r.get("hand_flipped"):
        xyz[..., 2] *= -1.0
    return xyz


def score_placements(r, dep_ca, centre) -> dict:
    """Placements against the deposited chains (module docstring)."""
    from scipy.optimize import linear_sum_assignment
    frs = r["frags"]
    rows, correct, wrong, placeable = [], 0, 0, 0
    for f in frs:
        chains = dep_ca.get(f["comp"], [])
        ok_chains = [(ch, d) for ch, d in chains if np.mean([int(n) in d for n in f["ca_num"]]) >= 0.5]
        placeable += min(f["copies"], len(ok_chains))
        ps = [p for p in r["placements"] if p["frag"] == f["idx"]]
        if not ps:
            continue
        D = np.full((len(ps), max(1, len(ok_chains))), 99.0)
        for i, p in enumerate(ps):
            ca = unmirror(np.asarray(p["ca"]), r) + centre
            for j, (ch, d) in enumerate(ok_chains):
                sel = [k for k, n in enumerate(f["ca_num"]) if int(n) in d]
                ref = np.stack([d[int(f["ca_num"][k])] for k in sel])
                D[i, j] = float(np.sqrt(((ca[sel] - ref) ** 2).sum(1).mean()))
        ri, cj = linear_sum_assignment(D)
        best = {i: (D[i, j], ok_chains[j][0] if ok_chains else "") for i, j in zip(ri, cj)}
        for i, p in enumerate(ps):
            rm, ch = best.get(i, (99.0, ""))
            good = rm <= 3.0
            correct += good
            wrong += not good
            rows.append(dict(fragment=f["key"], n_res=f["n_res"], z=round(p["z"], 2), gap=p.get("gap"), source=p.get("source"),
                             rmsd=round(float(rm), 2), deposited_chain=ch, correct=bool(good)))
    rms = [x["rmsd"] for x in rows]
    return dict(rows=rows, correct=int(correct), wrong=int(wrong), placeable=int(placeable),
                placements=len(r["placements"]), within_6a=int(sum(x <= 6.0 for x in rms)),
                within_10a=int(sum(x <= 10.0 for x in rms)), elsewhere=int(sum(x > 10.0 for x in rms)))


def candidate_rmsd(f, ca_abs, dep_ca) -> tuple:
    """(C-alpha RMSD of a candidate's C-alphas (A, map frame) to the nearest deposited chain of its entity, the
    chain); 99 without one."""
    best = (99.0, "")
    for ch, d in dep_ca.get(f["comp"], []):
        sel = [k for k, n in enumerate(f["ca_num"]) if int(n) in d]
        if len(sel) < 0.5 * len(f["ca_num"]):
            continue
        ref = np.stack([d[int(f["ca_num"][k])] for k in sel])
        rm = float(np.sqrt(((np.asarray(ca_abs)[sel] - ref) ** 2).sum(1).mean()))
        best = min(best, (rm, ch))
    return best


def score_model(model, chain_comp: dict, dep_ca) -> dict:
    """Residues within 3 A and chains placed of a model (chain id -> component) against the deposited C-alphas."""
    if model is None:
        return dict(residues_within_3a=0.0, chains_placed=0, chains=sum(len(v) for v in dep_ca.values()))
    mca = {}
    for r in fg.residues(model):
        ci = chain_comp.get(r["chain"])
        if ci is None:
            continue
        mca.setdefault((ci, int(r["num"])), []).append(model.xyz[r["ca"]])
    tot = hit = 0
    chains_ok, n_chains = 0, 0
    for ci, chs in dep_ca.items():
        for ch, d in chs:
            n_chains += 1
            h = 0
            for pos, x in d.items():
                ys = mca.get((ci, pos))
                if ys and min(np.linalg.norm(np.asarray(ys) - x, axis=1)) <= 3.0:
                    h += 1
            tot += len(d)
            hit += h
            chains_ok += h >= 0.5 * len(d)
    return dict(residues_within_3a=round(hit / max(1, tot), 4), chains_placed=int(chains_ok), chains=int(n_chains))


def quality(model, v, apix, origin, res, full: bool) -> dict:
    """CC_mask and mean Q at the map's resolution (modelmorph.fit_quality); full: also the map-model FSC 0.5."""
    from celeris.modelmorph import fit_quality
    q = fit_quality(model, v, apix, origin, res, log=lambda *x: None)
    out = dict(cc_mask=q["cc_mask"], q_mean=q["q_mean"])
    if full:
        s = mv.report(v, model, apix, origin, res_a=res, q=False, geometry=False, log=lambda *x: None)["summary"]
        out.update(map_model_05_a=s.get("map_model_0.5_a"), map_model_masked_05_a=s.get("map_model_masked_0.5_a"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emdb", default="")
    ap.add_argument("--pdb", default="")
    ap.add_argument("--map", default="", help="a local map (with --truth and --fasta instead of --emdb / --pdb)")
    ap.add_argument("--truth", default="", help="the reference model in that map")
    ap.add_argument("--fasta", default="")
    ap.add_argument("--structures", default="", help="JSON [{component, hit}] (else the best seqfind hit)")
    ap.add_argument("--meta", default="", help="seqfind's cache folder (AlphaFold DB records and files)")
    ap.add_argument("--search-cache", default="", help="keep the global searches here (module docstring)")
    ap.add_argument("--legacy-cache", default="", help="also read searches of the first cache version (.pt files, "
                    "unpickled: give only a folder you wrote yourself)")
    ap.add_argument("--report", action="store_true", help="also map-model FSC 0.5 (masked) of each model")
    ap.add_argument("--set", action="append", default=[], help="module.NAME=value: a module constant for this run "
                    "(e.g. fragassign.W_REG=0.5; several --set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.0)
    ap.add_argument("--orders", default="sequential,pursuit,joint")
    ap.add_argument("--z-min", type=float, default=sq.ModelFromSequenceSettings.z_min)
    ap.add_argument("--gap-min", type=float, default=sq.ModelFromSequenceSettings.gap_min)
    ap.add_argument("--plddt", type=float, default=70.0)
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--no-morph", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="also each whole prediction fitted rigidly (FitModel)")
    ap.add_argument("--email", default="")
    ap.add_argument("--search-res", type=float, default=0.0)
    ap.add_argument("--min-free", type=int, default=0)
    ap.add_argument("--pae-res", type=float, default=0.0)
    ap.add_argument("--tag", default="", help="result_<tag>.json and <tag>_<order>.cif (several runs on one download)")
    ap.add_argument("--sym", default="", help="the map's point group, as the job takes it from the map job (default: none)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True)
    data, meta = os.path.join(a.out, "data"), a.meta or os.path.join(a.out, "data", "meta")
    log = print
    cache_stats = cache_searches(a.search_cache, a.legacy_cache) if a.search_cache else None
    chosen = {}
    if a.map:
        v, apix, origin, dep, res, comps, chosen = local_inputs(a, log=log)
        log(f"[eval] {os.path.basename(a.map)} with {os.path.basename(a.truth)}: {len(comps)} protein entities, "
            f"{sum(c['copies'] for c in comps)} chains, map {v.shape[0]} px at {apix:.3f} A/px, {res} A")
    else:
        # the deposited entry: map, model, entities (= the FASTA)
        from celeris.importmap import _cube, _header
        mp = download_map(a.emdb, data)
        v, apix, origin = _header(mp)
        v, origin, _ = _cube(v, np.asarray(origin, float), apix)
        dep = mv.read_model(mv.fetch_model(a.pdb, data) if not os.path.exists(os.path.join(data, a.pdb.lower() + ".cif"))
                            else os.path.join(data, a.pdb.lower() + ".cif"))
        rec = sm.fetch_pdb(a.pdb, cache=meta)
        res = a.res or float((rec["ref_info"][f"PDB {a.pdb.upper()}"] or {}).get("resolution_a") or 4.0)
        comps = [sm._component(c) for c in rec["components"] if c.get("kind") == "protein"]
        log(f"[eval] {a.pdb} in EMD-{a.emdb}: {len(comps)} protein entities, {sum(c['copies'] for c in comps)} chains, "
            f"map {v.shape[0]} px at {apix:.3f} A/px, {res} A")
    s = sq.ModelFromSequenceSettings(plddt_min=a.plddt, z_min=a.z_min, gap_min=a.gap_min, email=a.email,
                                     search_res_a=a.search_res)
    import importlib
    for kv in a.set:
        name, val = kv.split("=", 1)
        mod, _, attr = name.rpartition(".")
        m = importlib.import_module(f"celeris.{mod}")
        cur = getattr(m, attr)
        if val.lower() == "none":
            new = None
        elif isinstance(cur, bool):
            new = val.lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            new = int(val)
        else:
            import ast
            try:
                new = ast.literal_eval(val)
            except (ValueError, SyntaxError):
                new = val
        setattr(m, attr, new)
        log(f"[eval] {mod}.{attr} = {getattr(m, attr)}")
    if a.min_free:
        from celeris import fragfit
        fragfit.MIN_FREE = a.min_free
    if a.pae_res:
        fg.RESOLUTION = a.pae_res
    t0 = time.perf_counter()
    found = []
    for c in comps:
        if c["name"].lower() in chosen:
            r = dict(hits=[dict(id=chosen[c["name"].lower()], source="given", identity=1.0, coverage=1.0)], errors=[])
        else:
            try:
                r = sf.find_structures(c["sequence"], c.get("uniprot", ""), email=a.email, cache=meta, log=log,
                                       organism=c.get("organism", ""))
            except ValueError as e:                  # a peptide under 10 residues: no lookup (seqmodel.choose_structures)
                r = dict(hits=[], errors=[f"not looked up: {e}"])
        h = r["hits"][0] if r["hits"] else None
        found.append(dict(component=c["name"], hits=r["hits"][:4], errors=r["errors"]))
        c["source"] = None
        if h:
            d = sf.afdb_files(h["id"], os.path.join(meta if a.meta else data, "afdb"), cache=meta, log=log)
            c["source"] = dict(id=d["id"], kind="alphafold", cif=d["cif"], pae=d["pae"], chain="",
                               how=f"{h['source']} (identity {h['identity']:.2f}, coverage {h['coverage']:.2f})")
        log(f"[eval] {c['name'][:40]}: " + (f"{h['id']} identity {h['identity']:.3f} coverage {h['coverage']:.3f} "
                                             f"({h['source']})" if h else f"no structure {r['errors']}"))
    t_find = time.perf_counter() - t0
    t0 = time.perf_counter()
    frags, recs = sq.fragments_of(comps, s, log=log)
    t_frag = time.perf_counter() - t0
    dep_ca = deposited(dep, comps)
    centre = np.asarray(origin, float) + (v.shape[0] // 2) * apix
    out = dict(pdb=a.pdb or os.path.basename(a.truth), emdb=a.emdb or os.path.basename(a.map), resolution_a=res, components=recs, found=found, fragments=len(frags),
               find_seconds=round(t_find, 1), fragment_seconds=round(t_frag, 1), orders={})
    from celeris.modelmorph import fit_quality
    for order in [x.strip() for x in a.orders.split(",") if x.strip()]:
        s.order = order
        s.morph = "off" if (order not in ("joint", "assign") or a.no_morph) else "morph"
        t0 = time.perf_counter()
        b = sq.build(comps, v, apix, res, origin, s, frags=frags, recs=recs, sym=a.sym or None, log=log)
        secs = time.perf_counter() - t0
        pl = b["placement"]
        sc = score_placements(pl, dep_ca, centre)
        chain_comp = {cid: p["comp"] for p, cid in zip(pl["placements"], b["chain_of"])}
        o = dict(sc, unplaced=pl["unplaced"], seconds=round(secs, 1), placement_seconds=pl["seconds"], searches=pl["searches"],
                 hand_flipped=pl["hand_flipped"], hand_z=pl["hand_z"], rescued=pl["rescued"],
                 rigid=score_model(b["rigid"], chain_comp, dep_ca))
        if b["rigid"] is not None:
            o["rigid"].update(quality(b["rigid"], v, apix, origin, res, a.report))
        if b["morph"] is not None and "error" not in b["morph"]:
            o["morphed"] = score_model(b["model"], chain_comp, dep_ca)
            o["morphed"].update(quality(b["model"], v, apix, origin, res, a.report), seconds=b["morph"].get("seconds"))
            if a.refine:
                from celeris import modelrefine as mr
                t1 = time.perf_counter()
                rr = mr.refine_model(b["model"], v, apix, res, origin, log=lambda *x: None)
                o["refined"] = score_model(rr["model"], chain_comp, dep_ca)
                q = fit_quality(rr["model"], v, apix, origin, res, log=lambda *x: None)
                o["refined"].update(cc_mask=q["cc_mask"], q_mean=q["q_mean"], seconds=round(time.perf_counter() - t1, 1))
                mv.write_cif(os.path.join(a.out, f"{a.tag + '_' if a.tag else ''}{order}_refined.cif"), rr["model"])
        if b["model"] is not None:
            mv.write_cif(os.path.join(a.out, f"{a.tag + '_' if a.tag else ''}{order}.cif"), b["model"])
        if cache_stats is not None:
            o["search_cache"] = dict(cache_stats)
        if pl.get("assignment"):
            o["assignment"] = pl["assignment"]
        if pl.get("registered"):                     # every registered candidate, labelled by its distance to the truth
            rows = []
            for c in pl["registered"]:
                f = pl["frags"][c["frag"]]
                rm, ch = candidate_rmsd(f, unmirror(c["ca_hi"], pl) + centre, dep_ca) if "ca_hi" in c else (99.0, "")
                rows.append(dict({k: v for k, v in c.items() if k not in ("ca_hi", "ca")}, n_res=f["n_res"],
                                 rmsd=round(rm, 2), chain=ch))
            with open(os.path.join(a.out, f"candidates_{a.tag or 'run'}_{order}.json"), "w") as fh:
                json.dump(mv._jsonable(rows), fh, indent=0)
        out["orders"][order] = o
        log(f"[eval] {order}: {sc['correct']} / {sc['placeable']} correct, {sc['wrong']} wrong (within 6 A "
            f"{sc['within_6a']}, within 10 A {sc['within_10a']}, elsewhere {sc['elsewhere']}), residues within 3 A "
            f"{o['rigid']['residues_within_3a']:.3f}, chains {o['rigid']['chains_placed']} / {o['rigid']['chains']}, "
            f"CC_mask {o['rigid'].get('cc_mask')}, {secs:.0f} s")
        with open(os.path.join(a.out, f"result{'_' + a.tag if a.tag else ''}.json"), "w") as f:
            json.dump(mv._jsonable(out), f, indent=1)
    if a.baseline:                                   # each whole prediction, trimmed by pLDDT, fitted rigidly
        t0 = time.perf_counter()
        parts, cc = [], {}
        for ci, c in enumerate(comps):
            if not c.get("source"):
                continue
            m = mv.read_model(c["source"]["cif"])
            qm, info = fg.to_query(m, c["sequence"])
            keep_res = set(np.asarray(info["positions"])[fg.confident(info["plddt"], a.plddt)].tolist())
            sel = np.isin(mf._resnum(qm), list(keep_res))
            qm = mv.subset(qm, sel)
            r = mf.fit_model(qm, v, apix, res, origin, copies=int(c["copies"]), check_hand=False, log=lambda *x: None)
            for k, cp in enumerate(r["copies"]):
                cid = f"{chr(65 + len(cc) % 26)}{len(cc) // 26 or ''}"
                cc[cid] = ci
                parts.append(replace(cp["model"], chain=np.array([cid] * len(cp["model"]))))
        bm = mf._concat(parts) if parts else None
        o = score_model(bm, cc, dep_ca)
        if bm is not None:
            q = fit_quality(bm, v, apix, origin, res, log=lambda *x: None)
            o.update(cc_mask=q["cc_mask"], q_mean=q["q_mean"])
        o["seconds"] = round(time.perf_counter() - t0, 1)
        out["baseline_whole_rigid"] = o
        log(f"[eval] whole predictions rigid: residues within 3 A {o['residues_within_3a']:.3f}, chains "
            f"{o['chains_placed']} / {o['chains']}, CC_mask {o.get('cc_mask')}, {o['seconds']} s")
    with open(os.path.join(a.out, f"result{'_' + a.tag if a.tag else ''}.json"), "w") as f:
        json.dump(mv._jsonable(out), f, indent=1)


if __name__ == "__main__":
    main()
