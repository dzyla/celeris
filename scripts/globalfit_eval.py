# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel `global_fit` (globalfit.py) on pairs of public EMDB maps of one protein in two states: the deposited model
of one state, docked rigidly into the map of the other, refined there; scored against that map's own deposited model.

    python scripts/globalfit_eval.py starts   --list L.json --data DATA --out OUT [CASE ...]
    python scripts/globalfit_eval.py run      --list L.json --data DATA --out OUT --arm global [--tag T] [--set ..] [--gpus 0] CASE ...
    python scripts/globalfit_eval.py score    --list L.json --data DATA --out OUT --tag T [--gpus 0] CASE ...
    python scripts/globalfit_eval.py preregister --list L.json --record R.json      # the rule and the test cases, before any test run
    python scripts/globalfit_eval.py analyze  --list L.json --out OUT --tags default,rigid,global --split test --record R.json

List (private: the case -> accession map stays off the repo): {"entries": [{case, split (dev / test / control), emd, res,
target (PDB id of the map's model), start (PDB id of the other state's model; = target for a control), published
(optional: another method's numbers for this map, quoted)}]}. DATA holds <pdb>.cif, emd_<n>.map and
emd_<n>_half_map_{1,2}.map (EMDB / RCSB downloads).

Start (`starts`): the start model's protein residues (standard amino acids with N, CA, C; first conformer; no
hydrogens), its chains matched to the target's by sequence (difflib ratio >= CHAIN_MATCH, greedily), residues paired
along the alignment (same residue name). Placed by FitModel's global search (modelfit.fit_model, search global, no
hand check) into the target map; a placement whose C-alpha RMSD to the target in the map's frame exceeds the RMSD
after the best superposition by more than PLACE_FAIL_A counts as failed and the start is superposed on the target
instead (recorded: placement "superposed"). A control (start = target) is the deposited model as it sits in its map.

Arms (`run`): default = refine_model with the RefineModel job's defaults (morph auto); rigid = + modelprior's rigid
domain stage (prior mode rigid, structural domains: no pLDDT); global = + global_fit on (the job's global_starts).
Scores (`score`): modelval.report against the full map at the entry's resolution with both half maps (masked map-model
FSC 0.5 against the map and each half, CC_mask, Q-score, Ramachandran, rotamers, all-atom clashscore, MolProbity
score), C-alpha RMSD to the target's deposited model over the paired residues: in the map's frame (`ca_rmsd`: the
fit), after one superposition of the whole model (`ca_rmsd_sup`: the measure of Raghu et al. 2025's Table 2) and with
each of the start's structural domains superposed on its own (`ca_rmsd_domains`: the domains' own structure).
The rule (`RULE`) is written to a record by `preregister` before the test cases are run; `analyze` applies it.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

CHAIN_MATCH = 0.5
PLACE_FAIL_A = 3.0
BOOT, BOOT_SEED = 10000, 20261123
STANDARD = ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
            "THR", "TRP", "TYR", "VAL", "MSE")
RULE = dict(
    unit="one fit per test map (the start: the other state's deposited model; for a map with several other states, the "
         "one farthest from the map's model after superposition, fixed before any run)",
    success=["P1: global vs default, median paired change of C-alpha RMSD in the map's frame < 0 and its bootstrap 95 % "
             "interval's upper end < 0",
             "P2: no test fit with C-alpha RMSD in the map's frame worse than default by more than 1.0 A",
             "P3: no test fit with masked map-model FSC 0.5 worse than default by more than one Fourier shell "
             "(crossing^2 / box_a at default's crossing)"],
    default=["success (P1 - P3)",
             "D1: control fits (each test map's own deposited model as the start): global vs default median |change| of "
             "C-alpha RMSD <= 0.05 A and no FSC 0.5 loss beyond one shell",
             "D2: median time of global <= 1.5 x default's on the test fits"],
    secondary="global vs rigid (paired, same statistics); C-alpha RMSD after superposition against the published "
              "numbers of Raghu et al. 2025 (their best of 25 samples by all-atom RMSD to the deposited model, from "
              "the sequence: not like for like - quoted, not run)")


def _protein(m):
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    import modelrefine_heldout as ho
    m = ho.first_conformer(mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D"))))
    r = mg.residues(m)
    ok = np.isin(r["name"].astype(str), STANDARD)
    nm = m.name.astype(str)
    for i in np.flatnonzero(ok):
        ok[i] = {"N", "CA", "C"} <= set(nm[r["start"][i]:r["end"][i]])
    m = mv.subset(m, ok[r["atom_res"]])
    m.het = np.zeros(len(m), bool)
    return m


def _chains(m) -> dict:
    """{chain: (residue numbers, names)} of the CA atoms in file order."""
    sel = m.name.astype(str) == "CA"
    out = {}
    for c, n, r in zip(m.chain.astype(str)[sel], np.asarray(m.resseq).astype(str)[sel], m.resname.astype(str)[sel]):
        out.setdefault(c, ([], []))
        out[c][0].append(n)
        out[c][1].append(r)
    return out


def _one(names) -> str:
    from celeris import modelgeom as mg
    return "".join(mg.ONE.get(x if x != "MSE" else "MET", "X") for x in names)


def chain_maps(start, target) -> list:
    """Chain correspondences start -> target: chains matched by sequence (greedy on difflib ratio); chains of one
    sequence (copies of a subunit, ratio >= 0.95 to each other) may be exchanged - every such exchange is listed (the
    placed model decides: `pair_residues` with the map giving the lowest RMSD in the map's frame)."""
    import itertools
    A, B = _chains(start), _chains(target)
    cand = []
    for ca, (na, ra) in A.items():
        for cb, (nb, rb) in B.items():
            q = difflib.SequenceMatcher(None, _one(ra), _one(rb), autojunk=False).ratio()
            if q >= CHAIN_MATCH:
                cand.append((q, ca, cb))
    cmap, used = {}, set()
    for q, ca, cb in sorted(cand, reverse=True):
        if ca in cmap or cb in used:
            continue
        cmap[ca] = cb
        used.add(cb)
    tg = list(cmap.values())
    cls = {}
    for cb in tg:
        key = next((k for k in cls if difflib.SequenceMatcher(None, _one(B[k][1]), _one(B[cb][1]), autojunk=False).ratio() >= 0.95), cb)
        cls.setdefault(key, []).append(cb)
    groups = [g for g in cls.values() if len(g) > 1]
    out = [cmap]
    if groups and sum(len(g) for g in groups) <= 8:
        out = []
        inv = {v: k for k, v in cmap.items()}
        for perm in itertools.product(*[itertools.permutations(g) for g in groups]):
            m = dict(cmap)
            for g, pg in zip(groups, perm):
                for old, new in zip(g, pg):
                    m[inv[old]] = new
            out.append(m)
    return out


def pair_residues(start, target, cmap: dict | None = None) -> tuple[dict, list]:
    """Residues of matched chains (chain_maps' first, or cmap) along the sequence alignment with the same name: (chain
    map start -> target, [(start chain:num, target chain:num)])."""
    A, B = _chains(start), _chains(target)
    cmap = cmap if cmap is not None else chain_maps(start, target)[0]
    one = _one
    pairs = []
    for ca, cb in cmap.items():
        (na, ra), (nb, rb) = A[ca], B[cb]
        for blk in difflib.SequenceMatcher(None, one(ra), one(rb), autojunk=False).get_matching_blocks():
            for t in range(blk.size):
                i, j = blk.a + t, blk.b + t
                if ra[i] == rb[j]:
                    pairs.append((f"{ca}:{na[i]}", f"{cb}:{nb[j]}"))
    return cmap, pairs


def _ca_by_key(m) -> dict:
    sel = m.name.astype(str) == "CA"
    return {f"{c}:{n}": x for c, n, x in zip(m.chain.astype(str)[sel], np.asarray(m.resseq).astype(str)[sel],
                                            np.asarray(m.xyz, float)[sel])}


def rmsd(model, target, sj: dict) -> dict:
    """C-alpha RMSD to the target over the paired residues: in the map's frame, after one superposition, per domain."""
    from celeris.modelmorph import kabsch
    A, D = _ca_by_key(model), _ca_by_key(target)
    P, Q, lab = [], [], []
    for ka, kd in sj["pairs"]:
        if ka in A and kd in D:
            P.append(A[ka])
            Q.append(D[kd])
            lab.append(sj["domains"].get(ka, -1))
    P, Q, lab = np.array(P), np.array(Q), np.array(lab)
    d = np.linalg.norm(P - Q, axis=1)
    R, t = kabsch(P, Q)
    ds = np.linalg.norm(P @ R.T + t - Q, axis=1)
    sq, n = 0.0, 0
    for k in sorted(set(lab.tolist())):
        m = lab == k
        if m.sum() < 10:
            continue
        R, t = kabsch(P[m], Q[m])
        sq += float((np.linalg.norm(P[m] @ R.T + t - Q[m], axis=1) ** 2).sum())
        n += int(m.sum())
    rms = lambda v: round(float(np.sqrt((v ** 2).mean())), 3)    # noqa: E731
    return dict(ca_rmsd=rms(d), ca_rmsd_sup=rms(ds), ca_rmsd_domains=round(float(np.sqrt(sq / max(1, n))), 3),
                residues=int(len(d)), within_1a=round(float((d < 1.0).mean()), 3), within_3a=round(float((d < 3.0).mean()), 3))


def load(a):
    return json.load(open(a.list))


def entry(L, case):
    return next(e for e in L["entries"] if e["case"] == case)


def _map(a, e, half=0):
    import modelrefine_vs_phenix as vp
    p = f"{a.data}/emd_{e['emd']}" + (f"_half_map_{half}" if half else "") + ".map"
    return vp.load_map(a.data, e["emd"], half) if os.path.exists(p) else None


def starts(a):
    from eval_gpu import held_gpu
    from celeris import modelfit as mf
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    from celeris import restraints as rs
    from celeris.fragments import structural_split
    L = load(a)
    os.makedirs(f"{a.out}/starts", exist_ok=True)
    with held_gpu("global fit eval starts", gpus=a.gpus or None):
        for e in L["entries"]:
            if a.cases and e["case"] not in a.cases:
                continue
            p = f"{a.out}/starts/{e['case']}.pdb"
            if os.path.exists(p) and not a.force:
                continue
            tgt = _protein(mv.read_model(f"{a.data}/{e['target']}.cif"))
            st = _protein(mv.read_model(f"{a.data}/{e['start']}.cif"))
            cmap, pairs = pair_residues(st, tgt)
            st = mv.subset(st, np.isin(st.chain.astype(str), list(cmap)))
            info = dict(case=e["case"], chains=len(cmap), pairs=len(pairs))
            if e["start"] != e["target"]:
                v, ap, o = _map(a, e)
                t0 = time.perf_counter()
                r = mf.fit_model(st, v, ap, e["res"], o, search="global", check_hand=False, log=lambda *x: None)
                R, d = np.asarray(r["R"], float), np.asarray(r["d"], float)
                placed = mv.subset(st, np.arange(len(st)))
                placed.xyz = np.asarray(st.xyz, float) @ R.T + d
                best = None                             # copies of a subunit may be docked on each other's places
                for cm in chain_maps(st, tgt):
                    _c, pr = pair_residues(st, tgt, cm)
                    q = rmsd(placed, tgt, dict(pairs=pr, domains={}))
                    if best is None or q["ca_rmsd"] < best[0]["ca_rmsd"]:
                        best = (q, cm, pr)
                r0, cmap, pairs = best
                info.update(fit_seconds=round(time.perf_counter() - t0, 1), fit_cc=round(float(r.get("cc") or 0), 4),
                            placement="fit")
                if r0["ca_rmsd"] > r0["ca_rmsd_sup"] + PLACE_FAIL_A:
                    from celeris.modelmorph import kabsch
                    A, D = _ca_by_key(st), _ca_by_key(tgt)
                    P = np.array([A[x] for x, y in pairs if x in A and y in D])
                    Q = np.array([D[y] for x, y in pairs if x in A and y in D])
                    R2, t2 = kabsch(P, Q)
                    placed.xyz = np.asarray(st.xyz, float) @ R2.T + t2
                    info.update(placement="superposed", fit_rmsd=r0["ca_rmsd"])
                st = placed
                best = None
                for cm in chain_maps(st, tgt):
                    _c, pr = pair_residues(st, tgt, cm)
                    q = rmsd(st, tgt, dict(pairs=pr, domains={}))["ca_rmsd"]
                    if best is None or q < best[0]:
                        best = (q, cm, pr)
                _q, cmap, pairs = best
            else:
                info["placement"] = "deposited"
            mv.write_pdb(p, st)
            m = mr.input_model(mv.read_model(p))
            T = rs.build(m, log=lambda *x: None)
            from celeris import modelprior as mp
            res = mp.residues(T)
            lab = np.full(len(res["idx"]), -1)
            ca = T.x0[res["idx"]]
            nxt = 0
            for c in dict.fromkeys(res["chain"].tolist()):
                k = np.flatnonzero((res["chain"] == c) & res["protein"])
                sub = structural_split(ca[k])
                lab[k] = sub + nxt
                nxt += int(sub.max()) + 1
            doms = {f"{c}:{n}": int(v) for c, n, v in zip(res["chain"], res["num"], lab) if v >= 0}
            sj = dict(pairs=pairs, domains=doms, chain_map=cmap)
            info.update(rmsd(mv.read_model(p), tgt, sj), domains=nxt)
            json.dump(dict(sj, info=info), open(f"{a.out}/starts/{e['case']}.json", "w"))
            print(e["case"], json.dumps(info), flush=True)


def run(a):
    import torch
    import modelrefine_benchmark as bm
    from eval_gpu import held_gpu
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    L = load(a)
    bm._settings(a)                                 # --set MOD.NAME=VALUE (globalfit constants while tuning)
    S = mr.RefineModelSettings()
    tag = a.tag or a.arm
    os.makedirs(f"{a.out}/{tag}", exist_ok=True)
    with held_gpu(f"global fit eval {tag}", gpus=a.gpus or None) as dev:
        for case in a.cases:
            p = f"{a.out}/{tag}/{case}.pdb"
            if os.path.exists(p[:-4] + ".json") and not a.force:
                continue
            e = entry(L, case)
            info = dict(case=case, arm=a.arm, set=a.set,
                        device=str(torch.cuda.get_device_name(dev)) if torch.cuda.is_available() else "cpu")
            try:
                v, ap, o = _map(a, e)
                start = mv.read_model(f"{a.out}/starts/{case}.pdb")
                if a.arm == "stage":                    # the global stage alone (tuning): geometry relaxed, then the stage
                    from celeris import globalfit as gf
                    from celeris import restraints as rs
                    t0 = time.perf_counter()
                    T = rs.build(mr.input_model(start), log=lambda *x: None)
                    en = mr.Energy(T, dev)
                    x = mr.lbfgs(en, torch.as_tensor(T.x0, device=dev), None, 0.0, 50)
                    x, rec = gf.setup(en, T, x, dict(mode="on", starts=int(a.starts or S.global_starts), seed=0), v, ap, o,
                                      e["res"], log=print)
                    out = mv.subset(T.model, np.arange(T.n))
                    out.xyz = x.detach().cpu().numpy().astype(np.float64)
                    info.update(seconds=round(time.perf_counter() - t0, 1), summary=dict(global_fit=rec))
                    mv.write_pdb(p, out)
                    with open(p[:-4] + ".json", "w") as f:
                        json.dump(info, f, indent=1, default=str)
                    print(case, tag, "seconds", info.get("seconds"), flush=True)
                    continue
                prior = dict(mode="rigid", plddt=None, pae=[], rigid=True) if a.arm in ("rigid", "global_rigid") else None
                glob = (dict(mode="on", starts=int(a.starts or S.global_starts), seed=0) if a.arm in ("global", "global_rigid")
                        else None)
                t0 = time.perf_counter()
                r = mr.refine_model(start, v, ap, e["res"], o, morph=S.morph, morph_res=S.morph_resolution_a,
                                    morph_domains=S.morph_domains, cdl=S.cdl, flips=S.peptide_flips, b_max=S.b_max,
                                    final_blur=S.final_blur, disulfides=S.disulfides, prior=prior, global_fit=glob,
                                    device=dev, log=print)
                info.update(seconds=round(time.perf_counter() - t0, 1), summary=r["summary"], history=r["history"])
                mv.write_pdb(p, r["model"])
            except Exception as ex:                     # noqa: BLE001
                import traceback
                info.update(error=repr(ex), trace=traceback.format_exc()[-2000:])
                print(case, "FAILED", repr(ex), flush=True)
            with open(p[:-4] + ".json", "w") as f:
                json.dump(info, f, indent=1, default=str)
            print(case, tag, "seconds", info.get("seconds"), flush=True)


SCORE_KEYS = ("map_model_masked_0.5_a", "half1_masked_0.5_a", "half2_masked_0.5_a", "cc_mask", "q_mean",
              "rama_favoured_pct", "rama_outliers_pct", "rotamer_outliers_pct", "clashscore", "clash_score",
              "molprobity_score", "bond_rmsd", "angle_rmsd", "cablam_outliers_pct", "atom_inclusion")


def score(a):
    from eval_gpu import held_gpu
    from celeris import modelval as mv
    L = load(a)
    tag = a.tag
    os.makedirs(f"{a.out}/scores", exist_ok=True)
    with held_gpu(f"global fit eval score {tag}", gpus=a.gpus or None):
        for case in a.cases:
            out = f"{a.out}/scores/{tag}_{case}.json"
            if os.path.exists(out) and not a.force:
                continue
            e = entry(L, case)
            src = f"{a.out}/starts/{case}.pdb" if tag == "start" else f"{a.out}/{tag}/{case}.pdb"
            if not os.path.exists(src):
                print(case, tag, "no model", flush=True)
                continue
            v, ap, o = _map(a, e)
            h1, h2 = _map(a, e, 1), _map(a, e, 2)
            halves = (h1[0], h2[0]) if h1 is not None and h2 is not None and h1[0].shape == v.shape else (None, None)
            m = mv.read_model(src)
            tgt = _protein(mv.read_model(f"{a.data}/{e['target']}.cif"))
            rep = mv.report(v, m, ap, o, halves[0], halves[1], e["res"], 0, 3.0, True, None, None, True, log=lambda *x: None)
            sj = json.load(open(f"{a.out}/starts/{case}.json"))
            rec = dict(case=case, tag=tag, **{k: rep["summary"].get(k) for k in SCORE_KEYS}, **rmsd(m, tgt, sj))
            rj = f"{a.out}/{tag}/{case}.json"
            if os.path.exists(rj):
                info = json.load(open(rj))
                rec["seconds"] = info.get("seconds")
                g = (info.get("summary") or {}).get("global_fit")
                if g:
                    rec["global_fit"] = {k: g.get(k) for k in ("kept", "used", "chosen", "paths", "domains", "links", "best_start",
                                                               "score_input", "score", "rms_a", "max_a", "moved_over_3a",
                                                               "seconds", "seconds_paths")}
                pr = (info.get("summary") or {}).get("prior")
                if pr and pr.get("rigid"):
                    rec["rigid"] = {k: pr["rigid"].get(k) for k in ("bodies", "rms_a", "max_a", "undone", "seconds")}
                mo = (info.get("summary") or {}).get("morph") or {}
                rec["morph"] = dict(ran=mo.get("ran"), undone=mo.get("undone"), rms_a=mo.get("rms_a"))
            json.dump(rec, open(out, "w"), indent=1)
            print(case, tag, {k: rec.get(k) for k in ("map_model_masked_0.5_a", "cc_mask", "q_mean", "ca_rmsd", "ca_rmsd_sup",
                                                      "ca_rmsd_domains", "seconds")}, flush=True)


METRICS = (("ca_rmsd", -1), ("ca_rmsd_sup", -1), ("ca_rmsd_domains", -1), ("within_3a", 1), ("map_model_masked_0.5_a", -1),
           ("half1_masked_0.5_a", -1), ("half2_masked_0.5_a", -1), ("cc_mask", 1), ("q_mean", 1), ("rama_outliers_pct", -1),
           ("rotamer_outliers_pct", -1), ("clashscore", -1), ("molprobity_score", -1), ("seconds", -1))


def _boot_median(d, seed=BOOT_SEED):
    d = np.asarray(d, float)
    if len(d) == 0:
        return None, None
    g = np.random.default_rng(seed)
    meds = np.median(d[g.integers(0, len(d), (BOOT, len(d)))], axis=1)
    return round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)


def _box_a(a, e) -> float:
    v = _map(a, e)
    if v is None:
        raise SystemExit(f"analyze needs the maps in --data (the FSC shell width of {e['case']})")
    return float(v[0].shape[0]) * float(v[1])


def preregister(a):
    from public_record import public_arguments
    import celeris.globalfit as gf
    L = load(a)
    test = [e["case"] for e in L["entries"] if e["split"] == "test"]
    rec = dict(script="scripts/globalfit_eval.py", command="preregister", date=time.strftime("%Y-%m-%d %H:%M"),
               arguments=public_arguments(a), rule=RULE, test_cases=test,
               control_cases=[e["case"] for e in L["entries"] if e["split"] == "control"],
               dev_cases=[e["case"] for e in L["entries"] if e["split"] == "dev"],
               constants={k: getattr(gf, k) for k in ("LEVELS", "REACH_A", "VOLUME", "MAX_PER_RES", "PAD_A", "SINK_ITERS",
                                                       "SELF_ITERS", "STEPS", "STOP_A", "LINK_W", "RIGID_ITERS", "STARTS",
                                                       "PERTURB_DEG", "PERTURB_A", "MIN_GAIN")})
    json.dump(rec, open(a.record, "w"), indent=1, default=str)
    print(json.dumps(rec, indent=1, default=str))


def analyze(a):
    from public_record import public_arguments
    L = load(a)
    tags = [t for t in a.tags.split(",") if t]
    rows = []
    for e in L["entries"]:
        if a.split not in ("all", e["split"]):
            continue
        sj = json.load(open(f"{a.out}/starts/{e['case']}.json")) if os.path.exists(f"{a.out}/starts/{e['case']}.json") else {}
        r = dict(case=e["case"], split=e["split"], res=e["res"], placement=(sj.get("info") or {}).get("placement"),
                 published=e.get("published"))
        for t in tags + ["start"]:
            f = f"{a.out}/scores/{t}_{e['case']}.json"
            if os.path.exists(f):
                sc = json.load(open(f))
                r[t] = {k: sc.get(k) for k, _d in METRICS}
                for k in ("global_fit", "rigid", "morph"):
                    if sc.get(k) is not None:
                        r[t][k] = sc[k]
        base = r.get(tags[0], {})
        if base.get("map_model_masked_0.5_a"):
            r["fsc_noise_a"] = round(float(base["map_model_masked_0.5_a"]) ** 2 / _box_a(a, e), 3)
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
        fsc_worse = [r["case"] for r in pairs if r[t].get("map_model_masked_0.5_a") is not None and r[base].get("map_model_masked_0.5_a")
                     is not None and r[t]["map_model_masked_0.5_a"] - r[base]["map_model_masked_0.5_a"] > r.get("fsc_noise_a", 0) + 1e-9]
        rmsd_worse = [r["case"] for r in pairs if r[t].get("ca_rmsd") is not None and r[t]["ca_rmsd"] - r[base]["ca_rmsd"] > 1.0]
        comp["fsc_worse_beyond_noise"] = fsc_worse
        comp["ca_rmsd_worse_over_1a"] = rmsd_worse
        if t != "start":
            g = comp.get("ca_rmsd", {})
            p1 = bool(g and g["median_delta"] < 0 and g["ci95"][1] is not None and g["ci95"][1] < 0)
            comp["rule"] = dict(P1=p1, P2=not rmsd_worse, P3=not fsc_worse, success=bool(p1 and not rmsd_worse and not fsc_worse))
            if a.split == "control":
                ad = [abs(r[t]["ca_rmsd"] - r[base]["ca_rmsd"]) for r in pairs
                      if r[t].get("ca_rmsd") is not None and r[base].get("ca_rmsd") is not None]
                comp["ca_rmsd_median_abs_change"] = round(float(np.median(ad)), 4) if ad else None
                comp["rule"]["D1"] = bool(ad and np.median(ad) <= 0.05 and not fsc_worse)
            sec = comp.get("seconds")
            tb = [r[base]["seconds"] for r in pairs if r[base].get("seconds")]
            tt = [r[t]["seconds"] for r in pairs if r[t].get("seconds")]
            if tb and tt:
                comp["rule"]["D2"] = bool(np.median(tt) <= 1.5 * np.median(tb))
                comp["time_ratio_median"] = round(float(np.median(tt) / np.median(tb)), 2)
            del sec
        summary[f"{t} - {base}"] = comp
    for t in tags + ["start"]:
        med = {}
        for k, _d in METRICS:
            v = [r[t][k] for r in rows if t in r and r[t].get(k) is not None]
            if v:
                med[k] = round(float(np.median(v)), 4)
        summary[f"median {t}"] = med
    rec = dict(script="scripts/globalfit_eval.py", command="analyze", date=time.strftime("%Y-%m-%d"), arguments=public_arguments(a),
               rule=RULE, split=a.split, tags=tags, cases=rows, summary=summary)
    if a.record:
        json.dump(rec, open(a.record, "w"), indent=1)
    for k, v in summary.items():
        print(k, json.dumps(v))
    for r in rows:
        print(r["case"], r["res"], r.get("placement"), " | ".join(
            f"{t}: rmsd {r[t]['ca_rmsd']} sup {r[t]['ca_rmsd_sup']} dom {r[t]['ca_rmsd_domains']} fsc {r[t]['map_model_masked_0.5_a']} "
            f"cc {r[t]['cc_mask']} q {r[t]['q_mean']} t {r[t].get('seconds')}" for t in tags + ["start"] if t in r))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("starts", "run", "score", "preregister", "analyze"))
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--list", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--arm", default="default", choices=("default", "rigid", "global", "global_rigid", "stage"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--tags", default="")
    ap.add_argument("--split", default="test")
    ap.add_argument("--starts", type=int, default=0, help="global_fit starts (0: the job's default)")
    ap.add_argument("--set", default="", help="MOD.NAME=VALUE,... module constants of celeris for this process")
    ap.add_argument("--record", default="")
    ap.add_argument("--gpus", default="")
    ap.add_argument("--kw", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
