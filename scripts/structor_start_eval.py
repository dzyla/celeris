# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor on top of a start model (celeris/structor_start.py) against Model from sequence and Structor alone, on a
deposited map and model: one project per case, the deposited protein entities' FASTA as the sample, and the jobs

  mfs        ModelFromSequence (AlphaFold DB structures found by sequence, pLDDT >= 70 runs, PAE domains, placed and
             morphed; refine off: its model is the start below)
  mfs_ref    RefineModel of mfs's model (what ModelFromSequence's refine on queues): "Model from sequence alone"
  structor   Structor with the sample's sequences (defaults): "Structor alone"
  start      Structor with the start input = mfs (defaults): "Model from sequence + Structor completion"
  (ablations, --arms: start_notrim = start_trim 0; start_nofill = start_fill off; start_nohold = start_hold 0)
  afdb_fit   AlphaFold DB starts: each entity's AlphaFold DB model (the one ModelFromSequence downloaded into the
             project, whole chain, every residue) docked by Fit model into map (global search, the entity's copies,
             rigid, the map's hand as given); the fitted models of all entities written as one start file
  afdb_ref   RefineModel of that docked model ("AlphaFold DB model docked + refined")
  afdb_start Structor with start_file = that docked model

each scored against the deposited model (the truth):
  coverage     deposited C-alphas with a model C-alpha of the same entity position (any chain of the entity) within
               3 A (residue numbers = sequence positions; a model chain belongs to the entity it aligns to);
  register     model residues placed in a sequence whose C-alpha lies within 3 A of a deposited C-alpha: the share
               whose nearest deposited C-alpha is the same entity position;
  matched      deposited C-alphas with any model C-alpha within 3 A (sequence-blind), and the C-alpha RMSD of the
               model C-alphas within 3 A of a deposited one;
  FSC 0.5      map-model FSC 0.5 crossing (unmasked / masked) in the full map, modelval.report;
  clashscore, Ramachandran outliers (modelval.report, all-atom contacts), and the jobs' seconds (start: mfs + start).

    python scripts/structor_start_eval.py run --case case_ss01 --map M.map --half1 H1 --half2 H2 --truth T.cif \
        --fasta F.fasta --res 3.1 --sym C1 --work DIR [--gpus 0] [--arms mfs,mfs_ref,structor,start]
    python scripts/structor_start_eval.py score --case case_ss01 --work DIR --truth T.cif --fasta F.fasta --out R.json
    python scripts/structor_start_eval.py trim --work DIR --truth T.cif --fasta F.fasta --out T.json
                                              # calibration: mfs residues' backbone map / median vs their error
    python scripts/structor_start_eval.py trimsim --case C --work DIR --map M --truth T.cif --fasta F --out S.json
                                              # trimming on the deposited model with 20 runs of 8 residues moved
    python scripts/structor_start_eval.py swapsim ... --trim 0.4 --out W.json  # the same as a start model, combined
    python scripts/structor_start_eval.py table R1.json R2.json ...
    EVAL_CODE=OTHER_CHECKOUT python scripts/structor_start_eval.py plain --case C --map M --fasta F --res R --out P.json
                                              # Structor without a start model (structor.build, the GPU, defaults):
                                              # fingerprints of trace / built / refined to compare two checkouts

The record holds no paths (scripts/public_record.public_arguments): --case names the data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("EVAL_CODE"):                 # plain: another checkout's celeris (the baseline without the start model)
    sys.path.insert(0, os.environ["EVAL_CODE"])

from public_record import public_arguments  # noqa: E402

ARMS = dict(
    mfs=("ModelFromSequence", lambda ids: dict(map=ids["map"]), dict(refine=False)),
    mfs_ref=("RefineModel", lambda ids: dict(map=ids["map"], model_job=ids["mfs"]), {}),
    structor=("Structor", lambda ids: dict(map=ids["map"]), {}),
    start=("Structor", lambda ids: dict(map=ids["map"], start=ids["mfs"]), {}),
    start_notrim=("Structor", lambda ids: dict(map=ids["map"], start=ids["mfs"]), dict(start_trim=0.0)),
    start_nofill=("Structor", lambda ids: dict(map=ids["map"], start=ids["mfs"]), dict(start_fill=False)),
    start_nohold=("Structor", lambda ids: dict(map=ids["map"], start=ids["mfs"]), dict(start_hold=0.0)),
    afdb_ref=("RefineModel", lambda ids: dict(map=ids["map"]), lambda ids: dict(model=ids["afdb_start_file"])),
    afdb_start=("Structor", lambda ids: dict(map=ids["map"]), lambda ids: dict(start_file=ids["afdb_start_file"])),
)
START_ARMS = ("start", "start_notrim", "start_nofill", "start_nohold")


def afdb_fit(a, prj, ids) -> dict:
    """The afdb_fit arm: per protein entity with an AlphaFold DB model in the project (models/metadata/afdb, the files
    ModelFromSequence downloaded; matched to the entity by sequence identity), a FitModel job (global search, copies =
    the entity's, morph off, check_hand off); the fitted models' chains renamed A, B, ... and written as one file
    (afdb_start.cif in the work folder). Returns the ids' new entries."""
    import glob
    from celeris import modelval as mv
    from celeris import seqfind as sf
    from celeris import structor_trace as tr
    from celeris import fragments as fg
    from celeris.modelzone import cat_models
    comps = _comps(a.fasta)
    files = sorted(glob.glob(os.path.join(a.work, "project", "models", "metadata", "afdb", "AF-*-model_v*.cif")))
    out, fitted, secs = {}, [], 0.0
    for f in files:
        m = mv.read_model(f)
        s = "".join(r["letter"] for r in fg.residues(m))
        best = None
        for ci, c in enumerate(comps):
            al = sf.align(c["sequence"], s)
            same = sum(c["sequence"][int(q)] == s[int(t)] for q, t in zip(al["qi"], al["ti"]))
            if len(al["qi"]) and same >= 0.5 * len(al["qi"]) and (best is None or same > best[0]):
                best = (same, ci)
        if best is None:
            continue
        ci = best[1]
        key = f"afdb_fit_{ci}"
        if ids.get(f"{key}_status") != "finished":
            t0 = time.time()
            try:
                r = prj.run("FitModel", inputs=dict(map=ids["map"]), settings=dict(model=os.path.abspath(f), search="global",
                            copies=str(int(comps[ci].get("copies") or 1)), morph="off", check_hand=False), label=key,
                            log=False, timeout=a.timeout or None, gpus=a.gpus or None)
                _note(a.work, key, r.id)
                _note(a.work, f"{key}_status", "finished")
            except Exception as ex:                        # noqa: BLE001 - a failure is a result
                _note(a.work, f"{key}_status", f"failed: {type(ex).__name__}: {ex}"[:400])
            _note(a.work, f"{key}_wall", round(time.time() - t0, 1))
            ids = _ids(a.work)
        if ids.get(f"{key}_status") == "finished":
            j = prj.job(ids[key])
            fitted.append(mv.read_model(j.file("fitted.cif")))
            secs += float((j.summary or {}).get("seconds") or ids.get(f"{key}_wall") or 0.0)
    if not fitted:
        return dict(afdb_fit_status="failed: no AlphaFold DB model docked")
    parts, k = [], 0
    for m in fitted:
        ch = np.asarray(m.chain).astype(str)
        new = ch.astype(object).copy()
        for c in dict.fromkeys(ch.tolist()):
            new[ch == c] = tr.chain_label(k)
            k += 1
        m.chain = np.asarray(new).astype(str)
        parts.append(m)
    path = os.path.abspath(os.path.join(a.work, "afdb_start.cif"))
    mv.write_cif(path, cat_models(parts), name="AlphaFold DB models docked")
    return dict(afdb_fit_status="finished", afdb_start_file=path, afdb_fit_seconds=round(secs, 1))


def _ids_path(work):
    return os.path.join(work, "eval_jobs.json")


def _ids(work) -> dict:
    p = _ids_path(work)
    return json.load(open(p)) if os.path.exists(p) else {}


def _note(work, key, v):
    d = _ids(work)
    d[key] = v
    json.dump(d, open(_ids_path(work), "w"), indent=1)


def run(a):
    import celeris as cel
    from celeris import sample as sm
    os.makedirs(a.work, exist_ok=True)
    prj = cel.open(os.path.abspath(os.path.join(a.work, "project")), create=True)
    ids = _ids(a.work)
    if "map" not in ids:
        j = prj.run("ImportMap", settings=dict(path=os.path.abspath(a.map), half1=os.path.abspath(a.half1) if a.half1 else "",
                                                half2=os.path.abspath(a.half2) if a.half2 else "", sym=a.sym,
                                                resolution_a=float(a.res), link=True), label="map", log=False)
        _note(a.work, "map", j.id)
        sm.add_fasta(prj.store, open(a.fasta).read(), replace=True)
        ids = _ids(a.work)
    for arm in a.arms.split(","):
        if arm == "afdb_fit":
            if ids.get("afdb_fit_status") != "finished" or arm in a.rerun.split(","):
                for k, v in afdb_fit(a, prj, ids).items():
                    _note(a.work, k, v)
            ids = _ids(a.work)
            print(arm, ids.get("afdb_fit_status"), ids.get("afdb_fit_seconds"), flush=True)
            continue
        if arm in ids and (ids.get(f"{arm}_status") == "finished") and arm not in a.rerun.split(","):
            continue
        jt, inputs, sett = ARMS[arm]
        if arm.startswith("afdb_") and ids.get("afdb_fit_status") != "finished":
            _note(a.work, f"{arm}_status", "no AlphaFold DB start (afdb_fit not finished)")
            continue
        t0 = time.time()
        try:
            r = prj.run(jt, inputs=inputs(ids), settings=dict(sett(ids) if callable(sett) else sett), label=arm, log=False,
                        timeout=a.timeout or None,
                        gpus=a.gpus or None)
            _note(a.work, arm, r.id)
            _note(a.work, f"{arm}_status", "finished")
        except Exception as ex:                           # noqa: BLE001 - a failure is a result
            last = prj.jobs()
            jid = int(last["id"].max()) if len(last) else None
            _note(a.work, arm, jid)
            _note(a.work, f"{arm}_status", f"failed: {type(ex).__name__}: {ex}"[:400])
        _note(a.work, f"{arm}_wall", round(time.time() - t0, 1))
        ids = _ids(a.work)
        print(arm, ids.get(f"{arm}_status"), ids.get(f"{arm}_wall"), flush=True)


# ------------------------------------------------------------------------------------------------- scoring
def _comps(fasta):
    from celeris import sample as sm
    return [c for c in sm.components_from_fasta(open(fasta).read()) if c.get("kind", "protein") == "protein"]


def deposited(dep, comps) -> list:
    """[(component, chain, position (1-based), CA xyz)] of the deposited model's protein chains aligned to entities."""
    from celeris import fragments as fg
    from celeris import sample as sm
    from celeris import seqfind as sf
    out = []
    res = fg.residues(dep)
    by = {}
    for r in res:
        by.setdefault(r["chain"], []).append(r)
    for ci, c in enumerate(comps):
        for ch in sm.chain_list(c.get("chains", "")):
            rr = by.get(ch) or []
            if len(rr) < 5:
                continue
            al = sf.align(c["sequence"], "".join(r["letter"] for r in rr))
            for q, t in zip(al["qi"], al["ti"]):
                out.append((ci, ch, int(q) + 1, np.asarray(dep.xyz[rr[int(t)]["ca"]], np.float64)))
    return out


def chain_comps(model, comps, offsets: dict | None = None) -> dict:
    """{model chain: component} by the best identity of its residues' sequence (>= 0.5 of the aligned pairs).
    offsets (a dict, filled): per chain the numbering offset (residue number - sequence position, the most common over
    the aligned pairs; 0 for a chain numbered by its sequence positions, as Celeris numbers its models) - a model
    numbered otherwise (an AlphaFold DB model's UniProt numbers for a shorter construct) is read at number - offset."""
    from collections import Counter
    from celeris import fragments as fg
    from celeris import seqfind as sf
    by, nums = {}, {}
    for r in fg.residues(model):
        by.setdefault(r["chain"], []).append(r["letter"])
        nums.setdefault(r["chain"], []).append(int(r["num"]))
    out = {}
    for ch, letters in by.items():
        s = "".join(letters)
        best = None
        for ci, c in enumerate(comps):
            al = sf.align(c["sequence"], s)
            n = len(al["qi"])
            same = sum(c["sequence"][int(q)] == s[int(t)] for q, t in zip(al["qi"], al["ti"]))
            if n and same >= 0.5 * n and (best is None or same > best[0]):
                best = (same, ci, al)
        if best is not None:
            out[ch] = best[1]
            if offsets is not None:
                al = best[2]
                cnt = Counter(nums[ch][int(t)] - (int(q) + 1) for q, t in zip(al["qi"], al["ti"]))
                o, k = cnt.most_common(1)[0]
                offsets[ch] = o if k > cnt.get(0, 0) else 0
    return out


def score(model, dep_rows, comps, renumber: bool = False) -> dict:
    """Coverage, register, in density and rmsd against the deposited rows. Residue numbers are the sequence positions
    (as Celeris numbers its models); renumber (the AlphaFold DB arms, whose start chains keep the AlphaFold DB model's
    UniProt numbers): each chain read at number - its numbering offset (chain_comps)."""
    from scipy.spatial import cKDTree
    from celeris import fragments as fg
    res = fg.residues(model)
    off = {}
    cc = chain_comps(model, comps, off if renumber else None)
    for r in res:                                           # (numbers as sequence positions: chain_comps' offsets)
        r["num"] = int(r["num"]) - off.get(r["chain"], 0)
    X = np.array([model.xyz[r["ca"]] for r in res], np.float64).reshape(-1, 3)
    D = np.array([d[3] for d in dep_rows]).reshape(-1, 3)
    key = [(d[0], d[2]) for d in dep_rows]
    out = dict(built=len(res), deposited=len(dep_rows))
    if not len(res) or not len(D):
        return dict(out, coverage=0.0, register=None, matched=0.0, rmsd=None, placed=0)
    mk = {}
    for k, r in enumerate(res):
        ci = cc.get(r["chain"])
        if ci is not None:
            mk.setdefault((ci, int(r["num"])), []).append(k)
    hit = 0
    for d in dep_rows:
        ks = mk.get((d[0], d[2]))
        if ks and np.min(np.linalg.norm(X[ks] - d[3], axis=1)) <= 3.0:
            hit += 1
    td = cKDTree(D)
    dist, nn = td.query(X)
    near = dist <= 3.0
    placed = np.array([cc.get(r["chain"]) is not None for r in res])
    ok = [key[nn[k]] == (cc[res[k]["chain"]], int(res[k]["num"])) for k in np.flatnonzero(near & placed)]
    tm = cKDTree(X)
    dd, _ = tm.query(D)
    return dict(out, placed=int(placed.sum()), coverage=round(hit / len(dep_rows), 4),
                register=round(float(np.mean(ok)), 4) if ok else None, register_n=len(ok),
                matched=round(float((dd <= 3.0).mean()), 4),
                rmsd=round(float(np.sqrt(np.mean(dist[near] ** 2))), 3) if near.any() else None)


def score_cmd(a):
    import celeris as cel
    from celeris import modelval as mv
    from celeris.maputil import read_mrc
    prj = cel.open(os.path.abspath(os.path.join(a.work, "project")))
    ids = _ids(a.work)
    comps = _comps(a.fasta)
    dep = mv.read_model(a.truth)
    dep = mv.subset(dep, ~np.isin(np.char.upper(np.char.strip(dep.element.astype(str))), ("H", "D")))
    dep = mv.one_conformer(dep)
    rows = deposited(dep, comps)
    vol, apix = read_mrc(a.map)
    from celeris.maputil import mrc_origin
    origin = mrc_origin(a.map, apix)
    out = dict(case=a.case, arguments=public_arguments(a, case=a.case), arms={})
    for arm in ARMS:
        if arm not in ids:
            continue
        st = ids.get(f"{arm}_status")
        row = dict(status=st, wall_s=ids.get(f"{arm}_wall"))
        if st != "finished":
            out["arms"][arm] = row
            continue
        j = prj.job(ids[arm])
        S = j.summary or {}
        row["seconds"] = S.get("seconds")
        if S.get("hand_flipped"):
            row["note"] = "built in the mirrored map: not scored"
            out["arms"][arm] = row
            continue
        m = mv.read_model(j.file("fitted.cif"))
        m = mv.subset(m, ~np.isin(np.char.upper(np.char.strip(m.element.astype(str))), ("H", "D")))
        row.update(score(m, rows, comps, renumber=arm.startswith("afdb_")))
        t0 = time.time()
        rep = mv.report(np.asarray(vol, np.float32), m, apix, origin, res_a=float(a.res), q=False, geometry=True,
                        log=lambda *x, **k: None)["summary"]
        row.update({k: rep.get(k) for k in ("map_model_0.5_a", "map_model_masked_0.5_a", "cc_mask", "clashscore",
                                             "rama_outliers_pct", "rama_favored_pct", "rotamer_outliers_pct")})
        row["report_s"] = round(time.time() - t0, 1)
        if arm.startswith("start") or arm == "afdb_start":
            row["start"] = {k: v for k, v in (S.get("start") or {}).items() if k in (
                "residues", "kept", "trimmed", "trimmed_short", "residues_kept", "traced", "taken", "into_start_chains",
                "new_chains", "held", "zone", "reach", "swapped", "filled", "junctions", "renumbered", "seconds")}
            fi = (S.get("start") or {}).get("fill") or {}
            row["start"]["fill"] = {k: fi.get(k) for k in ("parts", "built", "left", "seconds")}
        out["arms"][arm] = row
        print(arm, json.dumps({k: row.get(k) for k in ("coverage", "register", "matched", "rmsd", "map_model_0.5_a",
                                                       "clashscore", "rama_outliers_pct", "seconds")}), flush=True)
    for arm in ("afdb_ref", "afdb_start"):
        if arm in out["arms"] and ids.get("afdb_fit_seconds") is not None:
            out["arms"][arm]["seconds_with_fit"] = round((out["arms"][arm].get("seconds") or 0)
                                                         + float(ids["afdb_fit_seconds"]), 1)
            out["arms"][arm]["fit_seconds"] = ids["afdb_fit_seconds"]
    for arm in START_ARMS:
        if arm in out["arms"] and "mfs" in out["arms"]:
            out["arms"][arm]["seconds_with_mfs"] = round((out["arms"][arm].get("seconds") or 0)
                                                         + (out["arms"]["mfs"].get("seconds") or 0), 1)
    if "mfs_ref" in out["arms"] and "mfs" in out["arms"]:
        out["arms"]["mfs_ref"]["seconds_with_mfs"] = round((out["arms"]["mfs_ref"].get("seconds") or 0)
                                                           + (out["arms"]["mfs"].get("seconds") or 0), 1)
    json.dump(out, open(a.out, "w"), indent=1, default=str)


def trim_cmd(a):
    """The mfs model's residues: backbone map / the model's median (structor_start.backbone_scores, three-residue mean)
    against their C-alpha's distance to the same entity position in the deposited model (any chain): how well each
    threshold separates residues > 3 A off from the others."""
    import celeris as cel
    from celeris import modelval as mv
    from celeris import structor_start as ss
    from celeris.maputil import mrc_origin, read_mrc
    prj = cel.open(os.path.abspath(os.path.join(a.work, "project")))
    ids = _ids(a.work)
    comps = _comps(a.fasta)
    dep = mv.one_conformer(mv.read_model(a.truth))
    rows = deposited(dep, comps)
    pos = {}
    for ci, ch, p, x in rows:
        pos.setdefault((ci, p), []).append(x)
    vol, apix = read_mrc(a.map)
    origin = mrc_origin(a.map, apix)
    m = ss.prepare(mv.read_model(prj.job(ids["mfs"]).file("fitted.cif")), origin)
    R = ss.residue_table(m)
    sc = ss.backbone_scores(m, vol, apix, R)
    sm_ = sc.copy()
    for p in ss._pieces(R):
        v = sc[p]
        for k in range(len(p)):
            sm_[p[k]] = np.nanmean(v[max(0, k - 1):k + 2])
    med = float(np.nanmedian(sc[R["aa"]]))
    cc = chain_comps(m, comps)
    err = []
    for r in np.flatnonzero(R["aa"]):
        ci = cc.get(str(R["chain"][r]))
        xs = pos.get((ci, R["num"][r])) if ci is not None else None
        e = float(min(np.linalg.norm(np.asarray(xs) - (R["CA"][r] + origin), axis=1))) if xs else np.nan
        err.append((float(sm_[r] / med), e))
    E = np.array(err)
    ok = np.isfinite(E[:, 1])
    bad = E[ok, 1] > 3.0
    rat = E[ok, 0]
    tab = []
    for t in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        drop = rat < t
        tab.append(dict(trim=t, dropped=int(drop.sum()), bad_dropped=int((drop & bad).sum()), bad=int(bad.sum()),
                        good_dropped=int((drop & ~bad).sum()), good=int((~bad).sum())))
    out = dict(case=a.case, arguments=public_arguments(a, case=a.case), residues=int(len(E)),
               not_in_deposited=int((~ok).sum()), table=tab)
    json.dump(out, open(a.out, "w"), indent=1)
    for t in tab:
        print(t)


def plain(a):
    """structor.build without a start model on the map (hand as given, the sample = the FASTA's protein entities):
    fingerprints of the trace, the built model, the rows, the stats and the refined model, for two checkouts."""
    import hashlib
    from celeris import gpu
    from celeris import structor as so
    from celeris.maputil import read_mrc
    print("celeris from", os.path.dirname(so.__file__), flush=True)
    vol, apix = read_mrc(a.map)
    seqs = {c["name"] or f"e{k}": c["sequence"] for k, c in enumerate(_comps(a.fasta))}

    def h(m, dec):
        x = np.round(np.asarray(m.xyz, np.float64), dec) + 0.0
        k = "|".join(np.asarray(m.chain).astype(str)) + "#" + "|".join(np.asarray(m.resseq).astype(str)) + "#" + \
            "|".join(np.asarray(m.resname).astype(str)) + "#" + "|".join(np.asarray(m.name).astype(str))
        return hashlib.sha1(x.tobytes() + k.encode()).hexdigest()[:16]
    t0 = time.time()
    r = so.build(np.asarray(vol, np.float32), apix, float(a.res), seqs, dev=gpu.default(), log=lambda *x, **k: None)
    st = {k: v for k, v in r["stats"].items() if k != "seconds"}
    out = dict(case=a.case, arguments=public_arguments(a, case=a.case), trace=h(r["trace"], 4), built=h(r["built"], 4),
               refined_3=h(r["refined"], 3), refined_atoms=len(r["refined"]), stats=st,
               rows=hashlib.sha1(json.dumps(r["rows"], sort_keys=True, default=str).encode()).hexdigest()[:16],
               refined_xyz_sum=np.asarray(r["refined"].xyz, np.float64).sum(0).round(3).tolist(),
               seconds=round(time.time() - t0, 1))
    for k in ("trace", "built", "refined"):
        np.save(a.out.replace(".json", f"_{k}.npy"), np.asarray(r[k].xyz, np.float64))
    json.dump(r["rows"], open(a.out.replace(".json", "_rows.json"), "w"), default=str)
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "arguments"}, default=str))


def trimsim(a):
    """Trimming on the deposited model with misfit segments made: 20 random runs of 8 residues each moved 2, 4 or 6 A
    (one direction per run, seed 0); per threshold the share of moved residues dropped and of the others dropped."""
    from celeris import modelval as mv
    from celeris import structor_start as ss
    from celeris.maputil import mrc_origin, read_mrc
    vol, apix = read_mrc(a.map)
    origin = mrc_origin(a.map, apix)
    m = ss.prepare(mv.read_model(a.truth), origin)
    R = ss.residue_table(m)
    rng = np.random.default_rng(0)
    pieces = [p for p in ss._pieces(R) if len(p) >= 24]
    out = dict(case=a.case, arguments=public_arguments(a, case=a.case), runs=20, run_length=8, table=[])
    for shift in (2.0, 4.0, 6.0):
        x = np.asarray(m.xyz, np.float64).copy()
        moved = np.zeros(len(R["aa"]), bool)
        for _ in range(20):
            p = pieces[rng.integers(len(pieces))]
            k = int(rng.integers(8, len(p) - 16))
            d = rng.normal(size=3)
            d *= shift / np.linalg.norm(d)
            for r in p[k:k + 8]:
                x[R["starts"][r]:R["ends"][r]] += d
                moved[r] = True
        from dataclasses import replace
        mm = replace(m, xyz=x)
        R2 = ss.residue_table(mm)                         # (the moved coordinates; links as in the deposited model)
        sc = ss._smoothed(R, ss.backbone_scores(mm, vol, apix, R2))
        med = float(np.nanmedian(sc[R["aa"]]))
        for t in (0.2, 0.3, 0.4, 0.5, 0.6):
            drop = (sc < t * med) & R["aa"]
            out["table"].append(dict(shift_a=shift, trim=t, moved=int(moved.sum()),
                                     moved_dropped=round(float(drop[moved].mean()), 3),
                                     others_dropped=round(float(drop[~moved & R["aa"]].mean()), 4)))
    json.dump(out, open(a.out, "w"), indent=1)
    for row in out["table"]:
        print(row)


def swapsim(a):
    """Trimming and the combination together: the deposited model with 20 runs of 8 residues moved 2, 4 or 6 A (seed 0)
    as the start model, trimmed at --trim and combined (Start.combine) with the case's Structor-alone job's built model:
    moved residues trimmed, replaced (SWAP) and given way in the end (not in the start model after the combination:
    trimmed and not put back, or replaced); the same for the other residues."""
    import csv
    import glob
    from dataclasses import replace
    import celeris as cel
    from celeris import modelval as mv
    from celeris import structor_start as ss
    from celeris.maputil import mrc_origin, read_mrc
    prj = cel.open(os.path.abspath(os.path.join(a.work, "project")))
    ids = _ids(a.work)
    comps = _comps(a.fasta)
    vol, apix = read_mrc(a.map)
    origin = mrc_origin(a.map, apix)
    J = prj.job(ids["structor"])
    B = ss.prepare(mv.read_model(glob.glob(os.path.join(J.path, "models", "*structor_built.cif"))[0]), origin)
    rows = [dict(r, number=int(r["number"])) for r in
            csv.DictReader(open(glob.glob(os.path.join(J.path, "data", "*structor_residues.csv"))[0]))]
    seqs = {c["name"]: c["sequence"] for c in comps}
    m = ss.prepare(mv.read_model(a.truth), origin)
    R = ss.residue_table(m)
    rng = np.random.default_rng(0)
    pieces = [p for p in ss._pieces(R) if len(p) >= 24]
    out = dict(case=a.case, arguments=public_arguments(a, case=a.case), table=[])
    for shift in (2.0, 4.0, 6.0):
        x = np.asarray(m.xyz, np.float64).copy()
        moved = set()
        for _ in range(20):
            p = pieces[rng.integers(len(pieces))]
            k = int(rng.integers(8, len(p) - 16))
            d = rng.normal(size=3)
            d *= shift / np.linalg.norm(d)
            for r in p[k:k + 8]:
                x[R["starts"][r]:R["ends"][r]] += d
                moved.add((str(R["chain"][r]), R["num"][r]))
        mm = replace(m, xyz=x)
        kept, info = ss.trim(mm, vol, apix, float(a.trim))
        S = ss.Start(kept, seqs, {c["name"]: c["copies"] for c in comps}, info=info,
                     trimmed=mv.subset(mm, ~ss.start_mask(mm, kept)))
        before = {(str(c), int(n)) for c, n in zip(S.R["chain"], S.R["num"]) if n is not None}
        trimmed = {(k.split(":")[0], int(k.split(":")[1])) for k in info["dropped"]}
        _, _, ci = S.combine(B, rows, vol, apix)
        final = {(str(c), int(n)) for c, n in zip(S.R["chain"], S.R["num"]) if n is not None}
        swapped = before - final
        others = {(str(c), n) for c, n in zip(R["chain"], R["num"]) if n is not None} - moved
        rec = dict(shift_a=shift, trim=float(a.trim), moved=len(moved), moved_trimmed=len(moved & trimmed),
                   moved_swapped=len(moved & swapped), moved_given_way=len(moved - final), others=len(others),
                   others_trimmed=len(others & trimmed), others_swapped=len(others & swapped),
                   others_given_way=len(others - final), restored=ci["restored"])
        out["table"].append(rec)
        print(rec, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


def table(a):
    rs = [json.load(open(p)) for p in a.results]
    cols = ("coverage", "register", "matched", "rmsd", "map_model_0.5_a", "map_model_masked_0.5_a", "clashscore",
            "rama_outliers_pct", "seconds")
    print("| case | arm | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 2) + "|")
    for r in rs:
        for arm, x in r["arms"].items():
            sec = x.get("seconds_with_mfs", x.get("seconds_with_fit", x.get("seconds")))
            vals = [x.get(c) if c != "seconds" else sec for c in cols]
            print(f"| {r['case']} | {arm} | " + " | ".join("-" if v is None else str(v) for v in vals) + " |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "score", "trim", "plain", "trimsim", "swapsim"):
        p = sub.add_parser(name)
        p.add_argument("--case", required=True)
        p.add_argument("--work", required=True)
        p.add_argument("--map", required=True)
        p.add_argument("--truth", default="")
        p.add_argument("--fasta", required=True)
        p.add_argument("--res", type=float, default=0.0)
        if name == "run":
            p.add_argument("--half1", default="")
            p.add_argument("--half2", default="")
            p.add_argument("--sym", default="C1")
            p.add_argument("--arms", default="mfs,mfs_ref,structor,start")
            p.add_argument("--gpus", default="")
            p.add_argument("--timeout", type=float, default=0.0)
            p.add_argument("--rerun", default="", help="arms run again although finished (comma-separated)")
        else:
            p.add_argument("--out", required=True)
        if name == "swapsim":
            p.add_argument("--trim", type=float, default=0.4)
    t = sub.add_parser("table")
    t.add_argument("results", nargs="+")
    a = ap.parse_args()
    dict(run=run, score=score_cmd, trim=trim_cmd, table=table, plain=plain, trimsim=trimsim, swapsim=swapsim)[a.cmd](a)


if __name__ == "__main__":
    main()
