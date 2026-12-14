# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Trimming residues the map does not support, scored against what depositors left out (protocol and results:
records/benchmarks/residue-trim.md).

    python scripts/residue_trim_benchmark.py select   --list L.json --data DATA --used-ids IDS.txt   # draw + starts (network)
    python scripts/residue_trim_benchmark.py fetch    --list L.json --data DATA                     # the EMDB maps
    python scripts/residue_trim_benchmark.py refine   --list L.json --data DATA --out OUT ID ...    # arm R: RefineModel jobs
    python scripts/residue_trim_benchmark.py features --list L.json --data DATA --out OUT ID ...    # per-residue features (GPU)
    python scripts/residue_trim_benchmark.py develop  --list L.json --out OUT --record DEV.json      # the grid on the dev split
    python scripts/residue_trim_benchmark.py trimstart --list L.json --data DATA --out OUT --rule R.json ID ...
    python scripts/residue_trim_benchmark.py refine   --arm before ...                              # RefineModel on trimmed starts
    python scripts/residue_trim_benchmark.py metrics  --list L.json --data DATA --out OUT --rule R.json ID ...   # map-model numbers
    python scripts/residue_trim_benchmark.py score    --list L.json --out OUT --rule R.json --split heldout --record REC.json

The start of each entry: for every protein chain with one UniProt accession and an AlphaFold DB model, the model put on
the chain's construct sequence (the entity sequence of the deposited mmCIF, fragments.to_query: numbered by sequence
position, mismatches mutated), residues with pLDDT >= START_PLDDT kept, superposed on the deposited C-alphas
(pLDDT >= FIT_PLDDT pairs, refitted on pairs within FIT_CUT A), B from pLDDT (fragments.plddt_to_b, as ModelFromSequence
writes it). Each start residue is labelled by the deposited model: modelled (observed in pdbx_poly_seq_scheme), or
omitted - terminal (before the first / after the last modelled residue of the chain) or internal.
Jobs run in one project per entry (OUT/projects/<id>) through the project queue (api.Project.run), each in its own
process.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import model_benchmark as mb  # noqa: E402
import modelrefine_benchmark as bm  # noqa: E402
import modelrefine_heldout as hm  # noqa: E402

SEED = 2026112201
RELEASED = ("2026-01-01", "2026-04-30")
ATOMS = (2000, 30000)
BINS = (("fine", 2.0, 3.0, False), ("mid", 3.0, 3.6, False), ("coarse", 3.6, 4.5, True))   # lower included
N_DEV, N_HELD = 4, 6                       # per bin, in draw order: the first N_DEV qualifying -> dev, the next N_HELD -> held-out
SCAN_MAX = 250                             # candidates looked at per bin before its slots are left empty
AF_ID_MIN, AF_PLDDT_MEAN_MIN, AF_COVER_MIN, CHAIN_COVER_MIN = 0.95, 75.0, 0.90, 0.80
START_PLDDT, FIT_PLDDT, FIT_CUT, FIT_MIN_PAIRS = 50.0, 70.0, 3.0, 20
OMIT_MIN, GAP_MIN = 10, 4
SELF_FILES = ("residue-trim-2026-11", "residue_trim_benchmark.py")
EXTRA_RELATION_FILES = ("records/data/model-benchmark-list.json",)
UA = {"User-Agent": "Mozilla/5.0 (compatible; structure-benchmark/1.0)"}
TIMEOUT_S = 4 * 3600

# the development grid (protocol): every combination below
GRID = dict(
    q_rel=(0.2, 0.3, 0.4, 0.5, 0.6),
    dens_rel=(0.1, 0.2, 0.3, 0.4, 0.5),
    window=(1, 3, 5),
    min_run=(1, 3, 5),
    ss_guard=(False, True),
    plddt_max=(0.0, 70.0, 90.0),
)
DEV_DSR_SHARE, DEV_DSR_ENTRY = 0.05, 0.02            # selection: pooled share of removals the deposited model has; per entry
PASS_DSR_SHARE, PASS_DSR_ENTRY, PASS_ENTRY_FRAC = 0.10, 0.02, 0.90
PASS_RECALL_LOOPS, PASS_RECALL_TERMINI = 0.50, 0.50


# ------------------------------------------------------------------------------------------------- network
def _get(url, timeout=120, tries=4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as ex:
            if ex.code in (400, 404):
                raise
            if k == tries - 1:
                raise
        except Exception:                               # noqa: BLE001
            if k == tries - 1:
                raise
        time.sleep(5 * (k + 1))
    return b""


def _save(url, path) -> str:
    if os.path.exists(path) and os.path.getsize(path):
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = _get(url)
    if url.endswith(".gz"):
        import gzip
        data = gzip.decompress(data)
    tmp = path + ".part"
    open(tmp, "wb").write(data)
    os.replace(tmp, path)
    return path


def af_model(acc: str, data: str):
    """AlphaFold DB's model of a UniProt accession (F1) as data/AF_<acc>.pdb, or None (reason in AF_<acc>.pdb.none)."""
    p = f"{data}/AF_{acc}.pdb"
    if os.path.exists(p):
        return p
    if os.path.exists(p + ".none"):
        return None
    try:
        info = json.loads(_get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=60))
        f1 = [x for x in info if str(x.get("entryId", "")).endswith("-F1")] or info
        _save(f1[0]["pdbUrl"], p)
        with open(p + ".json", "w") as f:
            json.dump({k: f1[0].get(k) for k in ("entryId", "latestVersion", "modelCreatedDate", "uniprotStart",
                                                  "uniprotEnd", "pdbUrl", "globalMetricValue")}, f)
        return p
    except Exception as ex:                             # noqa: BLE001
        open(p + ".none", "w").write(repr(ex))
        return None


# ------------------------------------------------------------------------------------------------- used before
def repo_ids() -> tuple:
    """model_benchmark.repo_ids with this benchmark's own files left out (its list names its picks)."""
    pdb, emd = set(), set()
    for top in mb.SCAN:
        for dp, _dn, fn in os.walk(os.path.join(ROOT, top)):
            if "__pycache__" in dp or "/node_modules" in dp:
                continue
            for f in fn:
                if not f.endswith((".md", ".json", ".csv", ".txt", ".py", ".tex", ".js", ".html", ".yaml")):
                    continue
                if any(s in f for s in SELF_FILES):
                    continue
                try:
                    t = open(os.path.join(dp, f), errors="replace").read().lower()
                except OSError:
                    continue
                pdb |= set(mb.ID_RE.findall(t))
                for a_, b_ in mb.EMD_RE.findall(t):
                    emd.add(int(a_ or b_))
    return pdb, emd


def relation_ids() -> set:
    out = mb.relation_ids()
    for f in EXTRA_RELATION_FILES:
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            out |= {x for x in mb.ID_RE.findall(open(p, errors="replace").read().lower()) if re.search(r"[a-z]", x)}
    return out


def related_strict(k, others) -> str | None:
    """Within this draw: one deposition group / citation, or any shared UniProt accession / 95 % cluster."""
    for pid, o in others.items():
        if k["ids"] & o["ids"]:
            return f"this draw: same deposition group or citation as {pid.upper()}"
        if k["clusters"] & o["clusters"]:
            return f"this draw: same protein (UniProt or 95 % cluster) as {pid.upper()}"
    return None


# ------------------------------------------------------------------------------------------------- starts
def scheme(cif_text: str) -> dict:
    """Per protein chain (auth id) of pdbx_poly_seq_scheme: sequence (one letter per position), observed (bool per
    position), the auth residue key (number + insertion code) of each observed position, entity."""
    from celeris import modelgeom as mg
    rows = mb.cif_loop(cif_text, "pdbx_poly_seq_scheme")
    out = {}
    for r in rows:
        ch = r.get("pdb_strand_id")
        try:
            sid = int(r.get("seq_id"))
        except (TypeError, ValueError):
            continue
        d = out.setdefault(ch, dict(entity=r.get("entity_id"), pos={}))
        if sid in d["pos"]:
            continue                                       # microheterogeneity: the first
        mon = r.get("mon_id", "")
        one = mg.ONE.get(mg.AA_EXTRA.get(mon, mon), "X")
        obs = r.get("auth_seq_num") not in ("?", ".", None) and r.get("pdb_mon_id") not in ("?", ".", None)
        ins = r.get("pdb_ins_code") or ""
        ins = "" if ins in ("?", ".") else ins
        d["pos"][sid] = (one, obs, (r.get("pdb_seq_num") or "") + ins if obs else None, mon)
    res = {}
    for ch, d in out.items():
        ks = sorted(d["pos"])
        if not ks or ks[0] != 1 or ks[-1] != len(ks):
            continue                                       # (positions 1..L expected)
        res[ch] = dict(entity=d["entity"], seq="".join(d["pos"][k][0] for k in ks),
                       observed=np.array([d["pos"][k][1] for k in ks]), auth=[d["pos"][k][2] for k in ks],
                       mon=[d["pos"][k][3] for k in ks])
    return res


def build_start(pid: str, e: dict, data: str) -> tuple:
    """(start Model or None, info): the protocol's start of an entry and its per-residue labels; None with the reason."""
    from celeris import fragments as fg
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    from celeris.modelfit import _concat
    cif = _save(f"https://files.rcsb.org/download/{pid}.cif", f"{data}/{pid}.cif")
    text = open(cif, errors="replace").read()
    S = scheme(text)
    dep = hm.first_conformer(mv.read_cif(cif))
    dep = mv.subset(dep, ~np.isin(dep.element.astype(str), ("H", "D")))
    rd = mg.residues(dep)
    ca = mg._atoms(dep, rd, ("CA",))["CA"]
    ca_of = {(str(c), str(n)): dep.xyz[ca[i]] for i, (c, n) in enumerate(zip(rd["chain"], rd["num"])) if ca[i] >= 0}
    cu = hm.chain_uniprot(e)
    prot_obs = {ch: int(S[ch]["observed"].sum()) for ch in cu if ch in S}
    n_obs = sum(prot_obs.values())
    if not n_obs:
        return None, dict(why="no protein chain in pdbx_poly_seq_scheme")
    parts, chains, lab = [], {}, dict(chain=[], pos=[], plddt=[], label=[])
    for ch in sorted(prot_obs):
        accs = cu[ch]
        if len(accs) != 1:
            chains[ch] = f"{len(accs)} UniProt accessions"
            continue
        afp = af_model(accs[0], data)
        if afp is None:
            chains[ch] = "no AlphaFold DB model"
            continue
        af = mv.read_model(afp)
        af = mv.subset(af, ~np.isin(af.element.astype(str), ("H", "D")))
        sq = S[ch]["seq"]
        try:
            qm, info = fg.to_query(af, sq)
        except ValueError as ex:
            chains[ch] = f"AlphaFold DB model does not align: {ex}"
            continue
        pos, pl = np.asarray(info["positions"], int), np.asarray(info["plddt"], float)
        obs = S[ch]["observed"]
        obs_pos = set(np.flatnonzero(obs) + 1)
        cover = len(obs_pos & set(pos.tolist())) / max(1, len(obs_pos))
        if info["identity"] < AF_ID_MIN or cover < AF_COVER_MIN or pl.mean() < AF_PLDDT_MEAN_MIN:
            chains[ch] = dict(why="identity / cover / pLDDT", identity=round(info["identity"], 3), cover=round(cover, 3),
                              plddt_mean=round(float(pl.mean()), 1))
            continue
        qr = mg.residues(qm)
        qca = mg._atoms(qm, qr, ("CA",))["CA"]
        num_q = mg.resnum_int(qr["num"])
        P, Q = [], []
        for i, p_ in enumerate(num_q):
            if qca[i] < 0 or not obs[p_ - 1] or pl[i] < FIT_PLDDT:
                continue
            x = ca_of.get((ch, S[ch]["auth"][p_ - 1]))
            if x is not None:
                P.append(qm.xyz[qca[i]])
                Q.append(x)
        if len(P) < FIT_MIN_PAIRS:
            chains[ch] = f"{len(P)} C-alpha pairs to superpose"
            continue
        P, Q = np.asarray(P, float), np.asarray(Q, float)
        use = np.ones(len(P), bool)
        for _ in range(10):
            R, t = hm._kabsch(P[use], Q[use])
            d = np.linalg.norm(P @ R.T + t - Q, axis=1)
            nu = d < FIT_CUT
            if nu.sum() < FIT_MIN_PAIRS or (nu == use).all():
                break
            use = nu
        R, t = hm._kabsch(P[use], Q[use])
        d = np.linalg.norm(P @ R.T + t - Q, axis=1)
        keep_res = np.flatnonzero(pl >= START_PLDDT)
        idx = np.concatenate([np.arange(qr["start"][i], qr["end"][i]) for i in keep_res])
        part = mv.subset(qm, idx)
        part.xyz = qm.xyz[idx].astype(np.float64) @ R.T + t
        part.chain = np.array([ch] * len(idx))
        part.b = np.repeat(fg.plddt_to_b(pl[keep_res]), qr["end"][keep_res] - qr["start"][keep_res]).astype(np.float32)
        part.occ = np.ones(len(idx), np.float32)
        part.het = np.zeros(len(idx), bool)
        parts.append(part)
        first, last = (min(obs_pos), max(obs_pos)) if obs_pos else (0, 0)
        for i in keep_res:
            p_ = int(num_q[i])
            lab["chain"].append(ch)
            lab["pos"].append(p_)
            lab["plddt"].append(round(float(pl[i]), 2))
            lab["label"].append("modelled" if obs[p_ - 1] else ("terminal" if p_ < first or p_ > last else "internal"))
        chains[ch] = dict(acc=accs[0], identity=round(info["identity"], 3), cover=round(cover, 3),
                          plddt_mean=round(float(pl.mean()), 1), fit_pairs=int(use.sum()), pairs=len(P),
                          fit_ca_rmsd=round(float(np.sqrt((d[use] ** 2).mean())), 2), all_ca_rmsd=round(float(np.sqrt((d ** 2).mean())), 2),
                          kept=int(len(keep_res)), below_start_plddt=int(len(pl) - len(keep_res)))
    scored_obs = sum(prot_obs[c] for c, v in chains.items() if isinstance(v, dict))
    info = dict(chains=chains, protein_observed=n_obs, scored_observed=scored_obs, chain_cover=round(scored_obs / n_obs, 3))
    if not parts:
        return None, dict(info, why="no chain qualifies")
    if info["chain_cover"] < CHAIN_COVER_MIN:
        return None, dict(info, why=f"qualifying chains cover {info['chain_cover']:.2f} of the deposited protein residues")
    L = np.asarray(lab["label"])
    gap = _max_internal_run(lab)
    info.update(start_residues=len(L), modelled=int((L == "modelled").sum()), internal=int((L == "internal").sum()),
                terminal=int((L == "terminal").sum()), max_internal_run=gap,
                observed_not_in_start=int(scored_obs - (L == "modelled").sum()))
    if (L != "modelled").sum() < OMIT_MIN:
        return None, dict(info, why=f"{int((L != 'modelled').sum())} omitted residues in the start (< {OMIT_MIN})")
    if gap < GAP_MIN:
        return None, dict(info, why=f"longest internal omitted run {gap} (< {GAP_MIN})")
    m = _concat(parts)
    info["labels"] = lab
    info["dep_keys"] = {ch: {str(k): i + 1 for i, k in enumerate(S[ch]["auth"]) if k is not None} for ch in prot_obs}
    return m, info


def _max_internal_run(lab) -> int:
    best = cur = 0
    prev = None
    for ch, p_, l_ in zip(lab["chain"], lab["pos"], lab["label"]):
        if l_ == "internal" and prev is not None and prev[0] == ch and prev[1] == p_ - 1 and prev[2] == "internal":
            cur += 1
        else:
            cur = 1 if l_ == "internal" else 0
        best = max(best, cur)
        prev = (ch, p_, l_)
    return best


def select(a):
    """The protocol's draw: per bin the pool's ids sorted, permuted by default_rng(SEED + bin index), taken in that
    order until N_DEV + N_HELD entries qualify (the first N_DEV: development, the next N_HELD: held-out) or SCAN_MAX
    candidates were looked at; everything passed over is recorded with its reason."""
    from celeris import modelval as mv
    mb.RELEASED, mb.ATOMS = RELEASED, ATOMS
    used_pdb, used_emd = repo_ids()
    used_only = {x.strip().lower() for x in open(a.used_ids).read().split()} if a.used_ids else set()
    rel = sorted(relation_ids())
    rm = hm.meta(rel)
    used_keys = {p: hm.relation_keys(e) for p, e in rm.items()}
    os.makedirs(f"{a.data}/starts", exist_ok=True)
    rows, skipped, counts, picked = [], [], {}, {}
    seen_emd = set(used_emd)
    for bi, (bname, lo, hi, iu) in enumerate(BINS):
        ids = mb.search([mb.PROTEIN_ONLY], lo, hi, iu)
        counts[bname] = len(ids)
        order = np.random.default_rng(SEED + bi).permutation(len(ids))
        ids = [ids[i] for i in order]
        got, pos = 0, 0
        while got < N_DEV + N_HELD and pos < min(len(ids), SCAN_MAX):
            chunk = ids[pos:min(pos + 40, SCAN_MAX)]
            md = mb.meta(chunk)
            for pid in chunk:
                pos += 1
                if got >= N_DEV + N_HELD:
                    break
                e = md.get(pid)
                why, row = None, None
                if e is None:
                    why = "no RCSB record"
                elif pid in used_pdb or pid in used_only:
                    why = "used before (named in the repository or the ids-only list)"
                if why is None:
                    why, row = bm.qualify(pid, e, seen_emd)
                if why is None:
                    kk = hm.relation_keys(e)
                    why = hm.related(kk, used_keys) or related_strict(kk, picked)
                if why is None:
                    try:
                        m, info = build_start(pid, e, a.data)
                    except Exception as ex:                 # noqa: BLE001
                        m, info = None, dict(why=f"start failed: {type(ex).__name__}: {ex}"[:300])
                    if m is None:
                        why = info.get("why")
                        row = None
                if why is not None:
                    skipped.append(dict(pdb=pid, bin=bname, why=why))
                    continue
                split = "dev" if got < N_DEV else "heldout"
                mv.write_cif(f"{a.data}/starts/{pid}_start.cif", m, name=f"{pid}_start")
                with open(f"{a.data}/starts/{pid}_start.json", "w") as f:
                    json.dump(info, f)
                row.update(bin=bname, split=split, order=got + 1, released=e["rcsb_accession_info"]["initial_release_date"][:10],
                           sym=_sym(e), keywords=(e.get("struct_keywords") or {}).get("pdbx_keywords"),
                           start={k: v for k, v in info.items() if k not in ("labels", "dep_keys")})
                seen_emd.add(row["emd"])
                picked[pid] = hm.relation_keys(e)
                rows.append(row)
                got += 1
                print(bname, split, pid, row["emd"], row["res"], row["sym"], row["atoms"], row["box"],
                      info["modelled"], info["internal"], info["terminal"], row["title"][:60], flush=True)
        if got < N_DEV + N_HELD:
            skipped.append(dict(bin=bname, why=f"pool exhausted after {pos} candidates: {N_DEV + N_HELD - got} slot(s) left empty"))
    with open(a.list, "w") as f:
        json.dump(dict(seed=SEED, released=RELEASED, atoms=ATOMS, bins=BINS, date=time.strftime("%Y-%m-%d"), counts=counts,
                       entries=rows, skipped=skipped, used_named=len(used_pdb), used_ids_only=len(used_only)), f, indent=0)
    print(len(rows), "entries,", len(skipped), "passed over")


def _sym(e) -> str:
    sym = sorted({x.get("point_symmetry") for x in e.get("em_single_particle_entity") or [] if x.get("point_symmetry")})
    return sym[0] if len(sym) == 1 else (sym or ["C1"])[0]


# ------------------------------------------------------------------------------------------------- data and jobs
def _entries(a, L=None):
    L = L or json.load(open(a.list))
    return [e for e in L["entries"] if not a.cases or e["pdb"] in a.cases]


def fetch(a):
    for e in _entries(a):
        emd = e["emd"]
        try:
            _save(f"https://files.wwpdb.org/pub/emdb/structures/EMD-{emd:04d}/map/emd_{emd:04d}.map.gz", f"{a.data}/emd_{emd}.map")
            print(e["pdb"], emd, "ok", flush=True)
        except Exception as ex:                             # noqa: BLE001
            print(e["pdb"], emd, "FAILED", repr(ex), flush=True)


def _open(a, pid):
    import celeris as cel
    return cel.open(os.path.abspath(f"{a.out}/projects/{pid}"), create=True)


def _jobs(a, pid) -> dict:
    p = f"{a.out}/projects/{pid}/benchmark_jobs.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def _note(a, pid, key, jid):
    d = _jobs(a, pid)
    d[key] = jid
    json.dump(d, open(f"{a.out}/projects/{pid}/benchmark_jobs.json", "w"), indent=1)


def _run(prj, a, pid, key, jtype, inputs, settings):
    from celeris import api
    jid = _jobs(a, pid).get(key)
    if jid is not None:
        r = prj.job(jid)
        if r.status == "finished":
            return r, None
        if r.status == "failed" and not a.force:
            return r, (r.log(tail=3) or "failed")
    try:
        r = prj.run(jtype, inputs=inputs, settings=settings, label=key, log=False, timeout=TIMEOUT_S, gpus=a.gpus or None)
        _note(a, pid, key, r.id)
        return r, None
    except (api.JobFailed, Exception) as ex:                # noqa: BLE001 - a failure is a result
        last = prj.jobs()
        jid = int(last["id"].max()) if len(last) else None
        if jid is not None:
            _note(a, pid, key, jid)
        return (prj.job(jid) if jid is not None else None), f"{type(ex).__name__}: {ex}"[:600]


def refine(a):
    """arm R (--arm after, default): ImportMap of the deposited map (its point group and resolution), then RefineModel
    (defaults) on the start; --arm before: RefineModel on the start trimmed by the frozen rule (trimstart)."""
    for e in _entries(a):
        pid = e["pdb"]
        prj = _open(a, pid)
        os.makedirs(f"{a.out}/runs", exist_ok=True)
        rec_p = f"{a.out}/runs/{pid}_{a.arm}.json"
        if os.path.exists(rec_p) and not a.force:
            continue
        ids = _jobs(a, pid)
        if "map" not in ids:
            d = os.path.abspath(a.data)
            j = prj.run("ImportMap", settings=dict(path=f"{d}/emd_{e['emd']}.map", sym=e.get("sym") or "C1",
                                                    resolution_a=float(e["res"]), link=True), label="map", log=False)
            _note(a, pid, "map", j.id)
        ids = _jobs(a, pid)
        src = os.path.abspath(f"{a.data}/starts/{pid}_start.cif" if a.arm == "after" else f"{a.out}/trimmed/{pid}_start_trimmed.cif")
        info = dict(pdb=pid, arm=a.arm, start=src)
        if not os.path.exists(src):
            info["error"] = "no start file"
        else:
            t0 = time.time()
            r, err = _run(prj, a, pid, f"refine_{a.arm}", "RefineModel", dict(map=ids["map"]),
                          dict(model=src, resolution_a=float(e["res"])))
            info["wall_seconds"] = round(time.time() - t0, 1)
            if err or r is None or r.status != "finished":
                info.update(error=err or f"status {getattr(r, 'status', None)}")
            else:
                s = r.summary or {}
                info.update(job=r.id, fitted=r.file("fitted.cif"), seconds=s.get("seconds"), warnings=s.get("warnings") or [],
                            origin_a=s.get("origin_a"), apix=s.get("apix"), map=s.get("map"),
                            summary={k: s.get(k) for k in ("cc_mask", "q_mean", "morph", "side_chains", "b_bound", "map_weight",
                                                           "rama_outliers_pct", "rotamer_outliers_pct", "atoms", "residues")})
        json.dump(info, open(rec_p, "w"), indent=1, default=str)
        print(pid, a.arm, info.get("error") or f"{info.get('seconds')} s", flush=True)


# ------------------------------------------------------------------------------------------------- features
def _map(a, e, rec):
    from celeris import maputil
    p = rec.get("map") or f"{a.data}/emd_{e['emd']}.map"
    if not os.path.isabs(p):
        p = os.path.join(os.path.abspath(f"{a.out}/projects/{e['pdb']}"), p)
    v, _ap = maputil.read_mrc(p)
    return np.asarray(v, np.float32)


def _labels(a, pid):
    info = json.load(open(f"{a.data}/starts/{pid}_start.json"))
    lab = info["labels"]
    return info, {(c, int(p_)): (l_, pl) for c, p_, l_, pl in zip(lab["chain"], lab["pos"], lab["label"], lab["plddt"])}


def _table(F, L) -> dict:
    """features F with each residue's label and pLDDT (by chain and sequence position); residues without a label
    (none in a start or its refinement) get label ''."""
    lab, pl = [], []
    for c, n in zip(F["chain"], F["num"]):
        x = L.get((str(c), int(n)))
        lab.append(x[0] if x else "")
        pl.append(x[1] if x else np.nan)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in F.items()}
    out.update(label=lab, plddt=pl)
    return out


def features_cmd(a):
    """Per entry: lowdensity.features of the start and of arm R's refined model (and, when present, arm before's), in
    the deposited map; the deposited model's own Q per sequence position; OUT/features/<id>.json."""
    from celeris import modelval as mv
    from celeris import lowdensity as rt
    os.makedirs(f"{a.out}/features", exist_ok=True)
    for e in _entries(a):
        pid = e["pdb"]
        rec = json.load(open(f"{a.out}/runs/{pid}_after.json"))
        if rec.get("error"):
            print(pid, "no refinement:", rec["error"][:200], flush=True)
            continue
        info, L = _labels(a, pid)
        v = _map(a, e, rec)
        ap, org, res = float(rec["apix"]), np.asarray(rec["origin_a"], float), float(e["res"])
        out = dict(pdb=pid, res=res)
        for tag, path in (("start", f"{a.data}/starts/{pid}_start.cif"), ("refined", rec["fitted"])):
            m = mv.read_model(path)
            F = rt.features(m, v, ap, org, res)
            out[tag] = _table(F, L)
            out[tag + "_solvent"] = F["solvent_level"]
        dep = hm.first_conformer(mv.read_cif(f"{a.data}/{pid}.cif"))
        dep = mv.subset(dep, ~np.isin(dep.element.astype(str), ("H", "D")))
        Fd = rt.features(dep, v, ap, org, res)
        dk = info["dep_keys"]
        dq = {}
        for c, num_s, q in zip(Fd["chain"], Fd["key"], Fd["q_rel"]):
            k = num_s.split(":")[1]
            p_ = dk.get(str(c), {}).get(k)
            if p_ is not None and np.isfinite(q):
                dq[f"{c}:{p_}"] = round(float(q), 4)
        out["deposited_q_rel"] = dq
        rb = f"{a.out}/runs/{pid}_before.json"
        if os.path.exists(rb):
            rb = json.load(open(rb))
            if not rb.get("error"):
                out["before_refined"] = _table(rt.features(mv.read_model(rb["fitted"]), v, ap, org, res), L)
        json.dump(out, open(f"{a.out}/features/{pid}.json", "w"))
        print(pid, "features", len(out["refined"]["key"]), "residues", flush=True)


# ------------------------------------------------------------------------------------------------- the rule, scored
def _arrays(T: dict) -> dict:
    F = {k: np.asarray(v) for k, v in T.items()}
    for k in ("q", "q_rel", "dens", "dens_rel", "plddt"):
        F[k] = np.asarray([np.nan if x is None else x for x in T[k]], float)
    F["num"] = np.asarray(T["num"], int)
    F["protein"] = np.asarray(T["protein"], bool)
    return F


def count(F: dict, removed: np.ndarray) -> dict:
    """Counts of one entry: start-labelled protein residues, removed or not, by label and pLDDT stratum."""
    lab = F["label"]
    sc = F["protein"] & (lab != "")
    c = {}
    for L_ in ("modelled", "internal", "terminal"):
        s = sc & (lab == L_)
        c[f"n_{L_}"] = int(s.sum())
        c[f"cut_{L_}"] = int((s & removed).sum())
        for nm, lo, hi in (("p50", 50, 70), ("p70", 70, 101)):
            ss = s & (F["plddt"] >= lo) & (F["plddt"] < hi)
            c[f"n_{L_}_{nm}"] = int(ss.sum())
            c[f"cut_{L_}_{nm}"] = int((ss & removed).sum())
    c["cut"] = int((sc & removed).sum())
    return c


def rates(c: dict) -> dict:
    cut = c["cut"]
    om = c["cut_internal"] + c["cut_terminal"]
    return dict(cut=cut, dsr=c["cut_modelled"], dsr_share=(c["cut_modelled"] / cut if cut else 0.0),
                precision=(om / cut if cut else None),
                recall_loops=(c["cut_internal"] / c["n_internal"] if c["n_internal"] else None),
                recall_termini=(c["cut_terminal"] / c["n_terminal"] if c["n_terminal"] else None),
                recall_omitted=(om / (c["n_internal"] + c["n_terminal"]) if (c["n_internal"] + c["n_terminal"]) else None),
                dsr_of_modelled=(c["cut_modelled"] / c["n_modelled"] if c["n_modelled"] else 0.0))


def pooled(cs: list) -> dict:
    s = {}
    for c in cs:
        for k, v in c.items():
            s[k] = s.get(k, 0) + v
    return s


def grid_rules() -> list:
    from celeris.lowdensity import TrimRule
    out = []
    for w, n, g, p in itertools.product(GRID["window"], GRID["min_run"], GRID["ss_guard"], GRID["plddt_max"]):
        for t in GRID["q_rel"]:
            out.append(TrimRule("q_rel", t, 0.0, w, n, g, p))
        for t in GRID["dens_rel"]:
            out.append(TrimRule("dens_rel", t, 0.0, w, n, g, p))
        for t, t2 in itertools.product(GRID["q_rel"], GRID["dens_rel"]):
            out.append(TrimRule("both", t, t2, w, n, g, p))
    return out


def evaluate(rule, tables: dict, stage: str = "refined") -> dict:
    from celeris import lowdensity as rt
    per = {}
    for pid, T in tables.items():
        F = _arrays(T[stage])
        rm = rt.trim_mask(F, rule, plddt=F["plddt"])
        per[pid] = count(F, rm)
    P = pooled(list(per.values()))
    r = rates(P)
    worst = max((rates(c)["dsr_of_modelled"] for c in per.values()), default=0.0)
    ok_entries = sum(rates(c)["dsr_of_modelled"] <= PASS_DSR_ENTRY for c in per.values())
    return dict(rule=rule.label(), params=rule.__dict__.copy(), pooled=P, rates=r, worst_entry_dsr=worst,
                entries_within=ok_entries, entries=len(per), per_entry={k: dict(counts=v, rates=rates(v)) for k, v in per.items()})


def _load(a, split: str) -> dict:
    L = json.load(open(a.list))
    out = {}
    for e in L["entries"]:
        if e["split"] != split:
            continue
        p = f"{a.out}/features/{e['pdb']}.json"
        if os.path.exists(p):
            out[e["pdb"]] = json.load(open(p))
    return out


def develop(a):
    """The grid on the development split: per rule the pooled counts; chosen (protocol): among rules with pooled share
    of removals the deposited model has <= DEV_DSR_SHARE and every entry's removals of modelled residues <= DEV_DSR_ENTRY
    of its modelled residues, the highest pooled internal-loop recall; ties (within 0.005) by termini recall, then the
    smaller share. Primary: rules without a pLDDT gate; the pLDDT-gated best reported beside it."""
    tabs = _load(a, "dev")
    res = [evaluate(r, tabs) for r in grid_rules()]

    def ok(x):
        return x["rates"]["dsr_share"] <= DEV_DSR_SHARE and x["worst_entry_dsr"] <= DEV_DSR_ENTRY and x["rates"]["cut"] > 0

    def key(x):
        r = x["rates"]
        return (round(r["recall_loops"] or 0, 3), round(r["recall_termini"] or 0, 3), -r["dsr_share"])

    def best(group):
        c = [x for x in group if ok(x)]
        if not c:
            return None
        top = max(c, key=key)
        near = [x for x in c if (top["rates"]["recall_loops"] or 0) - (x["rates"]["recall_loops"] or 0) <= 0.005]
        return max(near, key=lambda x: (round(x["rates"]["recall_termini"] or 0, 3), -x["rates"]["dsr_share"]))
    prim = best([x for x in res if not x["params"]["plddt_max"]])
    gated = best([x for x in res if x["params"]["plddt_max"]])
    table = sorted(({k: v for k, v in x.items() if k != "per_entry"} for x in res),
                   key=lambda x: (-(x["rates"]["recall_loops"] or 0)))
    rec = dict(split="dev", entries=sorted(tabs), primary=prim, plddt_gated=gated, grid_size=len(res),
               admissible=sum(ok(x) for x in res), grid=table)
    json.dump(rec, open(a.record, "w"), indent=1, default=float)
    for nm, x in (("primary", prim), ("pLDDT-gated", gated)):
        if x:
            r = x["rates"]
            print(f"{nm}: {x['rule']}: cut {r['cut']}, share modelled {r['dsr_share']:.3f}, loops {_f(r['recall_loops'])}, "
                  f"termini {_f(r['recall_termini'])}, worst entry {x['worst_entry_dsr']:.3f}")
    print(f"{rec['admissible']} of {len(res)} rules admissible")


def _f(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def _rule(a):
    from celeris.lowdensity import TrimRule
    d = json.load(open(a.rule))
    return TrimRule(**d["primary"]), (TrimRule(**d["plddt_gated"]) if d.get("plddt_gated") else None)


def trimstart(a):
    """The start trimmed by the frozen primary rule on its own features (arm before's model)."""
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    from celeris import lowdensity as rt
    rule, _ = _rule(a)
    os.makedirs(f"{a.out}/trimmed", exist_ok=True)
    for e in _entries(a):
        pid = e["pdb"]
        T = json.load(open(f"{a.out}/features/{pid}.json"))["start"]
        F = _arrays(T)
        rm = rt.trim_mask(F, rule, plddt=F["plddt"])
        m = mv.read_model(f"{a.data}/starts/{pid}_start.cif")
        rr = mg.residues(m)
        if list(rr["key"].astype(str)) != list(F["key"]):
            raise RuntimeError(f"{pid}: residue order differs from the features'")
        keep = ~rm[rr["atom_res"]]
        mv.write_cif(f"{a.out}/trimmed/{pid}_start_trimmed.cif", mv.subset(m, keep), name=f"{pid}_start_trimmed")
        print(pid, "start trimmed:", int(rm.sum()), "residues", flush=True)


def metrics(a):
    """Map-model numbers (modelval.report, geometry off) of arm R's model, its trimmed subset (frozen rule), arm before's
    model; C-alpha RMSD to the deposited model over the sequence positions they share; OUT/metrics/<id>.json."""
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    from celeris import lowdensity as rt
    rule, _ = _rule(a)
    os.makedirs(f"{a.out}/metrics", exist_ok=True)
    for e in _entries(a):
        pid = e["pdb"]
        rec = json.load(open(f"{a.out}/runs/{pid}_after.json"))
        if rec.get("error"):
            continue
        info, _L = _labels(a, pid)
        v = _map(a, e, rec)
        ap, org, res = float(rec["apix"]), np.asarray(rec["origin_a"], float), float(e["res"])
        dep = hm.first_conformer(mv.read_cif(f"{a.data}/{pid}.cif"))
        rd = mg.residues(dep)
        ca = mg._atoms(dep, rd, ("CA",))["CA"]
        dk = info["dep_keys"]
        dca = {}
        for i, (c, n) in enumerate(zip(rd["chain"].astype(str), rd["num"].astype(str))):
            p_ = dk.get(c, {}).get(n)
            if p_ is not None and ca[i] >= 0:
                dca[(c, int(p_))] = dep.xyz[ca[i]]
        T = json.load(open(f"{a.out}/features/{pid}.json"))
        out = dict(pdb=pid)
        models = {}
        m = mv.read_model(rec["fitted"])
        F = _arrays(T["refined"])
        rr = mg.residues(m)
        rm = rt.trim_mask(F, rule, plddt=F["plddt"])
        models["refined"] = m
        models["refined_trimmed"] = mv.subset(m, ~rm[rr["atom_res"]])
        rb = f"{a.out}/runs/{pid}_before.json"
        if os.path.exists(rb) and not json.load(open(rb)).get("error"):
            models["before_refined"] = mv.read_model(json.load(open(rb))["fitted"])
        for k, mm in models.items():
            r = mv.report(v, mm, ap, org, res_a=res, geometry=False, log=lambda *x: None)
            s = r["summary"]
            r2 = mg.residues(mm)
            c2 = mg._atoms(mm, r2, ("CA",))["CA"]
            d = [np.linalg.norm(mm.xyz[c2[i]] - dca[(str(c), int(n))]) for i, (c, n) in
                 enumerate(zip(r2["chain"], mg.resnum_int(r2["num"]))) if c2[i] >= 0 and (str(c), int(n)) in dca]
            out[k] = dict(cc_mask=s.get("cc_mask"), q_mean=s.get("q_mean"), residues=len(r2["start"]),
                          ca_rmsd_modelled=round(float(np.sqrt(np.mean(np.square(d)))), 3) if d else None, ca_pairs=len(d))
        json.dump(out, open(f"{a.out}/metrics/{pid}.json", "w"), indent=1)
        print(pid, json.dumps(out), flush=True)


def score(a):
    """The frozen rules on a split: pooled and per-entry counts after refinement (primary, pLDDT-gated) and before
    (the primary on the start's own features), the pass rule (primary, after), the pLDDT-only baseline (pLDDT < 70), the
    removals of modelled residues by the deposited model's own Q (q_rel < 0.5: weak in the deposited model too), map-model
    numbers when metrics ran; the record."""
    rule, gated = _rule(a)
    tabs = _load(a, a.split)
    L = json.load(open(a.list))
    ent = [e["pdb"] for e in L["entries"] if e["split"] == a.split]
    rec = dict(split=a.split, entries_listed=ent, entries_scored=sorted(tabs), rule=rule.label(),
               plddt_gated_rule=gated.label() if gated else None)
    rec["after"] = evaluate(rule, tabs, "refined")
    rec["before"] = evaluate(rule, tabs, "start")
    if gated:
        rec["after_plddt_gated"] = evaluate(gated, tabs, "refined")
    rec["baseline_plddt70"] = _plddt_only(tabs, 70.0)
    # removals of modelled residues, by the deposited model's own fit
    from celeris import lowdensity as rt
    weak = strong = 0
    for pid, T in tabs.items():
        F = _arrays(T["refined"])
        rm = rt.trim_mask(F, rule, plddt=F["plddt"])
        dq = T["deposited_q_rel"]
        for i in np.flatnonzero(rm & (F["label"] == "modelled")):
            q = dq.get(f"{F['chain'][i]}:{F['num'][i]}")
            if q is not None and q < 0.5:
                weak += 1
            else:
                strong += 1
    rec["dsr_by_deposited_q"] = dict(weak_in_deposited=weak, other=strong)
    r = rec["after"]
    n = r["entries"]
    checks = dict(
        dsr_share=dict(value=r["rates"]["dsr_share"], bar=PASS_DSR_SHARE, ok=r["rates"]["dsr_share"] <= PASS_DSR_SHARE),
        entries_within=dict(value=f"{r['entries_within']} / {n}", bar=f">= {PASS_ENTRY_FRAC:.0%} with <= {PASS_DSR_ENTRY:.0%}",
                            ok=n > 0 and r["entries_within"] >= PASS_ENTRY_FRAC * n),
        recall_loops=dict(value=r["rates"]["recall_loops"], bar=PASS_RECALL_LOOPS,
                          ok=(r["rates"]["recall_loops"] or 0) >= PASS_RECALL_LOOPS),
        recall_termini=dict(value=r["rates"]["recall_termini"], bar=PASS_RECALL_TERMINI,
                            ok=(r["rates"]["recall_termini"] or 0) >= PASS_RECALL_TERMINI))
    rec["pass_rule"] = dict(checks=checks, passed=all(c["ok"] for c in checks.values()))
    mets = {}
    for pid in tabs:
        p = f"{a.out}/metrics/{pid}.json"
        if os.path.exists(p):
            mets[pid] = json.load(open(p))
    rec["metrics"] = mets
    json.dump(rec, open(a.record, "w"), indent=1, default=float)
    print(json.dumps(dict(after=r["rates"], before=rec["before"]["rates"], pass_rule=rec["pass_rule"],
                          baseline=rec["baseline_plddt70"]["rates"], dsr_by_deposited_q=rec["dsr_by_deposited_q"]), indent=1, default=float))


def _plddt_only(tabs, cut) -> dict:
    per = {}
    for pid, T in tabs.items():
        F = _arrays(T["refined"])
        per[pid] = count(F, F["protein"] & (F["plddt"] < cut))
    P = pooled(list(per.values()))
    return dict(rule=f"pLDDT < {cut:g}", pooled=P, rates=rates(P))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("select", "fetch", "refine", "features", "develop", "trimstart", "metrics", "score"))
    p.add_argument("--list", required=True)
    p.add_argument("--used-ids", dest="used_ids", default="")
    p.add_argument("--data", default="")
    p.add_argument("--out", default="")
    p.add_argument("--arm", default="after", choices=("after", "before"))
    p.add_argument("--rule", default="")
    p.add_argument("--split", default="heldout", choices=("dev", "heldout"))
    p.add_argument("--gpus", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--record", default="")
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    {"select": select, "fetch": fetch, "refine": refine, "features": features_cmd, "develop": develop,
     "trimstart": trimstart, "metrics": metrics, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
