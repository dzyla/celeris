# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Structures panel of a model page (web/modelstructs.js on web/structpanel.js; modelstructs_api.py): the atomic
models a model job's page can show beside its own, and their superposition and comparison.

    entries(project, job)                 the structures relevant to the job, grouped: this job's own model files (a
                                          Structor job: the refined model, the C-alpha trace, the model built before
                                          refinement, the pruned candidates), the job's input model, the project's other
                                          model jobs (modelcatalog.records) and the files in models/ - each with its
                                          chains, atom and residue counts (`quick_info`: a text scan, cached by file)
    trace(project, job, rel)              a structure as the page draws it: modelval.trace_dict on the job's own trace
                                          frame (model_trace.json's pixel size and origin), plus per residue its mean B
                                          and, for a job's model with a report, its Q / CC
    compare(project, job, a, b, ...)      residues of a paired with residues of b - per chain pair by a semi-global
                                          sequence alignment (superpose.pair_residues), chains paired by their best
                                          alignment, or by C-alpha distance where a chain has no sequence (a C-alpha
                                          trace of UNK residues) - then, with fit, b superposed on a by its C-alphas
                                          with ChimeraX matchmaker's pruning (`prune_fit`); the RMSD over the pruned
                                          pairs and over every pair, per chain pair, and per residue of b its C-alpha
                                          distance to its partner (the page colours by it)
    save_aligned(project, job, rel, R, t) a copy of a structure moved by a superposition, in models/

A superposition is a view transform: (R, t) in A, x' = R x + t, kept by the page per structure (the files are never
changed); compare takes each side's present transform, so b is fitted onto a as a is drawn.

Matchmaker (Meng et al. 2006, BMC Bioinformatics 7:339; ChimeraX `matchmaker`): after each least-squares fit the pairs
farther than the cutoff (2 A) are pruned, at most 10 % of them per round (the farthest first), until every pair left is
within the cutoff or 3 remain. Kabsch 1976, Acta Cryst A32:922.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import threading
from collections import OrderedDict

import numpy as np

from . import pathmap
from .modelcatalog import MODEL_EXT, is_model_file

PRUNE_CUTOFF_A = 2.0          # matchmaker's iteration cutoff
PRUNE_STEP = 0.1              # at most this share of the pairs pruned per round
NEAR_PAIR_A = 3.0             # sequence-free pairing: C-alphas this close are partners
OWN_MAX = 40                  # a job folder's model files listed at most (a ModelMorph's frames: the first ones)
STRUCTOR_NAMES = {"fitted.cif": "Refined model", "fitted.pdb": "Refined model (PDB)",
                  "structor_trace.cif": "C-alpha trace", "structor_built.cif": "Built, before refinement",
                  "structor_pruned.cif": "Pruned candidates (C-alphas)", "fitted_rigid.cif": "Placed domains, before the morph",
                  "morph.cif": "Morph (every frame)", "model.cif": "Model", "model.pdb": "Model"}

_info_cache: dict = {}
_model_cache: OrderedDict = OrderedDict()
_lock = threading.Lock()
MODEL_CACHE = 6               # models kept read (a page comparing a few structures reads each once)


# ---------------------------------------------------------------- files
def _stamp(path: str) -> tuple:
    st = os.stat(path)
    return os.path.realpath(path), st.st_mtime_ns, st.st_size


def _open_text(path: str):
    return gzip.open(path, "rt", errors="replace") if path.lower().endswith(".gz") else open(path, encoding="utf-8", errors="replace")


def quick_info(path: str) -> dict:
    """{atoms, chains: [ids in file order], residues} of a model file by a text scan (no coordinates parsed), cached by
    the file's path, time and size. mmCIF: the _atom_site loop's auth_asym_id (else label_asym_id) and residue columns;
    PDB: ATOM / HETATM records. Only the first model of a multi-model file."""
    key = _stamp(path)
    with _lock:
        hit = _info_cache.get(key[0])
        if hit and hit[0] == key:
            return dict(hit[1])
    chains, atoms, res, last = [], 0, 0, None
    seen = set()
    low = path.lower()
    with _open_text(path) as f:
        if low.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz")):
            cols, in_loop, data, model_col = [], False, False, -1
            ci = si = ni = -1
            first_model = None
            for line in f:
                s = line.strip()
                if not data:
                    if s.startswith("_atom_site."):
                        cols.append(s.split()[0][len("_atom_site."):])
                        in_loop = True
                        continue
                    if in_loop and cols:
                        def col(*names):
                            for n in names:
                                if n in cols:
                                    return cols.index(n)
                            return -1
                        ci = col("auth_asym_id", "label_asym_id")
                        si = col("auth_seq_id", "label_seq_id")
                        ni = col("auth_comp_id", "label_comp_id")
                        model_col = col("pdbx_PDB_model_num")
                        data = True
                    else:
                        continue
                if not s or s.startswith(("#", "loop_", "_")):
                    break
                v = s.split()
                if len(v) < len(cols):
                    continue
                if model_col >= 0:
                    if first_model is None:
                        first_model = v[model_col]
                    elif v[model_col] != first_model:
                        break
                atoms += 1
                c = v[ci] if ci >= 0 else ""
                r = (c, v[si] if si >= 0 else "", v[ni] if ni >= 0 else "")
                if c not in seen:
                    seen.add(c)
                    chains.append(c)
                if r != last:
                    res += 1
                    last = r
        else:
            for line in f:
                if line.startswith("ENDMDL"):
                    break
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                atoms += 1
                c = line[21:22].strip()
                r = (c, line[22:27], line[17:20])
                if c not in seen:
                    seen.add(c)
                    chains.append(c)
                if r != last:
                    res += 1
                    last = r
    out = dict(atoms=atoms, chains=chains, residues=res)
    with _lock:
        _info_cache[key[0]] = (key, out)
    return dict(out)


def read(path: str):
    """modelval.read_model, the last MODEL_CACHE models kept (by path, time and size)."""
    from .modelval import read_model
    key = _stamp(path)
    with _lock:
        hit = _model_cache.get(key)
        if hit is not None:
            _model_cache.move_to_end(key)
            return hit
    m = read_model(path)
    with _lock:
        _model_cache[key] = m
        while len(_model_cache) > MODEL_CACHE:
            _model_cache.popitem(last=False)
    return m


def resolve(project, rel: str) -> str:
    """A structure's id (a project-relative path; an absolute one inside the project) as a file path; anything outside
    the project, missing, or not a model file is refused (ValueError)."""
    rel = str(rel or "").strip()
    if not rel:
        raise ValueError("no structure given")
    root = os.path.normpath(project.root)
    p = os.path.normpath(rel if os.path.isabs(rel) else os.path.join(root, rel))
    if os.path.relpath(p, root).startswith(".."):
        raise ValueError(f"{rel}: not a file of this project")
    if not is_model_file(p):
        raise ValueError(f"{rel}: not a model file ({', '.join(MODEL_EXT[:4])} ...)")
    if not os.path.isfile(p):
        raise ValueError(f"{rel}: no such file")
    return p


def _rel(project, p: str) -> str:
    return os.path.relpath(os.path.normpath(p), os.path.normpath(project.root)).replace(os.sep, "/")


# ---------------------------------------------------------------- the list
def _own_files(j) -> list:
    """The model files in a job's folder (its own results), the job's model first."""
    from .modelval import model_file
    out = []
    for dp, dn, fn in os.walk(j.path):
        dn.sort()
        for n in sorted(fn):
            if is_model_file(n):
                out.append(os.path.join(dp, n))
        if len(out) >= 4 * OWN_MAX:
            break
    main = model_file(j)
    plain = lambda p: re.sub(r"^j\d+_", "", os.path.basename(p))
    order = list(STRUCTOR_NAMES)
    out.sort(key=lambda p: (p != main, order.index(plain(p)) if plain(p) in order else len(order), "/frames/" in p, p))
    return out[:OWN_MAX]


def _input_files(project, j) -> list:
    """The job's input model(s): a model job it took (model_job, or an input holding a model) and a file / PDB id named
    by its `model` setting - (path, job or None)."""
    from .modelval import is_alphafold_id, is_pdb_id, model_file
    out = []
    mj = j.params.get("model_job")
    cands = [int(mj)] if str(mj or "").isdigit() and int(mj) else []
    cands += [int(x) for x in (j.inputs or []) if str(x).isdigit()]
    for jid in cands:
        try:
            ij = project.job(jid)
        except (KeyError, ValueError):
            continue
        p = model_file(ij) if ij.status == "finished" else None
        if p and os.path.isfile(p):
            out.append((p, ij))
    v = str(j.params.get("model") or "").strip()
    if v:
        if (is_pdb_id(v) or is_alphafold_id(v)) and not os.path.exists(os.path.join(project.root, v)):
            p = os.path.join(project.root, "models", f"{v.lower()}.cif")
        else:
            p = v if os.path.isabs(v) else os.path.join(project.root, v)
        if is_model_file(p) and os.path.isfile(p):
            out.append((p, None))
    seen, uniq = set(), []
    for p, ij in out:
        k = os.path.realpath(p)
        if k not in seen:
            seen.add(k)
            uniq.append((p, ij))
    return uniq


def _label(path: str, j=None) -> str:
    n = re.sub(r"^j\d+_", "", os.path.basename(path))
    return STRUCTOR_NAMES.get(n, n)


def entries(project, j) -> dict:
    """The panel's list (see the module's docstring): {groups: [{key, label, items: [entry]}], active: id}; entry =
    {id (project path), name, file, group, job, job_type, chains, atoms, residues, report (Q / CC known), main}."""
    from . import modelcatalog
    from .modelval import model_file
    seen: set = set()

    def item(p, group, label, job=None, main=False):
        k = os.path.realpath(p)
        if k in seen:
            return None
        seen.add(k)
        try:
            inf = quick_info(p)
        except (OSError, ValueError, UnicodeError) as e:
            inf = dict(atoms=None, chains=[], residues=None, error=str(e))
        rep = bool(job is not None and model_file(job) and os.path.realpath(model_file(job)) == k and job.find("report.json"))
        return dict(id=_rel(project, p), name=label, file=os.path.basename(p), group=group,
                    job=job.name if job is not None else "", job_type=job.type if job is not None else "",
                    chains=inf.get("chains") or [], atoms=inf.get("atoms"), residues=inf.get("residues"),
                    report=rep, main=bool(main), error=inf.get("error"))

    groups = []
    main = model_file(j)
    own = [x for x in (item(p, "own", _label(p), j, main=bool(main) and os.path.realpath(p) == os.path.realpath(main))
                       for p in _own_files(j)) if x]
    groups.append(dict(key="own", label="This job", items=own))
    inp = [x for x in (item(p, "input", (f"{ij.name} · " if ij is not None else "") + _label(p), ij) for p, ij in _input_files(project, j)) if x]
    if inp:
        groups.append(dict(key="input", label="Its input", items=inp))
    jobs_, files = [], []
    for r in modelcatalog.records(project):
        if not r.get("inside"):
            continue
        p = os.path.join(project.root, r["path"])
        if r.get("source") == "job" and r.get("job"):
            try:
                rj = project.job(r["job"])
            except (KeyError, ValueError):
                rj = None
            x = item(p, "project", f"{r['job']} · {_label(p)}", rj)
            if x:
                x["key_text"] = r.get("key") or ""
                jobs_.append(x)
        elif r.get("source") in ("models", "file"):
            x = item(p, "models", r.get("pdb_id") or r["file"])
            if x:
                files.append(x)
    if jobs_:
        groups.append(dict(key="project", label="Model jobs", items=jobs_))
    if files:
        groups.append(dict(key="models", label="Model files (models/)", items=files))
    active = next((x["id"] for x in own if x["main"]), own[0]["id"] if own else None)
    return dict(groups=groups, active=active, frame=frame(project, j))


def add(project, spec: str) -> dict:
    """A structure added by hand: a file of the project (a path inside it), or a PDB / AlphaFold DB id (downloaded once
    into models/, modelval.model_source). Its entry, as entries' (group "added")."""
    from .modelval import is_alphafold_id, is_pdb_id, model_source
    s = str(spec or "").strip()
    if not s:
        raise ValueError("no structure given: a model file of the project, or a PDB / AlphaFold DB id")
    if (is_pdb_id(s) or is_alphafold_id(s)) and not os.path.exists(os.path.join(project.root, s)):
        if getattr(project, "remote", False):
            raise ValueError("no downloads on a cluster node")
        p = model_source(project, s)
    else:
        p = resolve(project, s)
    p = resolve(project, p)
    inf = quick_info(p)
    return dict(id=_rel(project, p), name=os.path.basename(p), file=os.path.basename(p), group="added", job="", job_type="",
                chains=inf["chains"], atoms=inf["atoms"], residues=inf["residues"], report=False, main=False, added=True)


# ---------------------------------------------------------------- one structure on the page's frame
def frame(project, j) -> dict:
    """The page's voxel frame: the job's model_trace.json's pixel size and origin (A)."""
    p = j.find("model_trace.json")
    if p:
        try:
            with open(p, encoding="utf-8") as f:
                head = f.read(4096)
            ap = re.search(r'"apix":\s*([-0-9.eE]+)', head)
            og = re.search(r'"origin":\s*\[([^\]]*)\]', head)
            if ap and og:
                return dict(apix=float(ap.group(1)), origin=[float(x) for x in og.group(1).split(",")], map=None)
            with open(p, encoding="utf-8") as f:
                t = json.load(f)
            return dict(apix=float(t.get("apix") or 1.0), origin=[float(x) for x in t.get("origin") or [0, 0, 0]], map=t.get("map"))
        except (OSError, ValueError):
            pass
    return dict(apix=1.0, origin=[0.0, 0.0, 0.0], map=None)


def _job_of_file(project, p: str):
    """The finished job whose model this file is (its report gives Q / CC), or None."""
    from .modelval import model_file
    rel = _rel(project, p)
    m = re.match(r"jobs/([^/]+)/", rel)
    if not m:
        return None
    try:
        jj = project.job(m.group(1))
    except (KeyError, ValueError):
        return None
    mf = model_file(jj)
    return jj if mf and os.path.realpath(mf) == os.path.realpath(p) else None


def _same(a, b) -> bool:
    try:
        return bool(a) and os.path.samefile(a, b)
    except OSError:
        return False


def trace(project, j, rel: str, max_atoms: int = 120000) -> dict:
    """A structure on the page's frame (module docstring); residues.b = mean B of each residue's atoms."""
    from . import modelval as mv
    p = resolve(project, rel)
    fr = frame(project, j)
    m = read(p)
    r = None
    jj = _job_of_file(project, p)
    # the job's report scores its model alone: another file of the job (a Structor stage model) gets no Q / CC
    if jj is not None and jj.find("report.json") and _same(mv.model_file(jj), p):
        try:
            with open(jj.find("report.json"), encoding="utf-8") as f:
                r = json.load(f)
            if not isinstance((r or {}).get("residues"), dict) or "key" not in r["residues"]:
                r = None
        except (OSError, ValueError):
            r = None
    t = mv.trace_dict(m, fr["apix"], fr["origin"], fr.get("map") or "", r, max_atoms)
    keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    sub = mv.subset(m, keep)
    from . import modelgeom
    rr = modelgeom.residues(sub)
    b = np.asarray(sub.b, np.float64)
    if len(b):
        s = np.bincount(rr["atom_res"], weights=b, minlength=len(rr["start"]))
        n = np.bincount(rr["atom_res"], minlength=len(rr["start"]))
        mb = s / np.maximum(n, 1)
        t["residues"]["b"] = [round(float(x), 1) for x in mb] if np.ptp(mb) > 0.01 else None
    t["id"] = _rel(project, p)
    t["info"] = quick_info(p)
    if jj is not None:
        t["job"] = jj.name
    return t


# ---------------------------------------------------------------- pairing and fitting
def _chains(m, chains=None) -> dict:
    """Per chain (in file order; `chains` given: those alone) its C-alpha residues: (keys, sequence, xyz)."""
    from . import superpose as sp
    ch = np.asarray(m.chain).astype(str)
    order = list(dict.fromkeys(ch.tolist()))
    want = [c for c in order if chains is None or c in set(chains)]
    out = {}
    for c in want:
        k, s, X = sp.residues(m, np.flatnonzero(ch == c))
        if len(k):
            out[c] = (k, s, X)
    return out


def _known(seq: str) -> bool:
    """A sequence to align on: at most half of it unknown (X / UNK: a C-alpha trace before its sequence is placed)."""
    return len(seq) >= 3 and seq.count("X") <= 0.5 * len(seq)


def _near_pairs(A: np.ndarray, B: np.ndarray, cut: float = NEAR_PAIR_A) -> list:
    """Mutual nearest C-alphas within cut: [(i, j)] (sequence-free pairing in the present frame)."""
    if not len(A) or not len(B):
        return []
    from scipy.spatial import cKDTree
    ta, tb = cKDTree(A), cKDTree(B)
    db, jb = tb.query(A, distance_upper_bound=cut)
    da, ia = ta.query(B, distance_upper_bound=cut)
    return [(i, int(j)) for i, j in enumerate(jb) if j < len(B) and ia[j] == i]


def pair_chains(ca: dict, cb: dict, chain_pairs=None, Xa=None, Xb=None) -> list:
    """Chain pairs with their residue pairs: [{a, b, pairs: [(i, j)], identity, by: 'sequence' | 'distance'}].
    chain_pairs given ([[a chain, b chain], ...]): those; else each chain of b with the chain of a its sequence aligns
    best with (most identical pairs, then the same chain ID), each chain of a used once. Xa / Xb: per chain the
    C-alphas in the present frames (for the sequence-free pairing)."""
    from . import superpose as sp

    def one(x, y):
        ka, sa, A = ca[x]
        kb, sb, B = cb[y]
        if _known(sa) and _known(sb):
            pr = sp.pair_residues(sa, sb)
            same = sum(1 for i, j in pr if sa[i] == sb[j] and sa[i] != "X")
            return dict(a=x, b=y, pairs=pr, identity=round(same / max(1, len(pr)), 3), by="sequence", score=same)
        P = (Xa or {}).get(x, A)
        Q = (Xb or {}).get(y, B)
        pr = _near_pairs(P, Q)
        return dict(a=x, b=y, pairs=pr, identity=None, by="distance", score=len(pr))

    if chain_pairs:
        out = []
        for x, y in chain_pairs:
            if x not in ca:
                raise ValueError(f"chain {x} has no C-alpha residues")
            if y not in cb:
                raise ValueError(f"chain {y} has no C-alpha residues")
            out.append(one(x, y))
        return out
    cand = []
    for y in cb:
        for x in ca:
            if ca[x][1] == cb[y][1]:
                n = len(ca[x][1])
                cand.append(dict(a=x, b=y, pairs=[(k, k) for k in range(n)], identity=1.0 if _known(ca[x][1]) else None,
                                 by="sequence" if _known(ca[x][1]) else "distance", score=n if _known(ca[x][1]) else 0))
                if not _known(ca[x][1]):
                    cand[-1] = one(x, y)
            else:
                cand.append(one(x, y))
    cand.sort(key=lambda c: (-c["score"], c["a"] != c["b"]))
    used_a, used_b, out = set(), set(), []
    for c in cand:
        if c["a"] in used_a or c["b"] in used_b or c["score"] < 3:
            continue
        used_a.add(c["a"])
        used_b.add(c["b"])
        out.append(c)
    return out


def prune_fit(P: np.ndarray, Q: np.ndarray, cutoff: float = PRUNE_CUTOFF_A, step: float = PRUNE_STEP):
    """Q fitted onto P with matchmaker's pruning (module docstring): (R, t, kept mask), R @ q + t ~ p."""
    from .superpose import kabsch
    keep = np.ones(len(P), bool)
    R, t, _ = kabsch(P, Q)
    while keep.sum() > 3:
        d = np.linalg.norm(P - (Q @ R.T + t), axis=1)
        far = np.flatnonzero(keep & (d > cutoff))
        if not len(far):
            break
        n = max(1, int(step * keep.sum()))
        drop = far[np.argsort(-d[far])][:n]
        if keep.sum() - len(drop) < 3:
            break
        keep[drop] = False
        R, t, _ = kabsch(P[keep], Q[keep])
    return R, t, keep


def _moved(X: np.ndarray, T) -> np.ndarray:
    if not T:
        return X
    R, t = np.asarray(T["R"], float).reshape(3, 3), np.asarray(T["t"], float).reshape(3)
    return X @ R.T + t


def _rms(d) -> float | None:
    d = np.asarray(d, float)
    return round(float(np.sqrt((d ** 2).mean())), 3) if len(d) else None


def compare(project, j, a: str, b: str, ta=None, tb=None, chains_a=None, chains_b=None, chain_pairs=None,
            fit: bool = True) -> dict:
    """b compared with a (module docstring). ta / tb: each side's present view transform {R, t} (A); chains_a / chains_b:
    the chains taken (None: all); chain_pairs: [[a, b], ...] chain to chain (None: paired by their sequences). With fit,
    the answer's R / t is b's new view transform (onto a as drawn)."""
    pa, pb = resolve(project, a), resolve(project, b)
    ma, mb = read(pa), read(pb)
    if chain_pairs:
        chains_a = chains_a or [x for x, _ in chain_pairs]
        chains_b = chains_b or [y for _, y in chain_pairs]
    for m, want, side in ((ma, chains_a, a), (mb, chains_b, b)):
        miss = [c for c in (want or []) if c not in set(np.asarray(m.chain).astype(str).tolist())]
        if miss:
            raise ValueError(f"{'chains' if len(miss) > 1 else 'chain'} {', '.join(miss)} not in {os.path.basename(side)}")
    ca, cb = _chains(ma, chains_a), _chains(mb, chains_b)
    if not ca or not cb:
        raise ValueError("no C-alpha residues in " + ("the chains chosen" if (chains_a or chains_b) else "one of the two structures"))
    Xa = {c: _moved(v[2], ta) for c, v in ca.items()}
    Xb = {c: _moved(v[2], tb) for c, v in cb.items()}
    cp = pair_chains(ca, cb, chain_pairs, Xa, Xb)
    P, Q, tag = [], [], []
    for k, c in enumerate(cp):
        for i, jj in c["pairs"]:
            P.append(Xa[c["a"]][i])
            Q.append(Xb[c["b"]][jj])
            tag.append((k, i, jj))
    if len(P) < 3:
        raise ValueError(f"only {len(P)} residue pairs between the two structures: nothing to compare"
                         + ("" if cp else " (no chain of one pairs with a chain of the other)"))
    P, Q = np.asarray(P), np.asarray(Q)
    notes = []
    if fit:
        R, t, keep = prune_fit(P, Q)
        if any(c["by"] == "distance" for c in cp):     # sequence-free pairs: paired again where the fit put them
            for _ in range(4):
                Xb2 = {c: v @ R.T + t for c, v in Xb.items()}
                cp = pair_chains(ca, cb, [[c["a"], c["b"]] for c in cp], Xa, Xb2)
                P, Q, tag = [], [], []
                for k, c in enumerate(cp):
                    for i, jj in c["pairs"]:
                        P.append(Xa[c["a"]][i]); Q.append(Xb[c["b"]][jj]); tag.append((k, i, jj))
                if len(P) < 3:
                    break
                P, Q = np.asarray(P), np.asarray(Q)
                R, t, keep = prune_fit(P, Q)
            notes.append("chains without a sequence were paired by C-alpha distance (in the present frame, then after the fit)")
        Qf = Q @ R.T + t
    else:
        R, t, keep = np.eye(3), np.zeros(3), np.ones(len(P), bool)
        Qf = Q
    d = np.linalg.norm(P - Qf, axis=1)
    per_chain = []
    for k, c in enumerate(cp):
        sel = np.array([x[0] == k for x in tag])
        if not sel.any():
            continue
        per_chain.append(dict(a=c["a"], b=c["b"], by=c["by"], identity=c["identity"], n_pairs=int(sel.sum()),
                              n_pruned=int((sel & keep).sum()), rmsd=_rms(d[sel & keep]), rmsd_all=_rms(d[sel])))
    # per residue of b: its distance to its partner (b's residue keys as the trace writes them: chain:number:name)
    rk = []
    for (k, i, jj), dist in zip(tag, d):
        c = cp[k]
        kb_ = cb[c["b"]][0][jj]
        ka_ = ca[c["a"]][0][i]
        rk.append((f"{kb_[0]}:{kb_[1]}", f"{ka_[0]}:{ka_[1]}", round(float(dist), 2)))
    T = None
    if fit:                                          # b's new view transform: R (Rb x + tb) + t
        Rb = np.asarray(tb["R"], float).reshape(3, 3) if tb else np.eye(3)
        tb_ = np.asarray(tb["t"], float).reshape(3) if tb else np.zeros(3)
        T = dict(R=np.round(R @ Rb, 8).tolist(), t=np.round(R @ tb_ + t, 4).tolist())
    ident = [c["identity"] for c in cp if c["identity"] is not None]
    return dict(a=_rel(project, pa), b=_rel(project, pb), fit=bool(fit), transform=T,
                rmsd=_rms(d[keep]), n_pruned=int(keep.sum()), rmsd_all=_rms(d), n_pairs=int(len(d)),
                cutoff_a=PRUNE_CUTOFF_A if fit else None, per_chain=per_chain,
                identity=round(float(np.mean(ident)), 3) if ident else None,
                residues=dict(b=[x[0] for x in rk], a=[x[1] for x in rk], dist=[x[2] for x in rk]),
                within=dict(zip(("1", "2", "3"), (int((d <= x).sum()) for x in (1.0, 2.0, 3.0)))),
                median_a=round(float(np.median(d)), 3), notes=notes)


def save_aligned(project, j, rel: str, T: dict, name: str = "") -> dict:
    """A copy of the structure moved by T = {R, t} (its present view transform) in models/: {id, file}."""
    from dataclasses import replace
    from . import modelval as mv
    p = resolve(project, rel)
    m = read(p)
    x = _moved(np.asarray(m.xyz, np.float64), T)
    m2 = replace(m, xyz=x.astype(np.asarray(m.xyz).dtype))
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", name or re.sub(r"\.(cif|pdb|mmcif|ent)(\.gz)?$", "", os.path.basename(p), flags=re.I))[:80]
    d = os.path.join(project.root, "models")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"{stem}_aligned_{j.id:03d}.cif")
    k = 2
    while os.path.exists(out):
        out = os.path.join(d, f"{stem}_aligned_{j.id:03d}_{k}.cif")
        k += 1
    mv.write_cif(out, m2, name=stem)
    return dict(id=_rel(project, out), file=os.path.basename(out))


# ---------------------------------------------------------------- another structure made the active one
# The page's numbers, To check and residue list are a report (modelval.report: Q, CC, geometry ...). The job's model has
# the job's own; another structure gets one on request, scored as the job's model was - the same map file the job's 3D
# view shows (its model_trace.json's map: the mirrored map when the job used it), the job report's resolution and
# contour, the job's half maps when they belong to that map - in a process of its own, cached in
# data/NNN/structs/<key>/ (report.json, residues.csv, model_trace.json, the model map and figures).
REPORT_FILES = ("report.json", "residues.csv", "model_trace.json")


def _report_dir(project, j, rel: str) -> str:
    import hashlib
    p = resolve(project, rel)
    st = os.stat(p)
    key = hashlib.sha1(f"{_rel(project, p)}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]
    return os.path.join(j.data_path, "structs", key)


def report_state(project, j, rel: str) -> dict:
    """{state: done | running | failed | none, files: {name: project path} when done, source: job | request}."""
    from .modelval import model_file
    p = resolve(project, rel)
    if _same(model_file(j), p) and all(j.find(n) for n in REPORT_FILES):
        return dict(state="done", source="job", id=_rel(project, p), files={n: _rel(project, j.find(n)) for n in REPORT_FILES})
    d = _report_dir(project, j, rel)
    got = {n: os.path.join(d, n) for n in REPORT_FILES}
    if all(os.path.exists(x) for x in got.values()):              # (and its figures, model map, FSC: the page's plots)
        extra = {n: _rel(project, os.path.join(d, n)) for n in sorted(os.listdir(d))
                 if n not in got and not n.startswith(("progress.json", "compute.log")) and not n.endswith(".part")}
        return dict(state="done", source="request", id=_rel(project, p), files=dict(extra, **{n: _rel(project, x) for n, x in got.items()}))
    try:
        with open(os.path.join(d, "progress.json"), encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        return dict(state="none", id=_rel(project, p))
    if st.get("state") == "running":
        from .project import is_process_alive
        if not is_process_alive(st.get("pid")):
            st.update(state="failed", error=st.get("error") or "the computation stopped")
    st["id"] = _rel(project, p)
    return st


def _progress(d: str, **kw):
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f"progress.json.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(kw, f)
    pathmap.replace(tmp, os.path.join(d, "progress.json"))


def start_report(project, j, rel: str) -> dict:
    """report_of in a process of its own (never in the dashboard's request threads), one per structure and job."""
    import subprocess
    import sys
    import time
    if getattr(project, "remote", False):
        raise ValueError("no reports on a cluster node")
    if j.status != "finished" or not j.find("report.json") or not j.find("model_trace.json"):
        raise ValueError(f"{j.name}: a finished model job with a report")
    st = report_state(project, j, rel)
    if st.get("state") in ("done", "running"):
        return st
    d = _report_dir(project, j, rel)
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with open(os.path.join(d, "compute.log"), "ab") as lg:
        from .oomguard import child_env
        pr = subprocess.Popen([sys.executable, "-m", "celeris.modelstructs", project.root, j.name, _rel(project, resolve(project, rel))],
                              stdout=lg, stderr=subprocess.STDOUT, env=child_env(env), start_new_session=True)
    _progress(d, state="running", pid=pr.pid, started=time.time())
    return report_state(project, j, rel)


class _Out:
    """The job-like target modelval.write_report writes through (out(name) -> a path in the cache folder)."""

    def __init__(self, d, j):
        self.d, self.name, self.params, self.id = d, j.name, {}, j.id

    def out(self, name):
        return os.path.join(self.d, name)


def report_of(project, j, rel: str, log=print) -> dict:
    """The structure scored in the job's map as the job's model was (section comment above); its files in the folder."""
    from . import modelval as mv
    from .voltools import _read
    p = resolve(project, rel)
    d = _report_dir(project, j, rel)
    with open(j.find("report.json"), encoding="utf-8") as f:
        S = (json.load(f).get("summary") or {})
    with open(j.find("model_trace.json"), encoding="utf-8") as f:
        T = json.load(f)
    map_rel = T.get("map") or S.get("map")
    if not map_rel:
        raise ValueError(f"{j.name}: its report names no map")
    mp = map_rel if os.path.isabs(map_rel) else project.abs(map_rel)
    vol, apix = _read(mp)
    origin = [float(x) for x in (T.get("origin") or S.get("origin_a") or [0, 0, 0])]
    h1 = h2 = None
    try:                                     # the job's half maps, when they are this map's (not a mirrored copy's)
        from .voltools import job_maps
        ref = (j.params or {}).get("map")
        if ref not in (None, "", 0):
            jm = job_maps(project, ref, int((j.params or {}).get("cls") or 0))
            if _same(jm["source"], mp) and jm["half1"] is not None and jm["map"].shape == vol.shape:
                h1, h2 = jm["half1"], jm["half2"]
    except Exception as e:                   # noqa: BLE001 - without half maps: FSC_work / free not given
        log(f"[structs] no half maps: {e}")
    m = mv.one_conformer(read(p))
    res = float(S.get("resolution_a") or 0.0)
    log(f"[structs] {_rel(project, p)}: {len(m)} atoms in {map_rel} at {res:g} A")
    r = mv.report(vol, m, apix, origin, h1, h2, res, 0, 3.0, True, None, S.get("contour"), True, log=log,
                  ccd=mv.project_ccd(project, log))
    r["summary"] = dict(r["summary"], model=_rel(project, p), map=map_rel, origin_a=origin,
                        scored_for=j.name, warnings=mv.warnings_for(r["summary"]))
    mv.write_report(project, _Out(d, j), r, p, mp, apix, origin, f"{os.path.basename(p)} in {j.name}'s map")
    mv.write_trace(os.path.join(d, "model_trace.json"), m, apix, origin, map_rel, r)
    return r["summary"]


def _main(argv=None):
    import argparse
    import time
    from .project import Project
    ap = argparse.ArgumentParser(description="a structure scored in a model job's map (the Structures panel's active one)")
    ap.add_argument("root")
    ap.add_argument("job")
    ap.add_argument("id", help="the structure: a path in the project")
    a = ap.parse_args(argv)
    prj = Project(a.root)
    j = prj.job(a.job)
    d = _report_dir(prj, j, a.id)
    t0 = time.time()
    _progress(d, state="running", pid=os.getpid(), started=t0)
    try:
        report_of(prj, j, a.id)
    except Exception as e:                   # noqa: BLE001 - said on the page
        _progress(d, state="failed", error=f"{type(e).__name__}: {e}")
        raise
    _progress(d, state="done", seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()
    _main()
