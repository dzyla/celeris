# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tools for editing a refined model (the Refine model page's Edit tab, on a modelzone.ZoneEngine; rotamer, peptide-flip
and rigid-body fitting as in Emsley et al. 2010, backrub as in Davis et al. 2006), and the model's list of problems kept
up to date as it is edited.

    chk = Checks(eng)                         # every residue checked once (the job's model and the edited one: ~1 s each for 8k atoms)
    chk.table()                               # residues with a problem now or in the job's model: each problem open / fixed / new
    chk.update(changed_atoms)                 # after an edit: only the residues near the moved atoms checked again
    rotamer_options(eng, r)                   # residue r's library rotamers, scored in the map (best first)
    pepflip_start(eng, r) / backrub_start(eng, r) / rotamer_start(eng, r, k)   # (zone, start coordinates) for a live refinement
    rigid_fit(eng, z)                         # the zone's moving atoms fitted as one rigid body: a proposal
    chain_residues(eng, r)                    # every residue of r's chain

The problems are the report's, judged by the report's own rule (modelgeom.residue_problems, kinds modelgeom.PROBLEMS):
Ramachandran outliers (and allowed, a minor kind), rotamer outliers, CaBLAM and C-alpha geometry outliers, C-beta deviations,
cis (cis-Pro a minor kind) and twisted peptides, bond and angle outliers over 4 sigma, clashes (MolProbity's all-atom rule), low Q (more than
0.3 below the expected at the resolution, where the report grades Q) and missing atoms. Q is computed in the engine's map
(the half map a use_half job refined against). Recomputing after an edit: the residues of the moved atoms, every residue
with an atom within CONTEXT_A of one (their clashes and Q change) and the sequence neighbours within SEQ_REACH (phi / psi,
CaBLAM), each in a sub-model of its residues, two residues either side and everything within CONTEXT_A, so an edit costs
~0.1 s, not a whole-model pass.

The tools move coordinates only (no atoms added or removed): each gives the coordinates a live refinement starts from
(modelzone.Live: the page shows it settle, the user pulls atoms, then Accept or Reject), or a proposal (rigid_fit).
  rotamers: the residue's Top8000 rotamers (and the 180 degree flip of Asn / Gln / His's last chi) built on its own N, CA, CB,
    ranked with the same occupancy-weighted density, chemical restraints, riding-H contacts and torsion prior as
    refinement, in a common fixed shell with the incumbent; the live refinement of the residue alone then fits it.
  pepflip: the peptide plane after residue r (C, O of r and N of r + 1) turned 180 degrees about the CA(r) - CA(r + 1) axis;
    the residues r - 1 .. r + 2 then refined live.
  backrub (Davis et al. 2006): residue r's CA, side chain and both neighbouring peptide planes turned about the CA(r - 1) -
    CA(r + 1) axis by -30 .. 30 degrees, each angle with r's best rotamer; the best map score kept, r - 1 .. r + 1 refined live.
  rigid body: rotation and shift of the moving atoms by Adam on the map term (z-weighted density at the atoms) and the
    contacts with the atoms around (no bonds or angles: the bonds across the zone's edge stretch, Refine afterwards heals them).
"""
from __future__ import annotations

import math
import os
from dataclasses import replace

import numpy as np
import torch

from . import pathmap
from .modelgeom import MINOR_KINDS, PROBLEM_KINDS as KINDS, PROBLEMS, Q_BELOW  # noqa: E402,F401 - the report's kinds

LABEL = {k: lab for k, lab, _h, _m in PROBLEMS}
HELP = {k: h for k, _l, h, _m in PROBLEMS}
CONTEXT_A = 5.0                     # a residue's clashes (vdW sums - 0.4 <= 3.2 A) and Q (neighbours within 4 A) need no more
SEQ_REACH = 2                       # CaBLAM of residue i reads the C-alphas of i - 2 .. i + 2
BACKRUB_DEG = tuple(range(-30, 31, 5))
# How the editor ranks a residue's library rotamers (rotamer_options: Auto-fit rotamer, the list, a mutation's start):
# "density" = Z-weighted map value of the side chain - 3 x squared overlaps with the other residues + 0.1 ln frequency;
# "energy" = the refinement's energy of each candidate in its shell (modelrefine.score_rotamer_candidates);
# "auto" = density at ROTAMER_DENSITY_RES_A or finer, energy at coarser maps. Measured (scripts/modelbuild_eval.py
# mutate --entry, 40 side chains cut to ALA and mutated back, chi1 within 40 deg / side chain within 1 A of the deposited,
# energy vs density): 6CVM chain A in EMD-7770 1.9 A 32, 30 vs 38, 32 of 40; 5VY5 A in EMD-8743 2.6 A 17, 14 vs 18, 17 of
# 21; 6VXX A in EMD-21452 2.8 A 29, 23 vs 33, 25 of 40; 3J5P A in EMD-5778 3.3 A 22, 9 vs 18, 8 of 39; bonds 0.005 -
# 0.007 A, angles 0.65 - 0.92 deg, no clash either way. Auto on these four: 111 and 83 of 140 (energy 100, 76; density
# 107, 82) - the 3.0 A switch rests on one map on its coarse side. "energy" alone was the rule from the whole-model
# rotamer work until this was measured: it took 6CVM's mutate-back from 19 to 15 of 20.
ROTAMER_RANK = os.environ.get("CELERIS_ROTAMER_RANK", "auto")
ROTAMER_DENSITY_RES_A = 3.0


def rotamer_rank(eng) -> str:
    """The ranking used on this engine's map: ROTAMER_RANK, "auto" resolved by the map's resolution."""
    if ROTAMER_RANK in ("density", "energy"):
        return ROTAMER_RANK
    return "density" if 0 < float(getattr(eng, "res", 0.0) or 0.0) <= ROTAMER_DENSITY_RES_A else "energy"


def _np(t) -> np.ndarray:
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


# ------------------------------------------------------------------------------------------------- the list of problems
def residue_keys(model) -> np.ndarray:
    """chain:number per residue (the name left out: a mutated residue keeps its key), as the edits' bookkeeping keys them."""
    from . import modelgeom as mg
    r = mg.residues(model)
    return np.char.add(np.char.add(r["chain"].astype(str), ":"), r["num"].astype(str))


def numbers_key(eng) -> str:
    """The job's model, map, resolution and the source of the code that measures them, hashed: the key of the numbers
    kept in the edit folder (base_cached, now_cached) - an update of that code recomputes them."""
    import hashlib
    import os
    key = getattr(eng, "_base_key", None)
    if key is None:
        h = hashlib.blake2b(digest_size=20)
        m0 = eng.model0
        for a in (eng.T0.x0, m0.xyz, m0.b, m0.occ, m0.element, m0.name, m0.resname, m0.chain, m0.resseq, m0.het, m0.altloc):
            _hash_array(h, a)
        v = eng.vol.detach().float().cpu().contiguous().numpy()
        h.update(str((v.shape, float(eng.apix), tuple(np.asarray(eng.origin, float).ravel()), float(eng.res))).encode())
        h.update(v.tobytes())
        here = os.path.dirname(os.path.abspath(__file__))
        for f in ("modeltools.py", "modelgeom.py", "modelh.py", "modelval.py", "modelstats.py", "restraints.py"):
            try:
                with open(os.path.join(here, f), "rb") as fh:
                    h.update(fh.read())
            except OSError:
                pass
        key = eng._base_key = h.hexdigest()
    return key


def _hash_array(h, a):
    a = np.ascontiguousarray(a)
    h.update(str((a.dtype, a.shape)).encode())
    h.update(a.astype(str).tobytes() if a.dtype == object else a.tobytes())


def _read_store(path: str) -> dict:
    """A cache file of the edit folder (a dict), {} when there is none or it cannot be read. Read by
    safeload.pickle_load: the folder is the project's, which others may write - arrays, plain values, the restraints'
    Topology and a Model are rebuilt, a file naming any other callable is not a cache."""
    import pickle
    from . import modelval, restraints
    from .safeload import pickle_load
    try:
        with open(path, "rb") as fh:
            store = pickle_load(fh, (restraints.Topology, modelval.Model))
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError, TypeError, IndexError,
            KeyError):
        return {}
    return store if isinstance(store, dict) else {}


def _write_store(path: str, store: dict | bytes):
    """Temp file + replace (a reader never sees half a file)."""
    import os
    import pickle
    data = store if isinstance(store, bytes) else pickle.dumps(store, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        pathmap.replace(tmp, path)
    except OSError:
        pass


def base_cached(eng, kind: str, make):
    """The job's model's numbers `kind` (they never change for a worker's job): made once per job and kept in its edit
    folder (base_numbers.pkl), keyed by numbers_key. A new editing process read them in 0 s instead of ~3 s on 4 CPU
    threads (beta-gal, 33k atoms: the problems list with Q of every atom, and the model map's CC). make None: the kept
    value or None, nothing made."""
    import os
    path = os.path.join(getattr(eng, "edit_path", "") or "", "base_numbers.pkl")
    key = numbers_key(eng)
    store = {}
    if getattr(eng, "edit_path", ""):
        store = _read_store(path)
        if store.get("key") != key:
            store = {"key": key}
        if kind in store:
            return store[kind]
    if make is None:                           # (only a look: None when not kept)
        return None
    value = make()
    if getattr(eng, "edit_path", ""):
        store[kind] = value
        _write_store(path, store)
    return value


NOW_FILE = "now_numbers.pkl"


def now_key(eng) -> str:
    """The model as edited now (coordinates, B, occupancies, names, its topology) on top of numbers_key."""
    import hashlib
    h = hashlib.blake2b(digest_size=20)
    h.update(numbers_key(eng).encode())
    m = eng.model
    occ = np.asarray(eng._occ_now() if hasattr(eng, "_occ_now") else m.occ).astype(np.asarray(m.occ).dtype)   # (as edited:
                                                                                             # a split residue's)
    for a in (eng.x, eng.b, occ, m.element, m.name, m.resname, m.chain, m.resseq, m.het, m.altloc, eng.T.atom_res):
        _hash_array(h, a)
    h.update(repr((float(eng.atom_radius), int(eng.nres))).encode())
    return h.hexdigest()


NOW_ARRAYS = ("now_mm.npy", "now_c.npy")   # the model map and the mask's count beside NOW_FILE (raw arrays, not pickled:
# a 122k-atom model's box of 408^3 voxels is 270 + 135 MB - a pickle of them took a copy in memory to write and to read)


def now_cached(eng) -> dict:
    """The edited model's numbers as an earlier editing process left them for these coordinates (now_store): {checks:
    (now, qnow, mnow), cc: ModelCC.state()}, or {} (another model, or none kept). Read once per engine and only while
    the engine's coordinates are the ones it opened with; the model map's arrays are memory-mapped (ModelCC copies them)."""
    import os
    if getattr(eng, "_now_cache", None) is None:
        eng._now_cache = {}
        if getattr(eng, "edit_path", ""):
            st = _read_store(os.path.join(eng.edit_path, NOW_FILE))
            if st.get("key") and st.get("key") == now_key(eng):
                if st.get("cc_meta") is not None:      # (the arrays in files of their own)
                    try:
                        mm, c = (np.load(os.path.join(eng.edit_path, f), mmap_mode="r", allow_pickle=False) for f in NOW_ARRAYS)
                        n = int(st["cc_meta"]["n"])
                        if mm.size == n ** 3 and c.size == n ** 3:
                            st["cc"] = dict(st["cc_meta"], MM=mm, C=c)
                    except (OSError, ValueError):
                        pass
                eng._now_cache = st
                eng._now_saved = st["key"]     # (kept already: a worker that ends needs not measure it again)
    c = eng._now_cache
    if c and c.get("key") != now_key(eng):
        c = eng._now_cache = {}
    return c


def _write_now(path: str, meta: dict, arrays: tuple):
    """NOW_ARRAYS first, then the small pickle whose key names them (a reader checks the key, then the arrays' size)."""
    import os
    d = os.path.dirname(path)
    try:
        for f, a in zip(NOW_ARRAYS, arrays):
            tmp = os.path.join(d, f"{f}.{os.getpid()}.tmp.npy")
            np.save(tmp, a)
            pathmap.replace(tmp, os.path.join(d, f))
    except OSError:
        return
    _write_store(path, meta)


def now_store(eng, fresh: bool = False) -> bool:
    """Keep the edited model's problems list and model map (eng.checks, eng.cc) for the next editing process of this job
    (NOW_FILE + NOW_ARRAYS in the edit folder; one model, the newest). fresh: measured again here from the coordinates
    alone (a worker that ends: the incremental lists are not trusted to equal a whole pass). False: nothing kept (no edit
    folder, nothing measured, or kept already)."""
    import os
    from . import modelstats as ms
    if not getattr(eng, "edit_path", ""):
        return False
    key = now_key(eng)
    if getattr(eng, "_now_saved", None) == key or (fresh and now_cached(eng).get("key") == key):
        return False
    if fresh:
        eng._now_cache = {}
        ch = Checks(eng, use_cache=False)
        cc = ms.ModelCC(eng)
    else:
        ch, cc = eng.checks, getattr(eng, "cc", None)
        if ch is None or cc is None:
            return False
    st = cc.state()                            # (copies, taken under the model map's lock)
    arrays = (st.pop("MM"), st.pop("C"))
    meta = dict(key=key, checks=(dict(ch.now), dict(ch.qnow), dict(ch.mnow)), cc_meta=st)
    path = os.path.join(eng.edit_path, NOW_FILE)
    if fresh:                                  # (a worker that ends: written before it does)
        _write_now(path, meta, arrays)
    else:                                      # (written while the page gets its answer)
        from . import bgthreads                # (finished at exit: no file of the pair left half written)
        bgthreads.start(_write_now, args=(path, meta, arrays), name="now-store")
    eng._now_saved = key
    return True


class Checks:
    """Per residue, its problems and numbers in the job's model (`base`, keyed by chain:number, so that residues added or
    removed by the edits keep the others matched) and now (`now`, by residue index of the engine's present topology).

    Numbers per residue (`metrics`): Ramachandran class (modelgeom: 2 favoured, 1 allowed, 0 outlier, -1 not rated),
    rotamer percentile (Top8000), the sum and count of its atoms' Q, its clash pairs (atom keys: modelgeom.clashes -
    MolProbity's all-atom clashes, the hydrogens placed on the sub-model checked), its atoms counted for the
    clashscore (hydrogens too); `summary` adds them up for the whole model (live statistics): its clash_score is
    MolProbity's clashscore of the model (clash_kind "all-atom")."""

    def __init__(self, eng, use_cache: bool = True, snap: dict | None = None):
        """snap: the model as a copy taken under the editing worker's read lock (modelrecheck.Rechecker.build: the first
        list made off the lock) - {x, T, model, clean (no edit since the job's model), cache (now_cached's checks)};
        default the engine's present model."""
        from . import modelval as mv
        self.eng = eng
        self.fresh = False                     # measured here (not the job's model's, nor kept by an earlier process)
        self.q_exp = mv.expected_q(eng.res)
        self.q_grade = mv.q_expected_graded(eng.res)    # (low Q only where the report grades Q: 1.5 - 5 A)
        base = getattr(eng, "_checks_base", None)
        if base is None:                       # the job's model, once per job (the engine's first topology; base_cached)
            def make():
                T0, m0 = eng.T0, eng.model0
                keys0 = residue_keys(m0)
                p, q, m = self._compute(np.arange(len(T0.res_name)), np.asarray(T0.x0, np.float64), T0, m0)
                return ({keys0[r]: v for r, v in p.items()}, {keys0[r]: v for r, v in q.items()}, {keys0[r]: v for r, v in m.items()})
            base = eng._checks_base = base_cached(eng, "checks", make)
        self.base, self.qbase, self.mbase = base
        if snap is None:
            snap = dict(x=eng.x, T=eng.T, model=eng.model, clean=eng.topo == 0 and not len(eng.changed_atoms()),
                        cache=now_cached(eng).get("checks") if use_cache else None)
        self.bind(snap["T"], snap["model"])
        if snap["clean"]:
            self.now = {r: self.base[k] for r, k in enumerate(self.rkey) if k in self.base}
            self.qnow = {r: self.qbase[k] for r, k in enumerate(self.rkey) if k in self.qbase}
            self.mnow = {r: self.mbase[k] for r, k in enumerate(self.rkey) if k in self.mbase}
        else:
            kept = snap.get("cache") if use_cache else None
            if kept is not None:                  # (an earlier editing process measured this very model: now_store)
                self.now, self.qnow, self.mnow = (dict(d) for d in kept)
                self.fresh = False
            else:
                T_ = snap["T"]
                self.now, self.qnow, self.mnow = self._compute(np.arange(len(T_.res_name)), snap["x"], T_, snap["model"], tt=self.tt)
                self.fresh = True

    def bind(self, T=None, model=None):
        """The engine's present topology (or T / model: a copy's): residue keys, names, the restraints' tensors."""
        from . import modelgeom as mg
        from . import restraints as rs
        eng = self.eng
        T = eng.T if T is None else T
        model = eng.model if model is None else model
        r = mg.residues(model)
        if len(r["key"]) != len(T.res_name) or not np.array_equal(r["atom_res"], T.atom_res):
            raise ValueError("the model's residues do not match its restraints' (cannot check it)")
        self.key, self.chain, self.name = r["key"].astype(str), r["chain"].astype(str), r["name"].astype(str)
        self.skip = np.isin(self.name, mg.WATER)
        self.tt = rs.Tensors(T, torch.device("cpu"))
        self.rkey = np.char.add(np.char.add(r["chain"].astype(str), ":"), r["num"].astype(str))   # (last: its identity
        self.T = T                                                                                # says which topology)

    def remap(self, old_rkey: np.ndarray):
        """The engine's topology changed (residues added, removed or renamed): the entries moved to the new residue indices
        by key (the caller then checks again the residues near the change)."""
        self.bind()
        new = {k: r for r, k in enumerate(self.rkey)}
        mv_ = lambda d: {new[old_rkey[r]]: v for r, v in d.items() if r < len(old_rkey) and old_rkey[r] in new}   # noqa: E731
        self.now, self.qnow, self.mnow = mv_(self.now), mv_(self.qnow), mv_(self.mnow)

    # -------------------------------------------------------------- one pass
    @staticmethod
    def near(points, x, T) -> np.ndarray:
        """The residues an edit at these places (A) can change (update's rule: a residue with an atom within CONTEXT_A of
        a place, and its sequence neighbours to SEQ_REACH) at coordinates x of topology T."""
        from scipy.spatial import cKDTree
        P = np.asarray(points, np.float64).reshape(-1, 3)
        nres = len(T.res_name)
        if not len(P) or not T.n:
            return np.zeros(0, np.int64)
        near = cKDTree(np.asarray(x, np.float64)).query_ball_point(P, CONTEXT_A)
        aa = np.unique(np.concatenate([np.asarray(a, np.int64) for a in near] + [np.zeros(0, np.int64)]))
        if not len(aa):
            return np.zeros(0, np.int64)
        rr = np.unique(T.atom_res[aa])
        rr = np.unique(np.concatenate([rr + d for d in range(-SEQ_REACH, SEQ_REACH + 1)]))   # (phi / psi, CaBLAM)
        return rr[(rr >= 0) & (rr < nres)]

    def put(self, rr, now: dict, q: dict, met: dict):
        """These residues' entries replaced by a check's (an empty one: nothing wrong any more). New dicts, each put in at
        once: a reader on another thread holds either the old one or the new one, never one being changed."""
        drop = {int(r) for r in np.asarray(rr, np.int64).tolist()}
        for name, new in (("now", now), ("qnow", q), ("mnow", met)):
            d = {r: v for r, v in getattr(self, name).items() if r not in drop}
            d.update(new)
            setattr(self, name, d)

    def _context(self, res: np.ndarray, x: np.ndarray, T) -> np.ndarray:
        from scipy.spatial import cKDTree
        nres = len(T.res_name)
        if len(res) == nres:
            return np.arange(T.n)
        core = np.flatnonzero(np.isin(T.atom_res, res))
        near = cKDTree(x).query_ball_point(x[core], CONTEXT_A)
        near = np.unique(np.concatenate([core] + [np.asarray(a, np.int64) for a in near]))
        rr = np.unique(np.concatenate([T.atom_res[near]] + [res + d for d in range(-SEQ_REACH, SEQ_REACH + 1)]))
        rr = rr[(rr >= 0) & (rr < nres)]
        return np.flatnonzero(np.isin(T.atom_res, rr))

    def _compute(self, res, x, T=None, model=None, tt=None) -> tuple[dict, dict, dict]:
        """Problems {residue: {kind: text}}, Q {residue: mean Q} and numbers {residue: metrics} of these residues at
        coordinates x (of topology T, model: the engine's present ones by default; tt: T's restraint tensors when the
        caller has them). A check on the re-check thread (modelrecheck) stops at its checkpoints when an edit supersedes it."""
        from .modelrecheck import checkpoint
        from . import modelgeom as mg
        from . import modelval as mv
        from . import modelzone as mz
        from . import restraints as rs
        eng = self.eng
        T = eng.T if T is None else T
        model = eng.model if model is None else model
        res = np.unique(np.asarray(res, np.int64))
        x = np.asarray(x, np.float64)
        ctx = self._context(res, x, T)
        sub = replace(mv.subset(model, ctx), xyz=x[ctx])
        checkpoint()
        g = mg.geometry(sub, ccd=getattr(eng, "ccd", None))      # (clashes: MolProbity's, hydrogens placed on the sub-model)
        checkpoint()
        gres = T.atom_res[ctx[g["residues"]["start"]]]
        pos = {int(r): k for k, r in enumerate(gres)}
        qa = mz.q_scores(eng, sub)
        qres, qsum = {}, {}
        ar = T.atom_res[ctx]
        want = np.isin(ar, res)
        if want.any():
            rr, inv = np.unique(ar[want], return_inverse=True)
            v = qa[want].astype(np.float64)
            ok = np.isfinite(v)
            s = np.bincount(inv[ok], v[ok], minlength=len(rr))
            n = np.bincount(inv[ok], minlength=len(rr))
            qres = {int(r): (float(s[k] / n[k]) if n[k] else None) for k, r in enumerate(rr)}
            qsum = {int(r): (float(s[k]), int(n[k])) for k, r in enumerate(rr)}
        checkpoint()
        if tt is None:
            tt = self.tt if T is getattr(self, "T", None) and hasattr(self, "tt") else rs.Tensors(T, torch.device("cpu"))
        with torch.no_grad():
            rot = rs.rotamer_values(mg.validation_tensors(tt, x), torch.as_tensor(x, dtype=torch.float32))
        rot_pct = {}
        for _k, (rr_, val) in rot.items():
            for a, b in zip(_np(rr_).tolist(), _np(val).tolist()):
                rot_pct[int(a)] = float(b)
        # clash pairs by atom keys (chain:number:atom - a hydrogen's own name, so two hydrogens of one carbon are two
        # clashes, as MolProbity counts), each pair under both of its residues; the atoms the score is per 1000 of
        # (hydrogens counted, waters not) per residue
        rk = residue_keys(sub)
        sr = mg.residues(sub)["atom_res"]
        cl = g["clash"]
        cnames = cl.get("names") or [(str(sub.name[int(i)]).strip(), str(sub.name[int(j)]).strip()) for i, j, _ in cl["pairs"]]
        pairs = {}
        for (i, j, _ov), (ni, nj) in zip(cl["pairs"], cnames):
            i, j = int(i), int(j)
            pk = tuple(sorted((f"{rk[sr[i]]}:{ni}", f"{rk[sr[j]]}:{nj}")))
            for a in (i, j):
                pairs.setdefault(int(T.atom_res[ctx[a]]), set()).add(pk)
        nclash = np.zeros(len(T.res_name), int)
        nclash[gres] = np.asarray(cl["atoms_per_residue"], int)
        self.clash_kind = cl["kind"]
        # the report's residue table for the sub-model (modelval.report's columns), judged by modelgeom.residue_problems
        from . import cablam as cb
        gr = g["residues"]
        tres = gres                                              # each sub-model residue's index in T
        ca_at, cbd = mg.cbeta_deviations(T, x)
        cb_of = dict(zip(T.atom_res[ca_at].tolist(), cbd.tolist()))
        try:
            cab = cb.validate(sub, gr)
        except Exception:                                        # noqa: BLE001 - as the report: no CaBLAM, no flag
            cab = dict(cablam=np.full(len(tres), np.nan), ca_level=np.full(len(tres), np.nan))
        t = dict(name=gr["name"], rama=g["rama"], rama_class=g["rama_class"], phi=g["phi"], psi=g["psi"], omega=g["omega"],
                 cis=g["cis"], cis_pro=g["cis_pro"], bond_out=g["bond_out"], bond_wz=g["bond_wz"], bond_ww=g["bond_ww"],
                 angle_out=g["angle_out"], angle_wz=g["angle_wz"], angle_ww=g["angle_ww"], clashes=g["clashes"],
                 missing=g["missing_atoms"], missing_names=g["missing_names"], cablam=cab["cablam"], cablam_ca=cab["ca_level"],
                 pucker=g["pucker"], pucker_what=g["pucker_what"],
                 rotamer=[rot_pct.get(int(r)) for r in tres], cbeta_dev=[cb_of.get(int(r)) for r in tres],
                 q=[qres.get(int(r)) for r in tres])
        t.update(self._disulfides(T, model, x, tres))
        out, met = {}, {}
        for r in res.tolist():
            if r not in pos:
                continue
            k = pos[r]
            met[r] = dict(rama=int(g["rama"][k]), rot=rot_pct.get(r), q=qsum.get(r, (0.0, 0)), clash=pairs.get(r, set()),
                          atoms=int(nclash[r]))
            if self._skip(T, r):
                continue
            f = mg.residue_problems(t, k, self.q_grade)
            if f:
                out[r] = f
        return out, qres, met

    def _disulfides(self, T, model, x, tres) -> dict:
        """The residue table's disulfide columns (disulfide.COLUMNS) for residues tres of topology T at x: bonded = T's
        pairs; a pair the job's model bonded and the edits broke is not listed as one to form (the user's choice)."""
        from . import disulfide as ds
        c = getattr(T, "_ss_cache", None)
        if c is None:                          # (per topology: the cysteines and the residue keys)
            c = T._ss_cache = (ds.cysteines(model), residue_keys(model))
        C, keys = c
        if not C:
            return {}
        S = ds.survey(model, x, bonded=T.ss, ignore=set(self.eng.T0.ss) - set(T.ss), C=C)
        return ds.columns(S, [keys[int(r)] for r in tres])

    @staticmethod
    def _skip(T, r: int) -> bool:
        from . import modelgeom as mg
        return str(T.res_name[r]) in mg.WATER

    # -------------------------------------------------------------- the page's list
    def entry(self, r: int) -> dict:
        k = self.rkey[r] if r < len(self.rkey) else None
        b, n = self.base.get(k, {}), self.now.get(r, {})
        if k is not None and b and str(self.key[r]).rsplit(":", 1)[-1] != self._base_name(k):
            b = {}                             # a mutated residue: the job's residue there was another one
        items = []
        for kk in KINDS:
            if kk in n:
                items.append(dict(kind=kk, text=n[kk], status="open" if kk in b else "new"))
            elif kk in b:
                items.append(dict(kind=kk, text=b[kk], status="fixed"))
            if items and items[-1]["kind"] == kk and kk in MINOR_KINDS:
                items[-1]["minor"] = True      # (listed, not a problem: the status below leaves it out)
        major = [i for i in items if not i.get("minor")]
        st = "new" if any(i["status"] == "new" for i in major) else "open" if any(i["status"] == "open" for i in major) else "fixed"
        q, q0 = self.qnow.get(r), self.qbase.get(k)
        return dict(r=int(r), key=str(self.key[r]), q=None if q is None else round(q, 3), q0=None if q0 is None else round(q0, 3),
                    items=items, status=st if major else "")

    def _base_name(self, k: str) -> str:
        names = getattr(self.eng, "_base_names", None)
        if names is None:
            from . import modelgeom as mg
            r = mg.residues(self.eng.model0)
            names = self.eng._base_names = dict(zip(residue_keys(self.eng.model0).tolist(), r["name"].astype(str).tolist()))
        return names.get(k, "")

    def _rows(self) -> list:
        idx = {k: r for r, k in enumerate(self.rkey)}
        return sorted(set(self.now) | {idx[k] for k in self.base if k in idx})

    def table(self) -> dict:
        return dict(items=[self.entry(r) for r in self._rows()], counts=self.counts(), q_expected=self.q_exp, kinds=list(KINDS),
                    labels=LABEL, help=HELP, minor=list(MINOR_KINDS))

    def counts(self) -> dict:
        """Problems open / fixed / new (the minor kinds left out)."""
        c = dict(open=0, fixed=0, new=0)
        for r in self._rows():
            for i in self.entry(r)["items"]:
                if not i.get("minor"):
                    c[i["status"]] += 1
        return c

    def update(self, atoms, left=None) -> dict:
        """Check again the residues an edit of these atoms can change; their entries (an empty one: nothing wrong any more).
        left: places (A) atoms left (ZoneEngine.take_left: an atom moved away, a water or side chain removed) - the residues
        near them are checked again too (their clashes and Q counted the atom that was there)."""
        from scipy.spatial import cKDTree
        eng, T = self.eng, self.eng.T
        atoms = np.unique(np.asarray(atoms, np.int64))
        atoms = atoms[(atoms >= 0) & (atoms < T.n)]
        left = np.zeros((0, 3)) if left is None else np.asarray(left, np.float64).reshape(-1, 3)
        if (not len(atoms) and not len(left)) or not T.n:
            return dict(items=[], counts=self.counts(), residues=[])
        x = eng.x
        tree = cKDTree(x)
        near = tree.query_ball_point(x[atoms], CONTEXT_A) if len(atoms) else []
        if len(left):
            near = list(near) + list(tree.query_ball_point(left, CONTEXT_A))
        aa = np.unique(np.concatenate([atoms] + [np.asarray(a, np.int64) for a in near]))
        rr = np.unique(T.atom_res[aa])
        rr = np.unique(np.concatenate([rr + d for d in range(-SEQ_REACH, SEQ_REACH + 1)]))   # (phi / psi, CaBLAM)
        rr = rr[(rr >= 0) & (rr < eng.nres)]
        if not len(rr):
            return dict(items=[], counts=self.counts(), residues=[])
        self.put(rr, *self._compute(rr, x))
        return dict(items=[self.entry(int(r)) for r in rr.tolist()], counts=self.counts(), residues=[int(r) for r in rr])

    # -------------------------------------------------------------- numbers: the whole model, a zone
    @staticmethod
    def _sum(mets) -> dict:
        from . import restraints as rs
        mets = list(mets)
        rated = [m["rama"] for m in mets if m["rama"] >= 0]
        rot = [m["rot"] for m in mets if m.get("rot") is not None]
        qs = sum(m["q"][0] for m in mets)
        qn = sum(m["q"][1] for m in mets)
        pairs = set()
        for m in mets:
            pairs |= m["clash"]
        atoms = sum(m["atoms"] for m in mets)
        out_r = sum(1 for v in rot if v < rs.ROT_OUTLIER)
        return dict(q=qs / qn if qn else None, rama_residues=len(rated),
                    rama_favoured_pct=100.0 * sum(1 for v in rated if v == 2) / len(rated) if rated else None,
                    rama_outliers=sum(1 for v in rated if v == 0),
                    rama_outliers_pct=100.0 * sum(1 for v in rated if v == 0) / len(rated) if rated else None,
                    rotamers=len(rot), rotamer_outliers=out_r,
                    rotamer_outliers_pct=100.0 * out_r / len(rot) if rot else None,
                    clashes=len(pairs), clash_score=1000.0 * len(pairs) / atoms if atoms else None)

    def _summed(self, mets) -> dict:
        return dict(self._sum(mets), clash_kind=getattr(self, "clash_kind", "all-atom"))

    def summary(self, residues=None, base: bool = False) -> dict:
        """The numbers added up over these residues (default every residue), now or in the job's model."""
        if base:
            return self._summed(self.mbase.values())
        if residues is None:
            return self._summed(self.mnow.values())
        return self._summed(self.mnow[int(r)] for r in residues if int(r) in self.mnow)


# ------------------------------------------------------------------------------------------------- residues
def chain_residues(eng, r: int) -> np.ndarray:
    """Every residue of residue r's chain (waters left out)."""
    from . import modelgeom as mg
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    nm = np.asarray(eng.T.res_name).astype(str)
    return np.flatnonzero((ch == ch[int(r)]) & ~np.isin(nm, mg.WATER))


def bonded_next(eng, r: int) -> bool:
    """Residue r + 1 follows r in the chain (C(r) - N(r + 1) < 2 A)."""
    T = eng.T
    if r + 1 >= eng.nres:
        return False
    a, b = T.res_atoms[r], T.res_atoms[r + 1]
    if "C" not in a or "N" not in b:
        return False
    return float(np.linalg.norm(eng.x[a["C"]] - eng.x[b["N"]])) < 2.0


def _rot(p, o, u, th):
    u = u / np.linalg.norm(u)
    v = p - o
    return o + v * math.cos(th) + np.cross(u, v) * math.sin(th) + u[None] * (v @ u)[:, None] * (1 - math.cos(th))


def _dih(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return math.degrees(math.atan2(np.cross(b1, v) @ w, v @ w))


# ------------------------------------------------------------------------------------------------- rotamers
def no_rotamers(eng, r: int) -> str:
    """Why residue r's side chain cannot be turned to library rotamers ('' when it can) - the one rule for op rotamers
    (an empty list with this note) and _side (raises it): not a standard amino acid with chi angles, Pro, no library
    entry, or a side chain with atoms missing (a truncated Lys / Arg of a deposited model)."""
    return _turnable(eng, r)[0]


def _turnable(eng, r: int):
    """(why not or '', name, library rotamer rows, the monomer's atom names and bonds, local atom names N CA CB side...)."""
    from .restraints import CHI, library
    T = eng.T
    name = str(T.res_name[r])
    if name not in CHI or name == "PRO":
        return f"{name}: no rotamers to choose (standard amino acids with chi angles, not Pro)", name, None, None, None, None
    lib = library()
    mon = lib["monomers"].get(name)
    rows = lib["rotamers"].get(name, [])
    if mon is None or not rows:
        return f"{name}: no rotamer library entry", name, None, None, None, None
    names = list(mon["atoms"])
    bonds = [(mon["atoms"][a], mon["atoms"][b]) for a, b, _, _ in mon["bonds"]]
    local = ["N", "CA", "CB", *[a for a in names if a not in ("N", "CA", "C", "O", "CB")]]
    at = T.res_atoms[r]
    have = sum(a in at for a in local)
    if have < len(local):
        return f"{name}: side chain incomplete ({have} of {len(local)} atoms); rebuild it first", name, rows, names, bonds, local
    return "", name, rows, names, bonds, local


def _side(eng, r: int):
    """(library name, the side chain's atom names beyond CB, the chi definitions with the atoms each turns, global atom
    indices of N, CA, CB, side...)."""
    from . import modelrefine as mr
    from .restraints import CHI
    why, name, rows, names, bonds, local = _turnable(eng, r)
    if why:
        raise ValueError(why)
    at = eng.T.res_atoms[r]
    pos = {a: i for i, a in enumerate(local)}
    chis = []
    for c in CHI[name]:
        a, b, c2, d = c.split()
        mv_ = [pos[q] for q in mr._downstream(bonds, local, b, c2) if q in pos]
        chis.append((pos[a], pos[b], pos[c2], pos[d], np.asarray(mv_, np.int64)))
    return name, rows, chis, np.asarray([at[a] for a in local], np.int64)


def _build(P0: np.ndarray, chis, mus_deg) -> np.ndarray:
    P = P0.copy()
    for (i0, i1, i2, i3, mv_), mu in zip(chis, mus_deg):
        cur = _dih(P[i0], P[i1], P[i2], P[i3])
        P[mv_] = _rot(P[mv_], P[i1], P[i2] - P[i1], math.radians(mu - cur))
    return P


def _scoring_energy(eng):
    """An Energy of the engine's topology for score_rotamer_candidates (which uses its topology, weights and atom
    weights), made once per topology: a backrub scored 13 rotamer sets, each building the whole model's Energy."""
    from . import modelrefine as mr
    c = getattr(eng, "_score_energy", None)
    if c is None or c[0] is not eng.T:
        c = (eng.T, mr.Energy(eng.T, eng.dev, weights=getattr(eng, "weights", None)))
        eng._score_energy = c
    if getattr(eng, "cdl", False):                  # the shells' backbone targets = the zones' (a CDL job's) at the
        from . import restraints as rs              # present coordinates (ZoneEngine.geometry's rule)
        E = c[1]
        if not getattr(E, "_cdl_tried", False):
            E._cdl_tried = True
            rs.cdl_setup(E.tt, eng.T)
        if getattr(E.tt, "cdl", None) is not None:
            rs.cdl_update(E.tt, torch.as_tensor(eng.x, dtype=torch.float32).to(eng.dev))
    return c[1]


def _host_tensors(eng):
    """restraints.Tensors of the engine's topology on the CPU, made once per topology (rotamer percentiles)."""
    from . import restraints as rs
    c = getattr(eng, "_host_tt", None)
    if c is None or c[0] is not eng.T:
        c = (eng.T, rs.Tensors(eng.T, torch.device("cpu")))
        eng._host_tt = c
    return c[1]


def _score(eng, r: int, idx: np.ndarray, cands: np.ndarray, x: np.ndarray, freqs: np.ndarray):
    """(map, clash, score) per candidate side chain (K, S, 3): as mr.rotamer_search."""
    from . import modelrefine as mr
    from .restraints import RADII
    T = eng.T
    side = idx[3:]
    zz = np.asarray([mr.Z.get(T.el[i], 6) for i in side], np.float64)
    q = torch.as_tensor(cands.reshape(-1, 3), device=eng.dev, dtype=torch.float32)
    with torch.no_grad():
        rho = _np(eng.level.rho(q)).astype(np.float64).reshape(cands.shape[:2])
    ms = (rho * zz).sum(1) / zz.sum()
    env = np.flatnonzero((T.atom_res != r) & (np.linalg.norm(x - x[idx[1]], axis=1) < 14.0))
    rad = np.asarray([RADII.get(e, 1.6) for e in T.el], np.float64)
    d = np.linalg.norm(cands[:, :, None] - x[env][None, None], axis=3)                      # (K, S, E)
    ov = np.maximum(0.0, rad[side][None, :, None] + rad[env][None, None] - 0.75 - d)
    cl = (ov ** 2).sum((1, 2))
    if rotamer_rank(eng) == "density":
        return ms, cl, ms - 3.0 * cl + 0.1 * np.log(np.maximum(freqs, 1e-3))
    energy = _scoring_energy(eng)
    es, _ = mr.score_rotamer_candidates(energy, torch.as_tensor(x, device=eng.dev, dtype=torch.float32), eng.level,
                                        side, torch.as_tensor(cands, device=eng.dev, dtype=torch.float32), eng.weight)
    return ms, cl, -es


def rotamer_options(eng, r: int, x: np.ndarray | None = None) -> dict:
    """Residue r's library rotamers built on its N, CA, CB (and Asn / Gln / His with the last chi turned 180 degrees),
    each scored in the map; best first, with the present conformation's score."""
    from . import modelgeom as mg
    from . import restraints as rs
    x = eng.x if x is None else x
    name, rows, chis, idx = _side(eng, r)
    tt = mg.validation_tensors(_host_tensors(eng), x)
    swap = None
    if name in ("LEU", "VAL") and name in tt.chi:      # the library's chi ends at the IUPAC first methyl, either name
        atoms, *_, res = tt.chi[name]
        end = atoms[res == r, -1, -1]
        if len(end):
            first = int(np.flatnonzero(idx == int(end[0]))[0])
            if first != chis[-1][3]:
                swap = [chis[-1][3], first]
            chis[-1] = (*chis[-1][:3], first, chis[-1][4])
    P0 = x[idx]
    names, freqs, mus = [], [], []
    for row in rows:
        names.append(str(row[0]))
        freqs.append(float(row[1]))
        mus.append([float(m) for m in row[2]])
    if name in ("ASN", "GLN", "HIS"):
        for k in range(len(rows)):
            m2 = list(mus[k])
            m2[-1] += 180.0
            names.append(names[k] + " flipped")
            freqs.append(freqs[k])
            mus.append(m2)
    cands = np.stack([_build(P0, chis, m)[3:] for m in mus])
    both, xs = np.concatenate([cands, P0[None, 3:]]), x
    if swap:
        # methyls named the other way round (a legacy Leu / Val): scored with the two positions exchanged, so the
        # refinement's energy (its rotamer term ends at the named CD1 / CG1, its angle targets differ by name) sees
        # the IUPAC arrangement and the ranking does not depend on the labels; map and clashes are the same either way
        a, b = swap
        both = both.copy()
        both[:, [a - 3, b - 3]] = both[:, [b - 3, a - 3]]
        xs = x.copy()
        xs[idx[[a, b]]] = xs[idx[[b, a]]]
    all_ms, all_cl, all_sc = _score(eng, r, idx, both, xs, np.r_[freqs, 1.0])
    ms, cl, sc = all_ms[:-1], all_cl[:-1], all_sc[:-1]
    ms0, cl0, sc0 = all_ms[-1:], all_cl[-1:], all_sc[-1:]
    now = [_dih(*P0[list(c[:4])]) for c in chis]
    with torch.no_grad():
        rv = rs.rotamer_values(tt, torch.as_tensor(x, dtype=torch.float32))
    pct = None
    for _k, (rr, val) in rv.items():
        rr = _np(rr)
        if (rr == r).any():
            pct = float(_np(val)[np.flatnonzero(rr == r)[0]])
    order = np.argsort(-sc)
    opts = [dict(index=int(k), name=names[k], freq=round(freqs[k], 4), chis=[round(v, 1) for v in mus[k]],
                 map=round(float(ms[k]), 3), clash=round(float(cl[k]), 3), score=round(float(sc[k]), 3)) for k in order]
    eng._rotamers = (int(r), cands, idx)
    return dict(residue=int(r), name=name, options=opts,
                current=dict(chis=[round(v, 1) for v in now], map=round(float(ms0[0]), 3), clash=round(float(cl0[0]), 3),
                             score=round(float(sc0[0]), 3), percentile=None if pct is None else round(pct, 4)))


def rotamer_start(eng, r: int, index: int | str = "best", x: np.ndarray | None = None) -> tuple[dict, np.ndarray, dict]:
    """(zone = the residue alone, start coordinates with rotamer `index` (or the best), a note). x: the coordinates to start
    from (a running refinement's, `current_x`), else the accepted ones; the options are made again on them."""
    c = getattr(eng, "_rotamers", None)
    if index == "best" or c is None or c[0] != int(r) or x is not None:
        o = rotamer_options(eng, r, x)
        if index == "best":
            index = o["options"][0]["index"]
        c = eng._rotamers
    _r, cands, idx = c
    index = int(index)
    if not 0 <= index < len(cands):
        raise ValueError("no such rotamer")
    xs = (eng.x if x is None else x).copy()
    xs[idx[3:]] = cands[index]
    return eng.zone_of([int(r)]), xs, dict(rotamer=index)


# ------------------------------------------------------------------------------------------------- backbone moves
def _zone_around(eng, r: int, lo: int, hi: int) -> dict:
    """Residues r + lo .. r + hi that are bonded to r along the chain."""
    rr = [r]
    for d in range(1, hi + 1):
        if bonded_next(eng, r + d - 1):
            rr.append(r + d)
        else:
            break
    for d in range(1, -lo + 1):
        if r - d >= 0 and bonded_next(eng, r - d):
            rr.append(r - d)
        else:
            break
    return eng.zone_of(sorted(rr))


def pepflip_start(eng, r: int, x: np.ndarray | None = None) -> tuple[dict, np.ndarray, dict]:
    """The peptide plane between residues r and r + 1 turned 180 degrees about CA(r) - CA(r + 1) (x: as rotamer_start)."""
    T = eng.T
    if not bonded_next(eng, r):
        raise ValueError("no peptide bond after this residue (the chain ends or breaks)")
    a, b = T.res_atoms[r], T.res_atoms[r + 1]
    if not all(k in a for k in ("CA", "C", "O")) or not all(k in b for k in ("N", "CA")):
        raise ValueError("backbone atoms missing")
    xs = (eng.x if x is None else x).copy()
    mv_ = [a["C"], a["O"], b["N"]]
    xs[mv_] = _rot(xs[mv_], xs[a["CA"]], xs[b["CA"]] - xs[a["CA"]], math.pi)
    return _zone_around(eng, r, -1, 2), xs, dict(peptide=[int(r), int(r) + 1])


def backrub_start(eng, r: int, angles=BACKRUB_DEG, x: np.ndarray | None = None) -> tuple[dict, np.ndarray, dict]:
    """Residue r's CA, side chain and its two peptide planes turned about CA(r - 1) - CA(r + 1), with r's best rotamer at
    each angle; the angle and rotamer with the best map score (all the turned atoms) minus clashes."""
    from . import modelrefine as mr
    T = eng.T
    if r < 1 or not bonded_next(eng, r - 1) or not bonded_next(eng, r):
        raise ValueError("a backrub needs both neighbours bonded")
    p, c, n = T.res_atoms[r - 1], T.res_atoms[r], T.res_atoms[r + 1]
    names_c = [k for k in c if k not in ("N",)]
    mv_ = [p["C"], p["O"]] if "O" in p else [p["C"]]
    mv_ = np.asarray(mv_ + [c["N"]] + [c[k] for k in names_c] + [n["N"]], np.int64)
    X0 = eng.x if x is None else x                       # (x: as rotamer_start)
    axis_o, axis_u = X0[p["CA"]], X0[n["CA"]] - X0[p["CA"]]
    has_rot = True
    try:
        _side(eng, r)
    except ValueError:
        has_rot = False
    zz = np.asarray([mr.Z.get(T.el[i], 6) for i in mv_], np.float64)
    best = None
    for ang in angles:
        xs = X0.copy()
        xs[mv_] = _rot(X0[mv_], axis_o, axis_u, math.radians(ang))
        rot_name = None
        if has_rot:
            o = rotamer_options(eng, r, xs)
            k = o["options"][0]["index"]
            xs[eng._rotamers[2][3:]] = eng._rotamers[1][k]
            rot_name = o["options"][0]["name"]
            clash = o["options"][0]["clash"]
        else:
            clash = 0.0
        with torch.no_grad():
            rho = _np(eng.level.rho(torch.as_tensor(xs[mv_], device=eng.dev, dtype=torch.float32))).astype(np.float64)
        s = float((rho * zz).sum() / zz.sum()) - 3.0 * clash
        if best is None or s > best[0]:
            best = (s, ang, xs, rot_name)
    s, ang, xs, rot_name = best
    eng._rotamers = None
    return _zone_around(eng, r, -1, 1), xs, dict(backrub_deg=int(ang), rotamer=rot_name, score=round(s, 3))


# ------------------------------------------------------------------------------------------------- rigid body
# ------------------------------------------------------------------------------------------------- hand edits
def _residue_graph(eng, r: int) -> dict:
    """Residue r's heavy-atom bonds as {atom: set(atoms)} (global indices)."""
    at = set(int(a) for a in eng.T.res_atoms[r].values())
    nb = {a: set() for a in at}
    B = np.asarray(eng.T.bonds)
    if len(B):
        m = np.isin(B[:, 0], list(at)) & np.isin(B[:, 1], list(at))
        for i, j in B[m]:
            nb[int(i)].add(int(j))
            nb[int(j)].add(int(i))
    return nb


def _beyond(nb: dict, b: int, c: int) -> list | None:
    """The atoms on c's side of the bond b - c (c included); None when the bond is in a ring."""
    seen, todo = {c}, [c]
    while todo:
        a = todo.pop()
        for q in nb[a]:
            if a == c and q == b:
                continue
            if q == b:
                return None
            if q not in seen:
                seen.add(q)
                todo.append(q)
    return sorted(seen)


def torsions(eng, r: int) -> dict:
    """Residue r's torsions a hand can turn: chi 1.. of an amino acid (the side chain beyond
    each bond), else every rotatable bond of the residue (not in a ring, a heavy atom beyond each end) with the smaller
    side moving. [{name, atoms (4 global indices), value (deg), moves (atom count)}]."""
    from .restraints import CHI, ROT_ALIAS
    r = int(r)
    T = eng.T
    name = str(T.res_name[r])
    at = T.res_atoms[r]
    nb = _residue_graph(eng, r)
    out = []
    key = ROT_ALIAS.get(name, name)
    if key in CHI and key != "PRO":
        for k, c in enumerate(CHI[key]):
            q = c.split()
            alias = {"SD": "SE"} if name == "MSE" else {}
            q = [alias.get(a, a) if name == "MSE" else a for a in q]
            if not all(a in at for a in q):
                break
            ids = [int(at[a]) for a in q]
            mv_ = _beyond(nb, ids[1], ids[2])
            if mv_ is None:
                break
            mv_ = [a for a in mv_ if a != ids[2]]
            out.append(dict(name=f"chi{k + 1}", atoms=ids, value=round(_dih(*eng.x[ids]), 1), moves=len(mv_), _mv=mv_))
        return dict(residue=r, name=name, torsions=out)
    seen = set()
    for b in sorted(nb):
        for c in sorted(nb[b]):
            if (c, b) in seen or len(nb[b]) < 2 or len(nb[c]) < 2:
                continue
            seen.add((b, c))
            side_c = _beyond(nb, b, c)
            if side_c is None:
                continue
            side_b = [a for a in nb if a not in side_c]
            if len(side_c) <= len(side_b):
                i, j, mv_ = b, c, side_c
            else:
                i, j, mv_ = c, b, side_b
            a0 = min(q for q in nb[i] if q != j)
            d0 = min(q for q in nb[j] if q != i)
            mv_ = [a for a in mv_ if a != j]
            if not mv_:
                continue
            nm = str(eng.model.name[a0]).strip(), str(eng.model.name[i]).strip(), str(eng.model.name[j]).strip(), str(eng.model.name[d0]).strip()
            out.append(dict(name=f"{nm[1]}-{nm[2]}", atoms=[a0, i, j, d0], value=round(_dih(*eng.x[[a0, i, j, d0]]), 1),
                            moves=len(mv_), _mv=mv_))
    return dict(residue=r, name=name, torsions=out)


def _propose_x(eng, z: dict, new: dict, what: str, numbers: bool = True) -> dict:
    """A proposal of the zone z with the atoms of new ({global atom: xyz}) placed."""
    s = eng.sub(z)
    L = np.asarray(s.L, np.int64)
    before = eng.x[L].copy()
    after = before.copy()
    pos = {int(a): k for k, a in enumerate(L)}
    for a, v in new.items():
        if a in pos:
            after[pos[a]] = v
    return eng.propose(z, s, before, after, what, numbers=None if numbers else ({}, {}))


def set_torsion(eng, r: int, name: str, angle: float, numbers: bool = True) -> dict:
    """Residue r's torsion `name` (torsions()) set to angle (deg): its moving side turned about the bond; a proposal (no
    refinement - Refine afterwards fits it)."""
    tt = {t["name"]: t for t in torsions(eng, r)["torsions"]}
    if name not in tt:
        raise ValueError(f"{name}: not a torsion of this residue ({', '.join(tt) or 'none'})")
    t = tt[name]
    a, b, c, d = t["atoms"]
    th = math.radians(float(angle) - _dih(*eng.x[[a, b, c, d]]))
    mv_ = np.asarray(t["_mv"], np.int64)
    if eng.pins and np.isin(mv_, np.fromiter(eng.pins, np.int64)).any():
        raise ValueError("a pinned atom would move: unpin it first")
    P = _rot(eng.x[mv_], eng.x[b], eng.x[c] - eng.x[b], th)
    out = _propose_x(eng, eng.zone_of([int(r)]), {int(q): P[k] for k, q in enumerate(mv_)}, f"{name} to {float(angle):.0f}°", numbers)
    out["torsion"] = dict(name=name, value=round(float(angle), 1))
    return out


def move_zone(eng, z: dict, p_from, p_to, mode: str = "shift", numbers: bool = True) -> dict:
    """The zone's moving atoms moved by hand as one body (rotate / translate): mode shift - by p_to - p_from
    (A); turn - about their centre by the rotation taking p_from - centre onto p_to - centre. A proposal; no refinement."""
    s = eng.sub(z)
    L = np.asarray(s.L, np.int64)
    mv_ = L[np.asarray(s.mov_l)]
    P = eng.x[mv_]
    f, t = np.asarray(p_from, np.float64).reshape(3), np.asarray(p_to, np.float64).reshape(3)
    if mode == "turn":
        c = P.mean(0)
        u, v = f - c, t - c
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        ax = np.cross(u, v)
        na = np.linalg.norm(ax)
        if nu < 1e-6 or nv < 1e-6 or na < 1e-9:
            Q, ang = P, 0.0
        else:
            ang = math.atan2(na, float(u @ v))
            Q = _rot(P, c, ax, ang)
        what, info = "moved by hand (turned)", dict(rotation_deg=round(math.degrees(ang), 2), shift_a=0.0)
    elif mode == "shift":
        Q = P + (t - f)
        what, info = "moved by hand", dict(rotation_deg=0.0, shift_a=round(float(np.linalg.norm(t - f)), 2))
    else:
        raise ValueError("mode shift or turn")
    before = eng.x[L].copy()
    after = before.copy()
    after[np.asarray(s.mov_l)] = Q
    out = eng.propose(z, s, before, after, what, numbers=None if numbers else ({}, {}))
    out["rigid"] = info
    return out


def _rodrigues(w: torch.Tensor) -> torch.Tensor:
    """Rotation matrix of a rotation vector (exp of its skew matrix: smooth through 0, where Rodrigues' formula is not)."""
    z = w.new_zeros(())
    K = torch.stack([torch.stack([z, -w[2], w[1]]), torch.stack([w[2], z, -w[0]]), torch.stack([-w[1], w[0], z])])
    return torch.linalg.matrix_exp(K)


def rigid_fit(eng, z: dict, weight: float | None = None, iters: int = 250, what: str = "rigid body") -> dict:
    """The zone's moving atoms as one rigid body (rotation about their centre and a shift) fitted to the map with the
    contacts of the atoms around: a proposal (eng.pending), its numbers before / after. Adam on (rotation vector x radius
    of gyration, shift), both in A, the step falling from 0.1 to 0.005 A: L-BFGS's line search jumped to another
    basin (8 degrees + 1.2 A off: 6.8 A away, Adam 0.1 A)."""
    import time
    if eng.live is not None:
        raise ValueError("a refinement is running: accept or reject it first")
    t0 = time.perf_counter()
    rt = eng.route(len(z["moving"]), what) if hasattr(eng, "route") else None     # a chain on a GPU when one is free
    try:
        out = _rigid_fit(eng, z, weight, iters, what, rt.dev if rt is not None else eng.dev,
                         rt.level if rt is not None else eng.level, t0)
    finally:
        if rt is not None:
            rt.release()
    if rt is not None:
        out.update(rt.answer())
    return out


def _rigid_fit(eng, z: dict, weight, iters: int, what: str, dev, lv, t0: float) -> dict:
    import time
    s = eng.sub(z, dev=dev)
    E = s.E
    mv_ = s.mov_t
    w = eng.weight if weight is None else float(weight)
    base = torch.as_tensor(eng.x[s.L], device=dev, dtype=torch.float32)
    p0 = base[mv_]
    c = p0.mean(0)
    rg = float(torch.sqrt(((p0 - c) ** 2).sum(1).mean()).clamp(min=1.0))
    zs = E.zs[mv_]
    with torch.no_grad():
        E.refresh(base)
    p6 = torch.zeros(6, device=dev, dtype=torch.float32, requires_grad=True)

    def place(q):
        return (p0 - c) @ _rodrigues(q[:3] / rg).T + c + q[3:]
    opt = torch.optim.Adam([p6], lr=0.1)
    best_e, best_q = torch.tensor(math.inf, device=dev), p6.detach().clone()
    for it in range(int(iters)):
        for g in opt.param_groups:
            g["lr"] = 0.005 + 0.095 * 0.5 * (1 + math.cos(math.pi * it / max(iters - 1, 1)))
        opt.zero_grad()
        pm = place(p6)
        e = -max(w, 1.0) * (zs * lv.rho(pm)).sum()
        nb = E.some_terms(base.index_put((mv_,), pm), ("nonbonded",)).get("nonbonded")     # the only term a rigid move changes
        if nb is not None:
            e = e + nb
        e.backward()
        with torch.no_grad():                 # the best kept on the device: no host sync per step (a GPU route's chain)
            better = e.detach() < best_e
            best_e = torch.where(better, e.detach(), best_e)
            best_q = torch.where(better, p6.detach(), best_q)
        opt.step()
    with torch.no_grad():
        q = best_q
        pm = place(q)
        x_after = _np(base.index_put((mv_,), pm)).astype(np.float64)
        ang = float(math.degrees(float(torch.sqrt((q[:3] ** 2).sum())) / rg))
        sh = float(torch.sqrt((q[3:] ** 2).sum()))
    out = eng.propose(z, s, eng.x[s.L].copy(), x_after, what)
    out.update(rigid=dict(rotation_deg=round(ang, 2), shift_a=round(sh, 2)), weight=w,
               seconds=dict(total=round(time.perf_counter() - t0, 3)))
    return out
