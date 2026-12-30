# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fix all: the editor's best fix tried for every listed problem at once, in the background, the results as a review list
the user accepts or rejects item by item (Exemplar's Fix mode, worker ops fixall_*; nothing is applied without Accept).

A run works on its own copy of the model (a second ZoneEngine made from the editing engine's present model, the same map,
resolution, weight, restraints and pins; on the CPU unless asked for a GPU - its zones are small, see DEVICE_AUTO), so the
user's engine stays free while it runs. It walks the problem residues of the fix queue (fixqueue.queue: To fix and Made worse,
the worst first by modelgeom.problem_weight, residues marked "keep as is" left out; `kinds` limits it to those problem
kinds), and for each tries the fixes fixqueue.fixes_for lists for it, in that order (the measured order of FIX_RULES), up
to TRIES of them: each is applied as the editor applies it (scripts/problem_fix_eval.py apply_fix: a tool's start, a live
refinement run until it settles or SETTLE_S, modelstats.effect for its numbers), accepted on the copy and taken back
(undo), so every candidate starts from the same model. The first candidate that removes every problem of the residue and
makes none stops the search; otherwise the best by (problems removed - problems made, residue Q change) is kept.

An item: the residue (key, index), its problems, the fix kept and every one tried, before -> after of the residue (Q, CC,
clashes, Ramachandran / rotamer) and of the zone (Q, CC, clashes, bond / angle rmsd), and its state:
    improved        removes >= 1 of its problems, makes none, the residue's Q drops by < DQ_TOL, no more clashes
    genuine         likely genuine - kept: the residue fits its density well at the outlier conformation (Q >= the
                    expected Q at this resolution, CC >= CC_STRONG) and every fix that removed the problem fit the map
                    worse (Q or CC down by more than DQ_TOL) - the density supports the outlier; skipped by default
    not_improved    no candidate helped (the best one is kept for review)
    manual          the fix needs a hand (tug) or nothing could be tried
    accepted / rejected / stale (the model changed there since the run: its atoms moved, or the residue is gone)
The kept candidate is held as a history entry made portable by atom identity (chain, number, residue, atom name), so
Accept applies it to the editing engine as one edit (Undo takes it back) wherever its atoms are now, after other items
added or removed atoms elsewhere; an entry whose atoms are not where the run found them is refused as stale.

"Keep as is" marks (keep_as_is): residues the user keeps with their outlier (state.json `keep_as_is`, by residue key
chain:number:name, with the kinds and a note); a fix-all run leaves them out, the fix queue marks them, the Deposition
check lists them as intended outliers. Marks are keyed chain:number (modeltools.residue_keys, the edits' bookkeeping key).
"""
from __future__ import annotations

import copy
import threading
import time

import numpy as np

TRIES = 3                       # fixes tried per residue at most (fixes_for's order)
SETTLE_S = 20.0                 # a candidate's live refinement taken as it is after this long without settling
DQ_TOL = 0.02                   # residue Q (or CC) lower by more than this: the candidate fits the map worse
CC_STRONG = 0.6                 # (with Q >= expected) a residue that fits its density: an outlier there may be genuine
MAX_ITEMS = 2000                # residues one run looks at, at most
BY_HAND = ("tug", "ssform")     # fixes a run never applies: a drag; a disulfide (bonding two residues is a decision)
# the kinds whose outlier conformation the density can hold (a strained backbone or a rare side chain that is really
# there); missing atoms, clashes, bond / angle outliers, waters and low Q are never "genuine"
SUPPORTABLE = frozenset(("rama", "ramaa", "rotamer", "cablam", "cbeta", "hand", "cis", "cispro", "cageom", "pucker"))
# DEVICE_AUTO: where a run's copy works when the page does not say: the CPU. Its zones are one residue's (a 10 A sphere, a pepflip's
# four residues, a rebuild's five), where the CPU outruns a GPU (modelzone.GPU_MIN_ATOMS: crossover ~7,000 moving atoms):
# 6CVM chain A in EMD-7770, 25 residues, the same 25 items and outcomes: RTX 5080 27.3 s per item, 4 CPU threads 9.95 s.
# device "gpu" asks for a GPU slot (the ledger, no waiting), else the CPU.
STATES = ("improved", "genuine", "not_improved", "manual", "accepted", "rejected", "stale")


# ---------------------------------------------------------------------------------------------------- keep as is
def keep_map(eng) -> dict:
    """{chain:number: {kinds, note, t}} of the residues marked keep as is."""
    d = getattr(eng, "keep_as_is", None)
    if d is None:
        d = eng.keep_as_is = {}
    return d


def residue_key(eng, r: int) -> str:
    """chain:number of residue r (modeltools.residue_keys: a mutated residue keeps it)."""
    from .modeltools import residue_keys
    return str(residue_keys(eng.model)[int(r)])


def set_keep(eng, residues, on: bool = True, note: str = "", kinds=None) -> dict:
    """Mark (on) or unmark residues (engine indices) keep as is; returns the marks."""
    K = keep_map(eng)
    from .modeltools import residue_keys
    keys = residue_keys(eng.model)
    for r in residues:
        r = int(r)
        if not 0 <= r < eng.nres:
            raise ValueError(f"no residue {r}")
        k = str(keys[r])
        if on:
            ks = kinds                         # (given: for every residue; else each residue's own open kinds)
            if ks is None and eng.checks is not None:
                ks = sorted(x["kind"] for x in eng.checks.entry(r).get("items", []) if x.get("status") != "fixed")
            K[k] = dict(kinds=list(ks or []), note=str(note or "")[:300], t=round(time.time(), 1))
        else:
            K.pop(k, None)
    return keep_list(eng)


def keep_list(eng) -> dict:
    """The marks with each residue's present index (-1: not in the model now)."""
    from .modeltools import residue_keys
    idx = {str(k): r for r, k in enumerate(residue_keys(eng.model))}
    K = keep_map(eng)
    return dict(keep_as_is=[dict(key=k, r=idx.get(k, -1), **v) for k, v in sorted(K.items(), key=lambda kv: idx.get(kv[0], 1 << 30))])


# ---------------------------------------------------------------------------------------------------- portable entries
def _ids(m, atoms) -> list:
    """(chain, number, residue, atom) of these atoms of model m."""
    a = np.asarray(atoms, np.int64)
    return list(zip(np.asarray(m.chain)[a].astype(str).tolist(), np.asarray(m.resseq)[a].astype(str).tolist(),
                    np.asarray(m.resname)[a].astype(str).tolist(), np.asarray(m.name)[a].astype(str).tolist()))


def _index(m) -> dict:
    return {t: i for i, t in enumerate(zip(np.asarray(m.chain).astype(str).tolist(), np.asarray(m.resseq).astype(str).tolist(),
                                           np.asarray(m.resname).astype(str).tolist(), np.asarray(m.name).astype(str).tolist()))}


def portable(C, p: dict) -> dict | None:
    """The copy's history entry p (just accepted there) by atom identity: coords (atoms by id), splice (its old / new
    rows; placed by the first old row), group of those with the coordinates last. None: a kind Accept cannot carry
    (disulfides, links, alternates, a restored version)."""
    k = p.get("kind", "coords")
    if k == "coords" and not p.get("target"):
        return dict(kind="coords", ids=_ids(C.model, p["atoms"]), before=np.asarray(p["before"]).copy(),
                    after=np.asarray(p["after"]).copy(), what=p.get("what", ""), map=p.get("map"),
                    b_before=None if p.get("b_before") is None else np.asarray(p["b_before"]).copy(),
                    b_after=None if p.get("b_after") is None else np.asarray(p["b_after"]).copy())
    if k == "splice":
        return dict(kind="splice", old=copy.deepcopy(p["old"]), new=copy.deepcopy(p["new"]), what=p.get("what", ""),
                    omega=copy.deepcopy(p.get("omega")), map=p.get("map"))
    if k == "group":
        parts = p["parts"]
        if any(q.get("kind", "coords") == "coords" for q in parts[:-1]):     # (coordinates between splices: not carried)
            return None
        out = []
        for q in parts:
            e = portable(C, q)
            if e is None:
                return None
            out.append(e)
        return dict(kind="group", parts=out, what=p.get("what", ""), map=p.get("map"))
    return None


def localise(eng, e: dict) -> dict:
    """A portable entry as a history entry of eng now (atom indices of its present model), or ValueError (stale) when
    its atoms are not where the run found them. Parts are placed in order on a scratch model (a splice shifts the rows
    after it), checked against eng's coordinates."""
    from . import modelzone as mz
    tol = 1e-4                                # (A: the run's coordinates against the model's now)
    m = eng.edited_model(np.float64)

    def place(e, m, first: bool):
        k = e["kind"]
        if k == "coords":
            idx = _index(m)
            try:
                atoms = np.asarray([idx[t] for t in e["ids"]], np.int64)
            except KeyError:
                raise ValueError("stale: atoms of it are no longer in the model") from None
            if first and not np.allclose(np.asarray(m.xyz)[atoms], e["before"], atol=tol):
                raise ValueError("stale: its atoms moved since the run")
            p = dict(atoms=atoms, before=np.asarray(m.xyz)[atoms].copy(), after=e["after"].copy(), what=e["what"],
                     b_before=None if e["b_before"] is None else e["b_before"].copy(),
                     b_after=None if e["b_after"] is None else e["b_after"].copy(), map=e.get("map"))
            xyz = np.asarray(m.xyz, np.float64).copy()
            xyz[atoms] = e["after"]
            from dataclasses import replace
            return p, replace(m, xyz=xyz)
        if k == "splice":
            old, new = e["old"], e["new"]
            idx = _index(m)
            ids0 = _ids(old, np.arange(len(old)))
            if not ids0:
                raise ValueError("stale: an empty edit")
            a0 = idx.get(ids0[0])
            if a0 is None or a0 + len(old) > len(m) or _ids(m, np.arange(a0, a0 + len(old))) != ids0:
                raise ValueError("stale: the residue changed since the run")
            if not np.allclose(np.asarray(m.xyz, np.float64)[a0:a0 + len(old)], np.asarray(old.xyz, np.float64), atol=tol):
                raise ValueError("stale: its atoms moved since the run")
            from . import modelval as mv
            m2 = mz.cat_models([mv.subset(m, np.arange(0, a0)), new, mv.subset(m, np.arange(a0 + len(old), len(m)))])
            m2.ss = m.ss
            p = dict(kind="splice", a0=int(a0), old=copy.deepcopy(old), new=copy.deepcopy(new), what=e["what"], map=e.get("map"))
            if e.get("omega"):
                p["omega"] = dict(e["omega"])
            return p, m2
        parts = []
        for i, q in enumerate(e["parts"]):
            p, m = place(q, m, first)        # (every part checked: a building fix's refined neighbours too)
            parts.append(p)
        return dict(kind="group", parts=parts, what=e["what"], map=e.get("map")), m

    p, _m = place(e, m, True)
    return p


# ---------------------------------------------------------------------------------------------------- the copy
def snapshot(eng) -> dict:
    """What make_copy needs of eng, taken at once (the op's thread, under the worker's write lock): the run's thread
    then builds its copy from this, never from eng while the user goes on editing it."""
    m = eng.edited_model(np.float64)
    ss = [tuple(q) for q in eng.ss_pairs()]
    m.ss = list(ss)
    tgt = dict(eng.target or {})
    other = tgt.get("map", "job") != "job" or round(float(tgt.get("b") or 0))
    return dict(model=m, ss=ss, dev=eng.dev, vol=eng.vol, apix=eng.apix, origin=np.asarray(eng.origin).copy(), res=eng.res,
                weight=eng.weight, cdl=eng.cdl, b_max=eng.b_max, ccd=getattr(eng, "ccd", None),
                sigma_scale=getattr(eng, "sigma_scale", 1.0), n=int(eng.T.n), nres=int(eng.nres),
                restr=eng.restr.to_json(), pins=set(eng.pins), target=tgt if other else None,
                level=eng.level if other else None, tvol=eng.tvol if other else None,
                job_name=getattr(eng, "job_name", ""), root=getattr(eng, "root", ""), weights=getattr(eng, "weights", None))


def make_copy(eng, device=None, log=lambda *a: None, snap: dict | None = None):
    """A second engine of eng's model and map (ZoneEngine; snap: snapshot(eng) taken earlier), for trying fixes without
    touching eng."""
    import torch
    from . import modelzone as mz
    from .modelrestr import Restraints
    S = snapshot(eng) if snap is None else snap
    m = S["model"]
    dev = S["dev"] if device is None else torch.device(device)
    vol = S["vol"].detach().cpu().numpy()
    C = mz.ZoneEngine(m, vol, S["apix"], S["origin"], S["res"], S["weight"], device=dev, log=log, cdl=S["cdl"], b_max=S["b_max"],
                      ccd=S.get("ccd"),                  # (the same CCD lookup: its ligands restrained as the engine's)
                      sigma_scale=S.get("sigma_scale", 1.0))
    if C.T.n != S["n"] or C.nres != S["nres"]:
        raise ValueError(f"the copy of the model has {C.T.n} atoms, the model {S['n']}")
    if sorted(map(tuple, C.ss_pairs())) != sorted(S["ss"]):
        C.set_model(m)
    C.restr = Restraints(S["restr"])
    C.pins = set(S["pins"])
    if S["target"] is not None:
        C.level = mz.level_on(S["level"], C.dev)         # the map the edits refine against (Q / CC stay the job's map)
        C.tvol = S["tvol"].to(C.dev)
        C.target = dict(S["target"])
    C.job_name, C.root = S["job_name"], S["root"]
    if S.get("weights"):
        C.weights = dict(S["weights"])
    return C


def _settle(C, cancel: threading.Event, timeout: float = SETTLE_S) -> str:
    """Wait for the copy's live refinement: "settled", "failed", "timeout" (taken as it is) or "cancelled"."""
    t0 = time.perf_counter()
    lv = C.live
    while True:
        with lv.cv:
            ph, ok = lv.phase, lv.numbers is not None and lv.nver == lv.ver
        if ph == "failed":
            return "failed"
        if ph == "settled" and ok:
            return "settled"
        if cancel.is_set():
            return "cancelled"
        if time.perf_counter() - t0 > timeout:
            return "timeout"
        time.sleep(0.03)


def _start(C, r: int, op: str):
    """The editor's fix op on residue r of the copy, started (scripts/problem_fix_eval.py apply_fix): True when a live
    refinement (or a building edit) is open, "done" when the fix was accepted at once (a deletion), None: cannot."""
    from . import modelrebuild as rb
    from . import modeltools as mt
    from . import modelzone as mz
    if op in ("refine", "reg"):
        z = mz._zone_of(C, dict(scope="sphere", residues=[r], diameter_a=10.0))
        C.live_start(z=z, weight=0.0 if op == "reg" else None, rotamers=op == "refine",
                     what="regularize" if op == "reg" else "refine")
    elif op == "fit":
        z, xs, note = mt.rotamer_start(C, r, "best")
        C.live_start(z=z, x_start=xs, what="rotamer", note=note)
    elif op in ("flip", "flipb"):
        rr = r if op == "flip" else r - 1
        if rr < 0:
            return None
        z, xs, note = mt.pepflip_start(C, rr)
        C.live_start(z=z, x_start=xs, what="pepflip" if op == "flip" else "pepflip before", note=note)
    elif op == "rub":
        z, xs, note = mt.backrub_start(C, r)
        C.live_start(z=z, x_start=xs, what="backrub", note=note)
    elif op == "rebuild":
        z, xs, note = rb.rebuild_start(C, r, index="best", log=lambda *a: None)
        C.live_start(z=z, x_start=xs, what="rebuild", note=note)
    elif op in ("cis", "fill"):
        out = mz._build(None, None, C, "cis_trans" if op == "cis" else "mutate",
                        dict(residue=r) if op == "cis" else dict(residue=r, to=str(C.T.res_name[r])))
        if not out.get("live") and C.live is None:
            return "done" if C.history and C.pending is None and C.build_open is None else None
    elif op == "delw":
        mz._build(None, None, C, "delete_residue", dict(residue=r))
        return "done"
    else:
        return None
    return True


def _residue_numbers(E: dict, r: int) -> tuple[dict, dict]:
    for d in E.get("per_residue") or []:
        if int(d["r"]) == int(r):
            return d.get("before") or {}, d.get("after") or {}
    return {}, {}


def _num(v, d=4):
    return None if v is None else round(float(v), d)


class Run:
    """One fix-all run in the background (a thread): its copy of the model, the residues to look at, the items made."""

    def __init__(self, eng, residues=None, kinds=None, device: str = "auto", tries: int = TRIES, log=lambda *a: None):
        from . import fixqueue
        from . import modelgeom as mg
        from . import modelstats as ms
        self.eng, self.log, self.tries = eng, log, max(1, int(tries))
        self.cancel, self.lock = threading.Event(), threading.Lock()
        self.items, self.state, self.error = [], "starting", None
        self.entries = {}                                 # item id -> its fix as a portable history entry
        self.moved = {}                                   # item id (kept on the copy) -> the atoms (ids) its fix moved
        self.t0 = time.perf_counter()
        self.seconds = 0.0
        self.base_edits = int(eng.edit_count())
        ms.ensure(eng, cc=False)
        Q = fixqueue.queue(eng)
        kept = keep_map(eng)
        want = set(kinds or [])
        minor = set(mg.MINOR_KINDS)
        todo = []
        for e in Q["to_fix"] + Q["made_worse"]:
            open_ = [x for x in e["items"] if x.get("status") != "fixed"]
            if kinds:
                open_ = [x for x in open_ if x["kind"] in want]
            elif not [x for x in open_ if x["kind"] not in minor]:
                continue                                  # (a minor kind alone: only when asked by kind)
            if not open_:
                continue
            key = str(e["key"])
            if key in kept or residue_key(eng, e["r"]) in kept:
                continue
            if residues is not None and int(e["r"]) not in set(int(x) for x in residues):
                continue
            w = sum(mg.problem_weight(x["kind"], x.get("text", "")) for x in open_)
            todo.append((-w, int(e["r"]), key, open_))
        todo.sort()
        self.todo = todo[:MAX_ITEMS]
        self.skipped_kept = len(kept)
        self.n = len(self.todo)
        self.done = 0
        self.covered = 0                                  # residues whose problems a fix kept before them removed
        self.q_exp = float(eng.checks.q_exp) if eng.checks is not None else None
        self.device_want = device
        self.device = "CPU"
        self.hold = None
        self.snap = snapshot(eng)                         # (here, under the op's lock: the thread copies from it)
        self.copied = False                               # the run's own copy made: accepts may change eng from then on
        self.thread = threading.Thread(target=self._run, name="fix-all", daemon=True)

    def start(self):
        self.thread.start()
        return self

    # ------------------------------------------------------------------ the thread
    def _copy(self):
        import torch
        from . import modelzone as mz
        dev, why = None, ""
        if self.device_want in ("cpu", "auto"):           # (auto: the CPU - one residue's zone is small; DEVICE_AUTO)
            dev = torch.device("cpu")
        elif self.device_want == "gpu":
            import os
            if os.environ.get("CELERIS_DEVICE", "") != "cpu":
                try:
                    d, hold, why = mz._gpu_slot("model editing: fix all")
                except Exception as e:                    # noqa: BLE001 - the CPU always works
                    d, hold, why = None, None, f"GPU not usable ({type(e).__name__})"
                if d is not None:
                    dev, self.hold = d, hold
            else:
                why = ""                                  # (CELERIS_DEVICE=cpu: the CPU, nothing to say)
        dev = dev if dev is not None else torch.device("cpu")
        self.device = ("GPU" if mz.gpu_device(dev) else "CPU") + (f" ({why})" if why and not mz.gpu_device(dev) else "")
        return make_copy(self.eng, dev, log=lambda *a: None, snap=self.snap)

    def _run(self):
        from . import fixqueue
        from . import modelstats as ms
        try:
            self.state = "running"
            C = self.C = self._copy()
            self.snap = None                              # (the copy holds what it needs)
            self.copied = True
            ms.ensure(C)
            ms.base(C)
            for k, (_w, r0, key, open0) in enumerate(self.todo):
                if self.cancel.is_set():
                    break
                rk = ":".join(str(key).split(":")[:2])
                where = {str(x): i for i, x in enumerate(C.checks.rkey)}
                r = where.get(rk, -1)
                # the residue's problems now on the copy: the fixes kept before it may have removed them (or moved it)
                open_ = [] if r < 0 else [x for x in C.checks.entry(r)["items"] if x.get("status") != "fixed"
                                          and x["kind"] in {y["kind"] for y in open0}]
                if not open_:
                    with self.lock:
                        self.covered += 1
                        self.done = k + 1
                    continue
                try:
                    it = self._one(C, len(self.items), r, key, open_, fixqueue.fixes_for(open_))
                except Exception as e:                    # noqa: BLE001 - one residue's failure never ends the run
                    it = dict(id=len(self.items), r=r, key=key, problems=[x.get("text", x["kind"]) for x in open_],
                              kinds=sorted({x["kind"] for x in open_}), state="manual", fix=None, tried=[],
                              note=f"{type(e).__name__}: {e}")
                    self._clean(C)
                if it is None:
                    break
                it["r"] = r0 if r0 is not None else r            # (the residue's index in the editing model at the start)
                with self.lock:
                    self.items.append(it)
                    self.done = k + 1
            self.state = "cancelled" if self.cancel.is_set() else "done"
        except Exception as e:                            # noqa: BLE001 - said on the page
            self.state, self.error = "failed", f"{type(e).__name__}: {e}"
        finally:
            self.seconds = round(time.perf_counter() - self.t0, 1)
            self._release()

    def _release(self):
        C = getattr(self, "C", None)
        if C is not None and C.live is not None:
            try:
                C.live.finish()
            except Exception:                             # noqa: BLE001
                pass
            C.live = None
        self.C = None
        if self.hold is not None:
            from . import gpulock
            gpulock.release_process_holds(self.hold)
            self.hold = None

    @staticmethod
    def _clean(C):
        """The copy back to its start after a candidate (taken back, whatever state it was left in)."""
        if C.live is not None or C.pending is not None or C.build_open is not None:
            try:
                C.reject()
            except Exception:                             # noqa: BLE001
                C.live, C.pending, C.build_open = None, None, None

    def _one(self, C, iid: int, r: int, key: str, open_: list, fixes: list) -> dict:
        from . import modelstats as ms
        kinds = sorted({x["kind"] for x in open_})
        it = dict(id=iid, r=r, key=key, problems=[x.get("text", x["kind"]) for x in open_], kinds=kinds, tried=[],
                  fix=None, state="manual", seconds=0.0)
        t0 = time.perf_counter()
        met = C.checks.mnow.get(r) or {}
        qs, qn = met.get("q", (0.0, 0)) if met else (0.0, 0)
        it["q_before"] = _num(qs / qn) if qn else None
        best, best_score = None, None
        ops = [f for f in fixes if f["op"] not in BY_HAND][:self.tries]
        if not ops:
            it["note"] = "fixed by hand: " + (", ".join(f["label"] for f in fixes[:2]) or "nothing to try")
            return it
        hist0 = len(C.history)
        for f in ops:
            if self.cancel.is_set():
                break
            op = f["op"]
            t1 = time.perf_counter()
            try:
                how = _start(C, r, op)
            except (ValueError, KeyError, IndexError) as e:
                it["tried"].append(dict(op=op, label=f["label"], error=str(e)[:200]))
                self._clean(C)
                continue
            if how is None:
                it["tried"].append(dict(op=op, label=f["label"], error="cannot be applied here"))
                self._clean(C)
                continue
            if how is True and C.live is not None:
                st = _settle(C, self.cancel)
                if st == "cancelled":
                    self._clean(C)
                    break
                if st == "failed":
                    it["tried"].append(dict(op=op, label=f["label"], error="the refinement failed"))
                    self._clean(C)
                    continue
                lv = C.live
                with lv.cv:
                    E = (lv.numbers or {}).get("effect") if lv.nver == lv.ver else None
                if E is None:
                    E = ms.effect(C)
                C.accept()
            elif how == "done":
                E = None
            else:
                E = ms.effect(C) if (C.pending is not None or C.build_open is not None) else None
                if C.pending is not None or C.build_open is not None:
                    C.accept()
            if len(C.history) <= hist0:
                it["tried"].append(dict(op=op, label=f["label"], error="nothing changed"))
                continue
            entry = portable(C, C.history[-1])
            if E is None:                         # (a deletion: its effect measured on the copy after it, then undone)
                E = dict(problems=dict(fixed=[dict(r=r, key=key, kind=k_, text="") for k_ in kinds], new=[]), per_residue=[],
                         zone=dict(before={}, after={}, change={}))
            C.undo()
            C.take_left()                         # (the copy's problems list is never brought up to date: it stays the start's)
            cand = self._candidate(r, key, kinds, f, E, entry, time.perf_counter() - t1)
            it["tried"].append({k_: v for k_, v in cand.items() if k_ not in ("entry",)})
            score = (cand["n_fixed"] - cand["n_new"], cand["dq"] if cand["dq"] is not None else -1.0)
            if cand["ok"] and cand["n_fixed"] == len([k_ for k_ in kinds]) and not cand["n_new"]:
                best = cand
                break
            if best is None or (cand["ok"] and not best["ok"]) or (cand["ok"] == best["ok"] and score > best_score):
                best, best_score = cand, score
        it["seconds"] = round(time.perf_counter() - t0, 2)
        if best is None and self.cancel.is_set():
            return None                          # (cancelled while this residue was tried: no item)
        if best is None:
            it["note"] = "no fix could be applied: " + "; ".join(f"{t['label']}: {t.get('error')}" for t in it["tried"] if t.get("error"))[:300]
            return it
        it.update(fix=best["op"], fix_label=best["label"], before=best["before"], after=best["after"], zone=best["zone"],
                  fixed=best["fixed"], new=best["new"], atoms=best["atoms"], dq=best["dq"], dcc=best["dcc"])
        self.entries[iid] = best["entry"]
        if best["ok"]:
            it["state"] = "improved"
        elif self._genuine(it):
            it["state"] = "genuine"
            it["note"] = ("likely genuine - kept: the residue fits its density at this conformation (Q "
                          f"{it['q_before']:.2f} >= expected {self.q_exp:.2f}) and every fix that removed the outlier fit the map worse")
        else:
            it["state"] = "not_improved"
        if best["entry"] is None and it["state"] == "improved":
            it["state"], it["note"] = "manual", "this edit cannot be carried over to the model: apply the fix by hand"
        if it["state"] == "improved":
            self._keep(C, iid, best["entry"], it)
        return it

    def _keep(self, C, iid: int, e: dict, it: dict):
        """An improved fix kept on the copy (the next residues are tried on the model with it, as Accept all improved
        leaves it); the items it builds on (an earlier kept fix moved atoms it starts from) noted in `needs`."""
        p = localise(C, e)
        parts = p["parts"] if p.get("kind") == "group" else [p]
        touched = set()
        for q in (e["parts"] if e["kind"] == "group" else [e]):
            if q["kind"] == "coords":
                touched |= set(q["ids"])
            else:
                touched |= set(_ids(q["old"], np.arange(len(q["old"]))))
        it["needs"] = sorted(j for j, mv_ in self.moved.items() if mv_ & touched)
        info = C._do(p, "after")
        C.history.append(p)
        C.future.clear()
        moved = set()                            # (atom indices of the model after the edit: a splice shifts rows)
        for q in parts:
            if q.get("kind", "coords") == "coords":
                moved |= set(_ids(C.model, q["atoms"]))
        C.checks.update(np.asarray(info["changed"], np.int64), C.take_left())
        self.moved[iid] = moved | {t for q in parts if q.get("kind") == "splice" for t in _ids(q["new"], np.arange(len(q["new"])))}

    def _candidate(self, r, key, kinds, f, E, entry, seconds) -> dict:
        from .modelgeom import MINOR_KINDS
        pb, pa = _residue_numbers(E, r)
        fixed = [p for p in (E.get("problems") or {}).get("fixed", []) if p.get("r") == r or p.get("key") == key]
        new = [p for p in (E.get("problems") or {}).get("new", []) if p.get("kind") not in MINOR_KINDS]
        nf = len({p["kind"] for p in fixed} & set(kinds)) if fixed else 0
        zb, za = (E.get("zone") or {}).get("before") or {}, (E.get("zone") or {}).get("after") or {}
        dq = None if pb.get("q") is None or pa.get("q") is None else round(float(pa["q"]) - float(pb["q"]), 4)
        dcc = None if pb.get("cc") is None or pa.get("cc") is None else round(float(pa["cc"]) - float(pb["cc"]), 4)
        dclash = None if zb.get("clashes") is None or za.get("clashes") is None else int(za["clashes"]) - int(zb["clashes"])
        ok = nf >= 1 and not new and (dq is None or dq >= -DQ_TOL) and (dclash is None or dclash <= 0)
        pick = lambda d: {k: d.get(k) for k in ("q", "cc", "clashes", "rama", "rotamer", "rama_outlier", "rotamer_outlier", "problems")}   # noqa: E731
        zk = ("q", "cc", "clashes", "clash_score", "bond_rmsd", "angle_rmsd", "rama_outliers", "rotamer_outliers")
        atoms = []
        if entry is not None:
            parts = entry["parts"] if entry["kind"] == "group" else [entry]
            atoms = sorted({f"{c}:{n}" for q in parts if q["kind"] == "coords" for (c, n, _rn, _a) in q["ids"]})
        return dict(op=f["op"], label=f["label"], ok=ok, n_fixed=nf, n_new=len(new), dq=dq, dcc=dcc, dclash=dclash,
                    fixed=[dict(kind=p["kind"], text=p.get("text", "")) for p in fixed],
                    new=[dict(key=p.get("key"), kind=p["kind"], text=p.get("text", "")) for p in new],
                    before=pick(pb), after=pick(pa), zone=dict(before={k: zb.get(k) for k in zk}, after={k: za.get(k) for k in zk}),
                    atoms=atoms, entry=entry, seconds=round(seconds, 2))

    def _genuine(self, it) -> bool:
        """Likely genuine: a kind the density can hold, the residue fitting well (Q >= expected, CC >= CC_STRONG when
        measured), and every candidate that removed the outlier fit the map worse."""
        if not set(it["kinds"]) & SUPPORTABLE or it.get("q_before") is None or self.q_exp is None:
            return False
        if it["q_before"] < self.q_exp:
            return False
        cc0 = (it.get("before") or {}).get("cc")
        if cc0 is not None and cc0 < CC_STRONG:
            return False
        removing = [t for t in it["tried"] if t.get("n_fixed")]
        if not removing:
            return False
        return all((t.get("dq") is not None and t["dq"] < -DQ_TOL) or (t.get("dcc") is not None and t["dcc"] < -DQ_TOL)
                   for t in removing)

    # ------------------------------------------------------------------ the page's view
    def status(self, since: int = 0) -> dict:
        where = {}
        ch = getattr(self.eng, "checks", None)
        if ch is not None:
            where = {str(x): i for i, x in enumerate(ch.rkey)}
        with self.lock:
            items = [dict(it, r=where.get(":".join(str(it["key"]).split(":")[:2]), it["r"])) for it in self.items[int(since or 0):]]
            n_items = len(self.items)
            counts = {s: sum(1 for it in self.items if it["state"] == s) for s in STATES}
        el = self.seconds if self.state in ("done", "cancelled", "failed") else round(time.perf_counter() - self.t0, 1)
        return dict(fixall=dict(state=self.state, n=self.n, done=self.done, items=items, since=int(since or 0),
                                n_items=n_items, counts=counts, seconds=el, device=self.device, error=self.error,
                                q_expected=self.q_exp, kept=self.skipped_kept, covered=self.covered,
                                base_edits=self.base_edits, copied=bool(getattr(self, "copied", False))))

    def item(self, iid: int) -> dict:
        for it in self.items:
            if it["id"] == int(iid):
                return it
        raise ValueError(f"no fix-all item {iid}")


# ---------------------------------------------------------------------------------------------------- worker ops
def run_of(eng) -> Run:
    R = getattr(eng, "fixall", None)
    if R is None:
        raise ValueError("no fix-all run: start one (Fix all)")
    return R


def running(eng) -> bool:
    R = getattr(eng, "fixall", None)
    return R is not None and R.state in ("starting", "running")


def start(eng, q: dict) -> dict:
    if running(eng):
        raise ValueError("a fix-all run is going on: cancel it first")
    kinds = q.get("kinds") or None
    res = q.get("residues")
    R = Run(eng, residues=None if res is None else [int(r) for r in res], kinds=kinds, device=str(q.get("device") or "auto"),
            tries=int(q.get("tries") or TRIES), log=eng.log)
    eng.fixall = R
    R.start()
    eng.log(f"[fixall] {R.n} residues to try (keep as is: {R.skipped_kept} left out)")
    return R.status()


def cancel(eng) -> dict:
    R = run_of(eng)
    R.cancel.set()
    R.thread.join(timeout=SETTLE_S + 30)
    return R.status()


def accept_items(eng, ids) -> dict:
    """The items' fixes applied to eng, each as one edit (one history entry: Undo takes it back), in the order given;
    stale ones (their atoms moved since) marked and skipped. Returns {applied: [ids], stale: [{id, why}], changed}."""
    R = run_of(eng)
    # accepting while the run goes on: the run works on its own copy (made from a snapshot, never eng after it), and an
    # item is applied only where its atoms still are (localise; else stale) and after the items it builds on (needs) -
    # so the user takes fixes as they come, not improved ones too; only before the copy exists wait
    if running(eng) and not getattr(R, "copied", False):
        raise ValueError("the fix-all run is still copying the model: accept in a moment")
    if eng.live is not None or eng.pending is not None or eng.build_open is not None:
        raise ValueError("an edit is open: accept or reject it first")
    entries = getattr(R, "entries", {})
    applied, stale, pts, idx, topo, whats = [], [], [], [], False, []
    for iid in ids:
        it = R.item(int(iid))
        if it["state"] in ("accepted", "rejected"):
            continue
        e = entries.get(int(iid))
        if e is None:
            stale.append(dict(id=int(iid), why="no fix to apply"))
            continue
        need = [j for j in it.get("needs") or [] if R.item(j)["state"] != "accepted"]
        if need:                                  # (an earlier kept fix moved atoms this one starts from)
            why = f"builds on item{'s' if len(need) > 1 else ''} {', '.join(str(j + 1) for j in need)}: accept {'those' if len(need) > 1 else 'it'} first"
            stale.append(dict(id=int(iid), why=why))
            continue
        try:
            p = localise(eng, e)
        except ValueError as ex:
            it["state"], it["note"] = "stale", str(ex)
            stale.append(dict(id=int(iid), why=str(ex)))
            continue
        p["what"] = f"fix all: {it.get('fix_label') or it.get('fix')} {it['key']}"
        info = eng._do(p, "after")
        eng.history.append(p)
        eng._fold()
        eng.future.clear()
        topo |= bool(info.get("topo"))
        c_ = np.asarray(info["changed"], np.int64)
        idx.append(c_)
        pts.append(eng.x[c_] if len(c_) else np.zeros((0, 3)))
        it["state"] = "accepted"
        applied.append(int(iid))
        whats.append(p["what"])
    out = dict(eng.where(), applied=applied, stale=stale, what=whats[-1] if whats else "")
    if topo:                                  # (a building fix renumbered the atoms after it: found again by place)
        ch = eng._near_points(np.concatenate(pts)) if pts else np.zeros(0, np.int64)
    else:
        ch = np.unique(np.concatenate(idx)) if idx else np.zeros(0, np.int64)
    out["changed"] = ch.tolist()
    if topo:
        out.update(eng.trace_out())
    elif len(ch):
        out.update(atoms=ch.tolist(), xyz=eng._vox(eng.x[ch]))
    return out


def reject_items(eng, ids) -> dict:
    """The items marked rejected (nothing changes in the model); items built on them (`needs`) can no longer apply as
    found: marked stale (a new run tries them again)."""
    R = run_of(eng)
    gone = set()
    for iid in ids:
        it = R.item(int(iid))
        if it["state"] not in ("accepted",):
            it["state"] = "rejected"
            gone.add(int(iid))
    changed = True
    while changed:
        changed = False
        for it in R.items:
            if it["state"] in ("improved",) and set(it.get("needs") or []) & gone:
                it["state"], it["note"] = "stale", "built on a rejected item: run Fix all again for it"
                gone.add(it["id"])
                changed = True
    return R.status()


def preview(eng, iid: int) -> dict:
    """The item's proposal for the view: its moved atoms (present indices) and where the fix puts them (voxels); the
    atom set it changes (a building fix) has no preview (empty)."""
    R = run_of(eng)
    e = getattr(R, "entries", {}).get(int(iid))
    if e is None:
        return dict(atoms=[], xyz=[])
    parts = e["parts"] if e["kind"] == "group" else [e]
    if any(q["kind"] != "coords" for q in parts):
        return dict(atoms=[], xyz=[], note="adds or removes atoms: shown after Accept")
    idx = _index(eng.model)
    at, xyz = [], []
    for q in parts:
        for t, x in zip(q["ids"], q["after"]):
            if t in idx:
                at.append(idx[t])
                xyz.append(x)
    if not at:
        return dict(atoms=[], xyz=[])
    return dict(atoms=at, xyz=eng._vox(np.asarray(xyz)))
