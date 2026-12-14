# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live statistics of a model being edited (the Refine model page's Edit tab): the whole model and the zone around the
chosen residue, brought up to date after every accepted edit, undo or redo without a whole-model pass. The one source of
the editor's numbers: the whole model (baseline = the job's model, now, change), a zone's numbers at any coordinates
(the numbers before / after of a refinement or a proposal: `zone_numbers`, what ZoneEngine.stats returns) and the effect
of the open edit before it is accepted (`effect`).

    cc = ModelCC(eng)                          # the model map of the whole model in a box around it (~1-3 s, once)
    cc.update(old_rows, new_rows)              # an edit: only the atoms it moved (or added / removed), in a box around them
    cc.cc() / cc.cc_near(atoms)                # CC_mask of the whole model / of the voxels near some atoms
    with cc.trial([(old, new)]): ...           # the same, for coordinates not accepted: put back exactly afterwards
    live(eng, residues=None)                   # the panel's numbers: the whole model, the zone, the job's model, the change
    zone_numbers(eng, residues, x, moving)     # a zone's numbers at full-model coordinates x (Checks' per-residue rules)
    effect(eng)                                # the open edit (running refinement, proposal, building edit): the zone and
                                               # the whole model before / after / change, per residue, problems fixed / new
    numbers(eng, residues=None)                # all of it in one answer (worker op "numbers")

The zone's and the model's numbers are the same measures (Checks._compute: modelgeom's Ramachandran classes and
MolProbity's all-atom clashes, Top8000 rotamers, Q-scores in the job's map; CC_mask from the incremental model map; the restraints'
bond / angle rmsd of the terms touching the zone, and of those crossing its edge), so a proposal's change and the model's
change after Accept agree: the model after = the model now with the affected residues' entries replaced.

CC_mask here is the atom-radius CC (modelval.map_model_cc's cc_mask_atom_radius, the region of its per-residue and per-chain
CCs): the map against the model map at the map's resolution (modelfit.lowpass), in the voxels within the atom radius of an
atom (modelval.atom_radius at the job's resolution and mean B). It is not the job report's CC_mask, which
is taken in the molecular mask with a sharply cut model map (phenix.map_model_cc's): a sharp cut rings further than an
update box reaches, and the shrunk mask is not a count of atoms per voxel. Baseline and edits are both measured this way. The model map is linear in the atoms and so is the low-pass: an edit adds the low-passed difference of its new and old
atoms' maps, made in a box around them padded by UPDATE_PAD_A (the low-pass kernel has died out there), and the mask is a
count of atoms per voxel (an atom moved: its old voxels -1, its new +1). The whole map in the box is the job's map as the
engine holds it (the half map a use_half job refined against). The other numbers come from modeltools.Checks's per-residue
numbers (modelgeom's Ramachandran classes and all-atom clashes, Top8000 rotamers, Q-scores) and the restraints' bond and
angle rmsd (restraints.build's targets).

Measured (scripts/modelbuild_eval.py stats; beta-gal chain A, 9,264 atoms with waters, in EMD-7770 at 1.9 A, 4 CPU threads):
see that script's output in the commit message: the incremental CC against a whole recompute, the time of an update.
"""
from __future__ import annotations

import contextlib
import math
import threading
import time

import numpy as np
import torch

_LOCK = threading.RLock()       # the engine's Checks / ModelCC made once, whichever thread asks first (a live refinement's)

PAD_A = 8.0                     # the whole model's box: this far beyond its atoms
UPDATE_PAD_A = 12.0             # an update's box: this far beyond the moved atoms (low-pass kernel at 1.9-4 A: < 1e-3 there)


def _rows(m, idx=None):
    """(xyz, element, b, occ) of a Model (or of its atoms idx)."""
    if idx is not None:
        idx = np.asarray(idx, np.int64)
        return (np.asarray(m.xyz, np.float64)[idx], np.asarray(m.element)[idx], np.asarray(m.b, np.float64)[idx],
                np.asarray(m.occ, np.float64)[idx])
    return np.asarray(m.xyz, np.float64), np.asarray(m.element), np.asarray(m.b, np.float64), np.asarray(m.occ, np.float64)


class _Atoms:
    """The fields modelval.model_map reads."""

    def __init__(self, rows):
        self.xyz, self.element, self.b, self.occ = rows

    def __len__(self):
        return len(self.xyz)


class ModelCC:
    """CC_mask of the whole model, kept up to date by updates of the atoms that change."""

    def __init__(self, eng, model=None, state: dict | None = None):
        """state: an earlier process's state() for this very model (modeltools.now_cached): the model map and the
        mask's count taken from it instead of made again (~1 s for 33k atoms on 4 CPU threads)."""
        from . import modelval as mv
        from .modelfit import lowpass
        t0 = time.perf_counter()
        self.eng = eng
        self.dev = torch.device("cpu") if eng.vol.device.type == "cpu" else eng.vol.device
        m = eng.edited_model() if model is None else model
        x = np.asarray(m.xyz, np.float64)
        ap, o0, n0 = float(eng.apix), np.asarray(eng.origin, np.float64), np.asarray(eng.vol.shape[::-1], int)
        lo = np.floor((x.min(0) - PAD_A - o0) / ap).astype(int)
        hi = np.ceil((x.max(0) + PAD_A - o0) / ap).astype(int)
        n = int((hi - lo).max())
        n += n % 2
        lo = lo - (n - (hi - lo)) // 2
        self.lo, self.n, self.ap = lo, n, ap
        self.o = o0 + lo * ap
        V = torch.zeros((n, n, n), dtype=torch.float32, device=self.dev)
        a, b = np.maximum(lo, 0), np.minimum(lo + n, n0)
        if (b > a).all():
            V[a[2] - lo[2]:b[2] - lo[2], a[1] - lo[1]:b[1] - lo[1], a[0] - lo[0]:b[0] - lo[0]] = \
                eng.vol[a[2]:b[2], a[1]:b[1], a[0]:b[0]].to(self.dev)
        self.V = V.reshape(-1)
        self.res = float(eng.res)
        self.rv = float(eng.atom_radius) / ap
        self.lock = threading.RLock()            # the live refinement's thread measures trials while the worker answers
        self.ver = 0                             # changes of the model map (cc() keeps its value for one)
        self.fresh = True
        if (state is not None and int(state.get("n", -1)) == n and np.array_equal(np.asarray(state.get("lo")), lo)
                and abs(float(state.get("ap", 0)) - ap) < 1e-9 and abs(float(state.get("rv", 0)) - self.rv) < 1e-9):
            self.MM = torch.from_numpy(np.array(state["MM"], np.float32).reshape(-1)).to(self.dev)   # (copies: the kept
            self.C = torch.from_numpy(np.asarray(state["C"]).astype(np.int32).reshape(-1)).to(self.dev)   # arrays are mapped)
            self.fresh = False
        else:
            from .modelzone import whole_gpu

            def make(dev):                       # the model map and the mask's count made on dev, kept on self.dev
                was, self.dev = self.dev, dev
                try:
                    MM = lowpass(mv.model_map(m, n, ap, self.o, dev=dev), ap, self.res).reshape(-1)
                    self.C = torch.zeros(n ** 3, dtype=torch.int32, device=dev)
                    self._count(x, +1)
                    return MM.to(was), self.C.to(was)
                finally:
                    self.dev = was
            with torch.no_grad():
                got = None
                with whole_gpu(eng, len(x), "the model map") as gdev:    # (a large model on a CPU engine: a free GPU)
                    if gdev is not None:
                        try:
                            got = make(gdev)
                        except Exception as e:  # noqa: BLE001 - out of memory on a shared card: the CPU
                            eng.log(f"[zone] the model map on {gdev} failed ({type(e).__name__}): on the CPU")
                self.MM, self.C = got if got is not None else make(self.dev)
        self.seconds = round(time.perf_counter() - t0, 2)

    def state(self) -> dict:
        """What a later process needs to take this model map up again (ModelCC(state=...)): the model map and the mask's
        count (int16: an atom count per voxel), the box."""
        with self.lock:
            c = self.C.cpu().numpy()
            return dict(n=int(self.n), lo=np.asarray(self.lo).copy(), ap=float(self.ap), rv=float(self.rv),
                        MM=self.MM.cpu().numpy().copy(), C=c.astype(np.int16) if c.max(initial=0) < 32000 else c.copy())

    def _vox(self, xyz) -> torch.Tensor:
        return torch.as_tensor((np.asarray(xyz, np.float64) - self.o) / self.ap, dtype=torch.float32, device=self.dev)

    def _count(self, xyz, sign: int):
        """The mask's count: every voxel within the atom radius of each atom, sign added once per atom."""
        from . import modelval as mv
        if not len(xyz):
            return
        for vx in mv._near_chunks(self._vox(xyz), self.n, self.rv):     # (an atom's voxels are distinct: no unique;
            self.C.index_add_(0, vx, torch.full((len(vx),), int(sign), dtype=torch.int32, device=self.dev))   # chunked)

    def _box(self, old, new):
        P = np.concatenate([old.xyz, new.xyz]) if len(old) and len(new) else (old.xyz if len(old) else new.xyz)
        lo = np.floor((P.min(0) - UPDATE_PAD_A - self.o) / self.ap).astype(int)
        hi = np.ceil((P.max(0) + UPDATE_PAD_A - self.o) / self.ap).astype(int)
        m = int((hi - lo).max())
        m += m % 2
        return lo, m

    def update(self, old, new):
        """Atoms old (rows: xyz, element, b, occ) replaced by new: the model map and the mask in a box around them."""
        with self.lock:
            self._update(old, new)

    @contextlib.contextmanager
    def trial(self, changes):
        """The model map and mask with these changes [(old rows, new rows), ...] applied, inside the block only: the boxes
        they touch are copied first and put back exactly after it (no drift from adding and subtracting again). The mask's
        voxels lie within the atom radius of an atom, inside the update box (UPDATE_PAD_A > the radius)."""
        with self.lock:
            saved = []
            MM, C = self.MM.view(self.n, self.n, self.n), self.C.view(self.n, self.n, self.n)
            try:
                for old, new in changes:
                    o_, n_ = _Atoms(old), _Atoms(new)
                    if not len(o_) and not len(n_):
                        continue
                    lo, m = self._box(o_, n_)
                    a, b = np.maximum(lo, 0), np.minimum(lo + m, self.n)
                    if (b > a).all():
                        sl = (slice(a[2], b[2]), slice(a[1], b[1]), slice(a[0], b[0]))
                        saved.append((sl, MM[sl].clone(), C[sl].clone()))
                    self._update(old, new)
                yield self
            finally:
                for sl, mm, cc in reversed(saved):
                    MM[sl] = mm
                    C[sl] = cc
                self.ver += 1

    def _update(self, old, new):
        from . import modelval as mv
        from .modelfit import lowpass
        old, new = _Atoms(old), _Atoms(new)
        if not len(old) and not len(new):
            return
        self.ver += 1
        lo, m = self._box(old, new)
        ou = self.o + lo * self.ap
        with torch.no_grad():
            d = torch.zeros((m, m, m), dtype=torch.float32, device=self.dev)
            if len(new):
                d += mv.model_map(new, m, self.ap, ou, dev=self.dev)
            if len(old):
                d -= mv.model_map(old, m, self.ap, ou, dev=self.dev)
            d = lowpass(d, self.ap, self.res)
            a, b = np.maximum(lo, 0), np.minimum(lo + m, self.n)
            if (b > a).all():
                MM = self.MM.view(self.n, self.n, self.n)
                MM[a[2]:b[2], a[1]:b[1], a[0]:b[0]] += d[a[2] - lo[2]:b[2] - lo[2], a[1] - lo[1]:b[1] - lo[1], a[0] - lo[0]:b[0] - lo[0]]
            self._count(old.xyz, -1)
            self._count(new.xyz, +1)

    def cc(self) -> float | None:
        """CC_mask of the whole model (kept until the model map changes: the panel asks it at every residue, 0.2 s for a
        408^3 box)."""
        from . import modelval as mv
        with self.lock, torch.no_grad():
            kept = getattr(self, "_cc", None)
            if kept is not None and kept[0] == self.ver:
                return kept[1]
            k = self.C > 0
            if int(k.sum()) < 4:
                v = None
            else:
                v = mv._pearson(self.V[k], self.MM[k])
                v = None if not math.isfinite(v) else v
            self._cc = (self.ver, v)
        return v

    def cc_groups(self, xyz, groups, n_groups: int) -> np.ndarray:
        """cc_near of each group of atoms at once (groups: one id 0..n_groups-1 per atom): the CC in the voxels within the
        atom radius of the group's atoms; NaN where fewer than 4 voxels. One pass instead of a call per group (the
        sequence view's 4,096 residues: 0.87 s -> ~0.1 s)."""
        from . import modelval as mv
        out = np.full(int(n_groups), np.nan)
        if not len(xyz):
            return out
        with self.lock, torch.no_grad():
            g = torch.as_tensor(np.asarray(groups, np.int64), device=self.dev)
            acc = None                                   # (sums chunk by chunk: a 122k-atom model's residues hold ~100M
            for key in mv._near_chunks(self._vox(xyz), self.n, self.rv, g):     # (residue, voxel) pairs at 8 A radius)
                gr, vx = key // (self.n ** 3), key % (self.n ** 3)
                acc = mv._group_sums(gr, self.V[vx], self.MM[vx], int(n_groups), acc)
            if acc is None:
                return out
            cc = mv._cc_of_sums(acc)
            cnt = acc[0].cpu().numpy()
        return np.where(cnt >= 4, cc, np.nan)

    def cc_near(self, xyz) -> float | None:
        """CC in the voxels within the atom radius of these atoms (the whole model's model map there)."""
        from . import modelval as mv
        if not len(xyz):
            return None
        with self.lock, torch.no_grad():
            vx = mv._near_atoms(self._vox(xyz), self.n, self.rv)
            if len(vx) < 4:
                return None
            v = mv._pearson(self.V[vx], self.MM[vx])
        return None if not math.isfinite(v) else v


def _tensors(eng):
    from . import restraints as rs
    tt = getattr(eng, "_tt_stats", None)
    if tt is None or tt.T is not eng.T:
        tt = eng._tt_stats = rs.Tensors(eng.T, torch.device("cpu"))
    return tt


def geometry_rmsd(eng, atoms=None, x=None, edge: bool = False, T=None) -> dict:
    """Bond and angle rmsd against the restraints' targets: every term, or the terms with an atom among `atoms`, at the
    accepted coordinates (or x: full-model coordinates, A). edge: also the terms that cross the atoms' edge (some atoms
    among them, some not: a zone's seams) - their count and worst deviation (A, deg) and worst bond in standard
    deviations. T: another topology of the engine (the job's model's, eng.T0; x then its coordinates)."""
    from . import restraints as rs
    tt = _tensors(eng) if T is None or T is eng.T else rs.Tensors(T, torch.device("cpu"))
    n = eng.T.n if T is None else T.n
    x = torch.as_tensor(eng.x if x is None else x, dtype=torch.float32)
    out = {}
    with torch.no_grad():
        sel = None
        if atoms is not None:
            sel = torch.zeros(n, dtype=torch.bool)
            sel[torch.as_tensor(np.asarray(atoms, np.int64))] = True
        if len(tt.bonds):
            b = tt.bonds
            k = slice(None) if sel is None else sel[b].any(1)
            d = (x[b[k, 0]] - x[b[k, 1]]).norm(dim=1) - tt.bond_d[k]
            out["bond_rmsd"] = float(torch.sqrt((d ** 2).mean())) if len(d) else None
            if edge and sel is not None:
                e = sel[b].any(1) & ~sel[b].all(1)
                de = (x[b[e, 0]] - x[b[e, 1]]).norm(dim=1) - tt.bond_d[e]
                out["edge_bonds"] = int(e.sum())
                out["edge_bond_max_a"] = float(de.abs().max()) if len(de) else 0.0
                out["edge_bond_max_z"] = float((de / tt.bond_s[e]).abs().max()) if len(de) else 0.0
        if len(tt.ang):
            a = tt.ang
            k = slice(None) if sel is None else sel[a].any(1)
            u, w = x[a[k, 0]] - x[a[k, 1]], x[a[k, 2]] - x[a[k, 1]]
            ang = torch.atan2(torch.linalg.cross(u, w, dim=-1).norm(dim=-1), (u * w).sum(-1)) * 180 / math.pi
            dv = ang - tt.ang_v[k]
            out["angle_rmsd"] = float(torch.sqrt((dv ** 2).mean())) if len(dv) else None
            if edge and sel is not None:
                e = sel[a].any(1) & ~sel[a].all(1)
                u, w = x[a[e, 0]] - x[a[e, 1]], x[a[e, 2]] - x[a[e, 1]]
                ae = torch.atan2(torch.linalg.cross(u, w, dim=-1).norm(dim=-1), (u * w).sum(-1)) * 180 / math.pi
                de = ae - tt.ang_v[e]
                out["edge_angles"] = int(e.sum())
                out["edge_angle_max_deg"] = float(de.abs().max()) if len(de) else 0.0
    return out


KEYS = ("cc_mask", "q", "rama_favoured_pct", "rama_outliers", "rotamer_outliers", "clash_score", "bond_rmsd", "angle_rmsd")


def _pick(d: dict) -> dict:
    return {k: (None if d.get(k) is None else round(float(d[k]), 4)) for k in KEYS} | {
        k: d[k] for k in ("rama_residues", "rotamers", "clashes", "clash_kind", "rama_outliers_pct", "rotamer_outliers_pct") if k in d}


def base(eng) -> dict:
    """The job's model's numbers (once per worker): Checks' base and the CC of its own model map."""
    b = getattr(eng, "_stats_base", None)
    if b is None:
        from .modeltools import base_cached
        ensure(eng, cc=False)
        b = eng._stats_base = base_cached(eng, "stats", lambda: _base_now(eng))
    return b


def _base_now(eng) -> dict:
    """The job's model's numbers measured: its problems summary, its model map's CC, its restraints' rmsd."""
    s = eng.checks.summary(base=True)
    from dataclasses import replace
    if eng.topo == 0 and not len(eng.changed_atoms()):
        if getattr(eng, "cc", None) is None:
            eng.cc = ModelCC(eng)
        s["cc_mask"] = eng.cc.cc()
    else:
        m0 = replace(eng.model0, xyz=np.asarray(eng.T0.x0, np.float64), b=np.asarray(eng.model0.b, np.float32))
        s["cc_mask"] = ModelCC(eng, m0).cc()
    # the restraints' rmsd of the job's model: its own topology (the engine's own T / x untouched: a live
    # refinement's thread may read them meanwhile)
    s.update(geometry_rmsd(eng, x=np.asarray(eng.T0.x0, np.float64), T=eng.T0))
    return _pick(s)


def live(eng, residues=None, wait: bool = True) -> dict:
    """The panel's numbers: whole model now, the job's model, now - job; the zone (these residues) now. wait False:
    while the model map is being made (the worker's warm-up: ~20 s for a 122k-atom model on 4 CPU threads), the
    numbers without CC_mask at once, cc_pending True (the page asks again); the job's model's numbers when kept."""
    t0 = time.perf_counter()
    held = None
    R = getattr(eng, "rechecks", None)
    if not wait and eng.checks is None and (getattr(eng, "warming", False) or (R is not None and R.building)):
        return dict(model={}, job={}, change={}, cc_pending=True, checking=True, seconds=0.0)   # (the first list being
                                               # made on another thread: the page asks again)
    if wait:
        ensure(eng)
        b, pending = base(eng), False
    else:                                      # (nothing waited for: the model map, a per-residue CC pass holding its
        from .modeltools import base_cached    # lock, the job's model's numbers - each made by the warm-up)
        ensure(eng, cc=False)
        b = getattr(eng, "_stats_base", None) or base_cached(eng, "stats", None)
        c = getattr(eng, "cc", None)
        pending = c is None or not c.lock.acquire(blocking=False)
        held = None if pending else c.lock
        b = b or {}
    try:
        s = eng.checks.summary()
        s["cc_mask"] = None if pending else eng.cc.cc()
        s.update(geometry_rmsd(eng))
        now = _pick(s)
        out = dict(model=now, job=b, change={k: (None if now.get(k) is None or b.get(k) is None else round(now[k] - b[k], 4)) for k in KEYS})
        if residues is not None and len(residues):
            rr = np.unique(np.asarray(residues, np.int64))
            rr = rr[(rr >= 0) & (rr < eng.nres)]
            atoms = np.flatnonzero(np.isin(eng.T.atom_res, rr))
            z = eng.checks.summary(rr)
            z["cc_mask"] = None if pending else eng.cc.cc_near(eng.x[atoms])
            z.update(geometry_rmsd(eng, atoms))
            out["zone"] = dict(_pick(z), residues=int(len(rr)), atoms=int(len(atoms)))
    finally:
        if held is not None:
            held.release()
    pending = pending or not b
    out["seconds"] = round(time.perf_counter() - t0, 3)
    if pending:
        out["cc_pending"] = True
    if checking(eng):                          # (an edit's re-check still running: its residues' entries are older)
        out["checking"] = True
    return out


# ------------------------------------------------------------------------------------------------- zones, the open edit
_CC_MAKE = threading.Lock()     # the model map made once (apart from _LOCK: the problems list is ready before it)


class NotReady(RuntimeError):
    """The problems list or the model map is still being made on another thread, and this thread does not wait for it
    (an edit, a live refinement: no_waiting)."""


_NOWAIT = threading.local()


@contextlib.contextmanager
def no_waiting():
    """Inside: ensure() raises NotReady instead of waiting for a list or model map another thread is making (the editing
    worker's edits and its live refinement's thread: an edit never waits for the first whole-model numbers)."""
    was = getattr(_NOWAIT, "on", False)
    _NOWAIT.on = True
    try:
        yield
    finally:
        _NOWAIT.on = was


def ready(eng, cc: bool = True) -> bool:
    """The problems list (and the model map, cc) exist: the numbers can be read without making them."""
    return eng.checks is not None and (not cc or getattr(eng, "cc", None) is not None)


def checking(eng) -> bool:
    """An edit's re-check (or the first list) is still running (modelrecheck): the list's entries near it are older."""
    R = getattr(eng, "rechecks", None)
    return bool(R is not None and R.busy())


def ensure(eng, cc: bool = True):
    """The engine's problems list (modeltools.Checks) and incremental model map (ModelCC), made once: (checks, cc). The
    two have locks of their own: a request for the problems list does not wait for a model map being made. In the
    editing worker (eng.rechecks) the list is made by the re-check thread's builder off the editing lock; a thread in
    no_waiting() gets NotReady while another one makes it."""
    from . import modeltools as mt
    made = False
    nowait = getattr(_NOWAIT, "on", False)
    R = getattr(eng, "rechecks", None)
    if eng.checks is None:
        if R is not None:
            if nowait and (R.building or getattr(eng, "warming", False)):
                raise NotReady("the problems list is being made")
            R.build(locked=nowait)               # (nowait: the worker's ops hold its lock already)
            made = eng.checks is not None and eng.checks.fresh
        else:
            with _LOCK:
                if eng.checks is None:
                    eng.checks = mt.Checks(eng)
                    made = eng.checks.fresh
    if cc and getattr(eng, "cc", None) is None:
        if nowait and (getattr(eng, "_cc_backlog", None) is not None or getattr(eng, "warming", False)):
            raise NotReady("the model map is being made")
        made = build_cc(eng) or made
    if made and getattr(eng, "cc", None) is not None and getattr(eng, "edit_path", "") and not checking(eng):
        with _LOCK:
            mt.now_store(eng)                    # (the next editing process of this job starts from them: ~3 s less)
    return eng.checks, getattr(eng, "cc", None)


def build_cc(eng, rw=None) -> bool:
    """The engine's model map (ModelCC), made once. rw (the editing worker's read / write lock): made from a copy of the
    model taken under its read lock, off it - the edits made meanwhile are kept (eng._cc_backlog: ZoneEngine.on_change)
    and applied in order when it is put in. True when it was made here from the atoms (not an earlier process's)."""
    from . import modeltools as mt
    with _CC_MAKE:
        lock = rw.read if rw is not None else contextlib.nullcontext
        while True:
            if getattr(eng, "cc", None) is not None:
                return False
            with lock():
                m = eng.edited_model()
                state = mt.now_cached(eng).get("cc")
                g0 = getattr(eng, "cc_gen", 0)        # (a version restored moves it: set_model(full=True))
                if rw is not None:
                    eng._cc_backlog = []
            try:
                c = ModelCC(eng, model=m, state=state)
            except BaseException:
                eng._cc_backlog = None
                raise
            with lock():
                if getattr(eng, "cc_gen", 0) != g0:   # (a version restored meanwhile: this map is of the model before
                    continue                          # it - the backlog holds edits, not the restore -: made again)
                for old, new in getattr(eng, "_cc_backlog", None) or []:
                    c.update(old, new)
                eng.cc = c
                eng._cc_backlog = None
            return c.fresh


def _rows_at(eng, idx, x, b):
    idx = np.asarray(idx, np.int64)
    return (np.asarray(x, np.float64)[idx].copy(), np.asarray(eng.model.element)[idx], np.asarray(b, np.float64)[idx].copy(),
            np.asarray(eng._occ_now() if hasattr(eng, "_occ_now") else eng.model.occ, np.float64)[idx])


def affected(eng, atoms, x=None, radius: float | None = None) -> np.ndarray:
    """The residues whose numbers an edit of these atoms can change (Checks.update's rule: the atoms' residues, every
    residue with an atom within CONTEXT_A (or radius) of one - at the accepted and at the new coordinates - and their
    sequence neighbours)."""
    from scipy.spatial import cKDTree
    from .modeltools import CONTEXT_A
    CONTEXT_A = CONTEXT_A if radius is None else float(radius)
    T = eng.T
    atoms = np.unique(np.asarray(atoms, np.int64))
    atoms = atoms[(atoms >= 0) & (atoms < T.n)]
    if not len(atoms):
        return np.zeros(0, np.int64)
    near = list(cKDTree(eng.x).query_ball_point(eng.x[atoms], CONTEXT_A))
    if x is not None:
        x = np.asarray(x, np.float64)
        near += list(cKDTree(x).query_ball_point(x[atoms], CONTEXT_A))
    aa = np.unique(np.concatenate([atoms] + [np.asarray(a, np.int64) for a in near]))
    rr = np.unique(T.atom_res[aa])
    rr = np.unique(np.concatenate([rr, rr - 1, rr + 1]))
    return rr[(rr >= 0) & (rr < eng.nres)]


def _metrics(eng, rr, x=None) -> tuple[dict, dict]:
    """(problems {r: {kind: text}}, numbers {r: metrics}) of residues rr at full-model coordinates x: the accepted
    coordinates (x None) read from the problems list's entries, which are kept up to date near every accepted edit; any
    other coordinates measured (Checks._compute: the residues in their context at x)."""
    checks = eng.checks
    rr = [int(r) for r in np.unique(np.asarray(rr, np.int64))]
    if not rr:
        return {}, {}
    if x is None:
        now_, mnow = checks.now, checks.mnow                   # (the re-check thread puts new dicts in, never changes these)
        R = getattr(eng, "rechecks", None)
        old = R.stale(rr) if R is not None else set()          # (near an edit whose re-check is still running: measured now)
        miss = [r for r in rr if r not in mnow or r in old]
        pr = {r: now_[r] for r in rr if r in now_ and r not in old}
        met = {r: mnow[r] for r in rr if r in mnow and r not in old}
        if miss:
            p2, _q, m2 = checks._compute(np.asarray(miss), eng.x)
            pr.update(p2)
            met.update(m2)
        return pr, met
    pr, _q, met = checks._compute(np.asarray(rr, np.int64), np.asarray(x, np.float64))
    return pr, met


def _residue_row(eng, r: int, met: dict, prob: dict, cc_r=None) -> dict:
    from . import restraints as rs
    m = met.get(r)
    key = str(eng.checks.key[r]) if r < len(eng.checks.key) else ""
    if m is None:
        return dict(r=int(r), key=key, q=None, cc=cc_r, rama=None, rotamer=None, rama_outlier=False, rotamer_outlier=False,
                    clashes=0, problems=sorted(prob.get(r, {})))
    qs, qn = m["q"]
    return dict(r=int(r), key=key, q=None if not qn else round(qs / qn, 4), cc=cc_r, rama=int(m["rama"]),
                rotamer=None if m.get("rot") is None else round(float(m["rot"]), 4), rama_outlier=m["rama"] == 0,
                rotamer_outlier=m.get("rot") is not None and m["rot"] < rs.ROT_OUTLIER, clashes=len(m["clash"]),
                problems=sorted(prob.get(r, {})))


PER_RESIDUE_MAX = 200           # a zone's per-residue CC only up to this many residues (each one its own masked CC)


def _zone(eng, rr, moving, x, M, changes) -> dict:
    """A zone's numbers from precomputed per-residue metrics M = (problems, numbers) and the model-map trial `changes`."""
    checks, cc = eng.checks, eng.cc
    pr, met = M
    S = checks._sum(met[r] for r in rr if r in met)
    rated = [met[r]["rama"] for r in rr if r in met and met[r]["rama"] >= 0]
    xf = eng.x if x is None else np.asarray(x, np.float64)
    moving = np.asarray(moving, np.int64)
    out = dict(residues=[int(r) for r in rr], moving_atoms=int(len(moving)), q=S["q"], rama_residues=S["rama_residues"],
               rama_favoured=sum(1 for v in rated if v == 2), rama_outliers=S["rama_outliers"], rotamers=S["rotamers"],
               rotamer_outliers=S["rotamer_outliers"], clashes=S["clashes"], clash_score=S["clash_score"])
    per_cc = {}
    with cc.trial(changes):
        out["cc"] = cc.cc_near(xf[moving]) if len(moving) else None
        if len(rr) <= PER_RESIDUE_MAX:
            for r in rr:
                a = np.flatnonzero(eng.T.atom_res == r)
                v = cc.cc_near(xf[a]) if len(a) else None
                per_cc[int(r)] = None if v is None else round(v, 4)
    if len(moving):
        out.update(geometry_rmsd(eng, moving, xf, edge=True))
    else:                                    # (no atom moves: no zone terms - never the whole model's rmsd)
        out.update(bond_rmsd=None, angle_rmsd=None)
    out["per_residue"] = [_residue_row(eng, int(r), met, pr, per_cc.get(int(r))) for r in rr]
    return out


def _changes(eng, moving, x, b) -> list:
    """The model-map trial of coordinates x / B b: every atom that differs from the accepted (the moving ones, and a
    tool's start that moved shell atoms too); [] when none does."""
    if x is None and b is None:
        return []
    xn = eng.x if x is None else np.asarray(x, np.float64)
    bn = eng.b if b is None else np.asarray(b, np.float64)
    d = (np.abs(xn - eng.x).max(1) > 1e-9) | (np.abs(bn - eng.b) > 1e-9)
    idx = np.flatnonzero(d)
    if not len(idx):
        return []
    return [(_rows_at(eng, idx, eng.x, eng.b), _rows_at(eng, idx, xn, bn))]


def zone_numbers(eng, residues, x=None, moving=None, b=None) -> dict:
    """A zone's numbers at full-model coordinates x (None: the accepted ones) and B b: Q (its atoms' mean), CC_mask of
    the voxels near its moving atoms (in the whole model's model map, the trial applied), Ramachandran / rotamer outliers,
    clash pairs and clashscore (MolProbity's rule), bond / angle rmsd of the terms touching the moving atoms and the worst across
    the zone's edge, and per residue. moving: the atoms that move (default: every atom of the residues). The numbers a
    refinement's or a proposal's before / after show (ZoneEngine.stats) - the same rules as the whole model's."""
    ensure(eng)
    rr = np.unique(np.asarray(residues, np.int64))
    rr = rr[(rr >= 0) & (rr < eng.nres)]
    moving = np.flatnonzero(np.isin(eng.T.atom_res, rr)) if moving is None else np.asarray(moving, np.int64)
    changes = _changes(eng, moving, x, b)
    M = _metrics(eng, rr, x if changes else None)
    return _zone(eng, rr, moving, x, M, changes)


def _delta(a: dict, b: dict, keys) -> dict:
    return {k: (None if a.get(k) is None or b.get(k) is None else round(float(b[k]) - float(a[k]), 4)) for k in keys}


ZONE_KEYS = ("q", "cc", "rama_outliers", "rotamer_outliers", "clashes", "clash_score", "bond_rmsd", "angle_rmsd",
             "edge_bond_max_z")


def open_edit(eng) -> dict | None:
    """The open edit (not accepted yet): kind live (a refinement running or settled) / proposal / build (atoms added,
    removed or renamed, with or without its refinement), what, the zone's residues, its moving atoms, the model's
    coordinates and B as they would be accepted. None when nothing is open."""
    from .modelzone import current_x
    b_open = getattr(eng, "build_open", None)
    if eng.live is not None:
        lv = eng.live
        return dict(kind="build" if b_open is not None else "live", what=lv.what, residues=np.asarray(lv.z["residues"], np.int64),
                    moving=np.asarray(lv.s.moving, np.int64), x=current_x(eng), b=None, build=b_open)
    if eng.pending is not None:
        p = eng.pending
        x = eng.x.copy()
        x[p["atoms"]] = p["after"]
        b = None
        if p.get("b_after") is not None:
            b = eng.b.copy()
            b[p["atoms"]] = p["b_after"]
        return dict(kind="build" if b_open is not None else "proposal", what=p["what"],
                    residues=np.asarray(p["zone"]["residues"], np.int64), moving=np.asarray(p["atoms"], np.int64), x=x, b=b,
                    build=b_open)
    if b_open is not None:
        near = eng._near_points(np.asarray(b_open["new"].xyz).reshape(-1, 3), 0.5)
        rr = np.unique(eng.T.atom_res[near]) if len(near) else np.zeros(0, np.int64)
        return dict(kind="build", what=b_open.get("what", ""), residues=rr, moving=near, x=None, b=None, build=b_open)
    return None


def effect(eng, edit: dict | None = None) -> dict:
    """What the open edit does, before Accept: its zone before / after / change, the whole model now / after Accept /
    change (and against the job's model), per affected residue, and the problems it fixes and makes. One evaluation:
    the affected residues measured once at the edit's coordinates; the model after = the model now with their entries
    replaced, its CC_mask by the incremental model map's trial (put back afterwards).

    A building edit (atoms added, removed or renamed) is applied before Accept: there "before" is the problems list's
    entries of the residues that were there (the list is checked again at Accept) and the CC_mask with the change taken
    back (a disulfide formed or broken changes no atom: the CC_mask before is the accepted one); the bond / angle rmsd before is the restraints' of the present topology at the accepted coordinates."""
    from .modelzone import _rows as model_rows
    t0 = time.perf_counter()
    e = open_edit(eng) if edit is None else edit
    if e is None:
        return dict(open=False)
    checks, cc = ensure(eng)
    build = e.get("build") is not None
    x, b, moving = e["x"], e["b"], np.asarray(e["moving"], np.int64)
    zr = np.unique(np.asarray(e["residues"], np.int64))
    zr = zr[(zr >= 0) & (zr < eng.nres)]
    moved = moving if x is None else np.union1d(moving, np.flatnonzero(np.abs(np.asarray(x) - eng.x).max(1) > 1e-9))
    aff = np.union1d(affected(eng, moved, x), zr).astype(np.int64)
    changes = _changes(eng, moving, x, b)
    revert = []
    if build:                               # the building edit's atoms are in the model map already: taken back for "before"
        bo = e["build"]                     # (a disulfide formed / broken: the same atoms, nothing to take back)
        revert = [] if bo.get("kind") == "ss" else [(model_rows(bo["new"]), model_rows(bo["old"]))]
        keep = set(aff.tolist())
        M0 = ({r: v for r, v in dict(checks.now).items() if r in keep}, {r: v for r, v in dict(checks.mnow).items() if r in keep})
        M1 = _metrics(eng, aff, eng.x if x is None else x)
    else:
        M0 = _metrics(eng, aff, None)
        M1 = _metrics(eng, aff, x if changes else None)
    zb = _zone(eng, zr, moving, None, M0, revert)
    za = _zone(eng, zr, moving, x, M1, changes)
    # the whole model: now (accepted), and after Accept (the affected residues' entries replaced)
    after_m = dict(checks.mnow)
    now = dict(checks._sum(dict(after_m).values()))
    for r in aff.tolist():
        after_m.pop(r, None)
    after_m.update(M1[1])
    after = dict(checks._sum(after_m.values()))
    with cc.trial(revert):
        now["cc_mask"] = cc.cc()
    with cc.trial(changes):
        after["cc_mask"] = cc.cc()
    now.update(geometry_rmsd(eng))
    after.update(geometry_rmsd(eng, x=x))
    nowp, afterp, job = _pick(now), _pick(after), base(eng)
    # problems fixed / made, residue by residue (kinds now -> after)
    pb, pa = M0[0], M1[0]
    fixed, made = [], []
    from .modelgeom import MINOR_KINDS                 # (Ramachandran allowed, cis-Pro: listed, not problems)
    for r in aff.tolist():
        k0, k1 = set(pb.get(r, {})) - set(MINOR_KINDS), set(pa.get(r, {})) - set(MINOR_KINDS)
        key = str(checks.key[r]) if r < len(checks.key) else ""
        fixed += [dict(r=r, key=key, kind=k, text=pb[r][k]) for k in sorted(k0 - k1)]
        made += [dict(r=r, key=key, kind=k, text=pa[r][k]) for k in sorted(k1 - k0)]
    rows0 = {d["r"]: d for d in zb["per_residue"]}
    per = [dict(r=d["r"], key=d["key"], before={k: v for k, v in rows0.get(d["r"], {}).items() if k not in ("r", "key")},
                after={k: v for k, v in d.items() if k not in ("r", "key")}) for d in za["per_residue"]]
    zb_ = {k: v for k, v in zb.items() if k != "per_residue"}
    za_ = {k: v for k, v in za.items() if k != "per_residue"}
    return dict(open=True, kind=e["kind"], what=e["what"], residues=[int(r) for r in zr], affected=[int(r) for r in aff],
                zone=dict(before=zb_, after=za_, change=_delta(zb_, za_, ZONE_KEYS)),
                model=dict(now=nowp, after=afterp, change=_delta(nowp, afterp, KEYS), job=job,
                           change_since_job=_delta(job, afterp, KEYS)),
                per_residue=per, problems=dict(fixed=fixed, new=made), seconds=round(time.perf_counter() - t0, 3),
                checking=checking(eng))


def numbers(eng, residues=None) -> dict:
    """Every live number the page shows, in one answer: the whole model (baseline = the job's model, now, change) and
    the zone of these residues; the open edit's effect; the fix queue's counts (fixqueue.py)."""
    from . import fixqueue
    return dict(stats=live(eng, residues), effect=effect(eng), queue=fixqueue.queue(eng, items=False))
