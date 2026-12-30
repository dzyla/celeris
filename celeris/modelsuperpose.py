# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Superposition in Exemplar (ops superpose / superpose_apply of modelzone's worker; the page's Superpose panel in
web/exemplar.js): the model being edited - a chain, a range or the editor's selection - compared with another model, the
Studio's engine (studio_align.compare: pdb_align when it is installed - sequence-guided, sequence-free or flexible
multi-domain fits, RMSD, TM-score, GDT_TS, lDDT-CA, coverage - else superpose.py's sequence pairing and one least-squares
fit, RMSD only).

    out = run(prj, j, eng, {"selection": "A", "other": {"kind": "chain", "chain": "B"}})      # NCS copy B drawn on A
    out = run(prj, j, eng, {"selection": "A:1-120", "other": {"kind": "file", "path": "models/ref.cif"},
                            "mode": "flexible"}, apply=True)                                   # A 1-120 moved onto it

The other model: another chain of the same model (NCS copies), a project model file (or an absolute path), a PDB id
(fetched once into models/pdb/), or a project job's model. Without `apply` the other model (its selection) is drawn as a
ghost on the edited one: R x + t of every heavy atom, in the page's voxels, bonds by distance; per residue of the edited
selection its C-alpha deviation from the ghost (the colouring) and lDDT-CA. With `apply` the edited selection is moved
onto the other model as ONE accepted edit (history entry: Ctrl+Z takes it back): rigid modes by one transform, flexible
by each domain's own (residues outside every domain by the largest domain's, as the Studio draws it).
"""
from __future__ import annotations

import os

import numpy as np
from . import pathmap

MODES = ("auto", "sequence", "structure", "flexible")


def _sel_list(eng, sel) -> list:
    """The editor's selection as chain selections: a chain ID / "A:10-150" (or a list of them) as given; residue
    indices (Exemplar's range / element / domain) as one "chain:lo-hi" per chain they touch."""
    if sel in (None, "", []):
        return []
    if isinstance(sel, str):
        return [x.strip() for x in sel.split(",") if x.strip()]
    if isinstance(sel, (list, tuple)) and sel and isinstance(sel[0], str):
        return [str(x).strip() for x in sel if str(x).strip()]
    from .modelgeom import resnum_int
    by = {}
    for r in sorted({int(x) for x in sel if 0 <= int(x) < eng.nres}):
        c, num, _n = eng._res_key(r)
        try:
            v = int(resnum_int(np.asarray([num]))[0])
        except (ValueError, TypeError):
            continue
        lo, hi = by.get(c, (v, v))
        by[c] = (min(lo, v), max(hi, v))
    return [f"{c}:{lo}-{hi}" for c, (lo, hi) in by.items()]


def _picked_residues(eng, sel):
    """The editor's residue indices of a selection given as indices (an int array), None for chain selections."""
    if not isinstance(sel, (list, tuple)) or not sel or isinstance(sel[0], str):
        return None
    return np.asarray(sorted({int(x) for x in sel if 0 <= int(x) < eng.nres}), np.int64)


def _now_file(eng) -> str:
    """The edited model as it is now, written for the aligner (the trace's atoms, no alternate labels), named by a digest
    of its atoms and coordinates: the aligner's cache (studio_align, keyed by path, mtime and size) never returns an
    older model's result, and a repeated comparison of the same model writes nothing."""
    import hashlib
    from dataclasses import replace
    from . import modelval as mv
    d = os.path.join(getattr(eng, "edit_path", None) or ".", "superpose")
    os.makedirs(d, exist_ok=True)
    m = eng.edited_model(np.float32)
    h = hashlib.blake2b(digest_size=10)
    h.update(np.ascontiguousarray(np.asarray(m.xyz, np.float64)).tobytes())
    for a in (m.chain, m.resseq, m.resname, m.name):
        h.update("|".join(np.asarray(a).astype(str).tolist()).encode())
    p = os.path.join(d, f"edited_{h.hexdigest()}.cif")
    if not os.path.exists(p):
        for f in os.listdir(d):                  # (the previous model's file)
            if f.startswith("edited_") and f.endswith(".cif"):
                try:
                    os.remove(os.path.join(d, f))
                except OSError:
                    pass
        m = replace(m, altloc=np.full(len(m), "", dtype=object).astype(str)) if getattr(m, "altloc", None) is not None else m
        tmp = f"{p[:-4]}.{os.getpid()}.tmp.cif"
        mv.write_cif(tmp, m, name="edited")
        pathmap.replace(tmp, p)
    return p


def other_model(prj, eng, o: dict) -> tuple:
    """(path, label, is_self) of the other model: {kind: chain} = the edited model itself; file {path}; pdb {id}; job
    {job} (that job's model file)."""
    from . import modelval as mv
    from . import pathmap
    kind = str((o or {}).get("kind") or "chain")
    if kind in ("chain", "self"):
        return None, "this model", True
    if kind == "file":
        ref = str(o.get("path") or "").strip()
        if not ref:
            raise ValueError("give the model file (its path in the project)")
        n = pathmap.native(ref)
        p = n if prj is None or os.path.isabs(n) else pathmap.join(prj.root, ref)
        if not os.path.isfile(p):
            raise ValueError(f"no model file {ref}")
        return p, os.path.basename(p), False
    if kind == "pdb":
        pid = str(o.get("id") or "").strip().upper()
        if not mv.is_pdb_id(pid):
            raise ValueError(f"{pid!r} is not a PDB id (e.g. 6CVM)")
        root = prj.root if prj is not None else (getattr(eng, "edit_path", None) or ".")
        d = os.path.join(root, "models", "pdb")
        p = os.path.join(d, f"{pid.lower()}.cif")
        if not os.path.exists(p):
            p = mv.fetch_model(pid, d, log=eng.log)
        return p, pid, False
    if kind == "job":
        if prj is None:
            raise ValueError("a job's model needs the project")
        jj = prj.job(o.get("job"))
        p = mv.model_file(jj)
        if not p:
            raise ValueError(f"{jj.name}: no model file")
        return p, jj.name, False
    raise ValueError(f"other model: chain, file, pdb or job, not {kind!r}")


def _res_index(eng) -> dict:
    """(chain, number) -> the editor's residue index."""
    out = {}
    for r in range(eng.nres):
        c, num, _n = eng._res_key(r)
        out.setdefault((c, num), r)
    return out


def _ghost(eng, m, sels, R, t) -> dict:
    """The other model's heavy atoms (its selection) at R x + t, in voxels, with bonds by distance (as reference_ghost)."""
    from scipy.spatial import cKDTree
    from . import superpose as sp
    from .restraints import COV
    el = np.char.upper(np.char.strip(np.asarray(m.element).astype(str)))
    rows = np.unique(np.concatenate([sp.rows_of(m, s) for s in sels])) if sels else np.arange(len(m))
    rows = rows[~np.isin(el[rows], ["H", "D"])]
    X = np.asarray(m.xyz, np.float64)[rows] @ np.asarray(R).T + np.asarray(t)
    rad = np.array([COV.get(e, 0.77) for e in el[rows]])
    bonds = []
    if len(X):
        for i, j in cKDTree(X).query_pairs(2.0):
            if np.linalg.norm(X[i] - X[j]) < rad[i] + rad[j] + 0.45:
                bonds += [int(i), int(j)]
    vox = (X - np.asarray(eng.origin)) / eng.apix
    return dict(xyz=np.round(vox, 3).reshape(-1).tolist(), pairs=bonds, atoms=int(len(rows)))


def _per_residue(eng, side: dict) -> dict:
    """{residue index: {d, lddt}} of the edited model's matched residues (the colouring)."""
    idx = _res_index(eng)
    out = {}
    for k, d, l in zip(side.get("keys") or [], side.get("deviation") or [], side.get("lddt") or [None] * 10 ** 6):
        r = idx.get((str(k[0]), str(k[1]).strip()))
        if r is not None and d is not None:
            out[int(r)] = dict(d=round(float(d), 3), lddt=None if l is None else round(float(l), 3))
    return out


def run(prj, j, eng, q: dict, apply: bool = False) -> dict:
    """See the module docstring. q: selection (chain / "A:10-150" / residue indices; empty = the whole model), other
    {kind, chain | path | id | job}, other_selection (its chains / range; empty: all, or for a chain of this model the
    chain), mode (auto / sequence / structure / flexible). {transform, metrics, chain_mapping, domains, notes, engine,
    per_residue, ghost | edit fields}."""
    from . import studio_align as sa
    from . import studio
    if apply and (eng.live is not None or eng.pending is not None or eng.build_open is not None):
        raise ValueError("accept or reject the open edit first")
    mode = str(q.get("mode") or "auto")
    if mode not in MODES:
        raise ValueError(f"mode: one of {', '.join(MODES)}")
    sel = _sel_list(eng, q.get("selection"))
    o = dict(q.get("other") or {})
    o_path, o_label, self_ = other_model(prj, eng, o)
    osel = _sel_list(eng, o.get("chain")) if self_ else _sel_list(eng, q.get("other_selection"))
    if self_ and not osel:
        raise ValueError("name the chain of this model to compare with (an NCS copy: B)")
    if self_ and sel and set(s.split(":")[0] for s in sel) & set(s.split(":")[0] for s in osel) \
            and not any(":" in s for s in sel + osel):
        raise ValueError("the two selections are the same chain")
    now = _now_file(eng)
    if self_:
        o_path = now
    if apply:                                   # the edited selection (mobile) onto the other (reference)
        ref, mob, rsel, msel = o_path, now, osel, sel
    else:                                       # the other (mobile) onto the edited selection (reference): a ghost
        ref, mob, rsel, msel = now, o_path, sel, osel
    opts = dict(mode=mode, ref_chains=rsel or None, mob_chains=msel or None)
    r = sa.compare(ref, mob, opts, log=eng.log)
    R, t = sa.as_matrix(r["transform"])
    out = dict(transform=r["transform"], metrics=r.get("metrics") or [], chain_mapping=r.get("chain_mapping") or [],
               domains=r.get("domains") or [], notes=list(r.get("notes") or []), engine=r.get("engine") or {},
               method=r.get("method", ""), mode=mode, other=o_label, selection=sel, other_selection=osel,
               direction="apply" if apply else "ghost")
    if not apply:
        mm = studio.read_model(mob)
        out["ghost"] = _ghost(eng, mm, msel, R, t)
        out["per_residue"] = _per_residue(eng, (r.get("per_residue") or {}).get("ref") or {})
        out["entry"] = False
        return out
    # apply: the selection's atoms moved (flexible: each domain's own transform, through the residue pairs)
    from . import superpose as sp
    m = eng.edited_model(np.float64)
    picked = _picked_residues(eng, q.get("selection"))
    if picked is not None:                      # residue indices (a domain, the page's pick): their atoms only - the
        rows = np.flatnonzero(np.isin(np.asarray(eng.T.atom_res), picked))   # chain ranges sent to the aligner span
    else:                                       # the residues between them, which are not moved
        rows = np.unique(np.concatenate([sp.rows_of(m, s) for s in sel])) if sel else np.arange(eng.T.n)
    if not len(rows):
        raise ValueError("the selection has no atoms")
    X = np.asarray(eng.x, np.float64)[rows]
    Xn = X @ R.T + t
    dom_T = _domain_transforms(r, mode) if mode == "flexible" else []
    if dom_T:
        mob_keys = (r.get("per_residue") or {}).get("mob", {}).get("keys") or []
        ref_keys = (r.get("per_residue") or {}).get("ref", {}).get("keys") or []
        dom_of = {}
        for (rc, rn), (mc, mn) in zip(ref_keys, mob_keys):
            try:
                v = int("".join(ch for ch in str(rn) if ch.isdigit() or ch == "-"))
            except ValueError:
                continue
            for k, (c, lo, hi, _R, _t) in enumerate(dom_T):
                if rc == c and lo <= v <= hi:
                    dom_of[(str(mc), str(mn).strip())] = k
        ch = np.asarray(m.chain).astype(str)[rows]
        num = np.char.strip(np.asarray(m.resseq).astype(str))[rows]
        for i in range(len(rows)):
            k = dom_of.get((ch[i], num[i]))
            if k is not None:
                Xn[i] = X[i] @ dom_T[k][3].T + dom_T[k][4]
        out["notes"].append(f"flexible: {len(dom_T)} domains each moved by its own fit; the joins between them are not "
                            "refined (Refine the zone after)")
    moved = float(np.sqrt(np.mean(np.sum((Xn - X) ** 2, 1))))
    p = dict(atoms=rows.astype(np.int64), before=X.copy(), after=Xn, b_before=None, b_after=None,
             what=f"superpose {', '.join(sel) or 'the model'} onto {o_label}" + (f" {', '.join(osel)}" if osel else ""),
             map=eng.map_tag())
    eng._apply(p, "after")
    eng.history.append(p)
    eng._fold()
    eng.future.clear()
    out.update(eng.where(), atoms=rows.tolist(), xyz=eng._vox(Xn), changed=rows.tolist(), entry=True, what=p["what"],
               moved_rms_a=round(moved, 3), per_residue=_per_residue(eng, (r.get("per_residue") or {}).get("mob") or {}))
    return out


def _domain_transforms(r: dict, mode: str) -> list:
    """Flexible fits: per domain (chain, start, end in the reference's numbering, R, t mobile -> reference) composed as
    studio_align draws them (the domain's fit on the first fit's frame). [] for a rigid result."""
    if mode != "flexible" or not r.get("domains") or not r.get("domain_fits"):
        return []
    out = []
    for d, f in zip(r["domains"], r["domain_fits"]):
        R, t = np.asarray(f[0], float), np.asarray(f[1], float)
        out.append((str(d["chain"]), int(d["start"]), int(d["end"]), R, t))
    return out
