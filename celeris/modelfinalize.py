# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Finalize a protein model: every residue named by what it is, every side chain of that type built.

`model_consistency(model)` lists every protein residue whose atoms do not match its name: side-chain atoms of the named
residue missing (`partial`), a stub - backbone and CB, nothing past it - under a name that needs more (`stub`; a
proline without CG / CD is one), side-chain atoms of another residue type (`foreign`), a proline whose ring is not
closed (`pro_open`), a main-chain atom (N, C, O) missing under a complete side chain (`backbone`), a CA-only residue
(`ca_only`). A modified amino acid (SEP, TPO, HYP, MSE ...: modelgeom.AA_EXTRA names the restraint library holds under
their own name) is compared with its own library entry, not its parent's; OT1 / OT2 count as O / OXT.

`finalize(model, vol, ...)` (RefineModel `finalize`) makes a model consistent in four steps:
  1. identity: a residue whose atoms already match its name keeps it, bit for bit; a modified amino acid, a residue that
     lacks only main-chain atoms and an alanine of a chain that holds other types (a run of alanines, not a poly-Ala
     trace) or that the sequence confirms are never changed. For the others the sequence names the
     type when one is given and the chain's numbering agrees with it (`sidechains.identities`'s alignment); without
     one the type is called from the map (`call_types`): each of the 20 types is placed on the residue's own backbone
     by the rotamer search and scored by the correlation of the map with the model's calculated density within
     `PATCH_A` of the residue's CA (`_patch_cc`: atoms as Gaussians of `BLUR` x the resolution, the atoms around it
     included), read as its Fisher z times the patch's independent resolution cells (`_score`: differences in nats), so
     a type whose atoms lie in empty space or whose atoms leave density unexplained scores lower.
     The table reports the call, the runner-up and the difference of their scores - evidence, no verdict.
  2. side chains: every residue named (or called) a type with side-chain atoms gets them from the ideal residue,
     rotamer search and local refinement as RefineModel's `build_side_chains` does, without its acceptance test (the
     purpose is a complete model; the test's numbers are in the table); except where the local resolution is coarser
     than `side_chain_max_res_a`: there nothing is invented. Prolines (ring) are always built.
  3. residues that stay without side chain are named by what is present: a name given by a sequence is kept (a stub
     deposited models carry too, listed as `truncated by choice`), a name called from the map or a guess becomes ALA
     (CB present) or UNK (no CB), with the reason in the table. A residue that keeps side-chain atoms past CB and was
     not rebuilt keeps them and its name (listed as left inconsistent): no atom of the input is deleted.
  4. names, atom order within each residue (the ideal residue's), a C-terminal OXT where a chain ends; hydrogens are
     dropped, as RefineModel's side-chain stage drops them. The report counts rebuilt side chains, renamed residues and residues left as UNK and runs
     `model_consistency` on the result.
"""
from __future__ import annotations

import time

import numpy as np

from . import modelgeom as mg

BACKBONE = ("N", "CA", "C", "O", "OXT")
PLACE_TOP_K = 1             # the type call's rotamer search: the best-fitting shortlisted pose, relaxed this many iterations
PLACE_RELAX = 2             # (build_side_chains' own search, 100 iterations of local refinement, follows for the chosen type)
PATCH_A = 5.5               # the fit of a type is read in the map within this distance of the residue's CA ...
PATCH_STEP_A = 0.9          # ... on a grid of this spacing
BLUR = 0.35                 # an atom's density in the calculated patch: a Gaussian of this x the resolution (sd) ...
ATOM_WEIGHT = dict(H=1.0, C=6.0, N=7.0, O=8.0, S=16.0, SE=34.0)   # ... times its atomic number
CALL_RES_A = 5.0            # no type is called where the local resolution is coarser than this


def _atoms(model, k, r, heavy=True):
    nm = model.name.astype(str)[r["start"][k]:r["end"][k]]
    if heavy:
        el = np.asarray(model.element).astype(str)[r["start"][k]:r["end"][k]]
        nm = nm[~np.isin(el, ("H", "D"))]
    return nm


TERMINAL_NAMES = {"OT1": "O", "OT2": "OXT"}   # C-terminal oxygens as CHARMM / GROMACS name them


def own_heavy(name: str):
    """The heavy atoms (OXT left out) of a modified amino acid as the restraint library holds it: a name of
    modelgeom.AA_EXTRA the library has under its own name (SEP, TPO, PTR, HYP, MSE, KCX ...). None for the 20 standard
    residues and for names that only rename their parent's atoms (HIE, CYX, ASH ...: compared with the parent)."""
    if name in mg.HEAVY or name not in mg.AA_EXTRA:
        return None
    from . import restraints as rs
    m = rs.library()["monomers"].get(name)
    if m is None or not m.get("atoms"):
        return None
    return tuple(a for a, e in zip(m["atoms"], m.get("el") or [""] * len(m["atoms"]))
                 if str(e).upper() not in ("H", "D") and a != "OXT")


def modified(name: str) -> bool:
    """A modified amino acid (own_heavy): finalize keeps it as it is."""
    return own_heavy(name) is not None


def residue_kind(name: str, atoms) -> tuple:
    """(kind, missing, foreign) of one residue named `name` with these heavy atoms: ok / ca_only / stub / partial /
    foreign / pro_open / backbone. stub, partial and foreign are read from the side-chain atoms alone; a residue whose
    side chain matches its name but lacks N, C or O is `backbone`. OT1 / OT2 count as O / OXT."""
    rn = mg.AA_EXTRA.get(name, name)
    own = own_heavy(name)
    met = rn == "MET"
    sel = (lambda q: "SD" if met and q == "SE" else q)             # selenomethionine's SE stands for SD
    have = {sel(TERMINAL_NAMES.get(a, a)) for a in atoms}
    want = {sel(a) for a in (own if own is not None else mg.HEAVY[rn])}
    if have == {"CA"}:
        return "ca_only", sorted(want - {"CA"}), []
    main = {"N", "CA", "C", "O"}
    side = want - main
    side_have = have - main - {"OXT"}
    foreign = sorted(side_have - side)
    missing_side = sorted(side - have)
    missing = sorted(want - have)
    if foreign:
        return "foreign", missing, foreign
    if missing_side and {"N", "CA", "C"} <= have and side_have <= {"CB"}:
        return ("pro_open" if rn == "PRO" else "stub"), missing, []
    if missing_side:
        return ("pro_open" if rn == "PRO" and ({"CG", "CD"} & set(missing_side)) else "partial"), missing, []
    if missing:
        return "backbone", missing, []
    return "ok", [], []


def model_consistency(model) -> dict:
    """Every protein residue whose atoms do not match its name. Returns dict(rows=[one dict per inconsistent residue:
    chain, num, name, kind, missing, foreign], counts={kind: n}, residues=n protein residues, consistent=n ok).
    Kinds: stub (backbone + CB under a name that needs more side-chain atoms), partial (some side-chain atoms
    missing), foreign (side-chain atoms of another residue type: e.g. an ALA with a Lys side chain), pro_open (a proline
    without CG / CD, or with N - CD more than 1.7 A apart), backbone (N, C or O missing, the side chain complete),
    ca_only. A proline whose ring is closed is ok; a modified amino acid is compared with its own library entry."""
    r = mg.residues(model)
    rows, counts, n_prot = [], {}, 0
    xyz = np.asarray(model.xyz)
    for k in range(len(r["start"])):
        nm = str(r["name"][k])
        if r["kind"][k] != "protein":
            continue
        n_prot += 1
        a = _atoms(model, k, r)
        kind, missing, foreign = residue_kind(nm, a)
        if kind == "ok" and mg.AA_EXTRA.get(nm, nm) == "PRO":
            names = model.name.astype(str)[r["start"][k]:r["end"][k]]
            ii = {x: r["start"][k] + j for j, x in enumerate(names)}
            if "N" in ii and "CD" in ii and np.linalg.norm(xyz[ii["N"]] - xyz[ii["CD"]]) > 1.7:
                kind = "pro_open"
        if kind != "ok":
            rows.append(dict(chain=str(r["chain"][k]), num=str(r["num"][k]), name=nm, kind=kind, missing=missing,
                             foreign=foreign))
            counts[kind] = counts.get(kind, 0) + 1
    return dict(rows=rows, counts=counts, residues=n_prot, consistent=n_prot - len(rows))


# ------------------------------------------------------------------------------------------------- the type call
RENAME_MARGIN = 3.0         # a residue keeps its own name unless another type scores this much better (nats of the
                            # log-likelihood ratio, a factor 20)
CALL_MARGIN = 3.0           # a type is called for a residue named ALA / UNK only when it beats the runner-up by this (nats)
FREE_NAMES = ("ALA", "UNK")  # names that say nothing (a poly-Ala trace, an unknown); a call replaces them without margin
ACCEPT_ALL = dict(q_margin=-1e9, ratio_min=-1e9, z_min=-1e9, qb_margin=None)


def _key(r, k):
    return (str(r["chain"][k]), str(r["num"][k]))


def _strip_side(model, keys: set):
    """The model with the side-chain atoms (everything past the backbone, CB too) of the residues `keys` removed and
    those residues named UNK, and hydrogens dropped."""
    from . import modelval as mv
    r = mg.residues(model)
    keep = np.ones(len(model), bool)
    keep[np.isin(np.asarray(model.element).astype(str), ("H", "D"))] = False
    an = model.name.astype(str)
    out_name = model.resname.astype(str).copy()
    for k in range(len(r["start"])):
        if _key(r, k) in keys and r["kind"][k] == "protein":
            sl = slice(r["start"][k], r["end"][k])
            keep[sl] &= np.isin(an[sl], BACKBONE)
            out_name[sl] = "UNK"
    m = mv.subset(model, np.flatnonzero(keep))
    m.resname = out_name[keep]
    return m


_PATCH = None


def _patch_template():
    global _PATCH
    if _PATCH is None:
        g = np.arange(-PATCH_A, PATCH_A + 1e-6, PATCH_STEP_A)
        p = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        _PATCH = p[np.linalg.norm(p, axis=1) <= PATCH_A]
    return _PATCH


def _score(cc: float, res: float) -> float:
    """The fit of a type as a log-likelihood-like score: the Fisher z of the patch correlation x the patch's independent
    resolution cells (its volume / res^3), so that differences are in nats and a prior in nats adds to them."""
    if not np.isfinite(cc):
        return float("-inf")
    n_eff = (4.0 / 3.0 * np.pi * PATCH_A ** 3) / max(res, 1.0) ** 3
    return float(n_eff * np.arctanh(np.clip(cc, -0.999, 0.999)))


def _patch_cc(model, xyz, tree, rows, vol, apix, origin, res) -> float:
    """Correlation of the map and the model's calculated density (atoms as Gaussians, BLUR x res, weighted by atomic
    number) on a grid within PATCH_A of the residue's CA, the whole model's atoms around it included."""
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    an = model.name.astype(str)
    ca = [i for i in rows if an[i] == "CA"]
    if not ca:
        return float("nan")
    c = xyz[ca[0]]
    pts = c + _patch_template()
    near = tree.query_ball_point(c, PATCH_A + 6.0)
    el = np.asarray(model.element).astype(str)[near]
    w = np.array([ATOM_WEIGHT.get(e.upper(), 6.0) for e in el])
    d2 = ((pts[:, None, :] - xyz[near][None]) ** 2).sum(-1)
    s2 = (BLUR * max(res, 1.0)) ** 2
    calc = (np.exp(-d2 / (2 * s2)) * w[None]).sum(1)
    vox = ((pts - np.asarray(origin)[None]) / apix)[:, ::-1].T
    obs = map_coordinates(np.asarray(vol, np.float32), vox, order=1, mode="nearest")
    if np.std(calc) < 1e-9 or np.std(obs) < 1e-9:
        return 0.0
    return float(np.corrcoef(calc, obs)[0, 1])


def _place_score(base, assign: dict, vol, apix, origin, res, wdev, map_weight, skip_new: bool, log):
    """Place the type assign[key] on each residue `key` of `base` (their side chains absent) by the rotamer search and
    score it. Returns ({key: score}, model with the side chains placed, its coordinates)."""
    import torch
    from . import gpu
    from . import modelrefine as mr
    from . import restraints as rs
    from . import sidechains as sc
    rb = mg.residues(base)
    cands = [c for c in sc.candidates(base, assign) if c["buildable"] and (c["chain"], c["num"]) in assign]
    if not cands:
        return {}, base, None
    full, rows_of = sc.complete(base, cands)
    T = rs.build(full)
    X = torch.as_tensor(T.x0, device=wdev)
    E = mr.Energy(T, wdev)
    lv = mr.MapLevel(np.asarray(vol, np.float32), apix, origin, res, X, wdev)
    res_idx = set(int(r_) for r_ in rows_of)
    an = full.name.astype(str)
    skip = None
    if skip_new:
        skip = np.zeros(T.n, bool)
        for _r, (rows, _side) in rows_of.items():
            skip[rows[~np.isin(an[rows], BACKBONE)]] = True
    try:
        if gpu.is_gpu(wdev):
            X, _s = mr.rotamer_search_batched(E, X, lv, w_map=map_weight, top_k=PLACE_TOP_K, relax_iters=PLACE_RELAX,
                                              residues=res_idx, rebuild=True, env_skip=skip, log=lambda *a, **k: None,
                                              label="")
        else:
            X, _s = mr.rotamer_search(E, X, lv, w_map=map_weight, top_k=PLACE_TOP_K, relax_iters=PLACE_RELAX,
                                      residues=res_idx, rebuild=True, env_skip=skip)
    except Exception as e:            # noqa: BLE001 - a type that cannot be placed scores as built
        log(f"[finalize] rotamer search failed ({type(e).__name__}); scored as built")
    xyz = X.detach().cpu().numpy().astype(np.float64)
    rf = mg.residues(full)
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    out = {}
    for k, (rows, _side) in rows_of.items():
        out[_key(rf, k)] = _score(_patch_cc(full, xyz, tree, rows, vol, apix, origin, res), res)
    placed = full
    placed.xyz = X.detach().cpu().numpy().astype(np.float64)
    return out, placed, X


def _gly_scores(base, ok: dict, vol, apix, origin, res) -> dict:
    """The score of a glycine (no side-chain atom, not even CB) on each residue of `ok` ({key: residue index})."""
    from scipy.spatial import cKDTree
    xyz = np.asarray(base.xyz, np.float64)
    tree = cKDTree(xyz)
    rb = mg.residues(base)
    return {key: _score(_patch_cc(base, xyz, tree, np.arange(rb["start"][k], rb["end"][k]), vol, apix, origin, res), res)
            for key, k in ok.items()}


ROUND2_TOP = 20             # the second round re-scores each residue's best types (and its own name) in the environment
ROUND2_GROUPS = 3           # ... with the residues in this many groups (every n-th along a chain): a residue's neighbours
                            # in sequence are in place as called, so a side chain does not score the density of the next


def call_types(model, vol, apix: float, origin, res: float, keys, localres=None, prior: dict | None = None,
               device=None, work_device=None, map_weight: float = 30.0, log=print) -> dict:
    """The type of each residue of `keys` ((chain, number) pairs) called from the map. Round 1: every one of the 20 types
    placed on the residue's own backbone by the rotamer search and scored by the patch correlation (_score of
    _patch_cc, module docstring); the residues' own side chains are absent, so two neighbours may both claim a
    density. Round 2: the model with round 1's calls built; each residue's best ROUND2_TOP types (and its current name)
    are placed again and scored with its neighbours' side chains in place (the residues in ROUND2_GROUPS groups, one
    group's side chains taken out at a time). prior: {key: {type: log probability}} added to the score. Returns
    {key: dict(scores={type: score}, call, runner_up, margin)}; residues whose N, CA, C are not all there are left out."""
    from . import modelrefine as mr
    from . import modelval as mv
    import torch
    keys = set(keys)
    base = _strip_side(model, keys)
    rb = mg.residues(base)
    nm_b = base.name.astype(str)
    ok = {_key(rb, k): k for k in range(len(rb["start"])) if _key(rb, k) in keys
          and {"N", "CA", "C"} <= set(nm_b[rb["start"][k]:rb["end"][k]])}
    if not ok:
        return {}
    from . import sidechains as sc
    wdev = sc._work_device(work_device, whole=True)
    scores = {key: {} for key in ok}
    for t in mg.AA:
        if t == "GLY":
            for key, v in _gly_scores(base, ok, vol, apix, origin, res).items():
                scores[key]["GLY"] = v
            continue
        sc_, _m, _x = _place_score(base, {key: t for key in ok}, vol, apix, origin, res, wdev, map_weight, True, log)
        for key, v in sc_.items():
            scores[key][t] = v

    def finish(scores):
        out = {}
        for key, s_ in scores.items():
            s = dict(s_)
            if prior and key in prior:
                for t in s:
                    s[t] += float(prior[key].get(t, -10.0))
            order = sorted(s, key=lambda t: -s[t])
            if len(order) >= 2:
                out[key] = dict(scores=s, call=order[0], runner_up=order[1], margin=round(s[order[0]] - s[order[1]], 3))
        return out
    first = finish(scores)
    if not first:
        return first
    # round 2: neighbours' side chains in place
    calls = {key: d["call"] for key, d in first.items()}
    rm = mg.residues(model)
    cur = {_key(rm, k): str(rm["name"][k]) for k in range(len(rm["start"]))}
    _s, built, _X = _place_score(base, {k: t for k, t in calls.items() if t != "GLY"}, vol, apix, origin, res, wdev,
                                 map_weight, True, log)
    if built is base:
        return first
    rbuilt = mg.residues(built)
    order_keys = [_key(rbuilt, k) for k in range(len(rbuilt["start"])) if _key(rbuilt, k) in first]
    groups = {}
    last_chain, n = None, 0
    for key in order_keys:
        if key[0] != last_chain:
            last_chain, n = key[0], 0
        groups[key] = n % ROUND2_GROUPS
        n += 1
    second = {key: dict(first[key]["scores"]) for key in first}
    for g in range(ROUND2_GROUPS):
        gk = {k for k, v in groups.items() if v == g}
        if not gk:
            continue
        bg = _strip_side(built, gk)
        rg_ = mg.residues(bg)
        rbg = {_key(rg_, k): k for k in range(len(rg_['start']))}
        top = {}
        for key in gk:
            s = first[key]["scores"]
            tt = sorted((t for t in s if t != "GLY"), key=lambda t: -s[t])[:ROUND2_TOP]
            if cur.get(key) in mg.AA and cur[key] not in tt and cur[key] != "GLY":
                tt.append(cur[key])
            top[key] = tt
        for key, v in _gly_scores(bg, {k_: v_ for k_, v_ in ((k2, rbg[k2]) for k2 in gk if k2 in rbg)}, vol, apix, origin, res).items():
            second[key]["GLY"] = v
        for t in mg.AA:
            if t == "GLY":
                continue
            assign = {key: t for key in gk if t in top[key]}
            if not assign:
                continue
            sc_, _m, _x = _place_score(bg, assign, vol, apix, origin, res, wdev, map_weight, False, log)
            for key, v in sc_.items():
                second[key][t] = v
        for key in gk:                                # types not re-scored drop out of the call (round 1's value stays
            for t in list(second[key]):               # only for the record, below)
                if t not in top[key] and t != "GLY":
                    second[key][t] = first[key]["scores"][t] - 1e3
    return finish(second)


# ------------------------------------------------------------------------------------------------- finalize
def _order_atoms(model):
    """Atoms of each residue in the ideal residue's order (backbone N CA C O, side chain, OXT last); residues of unknown
    type and everything else keep theirs. Residue order is kept."""
    from . import modelval as mv
    r = mg.residues(model)
    an = model.name.astype(str)
    el = np.asarray(model.element).astype(str)
    perm = []
    for k in range(len(r["start"])):
        rows = np.arange(r["start"][k], r["end"][k])
        nm_k = str(r["name"][k])
        rn = None if modified(nm_k) else mg.AA_EXTRA.get(nm_k, nm_k)
        if rn in mg.HEAVY:
            pos = {a: j for j, a in enumerate(mg.HEAVY[rn])}
            alt = getattr(model, "altloc", None)
            alt = np.asarray(alt).astype(str) if alt is not None else np.full(len(model), "")
            key = [(2 if el[i] in ("H", "D") else 0) * 1000 + pos.get(an[i], 98 if an[i] != "OXT" else 99) for i in rows]
            order = sorted(range(len(rows)), key=lambda j: (alt[rows[j]], key[j], j)) if alt[rows].any() else \
                np.argsort(np.array(key), kind="stable")
            rows = rows[np.asarray(order, int)]
        perm.extend(rows.tolist())
    perm = np.asarray(perm, int)
    return model if np.array_equal(perm, np.arange(len(model))) else mv.subset(model, perm)


def add_oxt(model) -> tuple:
    """(model, n): an OXT on the last protein residue of each chain that has none and a C, CA and O (in the peptide plane,
    1.25 A from C, opposite O and CA)."""
    from . import modelval as mv
    r = mg.residues(model)
    an = model.name.astype(str)
    prot = [k for k in range(len(r["start"])) if r["kind"][k] == "protein" or str(r["name"][k]) == "UNK"]
    last = {}
    for k in prot:
        last[str(r["chain"][k])] = k
    add = []
    for ch, k in last.items():
        rows = np.arange(r["start"][k], r["end"][k])
        at = {a: int(i) for a, i in zip(an[rows], rows)}
        if "OXT" in at or "OT2" in at or modified(str(r["name"][k])) or not {"C", "CA", "O"} <= set(at):
            continue
        c, ca, o = (np.asarray(model.xyz)[at[q]] for q in ("C", "CA", "O"))
        u = (o - c) / np.linalg.norm(o - c) + (ca - c) / np.linalg.norm(ca - c)
        n_ = np.linalg.norm(u)
        if n_ < 1e-6:
            continue
        add.append((at["O"], c - 1.25 * u / n_))
    if not add:
        return model, 0
    ext = mv.subset(model, np.asarray([src for src, _x in add], int))
    ext.name = np.array(["OXT"] * len(add))
    ext.xyz = np.array([x for _s, x in add], np.float64)
    ext.element = np.array(["O"] * len(add))
    return _order_atoms(_insert_after(model, ext, [src for src, _x in add])), len(add)


def _terminal_names(model, keys):
    """`model` with OT1 / OT2 named O / OXT in the protein residues `keys` ((chain, number)) that have no atom of that
    name (a copy; the same model when there is none)."""
    from . import modelval as mv
    an = model.name.astype(str)
    if not np.isin(an, list(TERMINAL_NAMES)).any():
        return model
    r = mg.residues(model)
    new = an.copy()
    for k in range(len(r["start"])):
        if r["kind"][k] != "protein" or _key(r, k) not in keys:
            continue
        sl = slice(r["start"][k], r["end"][k])
        for a, b in TERMINAL_NAMES.items():
            if a in an[sl] and b not in an[sl]:
                new[sl] = np.where(an[sl] == a, b, new[sl])
    out = mv.subset(model, np.arange(len(model)))
    out.name = new
    return out


def _insert_after(model, ext, after_rows):
    """`model` with the atoms of `ext` placed right after atom rows `after_rows` (one each)."""
    from . import modelval as mv
    n = len(model)
    from .modelzone import cat_models
    allm = cat_models([model, ext])
    order = []
    where = {int(a): j for j, a in enumerate(after_rows)}
    for i in range(n):
        order.append(i)
        if i in where:
            order.append(n + where[i])
    return mv.subset(allm, np.asarray(order, int))


def _local_res_of(model, r, localres, vol, apix, origin, res):
    """Per residue local resolution (A): the local-resolution map's mean over its atoms, else the map's resolution."""
    out = np.full(len(r["start"]), float(res))
    if localres is None or np.shape(localres) != np.shape(vol):
        return out
    from . import modelval as mv
    import torch
    vox = torch.as_tensor((np.asarray(model.xyz) - np.asarray(origin)[None]) / apix, dtype=torch.float32)
    lr = mv.sample_at(torch.as_tensor(np.asarray(localres, np.float32)), vox)
    lr = np.asarray(lr)
    for k in range(len(r["start"])):
        v = lr[r["start"][k]:r["end"][k]]
        v = v[v > 0]
        if len(v):
            out[k] = float(np.clip(np.mean(v), min(res, 1.5), max(res, 8.0)))
    return out


def _one_half(use_half) -> str:
    """The side-chain builder's note when finalize works on one half map alone (the other kept free for the report)."""
    return f"half map {int(use_half)} alone, the other kept free for the report" if use_half else ""


def finalize(model, vol, apix: float, origin, res: float, half1=None, half2=None, localres=None, sequence: str = "",
             sample: dict | None = None, map_weight: float = 30.0, max_res: float = 5.0, prior: dict | None = None,
             use_half: int = 0, device=None, work_device=None, cdl: bool = False, log=print) -> dict:
    """Finalize `model` (module docstring). Returns {model, table (one row per residue changed or left inconsistent:
    chain, num, name_in, name_out, action, source, call, runner_up, margin, reason), summary, before, after
    (model_consistency)}. A model whose residues all match their names comes back unchanged, atom for atom."""
    from . import modelval as mv
    from . import sidechains as sc
    t0 = time.perf_counter()
    m0 = model
    before = model_consistency(m0)
    r0 = mg.residues(m0)
    seqs = sc._sequences(sequence, sample)
    local = _local_res_of(m0, r0, localres, vol, apix, origin, res)
    nm0 = m0.name.astype(str)
    # residues to decide: inconsistent ones (not a modified amino acid, kept as it is; not one that lacks only main-chain
    # atoms), UNK, and ALA / UNK in poly-Ala runs whose identity is unknown
    held = {_key(r0, k) for k in range(len(r0["start"])) if modified(str(r0["name"][k]))}   # (alternates of one too)
    bad = {(d["chain"], d["num"]): d for d in before["rows"] if d["kind"] not in ("ca_only", "backbone")
           and (d["chain"], d["num"]) not in held}
    unk = {_key(r0, k) for k in range(len(r0["start"])) if str(r0["name"][k]) == "UNK"
           and {"N", "CA", "C"} <= set(nm0[r0["start"][k]:r0["end"][k]])}
    vague = [k for k in range(len(r0["start"])) if (r0["kind"][k] == "protein" or _key(r0, k) in unk)
             and str(r0["name"][k]) in FREE_NAMES]
    poly = set()
    run = []
    for k in vague + [None]:
        if run and (k is None or _key(r0, k)[0] != _key(r0, run[-1])[0]
                    or mg.resnum_int([r0["num"][k]])[0] != mg.resnum_int([r0["num"][run[-1]]])[0] + 1):
            if len(run) >= sc.POLY_ALA_RUN:
                poly.update(_key(r0, q) for q in run)
            run = []
        if k is not None:
            run.append(k)
    # the sequence names the residues to decide too (a wrong Pro over an Ala backbone): they are UNK for the alignment,
    # and so are the poly-Ala runs, so that an alanine the sequence confirms is known as one
    seq_names = {}
    if seqs and (bad or unk or poly):
        mu = mv.subset(m0, np.arange(len(m0)))
        rn_ = mu.resname.astype(str).copy()
        for k in range(len(r0["start"])):
            if _key(r0, k) in bad or _key(r0, k) in poly:
                rn_[r0["start"][k]:r0["end"][k]] = "UNK"
        mu.resname = rn_
        seq_names = {k_: v_ for k_, v_ in sc.identities(mu, sequence, sample).items() if k_ in set(bad) | poly | unk}
    # a poly-Ala run is of unknown identity in a chain of ALA / GLY / UNK alone (a trace) that no sequence places; an
    # alanine of a chain that holds other types, or one the sequence confirms, is an alanine
    typed = {str(r0["chain"][k]) for k in range(len(r0["start"])) if r0["kind"][k] == "protein"
             and str(r0["name"][k]) not in ("ALA", "GLY")}
    poly = {k_ for k_ in poly if k_ in bad or k_ in unk or (seq_names[k_] != "ALA" if k_ in seq_names
                                                             else k_[0] not in typed)}
    seq_names = {k_: v_ for k_, v_ in seq_names.items() if k_ in bad or k_ in unk or k_ in poly}
    decide = set(bad) | poly | unk
    if not decide:                                   # nothing to name or build: the model as it is, atom for atom
        return dict(model=m0, table=[], before=before, after=before, side_chains=None, side_table=[],
                    summary=dict(residues=before["residues"], inconsistent_before=len(before["rows"]),
                                 by_kind_before=before["counts"], inconsistent_after=len(before["rows"]),
                                 by_kind_after=before["counts"], rebuilt=0, renamed=0, named_by_sequence=0,
                                 called_from_map=0, unresolved=0,
                                 left_unk=int(np.sum(r0["name"].astype(str) == "UNK")), truncated_by_choice=0,
                                 left_inconsistent=0, oxt_added=0, side_chain_max_res_a=max_res,
                                 seconds=round(time.perf_counter() - t0, 1),
                                 clean=all(d["kind"] == "ca_only" for d in before["rows"])))
    m0 = _terminal_names(m0, decide)                 # OT1 / OT2 -> O / OXT: a rebuilt residue keeps them
    nm0 = m0.name.astype(str)
    # identity: sequence first, then the map
    rk0 = {_key(r0, k): k for k in range(len(r0["start"]))}
    call_keys = [key for key in decide if key not in seq_names
                 and not (seqs and bad.get(key, {}).get("name") not in (None,) + FREE_NAMES)]
    call_keys = [key for key in call_keys if {"N", "CA", "C"} <= set(nm0[r0["start"][rk0[key]]:r0["end"][rk0[key]]])]
    rk = {_key(r0, k): k for k in range(len(r0["start"]))}
    lim = min(CALL_RES_A, max_res) if max_res else CALL_RES_A
    call_keys = [key for key in call_keys if local[rk[key]] <= lim]
    called = {}
    if call_keys:
        log(f"[finalize] type of {len(call_keys)} residues called from the map (20 types each)")
        called = call_types(m0, (half1 if use_half == 1 else half2) if use_half else vol, apix, origin, res, call_keys, localres, prior, device, work_device, map_weight, log)
    names, source, table_info = {}, {}, {}
    for key in decide:
        nm = str(r0["name"][rk[key]])
        if key in seq_names:
            names[key], source[key] = seq_names[key], "sequence"
        elif key in called:
            c = called[key]
            cur = c["scores"].get(nm) if nm not in FREE_NAMES else None
            if cur is not None and c["scores"][c["call"]] - cur < RENAME_MARGIN:
                names[key], source[key] = nm, "name kept"
            elif nm in FREE_NAMES and (c["margin"] < CALL_MARGIN or (nm in c["scores"] and c["call"] != nm and
                                                                     c["scores"][c["call"]] - c["scores"][nm] < RENAME_MARGIN)):
                names[key], source[key] = nm, "unresolved"          # the map does not tell the type: nothing is invented
            else:
                names[key], source[key] = c["call"], "map call"
            table_info[key] = dict(call=c["call"], runner_up=c["runner_up"], margin=c["margin"])
        else:
            names[key], source[key] = (nm if nm != "UNK" else "UNK"), "name"
    # a glycine by the sequence or the map loses its atoms past CA; a residue the model names GLY keeps what it has
    gly = {k_ for k_, v in names.items() if v == "GLY" and source[k_] in ("sequence", "map call")}
    build_names = {k_: v for k_, v in names.items() if v not in ("UNK", "GLY") and (v != str(r0["name"][rk[k_]])
                                                                                        or k_ in bad)}
    rule = dict(ACCEPT_ALL, max_res=max_res)
    work = vol
    if use_half:
        work = half1 if use_half == 1 else half2
    out = sc.build_side_chains(m0, work if use_half else vol, apix, origin, res,
                               None if use_half else half1, None if use_half else half2, work_half=1,
                               localres=localres, map_weight=map_weight, names=build_names, log=log, rule=rule,
                               device=device, work_device=work_device, cdl=cdl, in_sample=_one_half(use_half))
    m1 = out["model"]
    # glycines: CB removed
    r1 = mg.residues(m1)
    keep = np.ones(len(m1), bool)
    resn = m1.resname.astype(str).copy()
    nm1 = m1.name.astype(str)
    for k in range(len(r1["start"])):
        key = _key(r1, k)
        if key in gly and (r1["kind"][k] == "protein" or str(r1["name"][k]) == "UNK"):
            sl = slice(r1["start"][k], r1["end"][k])
            keep[sl] &= ~np.isin(nm1[sl], [a for a in set(nm1[sl]) if a not in ("N", "CA", "C", "O", "OXT")])
            resn[sl] = "GLY"
    m1 = mv.subset(m1, np.flatnonzero(keep))
    m1.resname = resn[keep]
    # prolines are built wherever they are: the ring is fixed by the backbone
    c1 = model_consistency(m1)
    pro = [d for d in c1["rows"] if d["name"] == "PRO" and d["kind"] in ("stub", "pro_open", "partial")]
    if pro:
        r1 = mg.residues(m1)
        ix = {_key(r1, k): k for k in range(len(r1["start"]))}
        o2 = sc.build_side_chains(m1, work if use_half else vol, apix, origin, res, None if use_half else half1,
                                  None if use_half else half2, work_half=1, localres=None, map_weight=map_weight,
                                  residues=[ix[(d["chain"], d["num"])] for d in pro], log=log,
                                  rule=dict(ACCEPT_ALL, max_res=0), device=device, work_device=work_device, cdl=cdl,
                                  in_sample=_one_half(use_half))
        m1 = o2["model"]
    # what is still a stub: named by what is present, unless the sequence names it
    c2 = model_consistency(m1)
    r1 = mg.residues(m1)
    ix = {_key(r1, k): k for k in range(len(r1["start"]))}
    keep = np.ones(len(m1), bool)
    resn = m1.resname.astype(str).copy()
    nm1 = m1.name.astype(str)
    reasons, final_name = {}, {}
    for d in c2["rows"]:
        key = (d["chain"], d["num"])
        k = ix[key]
        sl = slice(r1["start"][k], r1["end"][k])
        have = set(nm1[sl])
        if d["kind"] in ("ca_only", "backbone") or modified(d["name"]):
            continue
        if have - set(BACKBONE) - {"CB"} - set(TERMINAL_NAMES):       # side-chain atoms past CB, not rebuilt: kept
            reasons[key] = "side chain not built (" + (
                f"local resolution {local[rk[key]]:.1f} A coarser than {max_res:g} A" if max_res and local[rk[key]] > max_res
                else "not built") + "); its atoms and name kept"
            continue
        if source.get(key) == "sequence" or (seqs and source.get(key) in ("name", "name kept") and d["name"] not in FREE_NAMES):
            reasons[key] = ("named by the sequence" if source.get(key) == "sequence" else "name from the model, kept")\
                + "; side chain not built (" + (
                f"local resolution {local[rk[key]]:.1f} A coarser than {max_res:g} A" if max_res and local[rk[key]] > max_res
                else "not built") + ")"
            final_name[key] = d["name"]
            continue
        new = "ALA" if "CB" in have else "UNK"
        resn[sl] = new
        final_name[key] = new
        reasons[key] = (f"side chain not built (local resolution {local[rk[key]]:.1f} A coarser than {max_res:g} A): "
                        f"named {new} by the atoms present") if max_res and local[rk[key]] > max_res else \
            f"side chain not built: named {new} by the atoms present"
    m2 = mv.subset(m1, np.flatnonzero(keep))
    m2.resname = resn[keep]
    m2, n_oxt = add_oxt(m2)
    m2 = _order_atoms(m2)
    after = model_consistency(m2)
    # the table
    rA = mg.residues(m2)
    nowname = {_key(rA, k): str(rA["name"][k]) for k in range(len(rA["start"]))}
    side_tab = {(row["chain"], str(row["num"])): row for row in out["table"]} if out.get("table") else {}
    rows = []
    n_re, n_ren, n_unk, n_left = 0, 0, 0, 0
    kept_stub = 0
    for key in sorted(decide | set(final_name), key=lambda k_: (k_[0], mg.resnum_int([k_[1]])[0])):
        nin = str(r0["name"][rk[key]])
        nout = nowname.get(key, nin)
        d_after = next((d for d in after["rows"] if (d["chain"], d["num"]) == key), None)
        if key in final_name:
            action = "named by atoms" if final_name[key] != nin or nin in FREE_NAMES else "truncated by choice"
            if final_name[key] == "UNK":
                n_unk += 1
            if action == "truncated by choice":
                kept_stub += 1
        elif d_after is None:
            action = "rebuilt" if nout == nin else "rebuilt, renamed"
            n_re += 1
        else:
            action = "left inconsistent"
            n_left += 1
        if nout != nin:
            n_ren += 1
        row = dict(chain=key[0], num=key[1], name_in=nin, name_out=nout, action=action, source=source.get(key, ""),
                   reason=reasons.get(key, ""), **table_info.get(key, dict(call="", runner_up="", margin="")))
        rows.append(row)
    summ = dict(residues=before["residues"], inconsistent_before=len(before["rows"]), by_kind_before=before["counts"],
                inconsistent_after=len(after["rows"]), by_kind_after=after["counts"],
                rebuilt=n_re, renamed=n_ren, named_by_sequence=sum(1 for v in source.values() if v == "sequence"),
                called_from_map=sum(1 for v in source.values() if v == "map call"),
                unresolved=sum(1 for v in source.values() if v == "unresolved"),
                left_unk=int(np.sum(rA['name'].astype(str) == 'UNK')), truncated_by_choice=kept_stub, left_inconsistent=n_left, oxt_added=n_oxt,
                side_chain_max_res_a=max_res, seconds=round(time.perf_counter() - t0, 1),
                clean=bool(not after["rows"] or all(d["kind"] == "ca_only" or (d["chain"], d["num"]) in final_name
                                                    and reasons.get((d["chain"], d["num"]), "").startswith("named by the sequence")
                                                    for d in after["rows"])))
    log(f"[finalize] {before['residues']} residues: {len(before['rows'])} inconsistent before, {len(after['rows'])} after; "
        f"{n_re} side chains rebuilt, {n_ren} renamed, {n_unk} left UNK, {kept_stub} truncated by choice (named by the sequence), "
        f"{n_oxt} OXT added")
    return dict(model=m2, table=rows, summary=summ, before=before, after=after, side_chains=out.get("summary"),
                side_table=out.get("table"))


CSV_COLUMNS = ("chain", "num", "name_in", "name_out", "action", "source", "call", "runner_up", "margin", "reason")


def write_csv(path: str, rows: list):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for r in rows:
            w.writerow([r.get(c, "") for c in CSV_COLUMNS])
