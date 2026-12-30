# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The fix queue of a model being edited (the Refine model page's editor; worker op "queue"): the problems list
(modeltools.Checks: each residue's problems in the job's model and now) as three lists, and the history of how each
accepted edit, undo or redo moved residues between them.

    to_fix      a problem of the job's model is still there (and the edits made none)
    fixed       every problem the residue had in the job's model is gone, none new
    made_worse  the edits made a problem that the job's model did not have (a residue may have open ones too)

A residue leaves the lists when it has no problem now and had none in the job's model. Each entry carries the fixes to
try, the first one first (`fixes_for`: the same rule as web/modelgeom.js fixesFor, checked against it by
tests/test_exemplar.py). The lists follow the problems list, which the worker checks again near every accepted edit, undo,
redo and restored version (modelzone._checked calls `record` there); `log` keeps every move (edit number, op, what, from,
to, the kinds fixed and made), saved with the session (state.json "queue_log").
"""
from __future__ import annotations

import time

from . import modelgeom as mg

TABS = ("to_fix", "fixed", "made_worse")
_TAB = {"open": "to_fix", "new": "made_worse", "fixed": "fixed", "": "clean"}
LOG_KEEP = 2000                 # moves kept in the log (state.json)

# the editor's fixes (web/modelgeom.js FIX: label, key, what it does)
FIX = dict(fill=("Fill side chain", "k", "the missing side-chain atoms from the library, fitted in the map"),
           fit=("Auto-fit rotamer", "j", "the library rotamer that fits the map best, refined with the residue alone"),
           cis=("Cis ↔ trans", "", "the peptide after this residue turned cis ↔ trans, then refined"),
           flip=("Pepflip after", "q", "the peptide after this residue turned 180°, the four residues around it refined"),
           flipb=("Pepflip before", "", "the peptide before this residue turned 180°, the four residues around it refined"),
           rub=("Backrub", "", "the residue turned with its two peptides about its neighbours' C-alphas (±30°), best in the map, then refined"),
           rebuild=("Rebuild", "Shift+Y", "the residue ± 2 rebuilt with the residues either side held: backbones sampled from "
                    "the Ramachandran densities, closed onto them, the best in the map with side chains fitted, then refined"),
           refine=("Refine here", "", "the sphere around it refined in the map, running until Accept"),
           reg=("Regularize", "", "the sphere around it, geometry only (no map)"),
           delw=("Delete water", "", "the water removed (one edit: Undo brings it back)"),
           tug=("Tug", "u", "tug mode: drag an atom into the density (the zone refines around it)"),
           ssform=("Form disulfide", "Shift+S", "the cysteine and its partner bonded (SG-SG 2.05 Å, Cβ-SG-SG 103.5°, χ3 ±90°), the SG atoms put where they reach, then refined with their neighbours until Accept"))


# (problem kind, fix, the reason shown with it): the first rule whose kind is open gives the fix to try first (key s), the
# others follow in this order, each fix once with the reason of its first rule; "refine" closes every list. The order is
# the measured one (scripts/problem_fix_eval.py: share of each kind fixed by its first suggestion on 6CVM chain A in
# EMD-7770; Rebuild first for rama 19 / 23 vs the peptide before 12 / 23, cageom 4 / 5 vs refine 0 / 5 and ramaa 12 / 15
# vs backrub 4 / 14; after the flips for cablam: 15 / 20 vs 17 / 20, but 5 of the 8 they left). "hand": a C-beta >= 1 A off (modelgeom.CBETA_HAND_A); "geometry" (older lists: a bond or angle outlier) and a
# "cis" item saying "twisted" read as bond and twisted. web/modelgeom.js FIX_RULES is the same table (tests/test_exemplar.py).
FIX_RULES = (
    ("missing", "fill", "atoms are missing: built first, nothing else can be judged without them"),
    ("disulfide", "ssform", "two cysteines that can close a disulfide: bonded and refined - check that the density joins the SG atoms"),
    ("cis", "cis", "cis peptides not before a proline are rare: turned trans, the map decides"),
    ("twisted", "refine", "a twisted peptide: refined under the peptide-plane restraints it comes back planar"),
    ("ssgeom", "refine", "a disulfide off its geometry: refined in the map under the disulfide restraints"),
    ("rotamer", "fit", "a rotamer outlier: the library rotamer that fits the map best"),
    ("hand", "refine", "a Cβ over 1 Å off: the Cα hand may be inverted; refinement restores it under the chirality restraint - check the density"),
    ("rama", "rebuild", "a Ramachandran outlier: the residue ± 2 rebuilt from the Ramachandran densities with its ends held (a flipped peptide either side included)"),
    ("rama", "flipb", "a Ramachandran outlier is most often a peptide plane flipped about the Cα - Cα axis (here the one before the residue)"),
    ("rama", "flip", "the other peptide of the residue (after it)"),
    ("rama", "rub", "backrub: the residue and both peptides turned together"),
    ("cablam", "flipb", "a CaBLAM outlier: a carbonyl points against the Cα trace, most often a flipped peptide (here the one before the residue)"),
    ("cablam", "flip", "the other carbonyl CaBLAM reads (the peptide after the residue)"),
    ("cablam", "rebuild", "the stretch rebuilt with its ends held, where the flips leave it"),
    ("cablam", "rub", "backrub: both peptides turned together"),
    ("cbeta", "refine", "a Cβ off its ideal place: a strained backbone or side chain, relaxed by refining the zone"),
    ("cbeta", "fit", "a wrong side chain can push the Cβ off: the best library rotamer"),
    ("cageom", "rebuild", "the Cα trace itself is unusual: the residue ± 2 rebuilt with the residues either side held and fitted to the map"),
    ("cageom", "refine", "or the zone refined in the map"),
    ("ramaa", "rebuild", "allowed, not favoured: the residue ± 2 rebuilt from the Ramachandran densities with its ends held"),
    ("ramaa", "rub", "allowed, not favoured: backrub moves the residue with both peptides"),
    ("ramaa", "flip", "or the peptide after it flipped"),
    ("cispro", "cis", "a cis-Pro is often right (~5 % of prolines): turn it trans only where the density says so"),
    ("pucker", "refine", "a sugar pucker against its phosphate: the zone refined in the map - the pucker restraint follows the present δ, so a sugar the density puts in the other pucker stays flagged: check the density and the base - phosphate geometry"),
    ("bond", "refine", "a bond outlier: refined in the map under the restraints"),
    ("angle", "refine", "an angle outlier: refined in the map under the restraints"),
    ("clash", "refine", "clashing atoms: refining the zone pushes them apart"),
    ("water", "delw", "a water inside a residue's density (nearer than a hydrogen bond): delete it; Find waters places waters 2.4 - 3.4 Å from an N or O"),
    ("q", "refine", "outside its density: refine the zone into the map"),
    ("clash", "fit", "a side chain in the wrong place often clashes: the best library rotamer"),
    ("q", "fit", "a side chain outside the density: the best library rotamer"),
    ("q", "tug", "far from the density: drag it in"),
    ("q", "rub", "backrub: the residue moved with its peptides"),
    ("bond", "reg", "geometry alone (no map), if the map holds it strained"),
    ("angle", "reg", "geometry alone (no map), if the map holds it strained"),
    ("twisted", "reg", "geometry alone (no map), if the map holds it twisted"),
    ("*", "refine", "the sphere around it refined in the map"),
)


def _open_kinds(items) -> set:
    k = set()
    for x in items:
        kind, text = x["kind"], str(x.get("text", "")).lower()
        if kind == "cis" and "twisted" in text:
            kind = "twisted"
        elif kind == "geometry":
            kind = "angle" if text.startswith("angle") else "bond"
        k.add(kind)
        if kind == "cbeta" and "hand" in text:
            k.add("hand")
    return k


def fixes_for(items) -> list[dict]:
    """The tools for a residue's problems (items: {kind, text, status}), the one to try first at [0], each with the
    reason for it; [] when every problem is fixed."""
    open_ = [x for x in (items or []) if x and x.get("status") != "fixed"]
    if not open_:
        return []
    k = _open_kinds(open_)
    seen, out = set(), []
    for kind, op, reason in FIX_RULES:
        if (kind == "*" or kind in k) and op not in seen:
            seen.add(op)
            out.append(dict(op=op, label=FIX[op][0], key=FIX[op][1], why=FIX[op][2], reason=reason, kind=kind))
    return out


def tab_of(entry: dict) -> str:
    """The list a Checks.entry belongs to: to_fix / fixed / made_worse, or clean (no problem then or now)."""
    return _TAB.get(entry.get("status") or "", "clean")


def _rkey(eng, r: int) -> str:
    return str(eng.checks.rkey[r]) if r < len(eng.checks.rkey) else str(r)


def snapshot(eng) -> dict:
    """{chain:number: tab} of every residue on the lists, made once from the problems list (then kept by `record`)."""
    st = getattr(eng, "queue_state", None)
    if st is None:
        from . import modelstats as ms
        ms.ensure(eng, cc=False)
        st = eng.queue_state = {_rkey(eng, e["r"]): tab_of(e) for e in eng.checks.table()["items"]}
    return st


def record(eng, op: str, what: str, problems: dict | None) -> list[dict]:
    """The moves between the lists that an edit's re-check made (problems: Checks.update's answer); appended to the log.
    Call `snapshot` before the re-check (modelzone._checked does)."""
    st = snapshot(eng)
    have = {str(k) for k in eng.checks.rkey}    # residues the model no longer has (a version restored, an addition undone)
    for k in [k for k in st if k not in have]:  # leave the lists' state: one added again later starts clean
        st.pop(k)
    if not problems:
        return []
    n = len(getattr(eng, "history", []))
    moves = []
    for e in problems.get("items", []):
        k = _rkey(eng, e["r"])
        a, b = st.get(k, "clean"), tab_of(e)
        if a == b:
            continue
        st[k] = b
        if b == "clean":
            st.pop(k, None)
        items = e.get("items") or []
        moves.append(dict(edit=n, op=op, what=what or "", r=int(e["r"]), key=e.get("key", k), was=a, now=b,
                          fixed=[x["kind"] for x in items if x["status"] == "fixed"],
                          new=[x["kind"] for x in items if x["status"] == "new"], t=round(time.time(), 1)))
    if moves:                                   # (a new list put in at once: the page's queue reads it on another thread)
        eng.queue_log = (list(getattr(eng, "queue_log", [])) + moves)[-LOG_KEEP:]
    return moves


def queue(eng, items: bool = True, kind: str | None = None, model: bool = True) -> dict:
    """The three lists (residue order), each entry {r, key, tab, items, kinds (open / new), q, q0, fixes, since (the edit
    that moved it there, None: as in the job's model)}; counts per list and per kind (to fix and made worse); the log's
    last moves; `model`: the whole model's numbers outside their range (model_items). kind: only entries with an unfixed
    problem of that kind (modelgeom.PROBLEM_KINDS) - the fixed list keeps the residues whose fixed problems were of it; a
    minor kind (Ramachandran allowed, cis-Pro) lists its residues in To fix only under its own filter. Per-kind counts:
    residues, bond / angle outliers one by one (as the report). model False: `model` left empty (its whole-model Rama-Z
    and bond rmsZ are ~0.3 s for a ribosome: an edit's answer needs the counts only)."""
    from . import modelstats as ms
    ms.ensure(eng, cc=False)
    t = eng.checks.table()
    snapshot(eng)
    kept = getattr(eng, "keep_as_is", None) or {}
    last = {}
    for m in getattr(eng, "queue_log", []):
        last[m["key"]] = m
    lists = {k: [] for k in TABS}
    kinds, by_chain = {}, {}             # by_chain: the same counts per chain (the page's chain menu)
    start, start_chain = {}, {}          # the problems the job's model had (open now or fixed; not the new ones): "7 (2)"
    for e in t["items"]:
        for x in e["items"]:
            if x["status"] != "new":
                w = mg.problem_weight(x["kind"], x.get("text", ""))
                start[x["kind"]] = start.get(x["kind"], 0) + w
                sc = start_chain.setdefault(str(e["key"]).split(":")[0], {})
                sc[x["kind"]] = sc.get(x["kind"], 0) + w
        tab = tab_of(e)
        open_ = [x["kind"] for x in e["items"] if x["status"] != "fixed"]
        minor_only = tab == "clean"         # a minor kind alone (Ramachandran allowed, cis-Pro): only under its own filter
        if minor_only:
            if not open_:
                continue
            tab = "to_fix"
        if tab != "fixed":                  # (bond / angle outliers one by one, as the report counts them)
            for x in e["items"]:
                if x["status"] != "fixed":
                    w = mg.problem_weight(x["kind"], x.get("text", ""))
                    kinds[x["kind"]] = kinds.get(x["kind"], 0) + w
                    kc = by_chain.setdefault(str(e["key"]).split(":")[0], {})
                    kc[x["kind"]] = kc.get(x["kind"], 0) + w
        if minor_only and kind not in open_:
            continue
        if kind and kind not in ([x["kind"] for x in e["items"]] if tab == "fixed" else open_):
            continue
        if items:
            fx = fixes_for(e["items"])
            mv = last.get(e["key"])
            ent = dict(r=e["r"], key=e["key"], tab=tab, items=e["items"], kinds=open_, q=e["q"], q0=e["q0"],
                       fixes=fx, suggested=fx[0]["op"] if fx else None,
                       since=mv["edit"] if mv and mv["now"] == tab else None)
            if _rkey(eng, e["r"]) in kept:   # kept as is (fixall.set_keep): an intended outlier, left out of Fix all
                ent["kept"] = kept[_rkey(eng, e["r"])]
            lists[tab].append(ent)
        else:
            lists[tab].append(None)
    out = dict(counts={k: len(v) for k, v in lists.items()}, kinds=kinds, kinds_by_chain=by_chain, kinds_start=start,
               kinds_start_by_chain=start_chain, labels=t.get("labels"), help=t.get("help"),
               minor=t.get("minor"), q_expected=t.get("q_expected"), log=list(getattr(eng, "queue_log", []))[-200:],
               keep_as_is=[dict(key=k, **v) for k, v in sorted(kept.items())])
    try:
        out["model"] = model_items(eng) if model else []     # (model False: the counts alone - an edit's answer)
    except Exception as ex:                 # noqa: BLE001 - the residue lists stand without the model's numbers
        out["model"], out["model_error"] = [], f"{type(ex).__name__}: {ex}"
    if items:
        out.update(lists)
    return out


def model_numbers(eng) -> dict:
    """The edited model's numbers without residues, measured as the report measures them: Rama-Z (whole, helix, sheet,
    loop; modelgeom.rama_z) with each residue's score, bond / angle rmsZ (modelgeom.bond_geometry), clash score (the
    problems list's sum). Kept until the coordinates change."""
    import hashlib

    import numpy as np
    from dataclasses import replace
    x = np.ascontiguousarray(eng.x, np.float64)
    tag = (len(x), hashlib.blake2b(x.tobytes(), digest_size=16).hexdigest())
    c = getattr(eng, "_model_numbers", None)
    if c is not None and c[0] == tag:
        return c[1]
    m = replace(eng.model, xyz=x)
    r = mg.residues(m)
    bb = mg.backbone(m, r)
    terms = mg.rama_z_terms(m, r, bb)
    S = {}
    for part, z in mg.rama_z(m, terms).items():
        S[f"rama_z_{part}"], S[f"rama_z_{part}_sd"], S[f"rama_z_{part}_n"] = z["z"], z["sd"], z["n"]
    bg = mg.bond_geometry(m, r, bb)
    cs = eng.checks.summary()                    # (the list's clash numbers: MolProbity's clashscore, clash_kind says so)
    S.update(bond_rmsz=bg["bond_rmsz"], angle_rmsz=bg["angle_rmsz"], clash_score=cs.get("clash_score"),
             clash_kind=cs.get("clash_kind"), resolution_a=getattr(eng, "res", None))   # (resolution: the clashscore's peers)
    sc = mg.rama_z_scores(terms)
    res = dict(key=[str(k) for k in r["key"]], rama_z=[None if not np.isfinite(v) else float(v) for v in sc],
               ss=[str(s) for s in terms["ss"]])
    eng._model_numbers = (tag, (S, res))
    return S, res


def model_items(eng) -> list:
    """The whole model's numbers outside their accepted range (modelgeom.model_problems: the To check list's rule), each
    with the residues behind a negative Rama-Z as {r, key}: shown above the residue lists."""
    S, res = model_numbers(eng)
    items = mg.model_problems(S, restrained=bool(getattr(eng, "restrained", False)), residues=res)
    idx = {k: i for i, k in enumerate(res["key"])}
    for it in items:
        it["residues"] = [dict(r=idx[k], key=k) for k in it["residues"] if k in idx]
    return items
