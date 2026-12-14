# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Which chains of a model placed in a map the map holds: per chain the map-model correlation in the chain's own region
(CC within the atom radius of its atoms, phenix.map_model_cc's per-chain CC), the share of its atoms inside the contour
and its mean Q-score, and a SUGGESTION of chains to drop - those whose density is absent or poor next to the model's
best-supported chains. The suggestion is shown with its numbers; the user decides (FitModel / ModelMorph / RefineModel
`drop_chains`, Exemplar's Build tab, `exemplar --drop-chains`); only an explicit "auto" applies it.

    S = measure(vol, model, apix, origin_a, res_a)      # {chains: [{chain, residues, cc, inclusion, q, density, verdict, why}],
                                                         #  suggest: [chain ids], contour, reference}
    keep, drop = split(model, "A, D", "")               # a model's chains as the settings choose them

The contour (atom inclusion) is the EMDB recommended one when given, else the level enclosing the volume of the
SUPPORTED chains (modelval.volume_contour on them, a second pass): the whole model's volume - absent chains included -
puts the level into the noise and lets an absent chain's atoms read inside it.

Rule (calibrated on scripts/chain_support_eval.py). beta-gal 6CVM in EMD-7770 binned
to 1.27 A with chains C, D's density replaced by solvent-level noise, at 2.5 / 4 / 6 A: C, D CC 0.09-0.24, inclusion
0.03-0.11 (at 4 A 0.06), density -0.03 to -0.06 against A / B's CC 0.59-0.81, inclusion 0.92-0.97: suggested at each;
the deposited 6CVM + a foreign chain (X, from another deposited model) put in the solvent beside it: X (CC -0.04 to 0.15, inclusion 0.01-0.06)
suggested, A-D (0.95-1.00 density) kept; a deposited model of a large chain A with two small partner chains B, C, in a map of A
alone at 3.5 / 4 / 6 A: B, C (CC 0.09-0.35, inclusion 0-0.002) suggested. The first rule (inclusion at the volume of the chains NOT absent by
a first pass) missed C, D at 4 A (inclusion 0.53-0.55: the absent chains' share of the volume lowered the level into
noise); the contour is now the volume of the chains with CC above SUPPORT_REL x the reference's and the density
ratio is a second test. Docking (fit_model, global, one copy) with and without the absent chains, C-alpha rmsd of the
kept chains from the truth: beta-gal 1.31 / 1.17 / 1.03 A with C, D vs 1.15 / 0.79 / 0.75 A without;
the partner model 0.00-0.01 vs 0.03-0.07 A (chain A dominates).
Reference = the best chain of at least
REF_MIN_RES residues by CC. A chain is "absent" when CC < ABSENT_REL x the reference's AND inclusion < ABSENT_INC_REL
x the reference's or its density (median map value at its atoms) < ABSENT_DENSITY of the reference's (or
CC < ABSENT_CC outright); "poor" when CC < POOR_REL x the reference's (present but fitting badly:
listed, not suggested - morph or refine it first). Chains of fewer than MIN_RES residues (peptides, glycans named as a
chain) are judged but never suggested on CC alone.
"""
from __future__ import annotations

import numpy as np
import torch

ABSENT_CC = 0.10                 # a chain's CC below this: no density there whatever the others read
ABSENT_REL = 0.45                # CC below this share of the reference chain's ...
ABSENT_INC_REL = 0.5             # ... and atom inclusion below this share of its: absent
ABSENT_DENSITY = 0.25            # ... or the map at its atoms (median) below this share of the reference's: absent
SUPPORT_REL = 0.5                # the second pass's contour: the volume of chains with CC above this share of the reference's
POOR_REL = 0.7                   # CC below this share of the reference's (not absent): poor fit, listed
REF_MIN_RES = 30                 # the reference: the best chain of at least this many residues
MIN_RES = 8                      # smaller chains: judged on inclusion and CC together only


def chain_list(spec) -> list[str]:
    """ "A, B" / "A B" / ["A", "B"] -> ["A", "B"] (empty: [])."""
    if spec is None:
        return []
    if isinstance(spec, (list, tuple)):
        return [str(c).strip() for c in spec if str(c).strip()]
    return [c for c in str(spec).replace(",", " ").split() if c]


def split(model, chains="", drop_chains=""):
    """The model with only `chains` (empty: all) less `drop_chains` (a list / "A, B"; "auto" is the caller's: refused here).
    Raises when a named chain is not in the model or nothing is left."""
    from . import modelval as mv
    if str(drop_chains).strip().lower() == "auto":
        raise ValueError("drop_chains auto: measure the chains first (chainsupport.measure)")
    have = list(dict.fromkeys(np.asarray(model.chain).astype(str).tolist()))
    want, drop = chain_list(chains), chain_list(drop_chains)
    miss = [c for c in want + drop if c not in have]
    if miss:
        raise ValueError(f"chain{'s' if len(miss) > 1 else ''} {', '.join(miss)} not in the model (it has {', '.join(have)})")
    keep = [c for c in (want or have) if c not in drop]
    if not keep:
        raise ValueError(f"dropping {', '.join(drop)} leaves no chain of the model")
    if keep == have:
        return model
    return mv.subset(model, np.isin(np.asarray(model.chain).astype(str), keep))


def measure(vol, model, apix: float, origin_a=(0.0, 0.0, 0.0), res_a: float = 4.0, contour: float | None = None,
            q: bool = True, log=print) -> dict:
    """Per chain: residues, cc (map vs model map within the atom radius of its atoms, at res_a), inclusion (atoms at or
    above the contour), q (mean Q-score of its heavy atoms; None with q False), density (median map value at its atoms
    over the reference chain's); verdict ok / poor / absent and why; `suggest` = the absent chains."""
    from . import modelgeom as mg
    from . import modelval as mv
    dev = mv._dev()
    v = mv._on(vol, dev)
    m = mv.one_conformer(model)
    m = mv.subset(m, ~np.isin(np.asarray(m.element).astype(str), ("H", "D")))
    n = v.shape[0]
    res = max(float(res_a or 4.0), 2 * apix)
    rr = mg.residues(m)
    water = np.isin(rr["name"].astype(str), mg.WATER)
    chains = list(dict.fromkeys(rr["chain"].astype(str).tolist()))
    cid = {c: i for i, c in enumerate(chains)}
    ch_atom = np.array([cid[str(c)] for c in np.asarray(m.chain).astype(str)], np.int64)
    xyz_vox = torch.as_tensor((np.asarray(m.xyz, np.float64) - np.asarray(origin_a, np.float64)[None]) / apix,
                              dtype=torch.float32, device=dev)
    mm = mv.cc_model_map(mv.model_map(m, n, apix, origin_a, dev=dev), apix, res)
    b_mean = float(np.mean(m.b)) if len(m) else 30.0
    cc = mv.map_model_cc(v, mm, xyz_vox, apix, res, b_mean, rr["atom_res"], ch_atom, len(rr["start"]), len(chains))
    vals = mv.sample_at(v, xyz_vox)
    inside_box = ((xyz_vox >= 0) & (xyz_vox <= n - 1)).all(1).cpu().numpy()
    qa = None
    if q:
        try:
            qa = mv.q_scores(v, m, apix, origin_a)
        except Exception as e:                    # noqa: BLE001 - no Q: judged on CC and inclusion
            log(f"[chains] no Q-scores: {e}")
    poly_atom = ~water[rr["atom_res"]]
    rows = []
    for i, c in enumerate(chains):
        sel_r = (rr["chain"].astype(str) == c) & ~water
        at = (ch_atom == i) & poly_atom
        if not sel_r.any() or not at.any():
            continue
        rows.append(dict(chain=c, residues=int(sel_r.sum()), atoms=int(at.sum()),
                         cc=None if not np.isfinite(cc["chain_cc"][i]) else round(float(cc["chain_cc"][i]), 4),
                         q=None if qa is None or not np.isfinite(qa[at]).any() else round(float(np.nanmean(qa[at])), 4),
                         _vals=vals[at], _inbox=inside_box[at], _at=at))
    if not rows:
        return dict(chains=[], suggest=[], contour=None, reference=None)

    big = [r_ for r_ in rows if r_["residues"] >= REF_MIN_RES and r_["cc"] is not None] or [r_ for r_ in rows if r_["cc"] is not None]
    ref = max(big, key=lambda r_: r_["cc"]) if big else None
    med_ref = float(np.median(ref["_vals"])) if ref is not None else None
    for r_ in rows:
        r_["density"] = None if not med_ref else round(float(np.median(r_["_vals"])) / med_ref, 3)
    if contour is not None:
        lev, src = float(contour), "given"
    else:                                              # the level enclosing the volume of the chains with density
        ok = np.zeros(len(m), bool)
        for r_ in rows:
            if ref is None or (r_["cc"] is not None and r_["cc"] >= SUPPORT_REL * (ref["cc"] or 0.0)):
                ok |= r_["_at"]
        if ok.any() and not ok[poly_atom].all():
            lev = mv.volume_contour(v, mv.subset(m, ok), apix, xyz_vox[torch.as_tensor(np.flatnonzero(ok), device=dev)])
            src = "volume of the supported chains"
        else:
            lev, src = mv.volume_contour(v, m, apix, xyz_vox), "model volume"
    for r_ in rows:
        r_["inclusion"] = round(float(np.mean((r_["_vals"] >= lev) & r_["_inbox"])), 4)
    for r_ in rows:
        r_["verdict"], r_["why"] = _verdict(r_, ref)
    out = [{k: v_ for k, v_ in r_.items() if not k.startswith("_")} for r_ in rows]
    sug = [r_["chain"] for r_ in out if r_["verdict"] == "absent"]
    if len(sug) == len(out):                                 # (nothing supported: no suggestion)
        sug = []
    return dict(chains=out, suggest=sug, contour=round(float(lev), 6), contour_source=src,
                reference=None if ref is None else ref["chain"], resolution_a=round(res, 2),
                rule=dict(absent_cc=ABSENT_CC, absent_rel=ABSENT_REL, absent_inclusion_rel=ABSENT_INC_REL,
                          absent_density=ABSENT_DENSITY, poor_rel=POOR_REL))


def _verdict(r: dict, ref: dict | None) -> tuple[str, str]:
    cc, inc = r["cc"], r.get("inclusion")
    if cc is None:
        return "absent", "no map voxels at its atoms"
    if ref is None or ref is r:
        return "ok", "the reference chain" if ref is r else ""
    rc, ri = ref["cc"] or 0.0, ref.get("inclusion") or 0.0
    small = r["residues"] < MIN_RES
    if not small and cc < ABSENT_CC:
        return "absent", f"CC {cc:.2f} < {ABSENT_CC}"
    dens = r.get("density")
    if cc < ABSENT_REL * rc and ((inc is not None and inc < ABSENT_INC_REL * ri) or (dens is not None and dens < ABSENT_DENSITY)):
        why = (f"inclusion {inc:.2f} < {ABSENT_INC_REL:g} x its {ri:.2f}" if inc is not None and inc < ABSENT_INC_REL * ri
               else f"density {dens:.2f} < {ABSENT_DENSITY:g} of its")
        return "absent", f"CC {cc:.2f} < {ABSENT_REL:g} x {ref['chain']}'s {rc:.2f} and {why}"
    if cc < POOR_REL * rc:
        return "poor", f"CC {cc:.2f} < {POOR_REL:g} x {ref['chain']}'s {rc:.2f}: in the map but fitting badly"
    return "ok", ""


def text(S: dict) -> str:
    """One line per chain (logs, the CLI)."""
    lines = [f"chains vs the map (contour {S.get('contour')} from {S.get('contour_source', '?')}, reference {S.get('reference')}):"]
    for r in S.get("chains") or []:
        lines.append(f"  {r['chain']:>3} {r['residues']:5d} res  CC {r['cc'] if r['cc'] is not None else '-':>6}  inclusion "
                     f"{r.get('inclusion')}  Q {r.get('q') if r.get('q') is not None else '-'}  density {r.get('density')}  "
                     f"{r['verdict']}{(': ' + r['why']) if r.get('why') else ''}")
    lines.append(f"  suggested to drop: {', '.join(S.get('suggest') or []) or 'none'}")
    return "\n".join(lines)


def for_placed(fitted, copies, vol, apix: float, origin_a, res_a: float, contour=None, log=print) -> dict:
    """measure() of a placed model (FitModel's fitted.cif: copies' chains renamed A, B, ...) with each chain's copy and
    its chain id in the input model (copies' from_chains); `suggest_input` = input chains absent in EVERY copy (what
    drop_chains takes), `suggest` = the placed chains absent (what the editor's chain delete takes)."""
    S = measure(vol, fitted, apix, origin_a, res_a, contour=contour, log=log)
    of = {}
    for cp in copies or []:
        for c, c0 in (cp.get("from_chains") or {}).items():
            of[c] = (int(cp.get("copy") or 1), str(c0))
    for r in S["chains"]:
        r["copy"], r["from_chain"] = of.get(r["chain"], (1, r["chain"]))
    by: dict = {}
    for r in S["chains"]:
        by.setdefault(r["from_chain"], []).append(r["verdict"])
    S["suggest_input"] = [c for c, v in by.items() if v and all(x == "absent" for x in v)]
    if len(S["suggest_input"]) == len(by):
        S["suggest_input"] = []
    return S


def resolve_drop(drop_chains: str, S: dict | None) -> list[str]:
    """drop_chains as a list: "auto" = the measured suggestion (S['suggest_input'] or S['suggest']), else the chains named."""
    if str(drop_chains).strip().lower() == "auto":
        if S is None:
            return []
        return list(S.get("suggest_input") if S.get("suggest_input") is not None else S.get("suggest") or [])
    return chain_list(drop_chains)


def summary(S: dict) -> dict:
    """The job summary's record: per chain numbers, the suggestion, the rule (what the page's chain chips show)."""
    keys = ("chain", "copy", "from_chain", "residues", "cc", "inclusion", "q", "density", "verdict", "why")
    return dict(chains=[{k: r.get(k) for k in keys if k in r} for r in S.get("chains") or []], suggest=S.get("suggest") or [],
                suggest_input=S.get("suggest_input"), contour=S.get("contour"), contour_source=S.get("contour_source"),
                reference=S.get("reference"), resolution_a=S.get("resolution_a"),
                note="suggested: chains whose density is absent (CC and atom inclusion far below the best chain's); "
                     "drop them with drop_chains (or delete them in the editor) - nothing is dropped without that")
