# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Side chains of a model: built where the density supports them, or removed (RefineModel `build_side_chains`, `truncate`;
the editor's Build side chains).

    cands = candidates(model, names)               # truncated residues: what is missing, what could be built
    out = build_side_chains(model, vol, apix, origin, res, half1, half2, ...)   # {model, table, summary}
    m = truncate(model, "cb" | "ca", residues=None)                             # side chains removed (a CA trace)
    rr = coarse_residues(model, localres, apix, origin, limit_a)                # residues in regions coarser than limit_a

Models from low-resolution depositions and morphs carry truncated residues: nothing past CB (or CA), or UNK / poly-Ala
stretches. A truncated residue whose identity is known (its name; an UNK, or a residue in a poly-Ala run, only with a
sequence: `identities`) gets its whole side chain from the library's ideal geometry (modelbuild.ideal: no outside
coordinates), superposed on its N, CA, C (and CB); the Top8000 rotamer is chosen as RefineModel's rotamer search does
(modelrefine.rotamer_search: poses shortlisted by density and overlaps, relaxed in a fixed shell, ranked by the
refinement energy; `rebuild`: the just-built conformation is not an incumbent), first with the other new side chains
left out of the overlap term, then once more with them all in place; then every new side chain is refined in its zone
(modelzone.Sub: the side chains move, the residues within SHELL_A keep every restraint that crosses to them).

The test, per residue, on the map the side chains were NOT built against when there are half maps (built against half
map 1, tested on half map 2, as ModelValidate's FSC_work / FSC_free), else on the same map (in-sample, said so):
  q      side-chain Q-score (modelval.q_scores, Pintilie et al. 2020: the atoms beyond CB; Ala its CB) against the Q expected of a
         well-fitted model at the residue's local resolution (modelval.expected_q; the map's resolution without a
         local-resolution map): q - q_expected >= Q_MARGIN
  qb     the same Q against the residue's own backbone Q (N, CA, C, O; the map's filtering and the residue's local
         order cancel): q - q_backbone >= QB_MARGIN
  ratio  the map (MapLevel at the resolution: low-passed, z-scored at the model's atoms) along the side chain - its atoms
         and bond midpoints - over the same residue's backbone N, CA, C: >= RATIO_MIN
  z      the same mean over the map's standard deviation in the solvent 3.5 - 10 A from the model: >= Z_MIN
A residue passing all four keeps its side chain (then refined once more, against the full map); any other is put back
exactly as it was (truncated at CB, or at CA for a residue that had no CB). The constants were calibrated on deposited
models with half maps (scripts/sidechain_eval.py, docs/sidechain-build.md: 15 cases at 2.5 - 4.7 A, the rule with
the most right side chains built at mean precision >= 0.85 and <= 10 % of weak-density side chains built; precision
94 - 99 % at 2.5 - 3 A, 83 - 92 % at 3.3 - 3.7 A, 71 - 81 % at 4 - 4.7 A, where the rotamer choice, not the test, limits
it).

Truncation (`truncate`): "cb" keeps N, CA, C, O, OXT and CB of every amino acid; "ca" keeps the CA alone (nucleotides:
P), a CA trace; other residues (ligands, waters, ions) are kept. `coarse_residues` picks the residues whose local
resolution is coarser than a limit, for `truncate_res_a`.
"""
from __future__ import annotations

import csv
import math
import time

import numpy as np
import torch

# acceptance rule (calibrated: docs/sidechain-build.md)
Q_MARGIN = -0.35                 # side-chain Q - expected Q at the local resolution must reach this
RATIO_MIN = 0.35                 # mean map along the side chain / over the backbone N, CA, C
Z_MIN = 2.0                      # mean map along the side chain / the solvent's standard deviation
QB_MARGIN = -0.30                # side-chain Q - the residue's backbone Q (N, CA, C, O) must reach this; None: not tested
SHELL_A = 7.0                    # local refinement: residues this close to a moving atom stay fixed but restrained
REFINE_ITERS = 100               # L-BFGS iterations of the local refinement
MAX_LOCAL_RES_A = 5.0            # no side chain built where the local resolution is coarser (the calibration reached 4.7 A;
                                 # a 4 A map's 6 - 30 A regions read density ratios like ordered ones: blur makes them so)
LRES_RANGE = (1.5, 8.0)          # a residue's local resolution for its expected Q, clipped to this range (A)
WORK_DEVICE = "cpu"              # an editor zone's rotamer search and local refinements (_work_device); the test's Q-scores on the GPU
WHOLE_DEVICE = "auto"            # a whole model's (build_side_chains without `residues`): the GPU when there is one, the
                                 # rotamers decided many residues at a time (modelrefine.rotamer_search_batched)
POLY_ALA_RUN = 5                 # identities: an ALA in a run of this many ALA / UNK takes the sequence's residue
MIN_KNOWN = 10                   # identities: residues of known identity needed to place a chain on a sequence by numbering
MIN_IDENTITY = 0.9               # ... and the share of them that must agree
BACKBONE = ("N", "CA", "C", "O", "OXT")
# atoms of a side chain that the restraints treat alike (_keep_sites: a partly built residue's surviving one keeps its site)
EQUIVALENT = dict(LEU=("CD1", "CD2"), VAL=("CG1", "CG2"), ARG=("NH1", "NH2"), ASP=("OD1", "OD2"), GLU=("OE1", "OE2"))
# an input atom's site counts as kept when the rotamer search put one of the pair within this of it (kept sites were
# 0.3 - 0.6 A off before the local refinement in tests/test_leumin_review*.py; a moved side chain left both >= 2 A away)
KEEP_SITE_A = 1.0
THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS",
             M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")


def _np(t) -> np.ndarray:
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


# ------------------------------------------------------------------------------------------------- identities
def _sequences(sequence: str = "", sample: dict | None = None) -> list:
    """[(chains or None, one-letter sequence)] from a FASTA text (a header's words that look like chain ids, ">A" or
    ">A,B" or ">x|Chains A, B|...", name the chains; none: any chain) and the sample record's components."""
    import re
    from .sample import chain_list, clean_sequence
    out = []
    if sequence and sequence.strip():
        blocks = re.split(r"^>", sequence.strip(), flags=re.M)
        for b in blocks:
            if not b.strip():
                continue
            if "\n" in b and (sequence.lstrip().startswith(">") or blocks[0] == ""):
                head, body = b.split("\n", 1)
            else:
                head, body = "", b
            chains = None
            m = re.search(r"chains?\s+([A-Za-z0-9, ]+)", head, flags=re.I)
            if m:
                chains = [c for c in re.split(r"[,\s]+", m.group(1)) if c]
            elif head.strip() and re.fullmatch(r"[A-Za-z0-9]{1,4}([,\s]+[A-Za-z0-9]{1,4})*", head.strip()):
                chains = [c for c in re.split(r"[,\s]+", head.strip()) if c]
            seq = clean_sequence(body)
            if seq:
                out.append((chains, seq))
    for c in (sample or {}).get("components") or []:
        if c.get("sequence") and c.get("kind", "protein") == "protein":
            out.append((chain_list(c.get("chains")) or None, c["sequence"]))
    return out


def identities(model, sequence: str = "", sample: dict | None = None) -> dict:
    """{(chain, number): three-letter name} for residues whose name does not say what they are: UNK, and ALA in a run of
    POLY_ALA_RUN or more consecutive ALA / UNK (a poly-Ala stretch) where the sequence says otherwise. A chain is placed
    on a sequence by its residue numbers: the offset at which its residues of known identity (not ALA, GLY, UNK) agree
    with the sequence best (>= MIN_KNOWN of them, >= MIN_IDENTITY agreeing); a chain with fewer known residues only when
    the sequence names it, at offset 0 (number n = the sequence's n-th residue). Empty without sequences."""
    from . import modelgeom as mg
    seqs = _sequences(sequence, sample)
    if not seqs:
        return {}
    r = mg.residues(model)
    names = r["name"].astype(str)
    chain = r["chain"].astype(str)
    num = mg.resnum_int(r["num"])
    one = {v: k for k, v in THREE.items()}
    out = {}
    for ch in dict.fromkeys(chain):
        sel = np.flatnonzero((chain == ch) & (r["kind"] == "protein") | ((chain == ch) & (names == "UNK")))
        if not len(sel):
            continue
        nm = names[sel]
        # runs of ALA / UNK with consecutive numbers
        vague = np.isin(nm, ("ALA", "UNK"))
        poly = np.zeros(len(sel), bool)
        k = 0
        while k < len(sel):
            if not vague[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(sel) and vague[j + 1] and num[sel[j + 1]] == num[sel[j]] + 1:
                j += 1
            if j - k + 1 >= POLY_ALA_RUN:
                poly[k:j + 1] = True
            k = j + 1
        want = (nm == "UNK") | (poly & (nm == "ALA"))
        if not want.any():
            continue
        known = np.flatnonzero(np.isin(nm, list(one)) & ~np.isin(nm, ("ALA", "GLY")) & ~poly)
        best = None
        for chains, seq in seqs:
            named = chains is not None and ch in chains
            if chains is not None and not named:
                continue
            if len(known) >= MIN_KNOWN:
                kn = num[sel[known]]
                code = np.array([one[x] for x in nm[known]])
                sq = np.frombuffer(seq.encode(), "S1").astype(str)
                for off in range(int(-kn.max()), int(len(seq) - kn.min() + 1)):
                    pos = kn - 1 + off
                    ok = (pos >= 0) & (pos < len(seq))
                    if ok.sum() < MIN_KNOWN:
                        continue
                    ident = float((sq[pos[ok]] == code[ok]).mean())
                    if ident >= MIN_IDENTITY and (best is None or (ident, ok.sum()) > (best[0], best[1])):
                        best = (ident, int(ok.sum()), seq, off)
            elif named:
                best = best or (1.0, 0, seq, 0)
        if best is None:
            continue
        _i, _n, seq, off = best
        for q in np.flatnonzero(want):
            p = int(num[sel[q]]) - 1 + off
            if 0 <= p < len(seq) and seq[p] in THREE:
                t = THREE[seq[p]]
                if t != nm[q]:
                    out[(str(ch), str(r["num"][sel[q]]))] = t
    return out


# ------------------------------------------------------------------------------------------------- truncated residues
def candidates(model, names: dict | None = None) -> list:
    """The protein residues that lack side-chain atoms (or whose identity `names` gives: UNK, poly-Ala), one dict each:
    r (residue index), chain, num, name (as in the model), target (the residue to build), kind (ca: nothing past CA, cb:
    nothing past CB, partial: some side-chain atoms), missing (atom names), buildable, reason (when not)."""
    from . import modelgeom as mg
    names = names or {}
    r = mg.residues(model)
    an = model.name.astype(str)
    el = model.element.astype(str)
    out = []
    for k in range(len(r["start"])):
        ch, num, nm = str(r["chain"][k]), str(r["num"][k]), str(r["name"][k])
        tgt = names.get((ch, num), nm)
        if nm == "UNK" and tgt == "UNK":
            have = set(an[r["start"][k]:r["end"][k]])
            if {"CA"} <= have:
                out.append(dict(r=k, chain=ch, num=num, name=nm, target=nm, kind="unk", missing=[], buildable=False,
                                reason="identity not known (UNK: give a sequence)"))
            continue
        if tgt not in mg.HEAVY:
            continue
        rows = np.arange(r["start"][k], r["end"][k])
        rows = rows[~np.isin(el[rows], ("H", "D"))]
        have = set(an[rows])
        side_want = [a for a in mg.HEAVY[tgt] if a not in ("N", "CA", "C", "O")]
        side_have = [a for a in have if a not in BACKBONE]
        renamed = tgt != nm
        if renamed:
            missing = side_want
        else:
            missing = [a for a in side_want if a not in have and not (tgt == "MET" and a == "SD" and "SE" in have)]
        if not missing:
            continue
        kind = "partial" if any(a != "CB" for a in side_have) and not renamed else ("cb" if "CB" in have else "ca")
        d = dict(r=k, chain=ch, num=num, name=nm, target=tgt, kind=kind, missing=missing, renamed=renamed,
                 buildable=True, reason="")
        if not {"N", "CA", "C"} <= have:
            d.update(buildable=False, reason="no backbone N / C (a CA trace)")
        elif tgt == "GLY":
            d.update(buildable=False, reason="glycine")
        out.append(d)
    return out


def _cat(parts: list, model=None):
    """The parts as one model; model: the model they were made from, whose whole-model records (disulfides, the
    user's links: modelval.MODEL_FIELDS) the result keeps - cat_models takes them from the first part, which is a built
    residue without them when the model's first residue was rebuilt."""
    from .modelzone import cat_models
    out = cat_models(parts)
    if model is not None:
        from .modelval import MODEL_FIELDS
        for f in MODEL_FIELDS:
            v = getattr(model, f, None)
            setattr(out, f, [list(x) if f == "links" else tuple(x) for x in v] if v else None)
    return out


def complete(model, cands: list) -> tuple:
    """The model with every buildable candidate's side chain from the ideal residue (modelbuild.ideal) superposed on its
    N, CA, C (and CB when present: the built CB stays where it was); backbone atoms keep their coordinates and B. Returns
    (model, {r: (rows in the new model, side-chain rows: the atoms past CB, or CB for Ala)})."""
    from . import modelbuild as mb
    from . import modelgeom as mg
    from . import modelval as mv
    r = mg.residues(model)
    by = {c["r"]: c for c in cands if c["buildable"]}
    parts, rows_of, n = [], {}, 0
    an = model.name.astype(str)
    for k in range(len(r["start"])):
        rows = np.arange(r["start"][k], r["end"][k])
        c = by.get(k)
        if c is None:
            parts.append(mv.subset(model, rows))
            n += len(rows)
            continue
        at = {a: int(i) for a, i in zip(an[rows], rows)}
        idl = mb.ideal(c["target"])
        keys = [q for q in ("N", "CA", "C", "CB") if q in idl and q in at]
        Rm, t = mb.kabsch(np.array([idl[q] for q in keys]), np.array([model.xyz[at[q]] for q in keys]))
        nm_, el_, xyz = [], [], []
        for a in [a for a in idl if not a.startswith("_")]:
            nm_.append(a)
            el_.append(idl["_elements"][a])
            keep = a in at and (a in BACKBONE or a == "CB")
            xyz.append(model.xyz[at[a]] if keep else Rm @ idl[a] + t)
        if "OXT" in at:
            nm_.append("OXT")
            el_.append("O")
            xyz.append(model.xyz[at["OXT"]])
        bmean = float(np.mean(model.b[rows])) if len(rows) else 30.0
        new = mb._make(nm_, el_, xyz, c["target"], c["chain"], c["num"], bmean, bool(model.het[rows[0]]))
        for j, a in enumerate(nm_):
            if a in at:
                new.b[j] = model.b[at[a]]
                new.occ[j] = model.occ[at[a]]
        parts.append(new)
        side = [j for j, a in enumerate(nm_) if a not in BACKBONE and (a != "CB" or c["target"] == "ALA")]
        rows_of[k] = (n + np.arange(len(nm_)), n + np.asarray(side, np.int64))
        n += len(nm_)
    return _cat(parts, model), rows_of


def _keep_sites(model, full, rows_of: dict, x: np.ndarray) -> int:
    """After the rotamer search on complete()'s model `full` (coordinates x, changed in place): a residue that had atoms
    of an EQUIVALENT pair (a Leu with CD1 and no CD2, or with both methyls and no CG) gets the pair's two fitted
    positions exchanged when that puts each input atom's name back on its own site: with one atom, when the other name
    landed within KEEP_SITE_A of that atom's site and nearer than its own name; with both, when the exchange lowers
    the summed distance to the two sites and leaves each within KEEP_SITE_A. When the rotamer search moved the side
    chain away no site is kept and the ideal residue's (PDB) names stay. B, occupancy, pins, restraints, holds and NCS
    copies follow the name: the site is matched, the name is never changed. Returns the number exchanged."""
    from . import modelgeom as mg
    from . import restraints as rs
    r = mg.residues(model)
    an, fn, user = model.name.astype(str), full.name.astype(str), rs.user_monomers()
    n = 0
    for k, (rows, _side) in rows_of.items():
        res = str(r["name"][k])
        pair = EQUIVALENT.get(res)
        if pair is None or res in user or str(full.resname[rows[0]]) != res:
            continue
        old = np.arange(r["start"][k], r["end"][k])
        have = [a for a in pair if a in an[old]]
        if not have:
            continue
        i, j = (int(rows[fn[rows] == a][0]) for a in pair)
        s = {a: model.xyz[old[an[old] == a][0]] for a in have}
        d = lambda p, a: float(np.linalg.norm(x[p] - s[a]))
        if len(have) == 1:
            a = have[0]
            own, other = (i, j) if a == pair[0] else (j, i)
            swap = d(other, a) < KEEP_SITE_A and d(other, a) < d(own, a)
        else:
            swap = (d(j, pair[0]) + d(i, pair[1]) < d(i, pair[0]) + d(j, pair[1])
                    and max(d(j, pair[0]), d(i, pair[1])) < KEEP_SITE_A)
        if swap:
            x[[i, j]] = x[[j, i]]
            n += 1
    return n


# ------------------------------------------------------------------------------------------------- the density test
def _noise_sd(level, x: torch.Tensor, seed: int = 5) -> float:
    """The map level's standard deviation in the solvent 3.5 - 10 A from every atom (as modelbuild.map_levels)."""
    from scipy.spatial import cKDTree
    xn = _np(x).astype(np.float64)
    g = np.random.default_rng(seed)
    tree = cKDTree(xn)
    pts = []
    for _ in range(30):
        p = xn[g.integers(0, len(xn), 6000)] + g.normal(size=(6000, 3)) * 6.0
        d, _i = tree.query(p)
        pts.append(p[(d > 3.5) & (d < 10.0)])
        if sum(len(q) for q in pts) >= 6000:
            break
    p = np.concatenate(pts)[:6000]
    if len(p) < 50:
        return float("nan")
    with torch.no_grad():
        v = _np(level.rho(torch.as_tensor(p, dtype=torch.float32, device=x.device))).astype(np.float64)
    return float(np.std(v))


def residue_features(model, rows_of: dict, vol, apix: float, origin, res: float, localres=None, device=None) -> dict:
    """{r: {q, q_expected, ratio, z, d_side, d_backbone, local_res}} of the side chains `rows_of` (complete's) in this map:
    the side-chain atoms' mean Q-score, the map level at the resolution along the side chain (atoms and bond midpoints)
    and over the residue's N, CA, C, the solvent's standard deviation."""
    from . import modelgeom as mg
    from . import modelrefine as mr
    from . import modelval as mv
    dev = device or mv._dev()
    v = torch.as_tensor(np.asarray(vol, np.float32), device=dev)
    q = mv.q_scores(v, model, apix, origin)
    x = torch.as_tensor(np.asarray(model.xyz, np.float32), device=dev)
    level = mr.MapLevel(np.asarray(vol, np.float32), apix, origin, res, x, dev)
    noise = _noise_sd(level, x)
    an = model.name.astype(str)
    lr_at = None
    if localres is not None and np.shape(localres) == np.shape(vol):
        vox = torch.as_tensor((np.asarray(model.xyz) - np.asarray(origin)[None]) / apix, dtype=torch.float32, device=dev)
        lr_at = mv.sample_at(torch.as_tensor(np.asarray(localres, np.float32), device=dev), vox)
    from .restraints import COV
    el = model.element.astype(str)
    out = {}
    for r, (rows, side) in rows_of.items():
        rows, side = np.asarray(rows), np.asarray(side)
        if not len(side):
            continue
        names = an[rows]
        bb = rows[np.isin(names, ("N", "CA", "C"))]
        cb = rows[names == "CB"]
        chain_atoms = np.unique(np.r_[side, cb])
        P = np.asarray(model.xyz)[chain_atoms]
        d = np.linalg.norm(P[:, None] - P[None], axis=2)
        cov = np.array([COV.get(e, 0.76) for e in el[chain_atoms]])
        i, j = np.nonzero(np.triu((d < cov[:, None] + cov[None] + 0.45) & (d > 0.4), 1))
        pts = np.concatenate([np.asarray(model.xyz)[side], (P[i] + P[j]) / 2]) if len(i) else np.asarray(model.xyz)[side]
        with torch.no_grad():
            ds = _np(level.rho(torch.as_tensor(pts, dtype=torch.float32, device=dev))).astype(np.float64)
            db = _np(level.rho(torch.as_tensor(np.asarray(model.xyz)[bb], dtype=torch.float32, device=dev))).astype(np.float64)
        lv_ = lr_at[rows][lr_at[rows] > 0] if lr_at is not None else np.zeros(0)      # (0: outside the mask / box)
        lres = float(np.mean(lv_)) if len(lv_) else float("nan")
        lres = lres if np.isfinite(lres) and lres > 0 else res
        lres_raw = lres
        # expected_q is a fit over deposited maps of about 1.5 - 8 A; local-resolution maps carry box-sized values
        # outside their mask (a 450-px map: 30 - 34 A), where it reads Q_expected -20 and the Q test would pass anything
        lres = float(np.clip(lres, min(res, LRES_RANGE[0]), max(res, LRES_RANGE[1])))
        qs = q[side]
        qq = float(np.nanmean(qs)) if np.isfinite(qs).any() else float("nan")
        qb = q[rows[np.isin(names, ("N", "CA", "C", "O"))]]
        qbb = float(np.nanmean(qb)) if np.isfinite(qb).any() else float("nan")
        dmean, dbb = float(ds.mean()), float(db.mean()) if len(db) else float("nan")
        out[int(r)] = dict(q=qq, q_expected=mv.expected_q(lres), q_backbone=qbb, local_res=lres, local_res_raw=lres_raw, d_side=dmean, d_backbone=dbb,
                           d_side_min=float(np.min(_np(level.rho(torch.as_tensor(np.asarray(model.xyz)[side], dtype=torch.float32, device=dev))))),
                           ratio=dmean / dbb if np.isfinite(dbb) and abs(dbb) > 1e-6 else float("nan"),
                           z=dmean / noise if np.isfinite(noise) and noise > 0 else float("nan"))
    return out


REASONS = dict(res="local resolution coarser than the limit", q="low side-chain Q", qb="side-chain Q far below the backbone's", ratio="weak side chain against the backbone",
               z="side chain under the noise")


def accept(f: dict, q_margin: float = None, ratio_min: float = None, z_min: float = None,
           qb_margin: float = "default", max_res: float = None) -> tuple[bool, str, list]:
    """(kept, why not, the failed tests' codes: res / q / qb / ratio / z) of a residue's features by the rule above.
    max_res: a residue whose local resolution is coarser than this (A; default MAX_LOCAL_RES_A, 0: no limit) is not
    built whatever its density reads."""
    q_margin = Q_MARGIN if q_margin is None else q_margin
    ratio_min = RATIO_MIN if ratio_min is None else ratio_min
    z_min = Z_MIN if z_min is None else z_min
    qb_margin = QB_MARGIN if qb_margin == "default" else qb_margin
    max_res = MAX_LOCAL_RES_A if max_res is None else max_res
    why, codes = [], []
    lr = f.get("local_res_raw", f.get("local_res", np.nan))
    if max_res and np.isfinite(lr) and lr > max_res:
        why.append(f"local resolution {lr:.1f} A coarser than {max_res:g} A")
        codes.append("res")
    q, ratio, z, qb = (f.get(k, np.nan) for k in ("q", "ratio", "z", "q_backbone"))
    if not np.isfinite(q) or q - f["q_expected"] < q_margin:
        why.append(f"side-chain Q {q:.2f} < {f['q_expected'] + q_margin:.2f}")
        codes.append("q")
    if qb_margin is not None and (not np.isfinite(q) or not np.isfinite(qb) or q - qb < qb_margin):
        why.append(f"side-chain Q {q:.2f} < backbone Q {qb:.2f} {qb_margin:+.2f}")
        codes.append("qb")
    if not np.isfinite(ratio) or ratio < ratio_min:
        why.append(f"side chain / backbone density {ratio:.2f} < {ratio_min:g}")
        codes.append("ratio")
    if not np.isfinite(z) or z < z_min:
        why.append(f"side-chain density {z:.1f} sd < {z_min:g}")
        codes.append("z")
    return (not why), "; ".join(why), codes


# ------------------------------------------------------------------------------------------------- building
def _work_device(want=None, whole: bool = False) -> torch.device:
    """The rotamer search's and local refinements' device: want, else CELERIS_SC_DEVICE, else WHOLE_DEVICE for a whole
    model (whole), WORK_DEVICE for an editor zone. A zone's search is a few small L-BFGS runs, one residue at a time:
    launch-bound on a GPU (beta-gal 6CVM, 60 residues in the 32,772-atom tetramer: 18.2 s on an RTX PRO 4000, 8.3 s on 8
    CPU threads; a GPU busy with another job slowed it tenfold). A whole model's runs many residues in one optimisation
    (rotamer_search_batched) on the GPU."""
    import os
    w = want or os.environ.get("CELERIS_SC_DEVICE") or (WHOLE_DEVICE if whole else WORK_DEVICE)
    if str(w) == "auto":
        from . import modelval as mv
        return mv._dev()
    return torch.device(w) if not isinstance(w, torch.device) else w


def _local_refine(T, X: torch.Tensor, moving: np.ndarray, level, weight: float, iters: int, dev, cdl: bool = False) -> torch.Tensor:
    """The moving atoms refined in their zone: modelzone.Sub over them and every residue with an atom within SHELL_A;
    cdl: the backbone targets of the conformation-dependent library at X (as the refinement that built the model)."""
    from scipy.spatial import cKDTree
    from . import modelrefine as mr
    from .modelzone import Sub, minimise_sub
    if not len(moving):
        return X
    xn = _np(X).astype(np.float64)
    near = cKDTree(xn).query_ball_point(xn[moving], SHELL_A)
    atoms = np.unique(np.concatenate([moving] + [np.asarray(a, np.int64) for a in near]))
    L = np.flatnonzero(np.isin(T.atom_res, np.unique(T.atom_res[atoms])))
    N = T.n + T.n_h
    z = np.asarray([mr.Z.get(e, 6) for e in T.el], np.float32)
    geometry = None
    if cdl:
        from . import restraints as rs
        tt = rs.Tensors(T, dev)
        if rs.cdl_setup(tt, T):
            rs.cdl_update(tt, X)
            geometry = rs.present_geometry(tt)
    s = Sub(T, L, moving, dev, (T.excl // N, T.excl % N), float(z.mean()), geometry=geometry)
    xL = X[torch.as_tensor(L, device=dev)].detach().clone()
    y, _ev = minimise_sub(s, xL, level, weight, iters)
    out = X.detach().clone()
    out[torch.as_tensor(L, device=dev)] = y
    return out


def build_side_chains(model, vol, apix: float, origin, res: float, half1=None, half2=None, work_half: int = 0,
                      localres=None, map_weight: float = 30.0, names: dict | None = None, residues=None,
                      device=None, log=print, rule: dict | None = None, work_device=None, cdl: bool = False,
                      batched: bool | None = None, in_sample: str = "") -> dict:
    """Build the side chains of `model`'s truncated residues where the density supports them (module docstring).
    in_sample: without half maps, what the map is when that is not "no half maps" (the log line says it).
    vol: the full map; half1 / half2: its half maps (the test is then held out: built against work_half, default 1,
    tested on the other); localres: a local-resolution map on vol's grid; map_weight: the refinement's; names:
    identities() for UNK / poly-Ala residues; residues: only these residue indices (the editor's zone); work_device:
    where the rotamers and the local refinements run (default: a whole model on the GPU when there is one, its rotamers
    many residues at a time - WHOLE_DEVICE; an editor zone (residues) on the CPU - WORK_DEVICE), device the test's
    Q-scores; cdl:
    backbone targets from the conformation-dependent library (as the refinement that made the model); batched: the
    rotamers many residues at a time (modelrefine.rotamer_search_batched; default: on a GPU). Returns
    {model: the model with the side chains kept, table: one row per candidate, summary, features}."""
    from . import modelgeom as mg
    from . import modelrefine as mr
    from . import modelval as mv
    from . import restraints as rs
    t0 = time.perf_counter()
    dev = device or mv._dev()
    rule = rule or {}
    model = mv.subset(model, np.flatnonzero(~np.isin(model.element.astype(str), ("H", "D"))))
    cands = candidates(model, names)
    if residues is not None:
        keep = set(int(r) for r in residues)
        cands = [c for c in cands if c["r"] in keep]
    todo = [c for c in cands if c["buildable"]]
    held = half1 is not None and half2 is not None
    wh = int(work_half or 1) if held else 0
    work = (half1 if wh == 1 else half2) if held else vol
    test = (half2 if wh == 1 else half1) if held else vol
    summ = dict(candidates=len(cands), buildable=len(todo), built=0, kept_truncated=0, not_buildable=len(cands) - len(todo),
                held_out=held, work_half=wh, test=("half map %d" % (3 - wh)) if held else "the same map (no half maps)",
                rule=dict(q_margin=rule.get("q_margin", Q_MARGIN), ratio_min=rule.get("ratio_min", RATIO_MIN),
                          z_min=rule.get("z_min", Z_MIN), qb_margin=rule.get("qb_margin", QB_MARGIN),
                          max_res_a=rule.get("max_res", MAX_LOCAL_RES_A)))
    log(f"[sidechains] {len(cands)} truncated residues, {len(todo)} to try"
        + (f" (built against half map {wh}, tested on half map {3 - wh})" if held
           else f" ({in_sample}: tested in-sample)" if in_sample else " (no half maps: tested in-sample)"))
    by_kind = {}
    for c in cands:
        by_kind[c["kind"]] = by_kind.get(c["kind"], 0) + 1
    summ["kinds"] = by_kind
    max_res = summ["rule"]["max_res_a"]
    if todo and max_res and res and res > max_res and (localres is None or np.shape(localres) != np.shape(vol)):
        # no local-resolution map: the per-residue gate has nothing to read, so the map's own resolution stands in
        # (an 8.9 A map otherwise had every truncated residue built and tested)
        summ.update(kept_truncated=len(todo), skipped=f"map resolution {res:.1f} A coarser than {max_res:g} A "
                                                        "(no local-resolution map): no side chain built")
        log(f"[sidechains] {summ['skipped']}")
        todo = []
    if not todo:
        return dict(model=model, table=_table(cands, {}, {}, {}, {}), summary=dict(summ, seconds=round(time.perf_counter() - t0, 1)),
                    features={})
    full, rows_of = complete(model, todo)
    T = rs.build(full)
    if T.n != len(full):
        raise ValueError("the completed model's atoms do not match its restraints")
    wdev = _work_device(work_device, whole=residues is None)
    from . import gpu
    batched = gpu.is_gpu(wdev) if batched is None else bool(batched)      # (on a GPU: many residues per optimisation)
    X = torch.as_tensor(T.x0, device=wdev)
    E = mr.Energy(T, wdev)
    if cdl and rs.cdl_setup(E.tt, T):
        rs.cdl_update(E.tt, X)
    level = mr.MapLevel(np.asarray(work, np.float32), apix, origin, res, X, wdev)
    w = float(map_weight or 30.0)
    res_idx = set(int(r) for r in rows_of)
    skip = np.zeros(T.n, bool)
    for _r, (rows, side) in rows_of.items():
        skip[side] = True
    t1 = time.perf_counter()
    log(f"[sidechains] rotamers of {len(res_idx):,} residues on {wdev}" + (" (many residues at a time)" if batched else ""))
    if batched:
        X, st1 = mr.rotamer_search_batched(E, X, level, w_map=w, top_k=3, residues=res_idx, rebuild=True, env_skip=skip,
                                           log=log, label="rotamers placed")
        X, st2 = mr.rotamer_search_batched(E, X, level, w_map=w, top_k=3, residues=res_idx, margin=0.0, log=log,
                                           label="rotamers with all in place")
    else:
        X, st1 = mr.rotamer_search(E, X, level, w_map=w, top_k=3, residues=res_idx, rebuild=True, env_skip=skip)
        X, st2 = mr.rotamer_search(E, X, level, w_map=w, top_k=3, residues=res_idx, margin=0.0)
    log(f"[sidechains] rotamers: {st1['tried']} placed, {st2['moved']} changed with all in place "
        f"({time.perf_counter() - t1:.1f} s)")
    xs = _np(X).copy()
    if _keep_sites(model, full, rows_of, xs):
        X = torch.as_tensor(xs, device=wdev)
    moving = np.unique(np.concatenate([rows[np.isin(full.name[rows].astype(str), BACKBONE, invert=True)]
                                       for rows, _s in rows_of.values()]))
    t1 = time.perf_counter()
    X = _local_refine(T, X, moving, level, w, REFINE_ITERS, wdev, cdl=cdl)
    log(f"[sidechains] {len(moving):,} side-chain atoms refined in their zones ({time.perf_counter() - t1:.1f} s)")
    built = mv.subset(full, np.arange(len(full)))
    built.xyz = _np(X).astype(np.float64)
    # the test
    feats = residue_features(built, rows_of, test, apix, origin, res, localres, dev)
    feats_work = residue_features(built, rows_of, work, apix, origin, res, localres, dev) if held else feats
    kept, why, codes = {}, {}, {}
    for c in todo:
        f = feats.get(c["r"])
        if f is None:
            kept[c["r"]], why[c["r"]], codes[c["r"]] = False, "no side-chain atoms", ["z"]
            continue
        kept[c["r"]], why[c["r"]], codes[c["r"]] = accept(f, rule.get("q_margin"), rule.get("ratio_min"), rule.get("z_min"),
                                                          rule.get("qb_margin", "default"), rule.get("max_res"))
    # the final model: kept side chains (refined once more against the full map), the others as they were
    r0 = mg.residues(model)
    parts, final_rows = [], {}
    n = 0
    for k in range(len(r0["start"])):
        if kept.get(k):
            rows = rows_of[k][0]
            parts.append(mv.subset(built, rows))
        else:
            parts.append(mv.subset(model, np.arange(r0["start"][k], r0["end"][k])))
        final_rows[k] = n + np.arange(len(parts[-1]))
        n += len(parts[-1])
    final = _cat(parts, model)
    n_kept = sum(1 for v in kept.values() if v)
    if n_kept and held:
        T2 = rs.build(final)
        X2 = torch.as_tensor(T2.x0, device=wdev)
        lv2 = mr.MapLevel(np.asarray(vol, np.float32), apix, origin, res, X2, wdev)
        mov2 = np.unique(np.concatenate([final_rows[k][np.isin(final.name[final_rows[k]].astype(str), BACKBONE, invert=True)]
                                         for k, v in kept.items() if v]))
        X2 = _local_refine(T2, X2, mov2, lv2, w, REFINE_ITERS // 2, wdev, cdl=cdl)
        final.xyz = _np(X2).astype(np.float64)
    # Q per residue before / after, in the full map
    v = torch.as_tensor(np.asarray(vol, np.float32), device=dev)
    q0 = mv.q_scores(v, model, apix, origin)
    q1 = mv.q_scores(v, final, apix, origin)
    rq0 = _res_mean(q0, r0["atom_res"], len(r0["start"]))
    r1 = mg.residues(final)
    rq1 = _res_mean(q1, r1["atom_res"], len(r1["start"]))
    chi = _chis(final, final_rows, [k for k, v_ in kept.items() if v_])
    summ.update(built=n_kept, kept_truncated=len(todo) - n_kept,
                renamed=sum(1 for c in todo if c.get("renamed") and kept.get(c["r"])),
                q_before=_mean([rq0[c["r"]] for c in cands]), q_after=_mean([rq1[c["r"]] for c in cands]),
                q_side_built=_mean([feats[c["r"]]["q"] for c in todo if kept.get(c["r"]) and c["r"] in feats]),
                seconds=round(time.perf_counter() - t0, 1))
    reasons = {}
    for c in cands:
        if not c["buildable"]:
            reasons[c["reason"]] = reasons.get(c["reason"], 0) + 1
        elif not kept.get(c["r"]):
            for k in codes[c["r"]]:
                reasons[REASONS[k]] = reasons.get(REASONS[k], 0) + 1
    summ["reasons"] = reasons
    log(f"[sidechains] built {n_kept} of {len(todo)} (kept truncated {len(todo) - n_kept}; not buildable "
        f"{len(cands) - len(todo)}); residue Q of the candidates {summ['q_before']} -> {summ['q_after']} "
        f"({summ['seconds']} s)")
    table = _table(cands, feats, feats_work if held else {}, kept, why, rq0, rq1, chi)
    return dict(model=final, table=table, summary=summ, features=feats, built_model=built, rows_of=rows_of)


def _mean(v) -> float | None:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], np.float64)
    return round(float(a.mean()), 4) if len(a) else None


def _res_mean(q, atom_res, n) -> np.ndarray:
    ok = np.isfinite(q)
    s = np.bincount(atom_res[ok], q[ok], minlength=n)
    c = np.bincount(atom_res[ok], minlength=n)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def _chis(m, rows_of: dict, res) -> dict:
    """{r: [chi1, chi2, ...] (deg)} of residues res of model m."""
    from .restraints import CHI
    out = {}
    an = m.name.astype(str)
    for k in res:
        rows = rows_of[k]
        name = str(m.resname[rows[0]])
        at = {a: m.xyz[i] for a, i in zip(an[rows], rows)}
        vals = []
        for c in CHI.get(name, ()):
            a = c.split()
            if all(q in at for q in a):
                from .modelgeom import dihedral
                vals.append(round(float(dihedral(*[np.asarray(at[q])[None] for q in a])[0]), 1))
        out[int(k)] = vals
    return out


def _r(v, k=3):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def _table(cands, feats, feats_work, kept, why, rq0=None, rq1=None, chi=None) -> list:
    rows = []
    for c in cands:
        r = c["r"]
        f, fw = feats.get(r, {}), feats_work.get(r, {})
        st = ("built" if kept.get(r) else "kept truncated") if c["buildable"] else "not built"
        rows.append(dict(r=int(r), chain=c["chain"], num=c["num"], name=c["name"], residue=c["target"], kind=c["kind"],
                         missing=len(c["missing"]), status=st, reason=c["reason"] if not c["buildable"] else why.get(r, ""),
                         q_side=_r(f.get("q")), q_expected=_r(f.get("q_expected")), q_backbone=_r(f.get("q_backbone")),
                         local_res_a=_r(f.get("local_res"), 2),
                         density_ratio=_r(f.get("ratio")), density_z=_r(f.get("z"), 2),
                         q_side_work=_r(fw.get("q")), density_z_work=_r(fw.get("z"), 2),
                         q_before=_r(rq0[r]) if rq0 is not None else None, q_after=_r(rq1[r]) if rq1 is not None else None,
                         chi=(chi or {}).get(r)))
    return rows


CSV_COLUMNS = ("chain", "num", "name", "residue", "kind", "missing", "status", "reason", "q_side", "q_expected",
               "q_backbone", "local_res_a", "density_ratio", "density_z", "q_side_work", "density_z_work", "q_before", "q_after", "chi")


def write_csv(path: str, table: list):
    """side_chains.csv: one row per truncated residue."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for t in table:
            w.writerow(["" if t.get(k) is None else (" ".join(str(x) for x in t[k]) if isinstance(t.get(k), list) else t[k])
                        for k in CSV_COLUMNS])


# ------------------------------------------------------------------------------------------------- truncation
def truncate(model, level: str = "cb", residues=None):
    """The model with side chains removed: level "cb" keeps N, CA, C, O, OXT, CB of amino acids; "ca" keeps the CA
    alone (nucleotides: P). residues: a bool per residue (modelgeom.residues order) of the ones to truncate (default
    every one). Other residues (ligands, waters, ions) are kept."""
    from . import modelval as mv
    return mv.subset(model, truncation_keep(model, level, residues))


def truncation_keep(model, level: str = "cb", residues=None) -> np.ndarray:
    """truncate()'s atoms kept (indices into the model): one selection for every frame of a motion."""
    from . import modelgeom as mg
    level = str(level).lower()
    if level not in ("cb", "ca"):
        raise ValueError(f"truncate {level!r}: cb or ca")
    r = mg.residues(model)
    sel = np.ones(len(r["start"]), bool) if residues is None else np.asarray(residues, bool)
    an = model.name.astype(str)
    names = r["name"].astype(str)
    aa = np.isin(names, list(mg.HEAVY)) | np.isin(names, list(mg.AA_EXTRA)) | (names == "UNK")
    nuc = np.isin(names, mg.NUCLEIC)
    keep = np.ones(len(model), bool)
    res_of = r["atom_res"]
    t_aa = (sel & aa)[res_of]
    t_nuc = (sel & nuc)[res_of]
    if level == "cb":
        keep[t_aa] = np.isin(an[t_aa], BACKBONE + ("CB",))
    else:
        def has(name):
            h = np.zeros(len(r["start"]), bool)
            np.logical_or.at(h, res_of[an == name], True)
            return h
        ca, p, c4 = has("CA"), has("P"), has("C4'")
        ta = t_aa & ca[res_of]                    # (a residue without its CA is kept as it is: no trace atom)
        keep[ta] = an[ta] == "CA"
        tp = t_nuc & p[res_of]
        keep[tp] = an[tp] == "P"
        tc = t_nuc & ~p[res_of] & c4[res_of]      # a 5' nucleotide without P: its C4'
        keep[tc] = an[tc] == "C4'"
    keep &= ~np.isin(model.element.astype(str), ("H", "D")) | ~(t_aa | t_nuc)
    return np.flatnonzero(keep)


def coarse_residues(model, localres, apix: float, origin, limit_a: float) -> np.ndarray:
    """A bool per residue: its atoms' mean local resolution is coarser than limit_a (A)."""
    from . import modelgeom as mg
    from . import modelval as mv
    r = mg.residues(model)
    dev = mv._dev()
    vox = torch.as_tensor((np.asarray(model.xyz) - np.asarray(origin)[None]) / apix, dtype=torch.float32, device=dev)
    lv = mv.sample_at(torch.as_tensor(np.asarray(localres, np.float32), device=dev), vox)
    m = _res_mean(np.where(lv > 0, lv, np.nan), r["atom_res"], len(r["start"]))
    return np.isfinite(m) & (m > float(limit_a))


def apply_truncation(model, level: str, localres=None, apix: float = 1.0, origin=(0.0, 0.0, 0.0), limit_a: float = 0.0,
                     log=print) -> tuple:
    """truncate() for a job's `truncate` / `truncate_res_a` settings: (model, summary). limit_a > 0: only residues whose
    local resolution is coarser (needs localres); else every residue."""
    from . import modelgeom as mg
    level = str(level or "off").lower()
    if level in ("off", "", "none", "false", "0"):
        return model, None
    sel = None
    if limit_a and limit_a > 0:
        if localres is None:
            raise ValueError(f"truncate_res_a {limit_a:g}: the map has no local-resolution map")
        sel = coarse_residues(model, localres, apix, origin, limit_a)
    r = mg.residues(model)
    nm = r["name"].astype(str)
    aa = np.isin(nm, list(mg.HEAVY)) | np.isin(nm, list(mg.AA_EXTRA)) | (nm == "UNK")       # truncation_keep's
    n_aa = int(aa.sum())
    out = truncate(model, level, sel)
    n_sel = n_aa if sel is None else int((sel & aa).sum())
    summ = dict(level=level, limit_a=float(limit_a or 0.0), residues=n_sel, protein_residues=n_aa,
                atoms_before=int(len(model)), atoms_after=int(len(out)))
    log(f"[truncate] {n_sel} of {n_aa} amino acids truncated to {level.upper()}"
        + (f" (local resolution coarser than {limit_a:g} A)" if limit_a else "") + f": {len(model):,} -> {len(out):,} atoms")
    return out, summ
