# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A structure prediction as a prior in real-space refinement (RefineModel `prior`).

A predicted model (AlphaFold DB, AlphaFold, ColabFold, Boltz, ...) comes with its own error estimates: pLDDT per residue
(Jumper et al. 2021) and the predicted aligned error between residues (PAE). Where the prediction is confident its
local geometry is usually right while the arrangement of its domains may not match the map. The same idea as
refinement or sampling conditioned on a prediction (Fadini et al.; Raghu et al.), here without a network - two
stages on RefineModel's own energy:

1. Rigid stage (`rigid_stage`): the prediction's domains (`domains`: fragments.pae_domains on each chain's PAE, the
   approach of Oeffner et al. 2022; without a PAE the chain's structural domains, fragments.structural_split) moved as
   rigid bodies against the map at the morph resolution r_m = max(8 A, 2 r), then at max(1.4 r, r_m / 1.5)
   (morphfit.rigid_stage: a translation search per body, rotation + shift by L-BFGS with the covalent links between
   bodies as soft springs; a body keeps its move only when its local correlation gains at that resolution and does
   not lose at 1.4 r), the joins relaxed with every atom held; the whole stage undone when the local correlation fell
   at both resolutions.
2. Prior restraints (`restraints`), in every later stage of the refinement: for residue pairs i < j whose C-alphas are
   within D_MAX in the prediction (|i - j| >= SEQ_MIN within a chain), a distance restraint at the predicted distance
   d0 with sd sigma_ij = max(PAE_ij, SIGMA_MIN) (PAE_ij = the larger of PAE(i, j) and PAE(j, i); pairs above PAE_MAX
   dropped) - a spring constant 1 / PAE^2 - and weight WEIGHT x min(f_i, f_j), f = (pLDDT - PLDDT_MIN) /
   (PLDDT_FULL - PLDDT_MIN) clipped to 0 - 1: residues under PLDDT_MIN have none (those loops are free). Without a PAE
   the pair's sd is the pLDDT error estimate sqrt(e_i^2 + e_j^2), e = 1.5 exp(4 (0.7 - pLDDT / 100)) A (Hiranuma et
   al. 2021, the rule behind the pLDDT-to-B conversion of Oeffner et al. 2022), within a domain only. The restraint is
   robust (Geman & McClure): w r^2 / (1 + r^2 / ALPHA^2), r = (d - d0) / sigma - a pair the map pulls far from the
   prediction costs a bounded amount, as with the adaptive distance restraints of ISOLDE (Croll & Read 2021) and
   ProSMART's reference restraints (Nicholls et al. 2014). Distances only: the domains' placement, which the rigid
   stage changes, is not restrained. Strength per blur level SCHEDULE (2r, 1.4r, r): strong at the coarse levels,
   weaker at the map's resolution.

Report (`deviation`): per residue, how far it moved from the prediction after superposing its domain (each domain's
confident C-alphas, Kabsch), its pLDDT, domain and restraint count; RefineModel joins the input and refined models'
Q and CC per residue (`table`) - whether the density supports the move.
"""
from __future__ import annotations

import json
import os
import re
import time

import numpy as np
import torch
from . import pathmap
from . import netssl

PLDDT_MIN = 50.0        # residues under this pLDDT get no prior restraints (and are not part of a domain's fit)
PLDDT_FULL = 90.0       # ... full weight at or above this
PAE_MAX = 6.0           # pairs with a larger predicted aligned error (A) get none
D_MAX = 12.0            # pairs within this C-alpha distance in the prediction (A)
SEQ_MIN = 2             # ... at least this many residues apart along a chain (neighbours: the geometry holds them)
SIGMA_MIN = 0.5         # the smallest sd (A): a PAE under it counts as this
ALPHA = 2.0             # Geman-McClure: beyond ~ALPHA sd a pair's pull levels off
WEIGHT = 0.3            # the restraints' weight (x min(f_i, f_j)); the job's prior_weight multiplies it. Dev set (7 EMDB
                        # maps 4.0 - 5.8 A, scripts/modelprior_eval.py): 0.3 vs 1 / 0.1 - C-alpha RMSD to the deposited
                        # model median -0.006 / +0.008 / +0.007 A against no prior, Q +0.004 / +0.006 / +0.002; small and
                        # mixed, the map weight the trials pick moves CC_mask more than the prior does. Held-out (14 maps,
                        # 4.0 - 7.9 A): RMSD median -0.03 A (95 % -0.22 .. +0.06), FSC 0.5 worse > 1 shell on 4 maps at
                        # 4.0 - 4.8 A: RefineModel's prior stays off by default
SCHEDULE = (1.0, 0.5, 0.25)     # x the weight at the blur levels 2r, 1.4r, r (the geometry-only start: the first)
DOMAIN_PAE = 5.0        # PAE domains: fragments.pae_domains' edge cutoff
MIN_DOMAIN = 20         # a domain of fewer residues joins the domain it is linked to best
MOVED_A = 1.0           # report: a residue moved from the prediction (after its domain's superposition) by more than this
SUPPORT_DQ = 0.02       # ... is supported by the density when its Q rose by at least this (or its CC did, with Q not falling)
MODES = ("off", "auto", "prediction", "rigid")


# ------------------------------------------------------------------------------------------------- confidence
def mode_of(s) -> str:
    v = str(getattr(s, "prior", s) or "off").strip().lower()
    if v not in MODES:
        raise ValueError(f"prior {v!r}: off, auto (when the model is a prediction), prediction (the B column holds "
                         "pLDDT) or rigid (the domain stage alone)")
    return v


def residues(T) -> dict:
    """The topology's residues (modelmorph.residue_atoms of its heavy atoms): idx (representative atom: CA), chain,
    num, key, name, poly, atom_res; protein = polymer residues with a CA."""
    from . import modelmorph as mm
    from . import modelval as mv
    r = mm.residue_atoms(mv.subset(T.model, np.arange(T.n)))
    nm = np.asarray(T.model.name).astype(str)[: T.n]
    r["protein"] = r["poly"] & (nm[r["idx"]] == "CA")
    return r


def plddt_of(res: dict, plddt: dict | None) -> np.ndarray:
    """pLDDT per residue (NaN where unknown) from {"chain:number": pLDDT} (modelval.residue_plddt)."""
    out = np.full(len(res["idx"]), np.nan)
    if not plddt:
        return out
    for k, (c, n) in enumerate(zip(res["chain"], res["num"])):
        v = plddt.get(f"{c}:{n}")
        if v is not None:
            out[k] = float(v)
    if np.nanmax(out, initial=0.0) <= 1.0 and np.isfinite(out).any():      # 0 - 1 (ESMFold): on 0 - 100
        out = out * 100.0
    return out


def plddt_from_b(model) -> dict:
    """{"chain:number": mean B of its atoms}: the B column read as pLDDT (prior "prediction" on a file without a
    recognised prediction header)."""
    from . import modelval as mv
    return mv.residue_plddt(model, dict(source="the B column (prior prediction)")) or {}


def read_pae(path: str) -> np.ndarray:
    """A PAE matrix (A): AlphaFold DB / AlphaFold / ColabFold / AlphaFold 3 JSON (fragments.read_pae) or a NumPy file
    with a "pae" array (Boltz's pae_*.npz)."""
    if path.lower().endswith((".npz", ".npy")):
        d = np.load(path, allow_pickle=False)
        a = d["pae"] if hasattr(d, "files") else d
        return np.asarray(a, np.float32)
    from .fragments import read_pae as rp
    return rp(path)


def pae_candidates(model_path: str) -> list:
    """PAE files the predictors write beside a model, most specific first."""
    d, base = os.path.dirname(model_path), os.path.basename(model_path)
    stem = re.sub(r"\.(gz)$", "", base, flags=re.I)
    stem = re.sub(r"\.(cif|mmcif|pdb|ent)$", "", stem, flags=re.I)
    out = [f"{stem}-pae.json", f"{stem}_pae.json", f"{stem}.pae.json"]
    m = re.match(r"(?i)(af-[a-z0-9]+-f\d+)-model_v(\d+)$", stem)          # AlphaFold DB / seqfind.afdb_files names
    if m:
        out += [f"{m.group(1)}-predicted_aligned_error_v{m.group(2)}.json", f"{m.group(1)}-pae_v{m.group(2)}.json"]
    if re.match(r"(?i)af-[a-z0-9]+-f\d+$", stem):                         # modelval.fetch_alphafold_model's af-...-f1.cif
        out += [f"{stem}-pae.json"]
    if "_unrelaxed_" in stem or "_relaxed_" in stem:                     # ColabFold
        out.append(re.sub(r"_(un)?relaxed_", "_scores_", stem) + ".json")
    if stem.endswith("_model"):                                          # AlphaFold 3 (local)
        out.append(stem[: -len("_model")] + "_confidences.json")
    m = re.match(r"(.*)_model_(\d+)$", stem)
    if m:                                                                # AlphaFold 3 server / Boltz
        out += [f"{m.group(1)}_full_data_{m.group(2)}.json", f"pae_{stem}.npz"]
    if stem == "model":
        out.append("confidences.json")
    seen, found = set(), []
    for f in out:
        p = os.path.join(d, f)
        if p not in seen and os.path.isfile(p):
            seen.add(p)
            found.append(p)
    return found


def parse_pae_setting(text: str, root: str = "") -> list:
    """The prior_pae setting: "" (none given), a file (the whole model's matrix) or "A=f1.json, B=f2.json" (one per
    chain). Returns [(chain or None, path)]."""
    from . import pathmap
    out = []
    for part in [p.strip() for p in str(text or "").split(",") if p.strip()]:
        ch, f = (part.split("=", 1) if "=" in part and not os.path.exists(part) else (None, part))
        p = pathmap.join(root, os.path.expanduser(f.strip())) if root else os.path.expanduser(f.strip())
        out.append((ch.strip() if ch else None, p))
    if any(c is None for c, _ in out) and len(out) > 1:
        raise ValueError("prior_pae: one file for the whole model, or chain=file pairs (A=a.json, B=b.json)")
    return out


def prediction_rows(m) -> dict:
    """The rows of a whole prediction's matrix, from the prediction's own model m: rows {"chain:number": row} (its
    protein residues in file order, one row each: AlphaFold DB, ColabFold, AlphaFold 3 protein chains as written),
    names {"chain:number": residue name}, offsets {chain: first row by residue number} (each chain numbered from 1, in
    file order, taking as many rows as its largest number), total (their rows) and tokens (fragments.token_rows: the
    rows of an AlphaFold 3 / Boltz matrix, whose ligands, ions, glycans and nucleotides have rows too). The
    model refined may hold some of its residues only (RefineModel chains / drop_chains, a FitModel of one chain, a
    trimmed tail): they are found by chain and number (insertion code included)."""
    from .fragments import token_rows
    from .modelgeom import residues, resnum_int
    r = residues(m)
    prot = r["kind"] == "protein"
    keys = [f"{str(c).strip()}:{str(n).strip()}" for c, n in zip(r["chain"][prot], r["num"][prot])]
    names = dict(zip(keys, [str(x).strip() for x in r["name"][prot]]))
    num = resnum_int(r["num"])
    offsets, off = {}, 0
    for c in dict.fromkeys(r["chain"][prot].tolist()):
        offsets[str(c).strip()] = off
        off += int(num[prot & (r["chain"] == c)].max())
    rows = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return dict(rows=rows, names=names, offsets=offsets, total=off, tokens=token_rows(m))


def pae_rows(res: dict, n_pae: int, chain: str | None = None, pred: dict | None = None,
             labels: list | None = None) -> np.ndarray:
    """Each protein residue's row of a PAE matrix (-1: not in it). chain: the matrix is that chain's alone (rows =
    residue number - 1). Else the whole prediction's: labels (fragments.pae_tokens - the matrix's own row labels,
    AlphaFold 3) when they label every row, each residue's first row with its chain and number. pred (prediction_rows of
    the prediction's file): when the prediction has one protein residue per row, or its AlphaFold 3 / Boltz tokens
    (ligands, ions, nucleotides, modified residues: rows of their own, wherever they are in the file) are the matrix's
    rows, each residue's row there by chain and number (a residue the prediction lacks - built later - has none);
    otherwise by residue number with the prediction's chains (offsets). Without pred, the model's own: its protein
    residues in file order when their count is the matrix's, else by residue number with its chains. By residue
    number, several chains whose rows do not add up to the matrix (a chain left out, a trimmed tail before the last
    chain, rows of nucleic acids or ligands), or a prediction holding other molecules whose rows are not the matrix's,
    are refused: they were put on another molecule's rows."""
    from .modelgeom import resnum_int
    prot = res["protein"]
    rows = np.full(len(prot), -1, int)
    num = resnum_int(res["num"])
    ch = np.array([str(c).strip() for c in res["chain"]])
    keyed = False
    free = np.zeros(len(prot), bool)                     # residues that may have no row (the prediction lacks them)
    from .fragments import label_index, token_index
    tok = (pred or {}).get("tokens") or {}
    keys = [f"{c}:{str(n).strip()}" for c, n in zip(ch, res["num"])]
    index = None
    if chain is None:
        index = label_index(labels, n_pae, [k for k, p in zip(keys, prot) if p])
        if index is None and pred is not None:
            index = pred["rows"] if len(pred["rows"]) == n_pae else token_index(tok, n_pae) if tok else None
    if chain is not None:
        sel = prot & (res["chain"] == chain)
        rows[sel] = num[sel] - 1
    elif index is not None:
        rows[prot] = [index.get(k, -1) for k, p in zip(keys, prot) if p]
        keyed = True
        if prot.any() and not (rows[prot] >= 0).any():
            raise ValueError(f"the PAE matrix ({n_pae} rows) names none of the model's residues: give one file per "
                             f"chain (prior_pae A=..., B=...)")
    elif pred is None and int(prot.sum()) == n_pae:
        rows[prot] = np.arange(n_pae)
    else:
        if pred is not None:
            offsets, off = pred["offsets"], pred["total"]
        else:
            offsets, off = {}, 0
            for c in dict.fromkeys(ch[prot].tolist()):
                offsets[c] = off
                off += int(num[prot & (ch == c)].max())
        others = bool(tok) and tok["others"] > 0          # (rows of other molecules: where they are is not known)
        if (len(offsets) > 1 or others) and off != n_pae:
            raise ValueError(f"the PAE matrix ({n_pae} rows) does not match the prediction's chains (their residue "
                             f"numbers take {off} rows): give one file per chain (prior_pae A=..., B=...)")
        inpred = np.array([pred is None or f"{c}:{str(n).strip()}" in pred["names"] for c, n in zip(ch, res["num"])], bool)
        free = prot & ~inpred                            # built after the prediction: no row (B0: not A3's)
        starts = sorted(offsets.values())
        for c in dict.fromkeys(ch[prot].tolist()):
            if c not in offsets:
                free |= prot & (ch == c)
                continue
            sel = prot & (ch == c) & inpred
            lo = offsets[c]
            hi = next((o for o in starts if o > lo), max(off, n_pae))
            r_ = lo + num[sel] - 1
            rows[sel] = np.where((r_ >= lo) & (r_ < hi), r_, -1)   # a number outside its chain's rows: no other's row
    bad = (rows >= n_pae) | ((rows < 0) & prot & ((res["chain"] == chain) if chain is not None else ~free if not keyed
                                                  else False))
    if bad.any():
        raise ValueError(f"the PAE matrix ({n_pae} residues) does not match the model's residue numbers"
                         + (f" (chain {chain})" if chain else "") + ": give one file per chain (prior_pae A=..., B=...)")
    return rows


class Confidence:
    """A prediction's confidence on a topology's residues: pLDDT per residue and the PAE between pairs (when known)."""

    def __init__(self, res: dict, plddt: np.ndarray, pae: list | None = None, source: str = ""):
        self.res, self.plddt, self.source = res, np.asarray(plddt, np.float64), source
        self.pae = pae or []                           # [(rows (per residue, -1 = not in it), matrix)]

    @property
    def has_pae(self) -> bool:
        return bool(self.pae)

    def pair_pae(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """PAE of residue pairs (the larger of both directions); inf where no matrix holds both."""
        out = np.full(len(i), np.inf)
        for rows, P in self.pae:
            a, b = rows[i], rows[j]
            ok = (a >= 0) & (b >= 0)
            if ok.any():
                v = np.maximum(P[a[ok], b[ok]], P[b[ok], a[ok]])
                out[ok] = np.minimum(out[ok], v)
        return out


def confidence(T, plddt: dict | None, pae: list | None = None, source: str = "", pred: dict | None = None) -> Confidence:
    """Confidence of topology T's residues: plddt {"chain:number": value}; pae [(chain or None, matrix or path)];
    pred: prediction_rows of the prediction's file (a whole matrix: its rows by chain and number)."""
    res = residues(T)
    pl = plddt_of(res, plddt)
    mats = []
    for ch, P in pae or []:
        labels = None
        if isinstance(P, str):
            from .fragments import pae_tokens
            labels = pae_tokens(P) if ch is None else None
            P = read_pae(P)
        P = np.asarray(P, np.float32)
        if P.ndim != 2 or P.shape[0] != P.shape[1]:
            raise ValueError(f"a PAE matrix must be square, not {P.shape}")
        mats.append((pae_rows(res, len(P), ch, pred if ch is None else None, labels), P))
    return Confidence(res, pl, mats, source)


# ------------------------------------------------------------------------------------------------- restraints
def factor(plddt) -> np.ndarray:
    """f = (pLDDT - PLDDT_MIN) / (PLDDT_FULL - PLDDT_MIN) in 0 - 1; 0 where unknown."""
    p = np.nan_to_num(np.asarray(plddt, np.float64), nan=0.0)
    return np.clip((p - PLDDT_MIN) / max(1e-6, PLDDT_FULL - PLDDT_MIN), 0.0, 1.0)


def plddt_error(plddt) -> np.ndarray:
    """The coordinate error (A) a pLDDT stands for (Hiranuma et al. 2021): 1.5 exp(4 (0.7 - pLDDT / 100))."""
    x = np.clip(np.nan_to_num(np.asarray(plddt, np.float64), nan=0.0), 0, 100) / 100.0
    return 1.5 * np.exp(4.0 * (0.7 - x))


def restraints(T, x_pred, conf: Confidence, weight: float = 1.0, labels=None) -> dict:
    """The prior's distance restraints on the C-alphas (module docstring): {i, j (atom indices), d0, sigma, w, alpha
    (arrays), per_residue (count per residue), pairs, dropped_pae (pairs over the PAE cutoff), no_pae (pairs no PAE
    matrix holds, with a PAE; across chains or domains, without one), residues_free}. labels (domains per residue): without
    a PAE, pairs only within a domain (a pair across a hinge would hold the arrangement the rigid stage changes)."""
    from scipy.spatial import cKDTree
    res = conf.res
    x = np.asarray(x_pred, np.float64)
    f = factor(conf.plddt)
    use = np.flatnonzero(res["protein"] & (f > 0))
    n_res = len(res["idx"])
    empty = dict(i=np.zeros(0, np.int64), j=np.zeros(0, np.int64), d0=np.zeros(0), sigma=np.zeros(0), w=np.zeros(0),
                 alpha=np.zeros(0), per_residue=np.zeros(n_res, int), pairs=0, dropped_pae=0, no_pae=0,
                 residues_free=int((res["protein"] & (f <= 0)).sum()))
    if len(use) < 2:
        return empty
    ca = x[res["idx"][use]]
    pr = cKDTree(ca).query_pairs(D_MAX, output_type="ndarray")
    if not len(pr):
        return empty
    a, b = use[pr[:, 0]], use[pr[:, 1]]
    same = res["chain"][a] == res["chain"][b]
    from .modelgeom import resnum_int
    num = resnum_int(res["num"])
    keep = ~same | (np.abs(num[a] - num[b]) >= SEQ_MIN)
    a, b = a[keep], b[keep]
    if conf.has_pae:
        s = conf.pair_pae(a, b)
        ok = np.isfinite(s) & (s <= PAE_MAX)
    else:
        e = plddt_error(conf.plddt)
        s = np.sqrt(e[a] ** 2 + e[b] ** 2)
        ok = (res["chain"][a] == res["chain"][b]) & (s <= PAE_MAX)
        if labels is not None:
            ok &= np.asarray(labels)[a] == np.asarray(labels)[b]
    over = int((np.isfinite(s) & (s > PAE_MAX)).sum())
    no_pae = int((~ok).sum()) - over
    a, b, s = a[ok], b[ok], s[ok]
    ia, ib = res["idx"][a], res["idx"][b]
    d0 = np.linalg.norm(x[ia] - x[ib], axis=1)
    w = float(WEIGHT * weight) * np.minimum(f[a], f[b])
    per = np.bincount(a, minlength=n_res) + np.bincount(b, minlength=n_res)
    return dict(i=ia.astype(np.int64), j=ib.astype(np.int64), d0=d0, sigma=np.maximum(s, SIGMA_MIN), w=w,
                alpha=np.full(len(a), ALPHA), per_residue=per, pairs=int(len(a)), dropped_pae=over, no_pae=no_pae,
                residues_free=empty["residues_free"])


def as_extra(r: dict, dev) -> tuple:
    """Energy.extra's tuple (i, j, d0, sigma, w, alpha) on dev."""
    t = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), device=dev, dtype=dt)    # noqa: E731
    return (t(r["i"], torch.long), t(r["j"], torch.long), t(r["d0"]), t(r["sigma"]), t(r["w"]), t(r["alpha"]))


class Scaled:
    """The prior's rows of Energy.extra (after any other restraints) with their weight scaled per blur level."""

    def __init__(self, energy, extra: tuple):
        self.energy = energy
        old = energy.extra
        self.start = 0 if old is None else int(len(old[0]))
        self.w0 = extra[4].clone()
        energy.extra = extra if old is None else tuple(torch.cat([o.to(e.device), e]) for o, e in zip(old, extra))
        self.scale = 1.0

    def set(self, scale: float):
        e = self.energy
        if e.extra is None:
            return
        i, j, d0, s, w, al = e.extra
        w = w.clone()
        w[self.start: self.start + len(self.w0)] = self.w0 * float(scale)
        e.extra = (i, j, d0, s, w, al)
        self.scale = float(scale)


def level_scale(k: int, n_levels: int) -> float:
    """SCHEDULE's value for blur level k of n (more levels than entries: the last)."""
    return float(SCHEDULE[min(k, len(SCHEDULE) - 1)]) if n_levels else 1.0


# ------------------------------------------------------------------------------------------------- domains
def domains(conf: Confidence, x_pred) -> tuple[np.ndarray, str]:
    """A domain label per residue of conf.res: each chain's confident residues (pLDDT >= PLDDT_MIN, or every residue
    without pLDDT) cut by its PAE (fragments.pae_domains) or, without one, by its structure (fragments.structural_split);
    domains under MIN_DOMAIN residues joined to the one they link to best; every other residue (low pLDDT, ligands,
    waters) the label of the nearest labelled residue. Labels numbered across chains. Returns (labels, method)."""
    from scipy.spatial import cKDTree
    from . import fragments as fr
    res = conf.res
    x = np.asarray(x_pred, np.float64)
    n = len(res["idx"])
    lab = np.full(n, -1, int)
    known = np.isfinite(conf.plddt)
    conf_ok = res["protein"] & (~known | (conf.plddt >= PLDDT_MIN))
    nxt, method = 0, "structure"
    for c in dict.fromkeys(res["chain"][res["protein"]].tolist()):
        sel = np.flatnonzero(conf_ok & (res["chain"] == c))
        if len(sel) == 0:
            continue
        sub = None
        mats = [(rows, P) for rows, P in conf.pae if (rows[sel] >= 0).all()]
        if mats and len(sel) >= 2 * MIN_DOMAIN:
            rows, P = mats[0]
            try:
                sub = fr.pae_domains(P, rows[sel], DOMAIN_PAE)
                method = "pae"
            except Exception:                           # noqa: BLE001 - the structure instead
                sub = None
        if sub is None:
            sub = fr.structural_split(x[res["idx"][sel]]) if len(sel) >= 2 * MIN_DOMAIN else np.zeros(len(sel), int)
        sub = _merge_small(sub, x[res["idx"][sel]])
        lab[sel] = sub + nxt
        nxt += int(sub.max()) + 1
    have = np.flatnonzero(lab >= 0)
    if len(have) == 0:
        return np.zeros(n, int), "none"
    rest = np.flatnonzero(lab < 0)
    if len(rest):
        pts = x[res["idx"]]
        lab[rest] = lab[have][cKDTree(pts[have]).query(pts[rest])[1]]
    _, lab = np.unique(lab, return_inverse=True)
    return lab, method


def _merge_small(lab: np.ndarray, ca: np.ndarray) -> np.ndarray:
    """Domains under MIN_DOMAIN residues joined to the domain with most C-alpha contacts (< 8 A) to them."""
    from scipy.spatial import cKDTree
    lab = np.asarray(lab).copy()
    for _ in range(int(lab.max()) + 1 if len(lab) else 0):
        cnt = np.bincount(lab)
        small = [k for k in range(len(cnt)) if 0 < cnt[k] < MIN_DOMAIN]
        if not small or (cnt > 0).sum() <= 1:
            break
        k = min(small, key=lambda q: cnt[q])
        m = lab == k
        pr = cKDTree(ca).query_pairs(8.0, output_type="ndarray")
        touch = np.zeros(len(cnt))
        for a, b in pr:
            if m[a] != m[b]:
                touch[lab[b] if m[a] else lab[a]] += 1
        touch[k] = -1
        lab[m] = int(np.argmax(touch)) if touch.max() > 0 else int(np.argmax(np.where(np.arange(len(cnt)) == k, -1, cnt)))
    _, lab = np.unique(lab, return_inverse=True)
    return lab


# ------------------------------------------------------------------------------------------------- the rigid stage
def rigid_stage(energy, x: torch.Tensor, v, apix: float, origin, res_a: float, labels: np.ndarray, log=print) -> tuple:
    """The domains (labels per residue of residues(T)) moved as rigid bodies (module docstring, step 1). Returns (x,
    record)."""
    from . import modelrefine as mr
    from . import morphfit as mf
    t0 = time.perf_counter()
    dev = x.device
    T = energy.T
    info = mf.residues_of(T)
    rm = mf.morph_resolution(res_a)
    check_res = 1.4 * res_a
    pad = 14.0 + mf.RIGID_SEARCH_A
    level = mr.MapLevel(v, apix, origin, rm, x, dev, pad_a=pad)
    mom = mf.moments(level, rm)
    check = mf.moments(mr.MapLevel(v, apix, origin, check_res, x, dev, pad_a=pad), check_res)
    pts = x[torch.as_tensor(info["idx"], device=dev)].detach().cpu().numpy().astype(np.float64)
    units = mf.units_of(info, pts)
    nb = int(labels.max()) + 1 if len(labels) else 0
    x0 = x.clone()
    before = (float(mf.local_cc(mom, x, energy.zs)), float(mf.local_cc(check, x, energy.zs)))
    rec = dict(bodies=nb, resolution_a=round(rm, 2), sizes=np.bincount(labels).tolist() if nb else [])
    levels = [rm]
    if max(check_res, rm / 1.5) < rm - 0.5:
        levels.append(max(check_res, rm / 1.5))
    hist = []
    for k, lr in enumerate(levels):
        lv, mo = (level, mom) if k == 0 else (None, None)
        if lv is None:
            lv = mr.MapLevel(v, apix, origin, lr, x, dev, pad_a=pad)
            mo = mf.moments(lv, lr)
        x, h = mf.rigid_stage(energy, x, lv, mo, check, info, [(f"{nb} prediction domains at {lr:.1f} A", labels)], units, log=log)
        hist += h
        if k:
            del lv, mo
    rec["levels"] = hist
    if any(r["kept"] for r in hist):
        b0 = mf._bond_rms(energy, x)
        x = mf.pull(energy, x, torch.arange(len(x), device=dev), x.detach().clone(), k=mf.HOLD_K, iters=mf.JOIN_ITERS)
        rec["joins"] = dict(bond_rms_before=round(b0, 4), bond_rms_after=round(mf._bond_rms(energy, x), 4))
    after = (float(mf.local_cc(mom, x, energy.zs)), float(mf.local_cc(check, x, energy.zs)))
    rec.update(fit_before=[round(b, 3) for b in before], fit_after=[round(a, 3) for a in after])
    if after[0] < before[0] and after[1] < before[1]:
        x = x0
        rec["undone"] = True
        log(f"[prior] rigid stage undone: the local correlation fell at {rm:.1f} and {check_res:.1f} A")
    d = (x - x0)[torch.as_tensor(info["idx"], device=dev)].norm(dim=1).cpu().numpy()
    rec.update(rms_a=round(float(np.sqrt((d ** 2).mean())) if len(d) else 0.0, 3),
               max_a=round(float(d.max()) if len(d) else 0.0, 2), seconds=round(time.perf_counter() - t0, 1))
    log(f"[prior] rigid stage ({rec['seconds']} s): {nb} domains, residues moved rms {rec['rms_a']:.2f} A (at most "
        f"{rec['max_a']:.1f} A); local correlation {before[0]:.3f} -> {after[0]:.3f} ({rm:.1f} A), {before[1]:.3f} -> "
        f"{after[1]:.3f} ({check_res:.1f} A)")
    del level, check, mom
    return x, rec


# ------------------------------------------------------------------------------------------------- refine_model's part
def prior_confidence(T, prior: dict, log=print) -> Confidence:
    """confidence() of a job's prior dict (job_prior). A PAE the job found beside the model (not named by prior_pae)
    whose rows do not fit the model's protein residues is left out with a log line - a prediction with ligands,
    nucleic acids or glycans has rows a model file cannot place; a named one that does not fit is refused. Files given
    per chain (A=a.json): refused when none of the chains named is in the model, and a chain of the model without a file
    is named in the log (restraints() restrains no pair that no matrix holds)."""
    named = [c for c, _ in prior.get("pae") or [] if c is not None]
    if named:                                       # one file per chain: which of the model's chains they are
        res = residues(T)
        have = list(dict.fromkeys(str(c) for c in res["chain"][res["protein"]]))
        absent = [c for c in named if c not in have]
        if absent and len(absent) == len(named):    # (no pair would have a matrix: the prior would restrain nothing)
            raise ValueError(f"prior_pae: the model has no chain {', '.join(absent)} (its protein chains: "
                             f"{', '.join(have)})")
        if absent:
            log(f"[prior] prior_pae names chain {', '.join(absent)}, which the model refined does not hold: not used")
        bare = [c for c in have if c not in named]
        if bare:
            log(f"[prior] chain {', '.join(bare)} has no PAE file, so no pair in or with it is restrained: give prior_pae "
                "a file for each chain, or none (pair errors then come from the pLDDT, within domains)")
    try:
        return confidence(T, prior.get("plddt"), prior.get("pae"), prior.get("source", ""), prior.get("pae_index"))
    except ValueError:
        if prior.get("pae_given", True) or not prior.get("pae"):
            raise
    log("[prior] the PAE file found beside the model does not fit its protein residues (it may hold other molecules): "
        "pair errors from the pLDDT, within domains")
    return confidence(T, prior.get("plddt"), None, prior.get("source", ""))


def setup(energy, T, x: torch.Tensor, prior: dict, v, apix: float, origin, res_a: float, log=print) -> tuple:
    """refine_model's prior stage on the geometry-relaxed x: the rigid stage (prior["rigid"], default on), then the
    restraints at the prediction's own distances (T.x0) unless prior["mode"] is "rigid". prior: {plddt: {"chain:number":
    value}, pae: [(chain or None, matrix or path)], mode, weight, rigid}. Returns (x, state) - state["scaled"] (a
    Scaled or None) sets the restraints' weight per level, state["record"] the summary."""
    t0 = time.perf_counter()
    conf = prior.get("confidence") or prior_confidence(T, prior, log)
    mode = str(prior.get("mode", "prediction"))
    lab, method = domains(conf, T.x0)
    rec = dict(mode=mode, source=conf.source or prior.get("source", ""), pae=bool(conf.has_pae), domain_method=method,
               domains=int(lab.max()) + 1 if len(lab) else 0, plddt_mean=_r(np.nanmean(conf.plddt)) if np.isfinite(conf.plddt).any() else None,
               residues=int(conf.res["protein"].sum()),
               low_plddt=int((conf.res["protein"] & np.isfinite(conf.plddt) & (conf.plddt < PLDDT_MIN)).sum()))
    log(f"[prior] {rec['residues']} residues, pLDDT mean {rec['plddt_mean']}, {rec['low_plddt']} under {PLDDT_MIN:g} (free); "
        f"PAE {'yes' if conf.has_pae else 'no (pLDDT error estimates, within domains)'}; {rec['domains']} domains ({method})")
    if prior.get("rigid", True) and rec["domains"] >= 1:
        x, rec["rigid"] = rigid_stage(energy, x, v, apix, origin, res_a, lab, log=log)
    scaled = None
    per = np.zeros(len(conf.res["idx"]), int)
    if mode != "rigid":
        r = restraints(T, T.x0, conf, float(prior.get("weight", 1.0)), labels=lab)
        per = r["per_residue"]
        rec.update(restraints=r["pairs"], dropped_pae=r["dropped_pae"], no_pae=r["no_pae"], residues_free=r["residues_free"],
                   weight=float(WEIGHT * float(prior.get("weight", 1.0))), schedule=list(SCHEDULE), pae_max=PAE_MAX, d_max=D_MAX)
        if r["pairs"]:
            scaled = Scaled(energy, as_extra(r, x.device))
            scaled.set(SCHEDULE[0])
        log(f"[prior] {r['pairs']:,} C-alpha distance restraints (PAE <= {PAE_MAX:g} A, within {D_MAX:g} A; "
            f"{r['dropped_pae']:,} pairs over the PAE cutoff dropped"
            + (f", {r['no_pae']:,} pairs {'that no PAE matrix holds' if conf.has_pae else 'across chains or domains'} left out"
               if r["no_pae"] else "") + f"), weight {rec['weight']:g} x {', '.join(f'{q:g}' for q in SCHEDULE)} "
            "by blur level")
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    return x, dict(scaled=scaled, record=rec, labels=lab, confidence=conf, per_residue=per)


def _r(v, d=1):
    return None if v is None or not np.isfinite(v) else round(float(v), d)


def deviation(state: dict, x_pred, x) -> dict:
    """Per residue the distance (A) from the prediction after superposing its domain (Kabsch on the domain's residues
    with pLDDT >= PLDDT_MIN, all of them when fewer than 3): {key: (chain:number), moved_a, plddt, domain, restraints}
    columns, and the summary numbers."""
    from .modelmorph import kabsch
    conf, lab = state["confidence"], state["labels"]
    res = conf.res
    P = np.asarray(x_pred, np.float64)[res["idx"]]
    Q = np.asarray(x, np.float64)[res["idx"]]
    moved = np.full(len(P), np.nan)
    for k in range(int(lab.max()) + 1 if len(lab) else 0):
        m = (lab == k) & res["poly"]
        fit = m & (~np.isfinite(conf.plddt) | (conf.plddt >= PLDDT_MIN))
        if fit.sum() < 3:
            fit = m
        if fit.sum() < 3:
            continue
        R, t = kabsch(P[fit], Q[fit])
        moved[m] = np.linalg.norm(P[m] @ R.T + t - Q[m], axis=1)
    poly = res["poly"]
    keys = [f"{c}:{n}" for c, n in zip(res["chain"], res["num"])]
    rows = dict(key=[k for k, p in zip(keys, poly) if p], moved_a=[_r(v, 2) for v, p in zip(moved, poly) if p],
                plddt=[_r(v) for v, p in zip(conf.plddt, poly) if p], domain=[int(v) + 1 for v, p in zip(lab, poly) if p],
                restraints=[int(v) for v, p in zip(state["per_residue"], poly) if p])
    mv_ = moved[poly & np.isfinite(moved)]
    summ = dict(moved_median_a=_r(np.median(mv_), 2) if len(mv_) else None, moved_over_1a=int((mv_ > MOVED_A).sum()),
                moved_rms_a=_r(np.sqrt((mv_ ** 2).mean()), 2) if len(mv_) else None)
    return dict(rows=rows, summary=summ)


def table(dev_rows: dict, refined: dict | None, given: dict | None) -> tuple[list, dict]:
    """The report's per-residue table: deviation rows joined with the refined and input models' Q and CC (report
    payload "residues" tables, keyed chain:number). A residue moved > MOVED_A from the prediction is supported when its Q
    rose by >= SUPPORT_DQ, or its CC rose with Q not falling; not supported when its Q fell by as much. Returns (rows,
    counts)."""
    def by_key(t):
        if not t or "key" not in t:
            return {}
        out = {}
        for i, k in enumerate(t["key"]):
            kk = ":".join(str(k).split(":")[:2])
            out[kk] = (t.get("q", [None] * len(t["key"]))[i], t.get("cc", [None] * len(t["key"]))[i])
        return out
    R, G = by_key(refined), by_key(given)
    rows, sup, nsup, und = [], 0, 0, 0
    for i, k in enumerate(dev_rows["key"]):
        qa, ca_ = G.get(k, (None, None))
        qb, cb = R.get(k, (None, None))
        mv_ = dev_rows["moved_a"][i]
        dq = None if qa is None or qb is None else round(float(qb) - float(qa), 3)
        dc = None if ca_ is None or cb is None else round(float(cb) - float(ca_), 3)
        s = ""
        if mv_ is not None and mv_ > MOVED_A:
            if dq is not None and (dq >= SUPPORT_DQ or (dq >= 0 and dc is not None and dc > 0)):
                s, sup = "yes", sup + 1
            elif dq is not None and dq <= -SUPPORT_DQ:
                s, nsup = "no", nsup + 1
            else:
                s, und = "unclear", und + 1
        pl = dev_rows["plddt"][i]
        rows.append(dict(residue=k, plddt=pl, low_plddt=bool(pl is not None and pl < PLDDT_MIN), domain=dev_rows["domain"][i],
                         restraints=dev_rows["restraints"][i], moved_a=mv_, q_input=qa, q_refined=qb, dq=dq,
                         cc_input=ca_, cc_refined=cb, dcc=dc, supported=s))
    return rows, dict(moved_supported=sup, moved_not_supported=nsup, moved_unclear=und)


TABLE_COLUMNS = ("residue", "plddt", "low_plddt", "domain", "restraints", "moved_a", "q_input", "q_refined", "dq",
                 "cc_input", "cc_refined", "dcc", "supported")


def write_table(path: str, rows: list):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(TABLE_COLUMNS)
        for r in rows:
            w.writerow(["" if r[k] is None else r[k] for k in TABLE_COLUMNS])


# ------------------------------------------------------------------------------------------------- the job's inputs
def _upstream_model(project, model_job) -> str | None:
    """The model file the job line started from (up model_job to the job with a `model` setting), when on disk."""
    if project is None or model_job in (None, "", 0):
        return None
    from . import modelval as mv
    job = project.job(model_job)
    for _ in range(12):
        if job is None:
            return None
        spec = str((job.params or {}).get("model") or "").strip()
        if spec:
            return mv._cached_source(project, spec, (job.params or {}).get("assembly", ""))
        nxt = (job.params or {}).get("model_job")
        job = project.job(nxt) if nxt not in (None, "", 0) else None
    return None


def _placed_copies(project, model_job) -> bool:
    """Whether a FitModel job up the job line placed several copies (its chains renamed A, B, ... - copies of one
    predicted chain would take other chains' PAE rows, identical sequences too)."""
    if project is None or model_job in (None, "", 0):
        return False
    job = project.job(model_job)
    for _ in range(12):
        if job is None:
            return False
        if getattr(job, "type", "") == "FitModel":
            try:
                with open(job.out("transform.json"), encoding="utf-8") as f:
                    if len(json.load(f).get("copies") or []) > 1:
                        return True
            except (OSError, ValueError):
                pass
        if str((job.params or {}).get("model") or "").strip():
            return False
        nxt = (job.params or {}).get("model_job")
        job = project.job(nxt) if nxt not in (None, "", 0) else None
    return False


def find_pae(project, s, path: str, model_job=None, with_source: bool = False):
    """The PAE of a RefineModel job's model: the prior_pae setting, else a file the predictor wrote beside the model
    (pae_candidates), else beside the file the job line started from (a FitModel of a prediction: its model setting's
    file). [(chain or None, path)] or []; with_source: (that list, the model file the PAE belongs to - the file it was
    found beside; for prior_pae the file the job line started from, else path)."""
    root = str(getattr(project, "root", "") or "")
    given = parse_pae_setting(getattr(s, "prior_pae", "") or "", root)
    if given:
        for _c, p in given:
            if not os.path.isfile(p):
                raise ValueError(f"prior_pae: {p} is not a file")
        return (given, _upstream_model(project, model_job) or path) if with_source else given
    found = pae_candidates(path) if path else []
    source = path
    if not found:
        src = _upstream_model(project, model_job)
        found = pae_candidates(src) if src else []
        source = src if found else path
    out = [(None, found[0])] if found else []
    return (out, source) if with_source else out


def job_prior(project, s, X: dict, model_job=None, log=print) -> dict | None:
    """A RefineModel job's prior (its settings prior / prior_pae / prior_weight and _setup's X): the dict refine_model
    takes, or None (off; auto on a model that is no prediction)."""
    mode = mode_of(s)
    if mode == "off":
        return None
    plddt = X.get("plddt")
    source = (X.get("plddt_b") or {}).get("source", "")
    if not plddt:
        if mode == "auto":
            log("[prior] prior auto: the model is not recognised as a prediction (no pLDDT): refined without the prior")
            return None
        from . import modelval as mv
        given = mv.read_model(X["path"]) if X.get("path") else X["model"]
        plddt = plddt_from_b(given)
        source = "the B column, read as pLDDT (prior prediction)"
    if str(getattr(s, "model", "") or "").strip():      # a model file named: the job line above is not its source
        model_job = None
    pae, pae_model = find_pae(project, s, X.get("path") or "", model_job, with_source=True)
    if pae:
        log("[prior] PAE: " + ", ".join(f"{c + ' ' if c else ''}{os.path.basename(p)}" for c, p in pae))
    else:
        log("[prior] no PAE file found beside the model (prior_pae names one): pair errors from the pLDDT, within domains")
    index = None
    if any(c is None for c, _ in pae) and pae_model:   # a whole prediction's matrix: its rows from the prediction's
        from . import modelval as mv                     # file (the model refined may be some of its residues)
        from .modelgeom import residues
        index = prediction_rows(mv.read_model(pae_model))
        r = residues(X["model"] if X.get("model") is not None else mv.read_model(X["path"]))   # (the chains refined)
        prot = r["kind"] == "protein"
        names = index["names"]
        other = [k for k, n in zip((f"{str(c).strip()}:{str(q).strip()}" for c, q in zip(r["chain"][prot], r["num"][prot])),
                                   r["name"][prot]) if k in names and names[k] != str(n).strip()]
        if other or _placed_copies(project, model_job):  # (a FitModel copy renamed to another chain's id: that
            log("[prior] the PAE's residues are not the model's (its chains renamed or another sequence): pair errors "
                "from the pLDDT, within domains")        # chain's rows would be used)
            pae, index = [(c, p) for c, p in pae if c is not None], None
    return dict(mode="rigid" if mode == "rigid" else "prediction", plddt=plddt, pae=pae, source=source,
                weight=float(getattr(s, "prior_weight", 1.0) or 1.0), rigid=True, pae_index=index,
                pae_files=[(c, os.path.basename(p)) for c, p in pae],
                pae_given=bool(str(getattr(s, "prior_pae", "") or "").strip()))


def fetch_pae(record: dict, dst: str, get_bytes=None, timeout: float = 60.0, log=print) -> str | None:
    """An AlphaFold DB record's PAE (paeDocUrl) saved as dst (public data); None when it has none or the download
    fails (the prior then falls back to the pLDDT)."""
    url = record.get("paeDocUrl")
    if not url:
        return None
    try:
        if get_bytes is None:
            import urllib.request
            from .sample import USER_AGENT
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with netssl.urlopen(req, timeout=timeout) as r:
                data = r.read(256 << 20)
        else:
            data = get_bytes(url)
        if data[:2] == b"\x1f\x8b":
            import gzip
            data = gzip.decompress(data)
        json.loads(data)
    except Exception as e:                              # noqa: BLE001 - the model is usable without it
        log(f"[model] no PAE for {os.path.basename(dst)}: {type(e).__name__}: {e}")
        return None
    with open(dst + ".part", "wb") as f:
        f.write(data)
    pathmap.replace(dst + ".part", dst)
    log(f"[model] PAE {os.path.basename(url)} ({len(data) / 1e6:.1f} MB)")
    return dst


__all__ = ["MODES", "mode_of", "confidence", "restraints", "domains", "rigid_stage", "setup", "deviation", "table",
           "write_table", "find_pae", "prediction_rows", "job_prior", "pae_candidates", "fetch_pae", "read_pae", "Confidence", "Scaled"]
