# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Low-density stretches of an atomic model in its map, and chains that may be misplaced: a report, nothing removed.

    F = features(model, vol, apix, origin_a, res_a, q_res=None)     # per residue: q, q_rel, dens, dens_rel, ss, ...
    low = low_mask(F, DEFAULT_RULE)                                  # bool per residue: in a low-density stretch
    runs = stretches(F, low)                                         # chain / first / last / kind / means
    rep = summarise(F, low, plddt=None)                              # stretches with Q and pLDDT, chains, flags

Features (protein residues; others are never in a stretch):
  q         the residue's mean Q-score (modelval.q_scores at sigma 0.4 A; or the report's per-residue Q, q_res);
  q_rel     q / modelval.expected_q(res_a): the map's resolution enters here;
  dens      the mean map value at the residue's backbone atoms N, CA, C, O (trilinear);
  dens_rel  (dens - solvent level) / (the median dens of the model's protein residues - solvent level); the solvent
            level is the median map value farther than 6 A from every atom (modelval._solvent_level's rule);
  ss        H / S / L (modelgeom.rama_z_terms: C-alpha distances).
A rule: the feature (q_rel, dens_rel, or both below their thresholds) smoothed by a running median over `window`
residues along each chain segment (consecutive residue numbers), residues below the threshold, kept only in runs of at
least `min_run` residues; ss_guard: a helix or strand residue whose own (unsmoothed) feature is at or above the
threshold stays out; plddt_max > 0: only residues whose pLDDT is below it.

The rule and the misplacement threshold come from a study that first tried removing such stretches
(records/benchmarks/residue-trim.md: AlphaFold models refined into EMDB maps against deposited models
that leave residues out). Removing them was not shipped - on 18 held-out entries 22 % of the removed residues were
modelled by the depositors, and most of those lay in parts of the prediction the refinement had left outside their
density - so the stretches are reported for the user to judge, and a chain with a large share of them is flagged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURES = ("q_rel", "dens_rel", "both")
SOLVENT_A = 6.0                 # voxels farther than this from every atom give the solvent level


@dataclass
class Rule:
    feature: str = "q_rel"      # q_rel, dens_rel or both (q_rel below threshold AND dens_rel below threshold2)
    threshold: float = 0.5
    threshold2: float = 0.3     # feature both: the dens_rel threshold
    window: int = 3             # running median over this many residues (odd; 1: none)
    min_run: int = 3            # removed only in runs of at least this many residues
    ss_guard: bool = True       # helix / strand residues whose own value is at or above the threshold stay
    plddt_max: float = 0.0      # > 0: only residues with pLDDT below this are removed (predicted models)

    def label(self) -> str:
        f = (f"q_rel<{self.threshold:g}&dens_rel<{self.threshold2:g}" if self.feature == "both"
             else f"{self.feature}<{self.threshold:g}")
        return (f"{f} w{self.window} run{self.min_run}" + (" ss" if self.ss_guard else "")
                + (f" plddt<{self.plddt_max:g}" if self.plddt_max else ""))


# The report's stretches. The study's development split admitted no removal rule (none removed under 5 % residues the
# deposited models keep); this is its fallback - the rule of the smallest such share (development 16.7 %, held-out
# 22.4 % of the stretches' residues modelled by the depositors; 26 % of the omitted internal and 53 % of the omitted
# terminal residues fall in stretches): a stretch is a place to look, not a residue to delete.
DEFAULT_RULE = Rule("dens_rel", 0.2, 0.0, window=1, min_run=5, ss_guard=False)


def features(m, vol, apix: float, origin_a=(0.0, 0.0, 0.0), res_a: float = 0.0, q_res=None, dev=None) -> dict:
    """Per residue of m (modelgeom.residues order): key, chain, num (int), name, protein, q, q_rel, dens, dens_rel, ss.
    q_res: the residues' Q-scores in that order (a report's), else computed here."""
    import torch
    from . import modelgeom as mg
    from . import modelval as mv
    dev = dev or mv._dev()
    rr = mg.residues(m)
    nres = len(rr["start"])
    v = mv._on(vol, dev)
    n = v.shape[0]
    prot = rr["kind"] == "protein"
    if q_res is None:
        qa = mv.q_scores(v, m, apix, origin_a)
        ok = np.isfinite(qa)
        s_ = np.bincount(rr["atom_res"][ok], weights=qa[ok], minlength=nres)
        c_ = np.bincount(rr["atom_res"][ok], minlength=nres)
        q = np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)
    else:
        q = np.asarray([np.nan if x is None else float(x) for x in q_res], np.float64)
        if len(q) != nres:
            raise ValueError(f"q_res has {len(q)} values for {nres} residues")
    q_rel = q / mv.expected_q(res_a) if res_a and res_a > 0 else np.full(nres, np.nan)
    xyz_vox = torch.as_tensor((m.xyz - np.asarray(origin_a)[None]) / apix, dtype=torch.float32, device=dev)
    vals = mv.sample_at(v, xyz_vox)
    bb = np.isin(m.name.astype(str), ("N", "CA", "C", "O"))
    s_ = np.bincount(rr["atom_res"][bb], weights=vals[bb], minlength=nres)
    c_ = np.bincount(rr["atom_res"][bb], minlength=nres)
    dens = np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)
    mask = mv.model_mask(m, n, apix, origin_a, radius_a=SOLVENT_A, soft_a=0.0, dev=dev)
    bg = mv._solvent_level(v, mask)
    del mask
    ref = np.nanmedian(dens[prot]) if np.isfinite(dens[prot]).any() else np.nan
    dens_rel = (dens - bg) / (ref - bg) if np.isfinite(ref) and ref > bg else np.full(nres, np.nan)
    try:
        ss = np.asarray(mg.rama_z_terms(m, rr)["ss"]).astype(str)
    except Exception:                                   # noqa: BLE001 - no secondary structure: every residue a loop
        ss = np.full(nres, "L")
    return dict(key=rr["key"].astype(str), chain=rr["chain"].astype(str), num=mg.resnum_int(rr["num"]),
                name=rr["name"].astype(str), protein=prot, q=q, q_rel=q_rel, dens=dens, dens_rel=dens_rel, ss=ss,
                solvent_level=float(bg), dens_median=float(ref) if np.isfinite(ref) else None)


def segments(F: dict) -> list:
    """Index arrays of the chain segments: protein residues of one chain with consecutive numbers."""
    idx = np.flatnonzero(F["protein"])
    out, cur = [], []
    for i in idx:
        if cur and (F["chain"][i] != F["chain"][cur[-1]] or F["num"][i] != F["num"][cur[-1]] + 1):
            out.append(np.asarray(cur))
            cur = []
        cur.append(i)
    if cur:
        out.append(np.asarray(cur))
    return out


def _running_median(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(x) == 0:
        return x.copy()
    h = w // 2
    out = np.empty(len(x))
    for i in range(len(x)):
        seg = x[max(0, i - h):i + h + 1]
        seg = seg[np.isfinite(seg)]
        out[i] = np.median(seg) if len(seg) else np.nan
    return out


def low_mask(F: dict, rule: Rule = None, plddt=None, protect=None) -> np.ndarray:
    """Bool per residue: in a stretch the rule finds (DEFAULT_RULE when None). plddt: per residue (NaN: unknown, never
    in a stretch when the rule asks for pLDDT); protect: bool per residue left out."""
    rule = rule or DEFAULT_RULE
    if rule.feature not in FEATURES:
        raise ValueError(f"trim rule feature {rule.feature!r}: one of {', '.join(FEATURES)}")
    nres = len(F["key"])
    out = np.zeros(nres, bool)
    for seg in segments(F):
        if rule.feature == "both":
            a = F["q_rel"][seg].astype(float)
            b = F["dens_rel"][seg].astype(float)
            sa, sb = _running_median(a, rule.window), _running_median(b, rule.window)
            low = (sa < rule.threshold) & (sb < rule.threshold2)
            own_ok = (a >= rule.threshold) | (b >= rule.threshold2)
        else:
            a = F[rule.feature][seg].astype(float)
            sa = _running_median(a, rule.window)
            low = sa < rule.threshold
            own_ok = a >= rule.threshold
        low &= np.isfinite(sa)
        if rule.ss_guard:
            low &= ~(np.isin(F["ss"][seg], ("H", "S")) & own_ok)
        if rule.plddt_max and rule.plddt_max > 0:
            p = (np.full(len(seg), np.nan) if plddt is None else np.asarray(plddt, float)[seg])
            low &= np.isfinite(p) & (p < rule.plddt_max)
        if protect is not None:
            low &= ~np.asarray(protect, bool)[seg]
        i = 0
        while i < len(seg):                              # runs of at least min_run
            if low[i]:
                j = i
                while j < len(seg) and low[j]:
                    j += 1
                if j - i >= max(1, rule.min_run):
                    out[seg[i:j]] = True
                i = j
            else:
                i += 1
    return out


def stretches(F: dict, removed: np.ndarray) -> list:
    """The stretches of a low_mask: chain, first / last residue number, residues, kind (N-terminal / C-terminal: no
    residue of the chain outside a stretch before / after it, internal: between such residues), mean q_rel / dens_rel."""
    out = []
    removed = np.asarray(removed, bool)
    for ch in dict.fromkeys(F["chain"][F["protein"]]):
        idx = np.flatnonzero(F["protein"] & (F["chain"] == ch))
        kept = idx[~removed[idx]]
        lo, hi = (F["num"][kept].min(), F["num"][kept].max()) if len(kept) else (None, None)
        i = 0
        while i < len(idx):
            if removed[idx[i]]:
                j = i
                while j < len(idx) and removed[idx[j]] and (j == i or F["num"][idx[j]] == F["num"][idx[j - 1]] + 1):
                    j += 1
                sel = idx[i:j]
                a, b = int(F["num"][sel[0]]), int(F["num"][sel[-1]])
                kind = ("N-terminal" if lo is None or b < lo else "C-terminal" if a > hi else "internal")
                out.append(dict(chain=str(ch), first=a, last=b, residues=int(len(sel)), kind=kind,
                                q_rel=_r(np.nanmean(F["q_rel"][sel])), dens_rel=_r(np.nanmean(F["dens_rel"][sel]))))
                i = j
            else:
                i += 1
    return out


def _r(x, k: int = 3):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


# Possible misplacement: a chain of at least CHAIN_MIN protein residues with at least MISPLACED_SHARE of them in
# low-density stretches. Chosen on the study's 12 development entries (grid 0.10 - 0.40; entries with a chain >= 20 %
# of whose C-alphas lay > 5 A from the deposited model: 2 of 3 flagged, 0 of 9 false alarms); held-out 18 entries: 2 of
# the 4 misplaced flagged, 1 of the 14 others (a chain whose predicted termini the map does not show). A part placed
# into the wrong density is not seen by any density measure (the missed entries).
CHAIN_MIN = 50
MISPLACED_SHARE = 0.25

TrimRule, trim_mask, trimmed_runs = Rule, low_mask, stretches     # (the study's names: scripts/residue_trim_*.py)


def summarise(F: dict, low: np.ndarray, plddt=None) -> dict:
    """The report of a low_mask: {stretches (each with residues, mean dens_rel, Q, q_rel and pLDDT when given), chains
    (protein residues, in stretches, share, flagged), summary (counts, share, misplaced chains)}. plddt: per residue."""
    low = np.asarray(low, bool)
    pl = None if plddt is None else np.asarray(plddt, float)
    runs = stretches(F, low)
    for r_ in runs:
        sel = np.flatnonzero(F["protein"] & (F["chain"] == r_["chain"]) & (F["num"] >= r_["first"]) & (F["num"] <= r_["last"]))
        r_["q"] = _r(np.nanmean(F["q"][sel])) if np.isfinite(F["q"][sel]).any() else None
        r_["plddt"] = (_r(np.nanmean(pl[sel]), 1) if pl is not None and np.isfinite(pl[sel]).any() else None)
        r_["helix_strand"] = int(np.isin(F["ss"][sel], ("H", "S")).sum())
    chains = []
    for ch in dict.fromkeys(F["chain"][F["protein"]]):
        s_ = F["protein"] & (F["chain"] == ch)
        n, k = int(s_.sum()), int((low & s_).sum())
        share = k / max(1, n)
        chains.append(dict(chain=str(ch), residues=n, low=k, share=round(share, 4),
                           flagged=bool(n >= CHAIN_MIN and share >= MISPLACED_SHARE)))
    n_prot = int(np.asarray(F["protein"]).sum())
    summ = dict(low_density_residues=int(low.sum()), low_density_stretches=len(runs),
                low_density_share=round(float(low.sum() / max(1, n_prot)), 4),
                low_density_rule=DEFAULT_RULE.label(),
                misplaced_chains=[c["chain"] for c in chains if c["flagged"]])
    return dict(stretches=runs, chains=chains, summary=summ)


def warnings_of(summ: dict) -> list:
    """The report's warnings from summarise()'s summary keys (in a report summary)."""
    w = []
    mc = summ.get("misplaced_chains") or []
    if mc:
        w.append(f"chain(s) {', '.join(mc[:12])}{' ...' if len(mc) > 12 else ''}: {MISPLACED_SHARE:.0%} or more of the residues "
                 "lie in low-density stretches - parts of the model may be outside their density (misplaced, or not in "
                 "this map): check them before refining further")
    if summ.get("low_density_stretches"):
        w.append(f"{summ['low_density_residues']} residues in {summ['low_density_stretches']} low-density stretch(es) "
                 "(backbone density under a fifth of the model's median): listed on the page, nothing removed")
    return w
