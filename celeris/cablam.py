# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CaBLAM (Williams et al. 2018, Protein Sci 27:293; Prisant et al. 2020, Protein Sci 29:315): the backbone's
carbonyl directions judged against its C-alpha trace, for models at low resolution where phi / psi are poorly set.

    c = cablam.validate(model)          # per residue: CaBLAM and C-alpha levels, outliers; summary percentages

Written from the papers' definitions; no MolProbity / Phenix / cctbx code or data is used. The reference contours
(restraint_data/cablam.npz) are Celeris' own, built by scripts/build_cablam.py from the PDB (SOURCES.json "cablam").

Measures, for residue i with residues i-2 .. i+2 present and bonded in one chain (Williams 2018, "CaBLAM"):
    mu_in  = dihedral CA(i-2) CA(i-1) CA(i) CA(i+1)
    mu_out = dihedral CA(i-1) CA(i) CA(i+1) CA(i+2)
    nu     = dihedral O(i-1) X(i-1) X(i) O(i), X(i-1) the point of the line CA(i-1) - CA(i) nearest O(i-1), X(i) the
             point of CA(i) - CA(i+1) nearest O(i): the turn between two consecutive carbonyls about the C-alpha trace
    theta  = the C-alpha virtual angle CA(i-1) CA(i) CA(i+1)
The first and last two residues of a chain (or of a piece between breaks) have no values.

Levels. In the (mu_in, mu_out, nu) space and the (mu_in, mu_out, theta) space, separately for Gly, Pro and the other
residues (residue i's type), a reference density is estimated from high-resolution crystal structures; a residue's
level is the share of the reference residues of its class whose density is lower than its own (so 1 % = only 1 % of
the reference is as unusual). CaBLAM outlier: level < 1 % in (mu_in, mu_out, nu); disfavoured: < 5 %; C-alpha
geometry outlier: < 0.5 % in (mu_in, mu_out, theta) - the papers' cut-offs. Helix and strand levels (the same idea in
(mu_in, mu_out, nu) for residues of alpha helices / middle beta strands in the reference) say what a stretch's C-alpha
trace and carbonyls look like.
"""
from __future__ import annotations

import os

import numpy as np

CLASSES = ("general", "gly", "pro")
OUTLIER = 0.01
DISFAVORED = 0.05
CA_OUTLIER = 0.005
CA_BOND_MAX = 4.5                 # A: consecutive C-alphas farther apart are a chain break (trans 3.8, cis 2.9)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "restraint_data", "cablam.npz")


def residue_class(names) -> np.ndarray:
    """'gly' / 'pro' / 'general' per residue name."""
    n = np.asarray(names).astype(str)
    return np.where(n == "GLY", "gly", np.where(n == "PRO", "pro", "general"))


def _closest_on_line(a, b, p):
    """The point of the line through a and b nearest p (all (k, 3))."""
    d = b - a
    t = ((p - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12)
    return a + t[:, None] * d


def measures(m, rr: dict | None = None) -> dict:
    """mu_in, mu_out, nu, theta (deg, NaN where undefined) per residue of modelgeom.residues(m), the class, and the
    index of each used atom (ca: C-alpha of i-2 .. i+2, o: O of i-1, i; -1 where missing) so callers can filter by B."""
    from .modelgeom import _angle, _atoms, dihedral, residues
    rr = rr if rr is not None else residues(m)
    A = _atoms(m, rr, ("N", "CA", "C", "O"))
    n = len(rr["start"])
    X = np.asarray(m.xyz, np.float64)
    ca, o = A["CA"], A["O"]
    prot = (rr["kind"] == "protein") & (ca >= 0)
    # bonded to the next residue: same chain, both protein, C-alphas within CA_BOND_MAX (C - N < 2 A when both there)
    nxt = np.zeros(n, bool)
    if n > 1:
        same = (rr["chain"][1:] == rr["chain"][:-1]) & prot[1:] & prot[:-1]
        i = np.flatnonzero(same)
        d = np.linalg.norm(X[ca[i]] - X[ca[i + 1]], axis=1)
        ok = d <= CA_BOND_MAX
        cn = (A["C"][i] >= 0) & (A["N"][i + 1] >= 0)
        if cn.any():
            j = i[cn]
            ok[cn] &= np.linalg.norm(X[A["C"][j]] - X[A["N"][j + 1]], axis=1) < 2.0
        nxt[i[ok]] = True
    span = np.zeros(n, bool)                      # i-2 .. i+2 bonded
    if n >= 5:
        span[2:-2] = nxt[:-4] & nxt[1:-3] & nxt[2:-2] & nxt[3:-1]
    idx = np.flatnonzero(span)
    out = dict(mu_in=np.full(n, np.nan), mu_out=np.full(n, np.nan), nu=np.full(n, np.nan), theta=np.full(n, np.nan),
               cls=residue_class(rr["name"]), ca=np.full((n, 5), -1, int), o=np.full((n, 2), -1, int))
    if len(idx) == 0:
        return out
    c = [X[ca[idx + k]] for k in (-2, -1, 0, 1, 2)]
    out["mu_in"][idx] = dihedral(c[0], c[1], c[2], c[3])
    out["mu_out"][idx] = dihedral(c[1], c[2], c[3], c[4])
    out["theta"][idx] = _angle(c[1], c[2], c[3])
    out["ca"][idx] = np.stack([ca[idx + k] for k in (-2, -1, 0, 1, 2)], 1)
    oo = np.stack([o[idx - 1], o[idx]], 1)
    out["o"][idx] = oo
    h = (oo >= 0).all(1)
    if h.any():
        j = idx[h]
        o1, o2 = X[o[j - 1]], X[o[j]]
        x1 = _closest_on_line(X[ca[j - 1]], X[ca[j]], o1)
        x2 = _closest_on_line(X[ca[j]], X[ca[j + 1]], o2)
        out["nu"][j] = dihedral(o1, x1, x2, o2)
    return out


# --------------------------------------------------------------------------------------------- reference grids
class Grid:
    """A log-density on a regular grid over (mu_in, mu_out, third) - mu periodic in [-180, 180), the third axis
    periodic (nu) or not (theta) - and the reference's density quantiles that turn a density into a level."""

    def __init__(self, logd: np.ndarray, lo: float, step: float, periodic3: bool, quant: np.ndarray, floor: float):
        self.logd, self.lo, self.step, self.periodic3 = logd.astype(np.float32), float(lo), float(step), periodic3
        self.quant, self.floor = np.asarray(quant, np.float64), float(floor)

    def log_density(self, mu_in, mu_out, third) -> np.ndarray:
        """Trilinear interpolation of the log density (periodic in mu_in, mu_out and nu)."""
        g = self.logd
        n0, n1, n2 = g.shape
        x = np.stack([(np.asarray(mu_in, np.float64) + 180.0) / (360.0 / n0),
                      (np.asarray(mu_out, np.float64) + 180.0) / (360.0 / n1),
                      (np.asarray(third, np.float64) - self.lo) / self.step], -1)
        ok = np.isfinite(x).all(-1)
        out = np.full(x.shape[:-1], np.nan)
        x = x[ok]
        if not self.periodic3:
            x[:, 2] = np.clip(x[:, 2], 0, n2 - 1 - 1e-9)
        i0 = np.floor(x).astype(int)
        t = x - i0
        val = np.zeros(len(x))
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    w = (t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1]) * (t[:, 2] if c else 1 - t[:, 2])
                    k2 = (i0[:, 2] + c) % n2 if self.periodic3 else np.minimum(i0[:, 2] + c, n2 - 1)
                    val += w * g[(i0[:, 0] + a) % n0, (i0[:, 1] + b) % n1, k2]
        out[ok] = val
        return out

    def level(self, mu_in, mu_out, third) -> np.ndarray:
        """The share of the reference with a lower density (0 .. 1; NaN where a value is missing)."""
        ld = self.log_density(mu_in, mu_out, third)
        q = self.quant                                   # log densities at levels 0, 1/(k-1), .. 1 (ascending)
        lev = np.interp(ld, q, np.linspace(0.0, 1.0, len(q)), left=0.0, right=1.0)
        return np.where(np.isfinite(ld), lev, np.nan)


_GRIDS: dict | None = None


def grids(path: str = DATA) -> dict:
    """{(space, class): Grid}, space "co" (mu_in, mu_out, nu), "ca" (mu_in, mu_out, theta), "alpha" / "beta"
    (mu_in, mu_out, nu, all classes together: class "all")."""
    global _GRIDS
    if _GRIDS is not None and path == DATA:
        return _GRIDS
    z = np.load(path)
    out = {}
    for key in z.files:
        if not key.endswith("__q8"):
            continue
        name = key[:-4]
        space, cls = name.split("__")
        meta = z[name + "__meta"]                       # lo, step, periodic3, floor, scale
        lo, step, per, floor, scale = (float(x) for x in meta)
        logd = floor + z[key].astype(np.float32) * scale
        out[(space, cls)] = Grid(logd, lo, step, bool(per), z[name + "__quant"], floor)
    if path == DATA:
        _GRIDS = out
    return out


def save_grids(path: str, gs: dict, info: dict | None = None):
    """Write {(space, class): Grid} as 8-bit log densities (scaled between the floor and the maximum) + quantiles."""
    arrays = {}
    for (space, cls), g in gs.items():
        name = f"{space}__{cls}"
        top = float(g.logd.max())
        scale = max(top - g.floor, 1e-6) / 255.0
        q8 = np.clip(np.round((g.logd - g.floor) / scale), 0, 255).astype(np.uint8)
        arrays[name + "__q8"] = q8
        arrays[name + "__meta"] = np.array([g.lo, g.step, float(g.periodic3), g.floor, scale])
        arrays[name + "__quant"] = g.quant.astype(np.float32)
    if info:
        import json
        arrays["info"] = np.frombuffer(json.dumps(info).encode(), np.uint8)
    np.savez_compressed(path, **arrays)


# --------------------------------------------------------------------------------------------- validation
def validate(m, rr: dict | None = None, path: str = DATA) -> dict:
    """Per residue (of modelgeom.residues): mu_in, mu_out, nu, theta, cablam (level in (mu_in, mu_out, nu)),
    ca_level (in (mu_in, mu_out, theta)), alpha / beta (levels in the helix / strand references), flag ("outlier",
    "disfavored", "ca_outlier", "" or None where not measured); summary: residues measured, percentages."""
    from .modelgeom import residues
    rr = rr if rr is not None else residues(m)
    me = measures(m, rr)
    G = grids(path)
    n = len(rr["start"])
    cab, cal, al, be = (np.full(n, np.nan) for _ in range(4))
    for c in CLASSES:
        sel = me["cls"] == c
        if not sel.any():
            continue
        cab[sel] = G[("co", c)].level(me["mu_in"][sel], me["mu_out"][sel], me["nu"][sel])
        cal[sel] = G[("ca", c)].level(me["mu_in"][sel], me["mu_out"][sel], me["theta"][sel])
    if ("alpha", "all") in G:
        al = G[("alpha", "all")].level(me["mu_in"], me["mu_out"], me["nu"])
        be = G[("beta", "all")].level(me["mu_in"], me["mu_out"], me["nu"])
    flag = np.array([None] * n, dtype=object)
    meas = np.isfinite(cal)
    flag[meas] = ""
    flag[np.isfinite(cab) & (cab < DISFAVORED)] = "disfavored"
    flag[np.isfinite(cab) & (cab < OUTLIER)] = "outlier"
    flag[meas & (cal < CA_OUTLIER)] = "ca_outlier"
    nco, nca = int(np.isfinite(cab).sum()), int(meas.sum())
    pc = (lambda k, d: round(100.0 * k / d, 2) if d else None)
    summ = dict(cablam_residues=nca, cablam_outliers=int((np.isfinite(cab) & (cab < OUTLIER)).sum()),
                cablam_ca_outliers=int((meas & (cal < CA_OUTLIER)).sum()),
                cablam_outliers_pct=pc(int((np.isfinite(cab) & (cab < OUTLIER)).sum()), nco),
                cablam_disfavored_pct=pc(int((np.isfinite(cab) & (cab < DISFAVORED)).sum()), nco),
                cablam_ca_outliers_pct=pc(int((meas & (cal < CA_OUTLIER)).sum()), nca))
    return dict(mu_in=me["mu_in"], mu_out=me["mu_out"], nu=me["nu"], theta=me["theta"], cls=me["cls"], cablam=cab,
                ca_level=cal, alpha=al, beta=be, flag=flag, summary=summ)


def for_report(m, rr: dict, log=print) -> dict:
    """ModelValidate's entry (never fails a report): summary keys, per_residue (the CaBLAM level, 0 - 1, NaN where not
    measured), and for report.json the cut-offs and the flagged residues with their levels."""
    n = len(rr["start"])
    try:
        c = validate(m, rr)
    except Exception as ex:                             # noqa: BLE001
        log(f"[modelval] CaBLAM failed: {ex}")
        return dict(summary=dict(cablam_residues=0), per_residue=np.full(n, np.nan), per_residue_ca=np.full(n, np.nan),
                    error=str(ex))
    s = c["summary"]
    flagged = [dict(residue=str(rr["key"][i]), flag=str(c["flag"][i]), cablam=_r(c["cablam"][i]),
                    ca=_r(c["ca_level"][i])) for i in np.flatnonzero([bool(f) for f in c["flag"]])]
    if s["cablam_residues"]:
        log(f"[modelval] CaBLAM {s['cablam_outliers_pct']} % outliers, {s['cablam_disfavored_pct']} % disfavoured, "
            f"C-alpha geometry outliers {s['cablam_ca_outliers_pct']} % of {s['cablam_residues']} residues")
    return dict(summary=s, per_residue=c["cablam"], per_residue_ca=c["ca_level"], cutoffs=dict(outlier=OUTLIER, disfavored=DISFAVORED,
                ca_outlier=CA_OUTLIER), flagged=flagged)


def _r(x, k=4):
    return None if not np.isfinite(x) else round(float(x), k)
