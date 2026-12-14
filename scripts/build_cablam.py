# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Build CaBLAM's reference contours (celeris/restraint_data/cablam.npz) from high-resolution crystal structures.

    python scripts/build_cablam.py query   --out WORK            # WORK/entities.txt: the reference set (RCSB search)
    (download WORK/pdb/<id>.cif.gz for every entry of WORK/entries.txt from https://files.rcsb.org/download/)
    python scripts/build_cablam.py measure --out WORK [--procs 12]   # WORK/measures.npz
    python scripts/build_cablam.py grids   --out WORK [--write]      # the grids; --write: into celeris/restraint_data/

The set (Williams et al. 2018 built theirs the same way from the Top8000; their data is not used here): protein
polymer entities of X-ray entries at <= 1.8 A with R-free <= 0.24 and >= 50 residues, one representative per 30 %
sequence-identity cluster (RCSB search API, group_by sequence_identity, best resolution first), one chain of each.
Residues are kept as the paper's training set: every atom used (C-alphas of i-2 .. i+2, O of i-1 and i) present,
without alternate conformers, occupancy 1, B <= 30 A^2.

Density: per space (mu_in, mu_out, nu) / (mu_in, mu_out, theta) and class (general / Gly / Pro), the residues are
spread over a grid (cloud in cell; DIH_STEP for the dihedrals, periodic; THETA_STEP for theta), then smoothed by an
adaptive Gaussian kernel (Abramson: a pilot density with SIGMA, then each residue's width SIGMA (f_pilot /
geometric mean)^-1/2, clipped to 0.5 - 3 x, in LAMBDA_BINS groups each smoothed by FFT). The level of a density is the
share of the class's reference residues with a lower density (stored as quantiles). Helix / strand references: the
same over all classes, for residues in alpha helices (i-1, i, i+1 all in i -> i+4 hydrogen bonds) and in middle beta
strands (bridge partners on two strands); hydrogen bonds by the Kabsch & Sander (1983) electrostatic energy < -0.5
kcal/mol with the amide H placed from the previous carbonyl.

Built 2026-11-07: 11,160 chains, 1,761,872 residues (general 1,546,379, Gly 134,552, Pro 80,941; helix 568,971, middle
strand 169,511); query 2 s, download ~3 min (16 at a time), measure 31 s on 16 processes, grids 5 s. SIGMA / SIGMA_CA
were chosen (from 0.7 - 2.0) against phenix.cablam_validate 1.21.2 on 3J9I, 3J9J, 6CVM and 5VY5 (outliers 2.39 / 2.25
/ 2.46 / 1.47 % vs Phenix 2.39 / 2.25 / 2.41 / 1.84 %; per-residue level Spearman 0.95 - 0.998); wider kernels gave
fewer outliers (SIGMA 2.0: 1.67 % on 3J9I). Held out, 6YWE: 1.07 vs 1.13 % outliers, 5.84 vs 6.10 % disfavoured, C-alpha
0.33 vs 0.37 %, Spearman 0.997. The helix / strand levels are not Phenix's alpha / beta scores (Spearman 0.5 - 0.84).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

QUERY = {"query": {"type": "group", "logical_operator": "and", "nodes": [
    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined",
                                                           "operator": "less_or_equal", "value": 1.8}},
    {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match",
                                                           "value": "X-RAY DIFFRACTION"}},
    {"type": "terminal", "service": "text", "parameters": {"attribute": "refine.ls_R_factor_R_free",
                                                           "operator": "less_or_equal", "value": 0.24}},
    {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_entity_polymer_type",
                                                           "operator": "exact_match", "value": "Protein"}},
    {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_sample_sequence_length",
                                                           "operator": "greater_or_equal", "value": 50}}]},
    "return_type": "polymer_entity",
    "request_options": {"group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30,
                                     "ranking_criteria_type": {"sort_by": "rcsb_entry_info.resolution_combined",
                                                               "direction": "asc"}},
                        "group_by_return_type": "representatives", "paginate": {"start": 0, "rows": 10000},
                        "results_content_type": ["experimental"]}}

B_MAX = 30.0
DIH_STEP = 5.0
THETA_LO, THETA_HI, THETA_STEP = 50.0, 180.0, 2.5
SIGMA = 0.7                 # kernel width in grid steps, (mu_in, mu_out, nu) and the alpha / beta references (3.5 deg)
SIGMA_CA = 0.85             # (mu_in, mu_out, theta): 4.25 deg in mu, 2.1 deg in theta
LAMBDA_BINS = (0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0)
N_QUANT = 2001
FLOOR = -40.0               # log density floor (natural log; relative to a unit-sum density)


# --------------------------------------------------------------------------------------------- the set
def query(out: str):
    import urllib.request
    ids = []
    for start in range(0, 100000, 10000):
        q = json.loads(json.dumps(QUERY))
        q["request_options"]["paginate"]["start"] = start
        req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(q).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as f:
            d = json.load(f)
        got = [r["identifier"] for r in d.get("result_set", [])]
        ids += got
        if len(got) < 10000:
            break
    ids = sorted(set(ids))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "entities.txt"), "w") as f:
        f.write("\n".join(ids) + "\n")
    with open(os.path.join(out, "entries.txt"), "w") as f:
        f.write("\n".join(sorted({i.split("_")[0].lower() for i in ids})) + "\n")
    print(f"{len(ids)} entities; date {time.strftime('%Y-%m-%d')}")


# --------------------------------------------------------------------------------------------- reading
def read_backbone(path: str, entity: str):
    """N, CA, C, O of the first chain (label_asym_id) of the polymer entity (first model), as a modelval.Model with
    its alternate labels. Atom rows split on white space (backbone atom names hold no quotes)."""
    from celeris import modelval as mv
    cols, keep, first, chain = [], [], None, None
    with gzip.open(path, "rt", errors="replace") as f:
        for ln in f:
            if ln.startswith("_atom_site."):
                cols.append(ln.split()[0][len("_atom_site."):])
                continue
            if not ln.startswith(("ATOM", "HETATM")) or not cols:
                if keep and ln.startswith(("#", "loop_", "_")):
                    break
                continue
            r = ln.split()
            if len(r) != len(cols):
                continue
            if first is None:
                ci = {c: k for k, c in enumerate(cols)}
                need = ("label_entity_id", "label_asym_id", "label_atom_id", "label_comp_id", "label_alt_id",
                        "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "auth_seq_id",
                        "pdbx_PDB_ins_code", "pdbx_PDB_model_num", "group_PDB")
                if any(c not in ci for c in need):
                    return None
                first = r[ci["pdbx_PDB_model_num"]]
            if r[ci["pdbx_PDB_model_num"]] != first:
                break
            if r[ci["label_entity_id"]] != entity or r[ci["label_atom_id"]] not in ("N", "CA", "C", "O"):
                continue
            chain = chain or r[ci["label_asym_id"]]
            if r[ci["label_asym_id"]] != chain:
                continue
            keep.append(r)
    if len(keep) < 20:
        return None
    g = lambda k: [r[ci[k]] for r in keep]                                            # noqa: E731
    alt = np.array([("" if a in (".", "?") else a) for a in g("label_alt_id")], dtype="U1")
    ins = ["" if i in (".", "?") else i for i in g("pdbx_PDB_ins_code")]
    xyz = np.array([g("Cartn_x"), g("Cartn_y"), g("Cartn_z")], np.float64).T
    nm = np.array(g("label_atom_id"))
    return mv.Model(xyz=xyz, element=np.array([x[0] for x in nm]), b=np.array(g("B_iso_or_equiv"), np.float32),
                    occ=np.array(g("occupancy"), np.float32), name=nm, resname=np.array(g("label_comp_id")),
                    chain=np.array([chain] * len(keep)),
                    resseq=np.array([a + b for a, b in zip(g("auth_seq_id"), ins)]),
                    het=np.array([x == "HETATM" for x in g("group_PDB")]), altloc=alt)


# --------------------------------------------------------------------------------------------- secondary structure
def hbond_energy(m, rr) -> tuple:
    """Kabsch & Sander (1983) energy E[i, j] of the hydrogen bond O(i) .. H-N(j) (kcal/mol; +inf where not defined)."""
    from celeris.modelgeom import _atoms
    A = _atoms(m, rr, ("N", "CA", "C", "O"))
    X = m.xyz
    n = len(rr["start"])
    have = (A["N"] >= 0) & (A["C"] >= 0) & (A["O"] >= 0) & (A["CA"] >= 0)
    E = np.full((n, n), np.inf)
    if n < 3:
        return E, have
    N, C, O = X[np.maximum(A["N"], 0)], X[np.maximum(A["C"], 0)], X[np.maximum(A["O"], 0)]
    H = N.copy()
    co = C[:-1] - O[:-1]
    H[1:] = N[1:] + co / np.maximum(np.linalg.norm(co, axis=1, keepdims=True), 1e-9)   # 1.0 A from N, from C(i-1)=O
    d = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=-1)                   # noqa: E731
    with np.errstate(divide="ignore"):
        e = 0.084 * 332.0 * (1 / d(O, N) + 1 / d(C, H) - 1 / d(O, H) - 1 / d(C, N))
    ok = have[:, None] & have[None] & (d(O, N) < 5.2)
    ok[:, 0] = False                                    # the first residue has no H
    np.fill_diagonal(ok, False)
    E[ok] = e[ok]
    return E, have


def secondary(m, rr) -> np.ndarray:
    """0 none, 1 alpha helix (i-1, i, i+1 in i -> i+4 bonds), 2 middle beta strand (bridges to two strands)."""
    n = len(rr["start"])
    ss = np.zeros(n, int)
    if n < 6:
        return ss
    E, _ = hbond_energy(m, rr)
    hb = E < -0.5                                       # hb[i, j]: O(i) accepts from N-H(j)
    turn4 = np.zeros(n, bool)
    turn4[:-4] = hb[np.arange(n - 4), np.arange(4, n)]
    part = turn4.copy()
    part[4:] |= turn4[:-4]                              # residue k: O(k) -> N(k+4) or N(k) <- O(k-4)
    helix = np.zeros(n, bool)
    helix[1:-1] = part[:-2] & part[1:-1] & part[2:]
    # bridges (Kabsch & Sander): antiparallel [hb(i,j) & hb(j,i)] or [hb(i-1,j+1) & hb(j-1,i+1)];
    # parallel [hb(i-1,j) & hb(j,i+1)] or [hb(j-1,i) & hb(i,j+1)]
    partners = [set() for _ in range(n)]
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            if abs(i - j) < 3:
                continue
            if (hb[i, j] and hb[j, i]) or (hb[i - 1, j + 1] and hb[j - 1, i + 1]) or \
               (hb[i - 1, j] and hb[j, i + 1]) or (hb[j - 1, i] and hb[i, j + 1]):
                partners[i].add(j)
    for i in range(n):
        p = sorted(partners[i])
        if len(p) >= 2 and p[-1] - p[0] > 4:
            ss[i] = 2
    ss[helix] = 1
    return ss


def _one(args):
    path, entity = args
    from celeris import cablam
    from celeris import modelval as mv
    from celeris.modelgeom import residues
    try:
        m0 = read_backbone(path, entity)
        if m0 is None:
            return None
        alt_res = set()
        a = np.asarray(m0.altloc).astype(str)
        if (a != "").any():
            k = m0.residues()
            alt_res = set(k[a != ""].tolist())
        m = mv.one_conformer(m0)
        rr = residues(m)
        me = cablam.measures(m, rr)
        ok = np.isfinite(me["mu_in"]) & np.isfinite(me["nu"])
        # every used atom: present, no alternates, occupancy 1, B <= B_MAX
        used = np.concatenate([me["ca"], me["o"]], 1)
        okb = (used >= 0).all(1)
        uu = np.maximum(used, 0)
        okb &= (m.b[uu] <= B_MAX).all(1) & (m.occ[uu] >= 0.999).all(1)
        if alt_res:
            key = rr["key"]
            bad = np.array([k in alt_res for k in key])
            span_bad = np.zeros(len(key), bool)
            for s in (-2, -1, 0, 1, 2):
                span_bad |= np.roll(bad, s)
            okb &= ~span_bad
        ss = secondary(m, rr)
        keep = ok & okb
        cls = np.array([cablam.CLASSES.index(c) for c in me["cls"]])
        return dict(mu_in=me["mu_in"][keep], mu_out=me["mu_out"][keep], nu=me["nu"][keep], theta=me["theta"][keep],
                    cls=cls[keep].astype(np.int8), ss=ss[keep].astype(np.int8), n_all=int(ok.sum()))
    except Exception as e:                              # noqa: BLE001
        return dict(error=f"{os.path.basename(path)}: {e}")


def measure(out: str, procs: int):
    from multiprocessing import Pool
    ents = [ln.strip() for ln in open(os.path.join(out, "entities.txt")) if ln.strip()]
    jobs = []
    for e in ents:
        pid, num = e.split("_")
        p = os.path.join(out, "pdb", pid.lower() + ".cif.gz")
        if os.path.exists(p):
            jobs.append((p, num))
    t0 = time.time()
    res, errs, n_all = [], 0, 0
    with Pool(procs) as pool:
        for k, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=8)):
            if r is None:
                continue
            if "error" in r:
                errs += 1
                continue
            res.append(r)
            n_all += r["n_all"]
            if k % 1000 == 0:
                print(f"{k} / {len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    cat = {key: np.concatenate([r[key] for r in res]) for key in ("mu_in", "mu_out", "nu", "theta", "cls", "ss")}
    np.savez_compressed(os.path.join(out, "measures.npz"), **cat, chains=len(res), n_all=n_all)
    print(f"{len(res)} chains, {len(cat['cls'])} residues kept of {n_all} measured, {errs} errors, "
          f"classes {np.bincount(cat['cls'], minlength=3).tolist()}, helix {int((cat['ss'] == 1).sum())}, "
          f"strand {int((cat['ss'] == 2).sum())}")


# --------------------------------------------------------------------------------------------- density
def _cic(x, shape, periodic):
    """Cloud-in-cell weights of points x (k, 3; in grid units) on a grid."""
    h = np.zeros(shape)
    i0 = np.floor(x).astype(int)
    t = x - i0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1]) * (t[:, 2] if c else 1 - t[:, 2])
                idx = [i0[:, 0] + a, i0[:, 1] + b, i0[:, 2] + c]
                for d in range(3):
                    idx[d] = idx[d] % shape[d] if periodic[d] else np.clip(idx[d], 0, shape[d] - 1)
                np.add.at(h, tuple(idx), w)
    return h


def _smooth(h, sigma, periodic):
    """Gaussian smoothing by FFT; a non-periodic axis is zero-padded."""
    pad = [0 if p else int(4 * sigma) + 2 for p in periodic]
    hp = np.pad(h, [(q, q) for q in pad])
    out = hp
    for ax in range(3):
        n = hp.shape[ax]
        k = np.fft.fftfreq(n)
        g = np.exp(-2 * (np.pi * sigma * k) ** 2)
        shape = [1, 1, 1]
        shape[ax] = n
        out = np.real(np.fft.ifft(np.fft.fft(out, axis=ax) * g.reshape(shape), axis=ax))
    sl = tuple(slice(q, q + s) for q, s in zip(pad, h.shape))
    return np.maximum(out[sl], 0)


def density(pts, third_periodic: bool, sigma=SIGMA):
    """Adaptive kernel density of points (k, 3: mu_in, mu_out, third) on the grid; returns (log density grid, the
    grid units of the points, grid geometry)."""
    from celeris.cablam import Grid
    n_dih = int(round(360 / DIH_STEP))
    if third_periodic:
        lo, step, n3 = -180.0, DIH_STEP, n_dih
    else:
        lo, step = THETA_LO, THETA_STEP
        n3 = int(round((THETA_HI - THETA_LO) / THETA_STEP)) + 1
    shape = (n_dih, n_dih, n3)
    per = (True, True, third_periodic)
    x = np.stack([(pts[:, 0] + 180) / DIH_STEP, (pts[:, 1] + 180) / DIH_STEP, (pts[:, 2] - lo) / step], 1)
    if not third_periodic:
        x[:, 2] = np.clip(x[:, 2], 0, n3 - 1 - 1e-6)
    pilot = _smooth(_cic(x, shape, per), sigma, per)
    pilot /= pilot.sum()
    gtmp = Grid(np.log(np.maximum(pilot, 1e-30)), lo, step, third_periodic, np.zeros(2), FLOOR)
    fp = np.exp(gtmp.log_density(pts[:, 0], pts[:, 1], pts[:, 2]))
    lam = np.clip((fp / np.exp(np.mean(np.log(np.maximum(fp, 1e-30))))) ** -0.5, LAMBDA_BINS[0], LAMBDA_BINS[-1])
    grp = np.argmin(np.abs(np.log(lam)[:, None] - np.log(np.array(LAMBDA_BINS))[None]), 1)
    dens = np.zeros(shape)
    for k, lb in enumerate(LAMBDA_BINS):
        s = grp == k
        if s.any():
            dens += _smooth(_cic(x[s], shape, per), sigma * lb, per)
    dens /= dens.sum()
    logd = np.maximum(np.log(np.maximum(dens, 1e-300)), FLOOR)
    g = Grid(logd, lo, step, third_periodic, np.zeros(2), FLOOR)
    at = g.log_density(pts[:, 0], pts[:, 1], pts[:, 2])           # each reference residue's own density
    g.quant = np.quantile(at, np.linspace(0, 1, N_QUANT))
    return g


def build(out: str, write: bool):
    from celeris import cablam
    z = np.load(os.path.join(out, "measures.npz"))
    mu_in, mu_out, nu, th, cls, ss = (z[k] for k in ("mu_in", "mu_out", "nu", "theta", "cls", "ss"))
    gs = {}
    for ci, c in enumerate(cablam.CLASSES):
        s = cls == ci
        gs[("co", c)] = density(np.stack([mu_in[s], mu_out[s], nu[s]], 1), True)
        gs[("ca", c)] = density(np.stack([mu_in[s], mu_out[s], th[s]], 1), False, SIGMA_CA)
        print(c, int(s.sum()))
    for k, name in ((1, "alpha"), (2, "beta")):
        s = ss == k
        gs[(name, "all")] = density(np.stack([mu_in[s], mu_out[s], nu[s]], 1), True)
        print(name, int(s.sum()))
    info = dict(chains=int(z["chains"]), residues=int(len(cls)), classes=np.bincount(cls, minlength=3).tolist(),
                helix=int((ss == 1).sum()), strand=int((ss == 2).sum()), dih_step=DIH_STEP, theta_step=THETA_STEP,
                sigma=SIGMA, sigma_ca=SIGMA_CA, lambda_bins=list(LAMBDA_BINS), b_max=B_MAX)
    path = cablam.DATA if write else os.path.join(out, "cablam.npz")
    cablam.save_grids(path, gs, info)
    if write:
        rd = os.path.dirname(cablam.DATA)
        with open(os.path.join(out, "entities.txt")) as f:
            ents = f.read()
        with gzip.open(os.path.join(rd, "cablam_entities.txt.gz"), "wt") as f:
            f.write(ents)
        sp = os.path.join(rd, "SOURCES.json")
        with open(sp) as f:
            src = json.load(f)
        src["cablam"] = dict(
            url="https://www.rcsb.org (search API v2; coordinates from https://files.rcsb.org/download/<id>.cif.gz)",
            licence="PDB coordinates: CC0 1.0 (wwPDB); the grids are Celeris' own (no MolProbity / Phenix data used)",
            attribution="Built by scripts/build_cablam.py from the PDB entries listed in cablam_entities.txt.gz: X-ray, "
                        "<= 1.8 A, R-free <= 0.24, >= 50 residues, one entity per 30 % sequence-identity cluster; "
                        "definitions of Williams et al. 2018 / Prisant et al. 2020",
            query=QUERY, date=time.strftime("%Y-%m-%d"), command="python scripts/build_cablam.py query|measure|grids",
            **info)
        with open(sp, "w") as f:
            json.dump(src, f, indent=1)
    print(f"wrote {path} ({os.path.getsize(path) / 1e3:.0f} kB)", json.dumps(info))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=("query", "measure", "grids"))
    p.add_argument("--out", required=True)
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.cmd == "query":
        query(a.out)
    elif a.cmd == "measure":
        measure(a.out, a.procs)
    else:
        build(a.out, a.write)


if __name__ == "__main__":
    main()
