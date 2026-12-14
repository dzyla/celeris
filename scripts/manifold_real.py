# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Manifold3D on the public heterogeneity benchmarks (EMPIAR-10076, -10180) through a Celeris project, scored against
the published labels and cryoDRGN's published latent coordinates.

    setup10076 ROOT --data DIR      ImportParticles of cryoDRGN's 10076 particle set (cryoSPARC J33 poses + CTF, the
                                    published filter of 87,327), images read in place from the EMPIAR stack
    setup10180 ROOT --data DIR      ImportParticles of the 10180 RELION consensus (Example/consensus_data.star), images
                                    read in place, optionally cryoDRGN's filtered subset
    run ROOT --type T k=v ...       a job (Manifold3D, Modes3D, ...) on the import, inline, with settings k=v
    score ROOT JOB --labels ...     latent points of JOB (and cryoDRGN's z) vs published labels: held-out k-NN accuracy,
                                    mixture clusters' ARI / NMI, cluster agreement with cryoDRGN
    scorez ROOT JOB --star S ...    (no labels: 10180) agreement of JOB's latent points with cryoDRGN's z of the same
                                    particles (matched by image name): k-NN R^2 of each one's principal components from
                                    the other (held out), canonical correlations

The pickles of the cryoDRGN deposit are read with a restricted unpickler (numpy arrays only, nothing executed).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
            ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}


class _Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            import importlib
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def load_pkl(path):
    """numpy arrays (or tuples of them) from a pickle, refusing anything else."""
    with open(path, "rb") as f:
        return _Safe(f).load()


# ------------------------------------------------------------------------------------------------------ setup
def setup10076(root: str, data: str, filtered: bool = True):
    """cryoSPARC J33 particles (.cs) with their blob paths pointing at the EMPIAR stack (a folder laid out as cryoSPARC's:
    J3/imported/L17Combine_weight_local.mrc -> the download), restricted to cryoDRGN's filter; imported in place."""
    import celeris as cel
    cs_root = os.path.join(root, "cs_root")
    os.makedirs(os.path.join(cs_root, "J3", "imported"), exist_ok=True)
    os.makedirs(os.path.join(cs_root, "J33"), exist_ok=True)
    link = os.path.join(cs_root, "J3", "imported", "L17Combine_weight_local.mrc")
    if not os.path.lexists(link):
        os.symlink(os.path.join(data, "L17Combine_weight_local.mrc"), link)
    cs = np.load(os.path.join(data, "cryodrgn_inputs", "cryosparc_P4_J33_004_particles.cs"))
    name = "particles_all.cs"
    if filtered:
        ind = np.asarray(load_pkl(os.path.join(data, "cryodrgn_inputs", "filtered.ind.pkl")))
        cs = cs[np.sort(ind)]
        name = f"particles_filtered{len(cs)}.cs"
    out = os.path.join(cs_root, "J33", name)
    with open(out, "wb") as f:
        np.save(f, cs)
    prj = cel.open(root, create=True)
    r = prj.import_particles(path=out, project_dir=cs_root, particle_a=280.0, inline=True)
    print("import:", r.id, r.status, json.dumps(r.summary, default=str)[:600])
    return r


def setup10180(root: str, data: str, filtered: bool = True):
    """RELION 3.0 consensus star (rlnOriginX/Y px, rlnMagnification / rlnDetectorPixelSize): imported in place; with
    cryoDRGN's filter (its indices into the star's rows) a star of those rows only."""
    import celeris as cel
    from celeris import star
    src = os.path.join(data, "Example", "consensus_data.star")
    path = src
    if filtered:
        blocks = star.read_star(src)
        key = next(iter(blocks))
        df = blocks[key]
        ind = np.sort(np.asarray(load_pkl(os.path.join(data, "cryodrgn_inputs", "filtered.ind.pkl"))))
        df = df.iloc[ind].reset_index(drop=True)
        path = os.path.join(root, f"consensus_filtered{len(df)}.star")
        os.makedirs(root, exist_ok=True)
        star.write_star(path, {key: df})
    prj = cel.open(root, create=True)
    r = prj.import_particles(path=path, project_dir=data, particle_a=400.0, inline=True)
    print("import:", r.id, r.status, json.dumps(r.summary, default=str)[:600])
    return r


def run(root: str, job_type: str, settings: dict, label: str = ""):
    import celeris as cel
    prj = cel.open(root)
    imp = prj.latest("ImportParticles")
    ext = prj.latest("Extract")
    t0 = time.time()
    kw = dict(label=label) if label else {}
    r = prj.run(job_type, particles=ext, poses=imp, inline=True, **kw, **settings)
    print(f"{job_type} {r.id} {r.status} in {time.time() - t0:.0f}s:", json.dumps(
        {k: v for k, v in r.summary.items() if k not in ("history", "class_table", "validation")}, default=str)[:1500])
    return r


# ------------------------------------------------------------------------------------------------------ scores
def _knn_acc(Z, y, k=20, seed=0):
    import torch
    rng = np.random.default_rng(seed)
    n = len(y)
    p = rng.permutation(n)
    a, b = p[: n // 2], p[n // 2:]
    Za, Zb = torch.as_tensor(Z[a]).float(), torch.as_tensor(Z[b]).float()
    sd = Za.std(0).clamp_min(1e-9)
    hits = 0
    ya = y[a]
    off = int(y.min())
    for i in range(0, len(b), 4096):
        nn_ = torch.cdist(Zb[i:i + 4096] / sd, Za / sd).topk(k, largest=False).indices.numpy()
        lab = ya[nn_] - off
        pred = np.array([np.bincount(r_).argmax() for r_ in lab]) + off
        hits += int((pred == y[b][i:i + 4096]).sum())
    return hits / len(b)


def _ari(a, b):
    from scipy.special import comb
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    ct = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(ct, (a, b), 1)
    s = comb(ct, 2).sum()
    sa, sb = comb(ct.sum(1), 2).sum(), comb(ct.sum(0), 2).sum()
    e = sa * sb / comb(len(a), 2)
    return float((s - e) / (0.5 * (sa + sb) - e))


def _nmi(a, b):
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    ct = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(ct, (a, b), 1)
    p = ct / ct.sum()
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / (pa[:, None] * pb[None, :])[nz])).sum()
    ha, hb = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(), -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(2 * mi / (ha + hb))


def scores(Z, labels: dict, n_clusters: dict, seed=0) -> dict:
    """Held-out k-NN accuracy of each label set from Z, and a Gaussian mixture of n clusters on Z vs the labels."""
    from celeris.modes import gmm
    out = {}
    for name, y in labels.items():
        ok = y >= 0
        out[f"knn_acc_{name}"] = round(_knn_acc(Z[ok], y[ok].astype(int)), 4)
        g = gmm(Z, n_clusters[name], seed=seed, n_init=3)["labels"]
        out[f"ari_{name}"] = round(_ari(g[ok], y[ok]), 4)
        out[f"nmi_{name}"] = round(_nmi(g[ok], y[ok]), 4)
    return out


def score(root: str, job: str, labels_major: str, labels_minor: str, drgn_z: str, filtered: str, data_order: str = "slice"):
    """Our latent points (and cryoDRGN's z of the same particles) against the published 10076 labels."""
    import celeris as cel
    prj = cel.open(root)
    r = prj.job(job)
    t = r.particles()
    zc = sorted([c for c in t.columns if c.startswith("z_") and c[2:].isdigit()], key=lambda c: int(c[2:])) or \
        sorted([c for c in t.columns if c.startswith("mode_") and c[5:].isdigit()], key=lambda c: int(c[5:]))
    Z = t[zc].to_numpy(np.float64)
    orig = np.array([int(str(s).split("@")[0]) - 1 for s in t["image"]])       # 1-based slice -> particle index
    ind = np.asarray(load_pkl(filtered))
    major = np.asarray(load_pkl(labels_major)).astype(int)
    minor = np.asarray(load_pkl(labels_minor)).astype(int)
    labs = dict(major=major[orig], minor=minor[orig])
    ncl = dict(major=int(len(np.unique(labs["major"][labs["major"] >= 0]))),
               minor=int(len(np.unique(labs["minor"][labs["minor"] >= 0]))))
    out = dict(job=r.name, particles=len(Z), latent=len(zc), ours=scores(Z, labs, ncl))
    zd = np.asarray(load_pkl(drgn_z))
    pos = {int(v): i for i, v in enumerate(ind)}
    have = np.array([pos.get(int(o), -1) for o in orig])
    m = have >= 0
    if m.any():
        Zd = zd[have[m]]
        out["cryodrgn_same_particles"] = int(m.sum())
        out["cryodrgn"] = scores(Zd, {k: v[m] for k, v in labs.items()}, ncl)
        out["ours_on_those"] = scores(Z[m], {k: v[m] for k, v in labs.items()}, ncl)
        from celeris.modes import gmm
        for name, k in ncl.items():
            g1 = gmm(Z[m], k, seed=0, n_init=3)["labels"]
            g2 = gmm(Zd, k, seed=0, n_init=3)["labels"]
            out[f"clusters_vs_cryodrgn_ari_{name}"] = round(_ari(g1, g2), 4)
    out["label_counts"] = {k: dict(zip(*[x.tolist() for x in np.unique(v, return_counts=True)])) for k, v in labs.items()}
    print(json.dumps(out, indent=1))
    return out


def _pcs(Z, k):
    Z = np.asarray(Z, np.float64)
    Z = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    return U[:, :k] * S[:k]


def _knn_r2(Z, y, k=20, seed=0):
    import torch
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(y))
    a, b = p[: len(p) // 2], p[len(p) // 2:]
    Za, Zb = torch.as_tensor(Z[a]).float(), torch.as_tensor(Z[b]).float()
    sd = Za.std(0).clamp_min(1e-9)
    pred = np.zeros(len(b))
    for i in range(0, len(b), 4096):
        nn_ = torch.cdist(Zb[i:i + 4096] / sd, Za / sd).topk(k, largest=False).indices.numpy()
        pred[i:i + 4096] = y[a][nn_].mean(1)
    return float(1 - ((pred - y[b]) ** 2).sum() / ((y[b] - y[b].mean()) ** 2).sum())


def _cca(X, Y, k=3):
    X = np.asarray(X, np.float64) - np.mean(X, 0)
    Y = np.asarray(Y, np.float64) - np.mean(Y, 0)
    qx, _ = np.linalg.qr(X)
    qy, _ = np.linalg.qr(Y)
    return [round(float(v), 4) for v in np.linalg.svd(qx.T @ qy, compute_uv=False)[:k]]


def _key(name: str) -> str:
    sl, path = str(name).split("@", 1)
    return f"{int(sl)}@{os.path.basename(path)}"


def scorez(root: str, job: str, star_path: str, drgn_z: str, filtered: str) -> dict:
    """Our latent points vs cryoDRGN's z of the same particles (rows of the original star by image name)."""
    import celeris as cel
    from celeris import star
    prj = cel.open(root)
    r = prj.job(job)
    t = r.particles()
    zc = sorted([c for c in t.columns if c.startswith("z_") and c[2:].isdigit()], key=lambda c: int(c[2:])) or \
        sorted([c for c in t.columns if c.startswith("mode_") and c[5:].isdigit()], key=lambda c: int(c[5:]))
    Z = t[zc].to_numpy(np.float64)
    blocks = star.read_star(star_path)
    df = blocks[next(iter(blocks))]
    row = {_key(v): i for i, v in enumerate(df["rlnImageName"])}
    orig = np.array([row.get(_key(v), -1) for v in t["image"]])
    ind = np.asarray(load_pkl(filtered))
    pos = {int(v): i for i, v in enumerate(ind)}
    have = np.array([pos.get(int(o), -1) if o >= 0 else -1 for o in orig])
    m = have >= 0
    zd = np.asarray(load_pkl(drgn_z))[have[m]]
    Zm = Z[m]
    pd_, po = _pcs(zd, 3), _pcs(Zm, 3)
    out = dict(job=r.name, particles=len(Z), matched=int(m.sum()), latent=len(zc),
               cryodrgn_pcs_from_ours_r2=[round(_knn_r2(Zm, pd_[:, k]), 4) for k in range(3)],
               our_pcs_from_cryodrgn_r2=[round(_knn_r2(zd, po[:, k]), 4) for k in range(3)],
               canonical_correlations=_cca(Zm, zd, 5))
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup10076", "setup10180", "run", "score", "scorez"])
    ap.add_argument("--star", default="")
    ap.add_argument("root")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--data", default="")
    ap.add_argument("--all", action="store_true", help="setup: every particle, not cryoDRGN's filter")
    ap.add_argument("--type", default="Manifold3D")
    ap.add_argument("--label", default="")
    ap.add_argument("--labels-major", default="")
    ap.add_argument("--labels-minor", default="")
    ap.add_argument("--drgn-z", default="")
    ap.add_argument("--filtered", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "setup10076":
        setup10076(a.root, a.data, not a.all)
    elif a.cmd == "setup10180":
        setup10180(a.root, a.data, not a.all)
    elif a.cmd == "run":
        st = {}
        for kv in a.rest:
            k, v = kv.split("=", 1)
            try:
                st[k] = json.loads(v)
            except ValueError:
                st[k] = v
        run(a.root, a.type, st, a.label)
    elif a.cmd == "scorez":
        o = scorez(a.root, a.rest[0], a.star, a.drgn_z, a.filtered)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(o, f, indent=1)
    else:
        o = score(a.root, a.rest[0], a.labels_major, a.labels_minor, a.drgn_z, a.filtered)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(o, f, indent=1)


if __name__ == "__main__":
    main()
