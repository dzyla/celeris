# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training data: EMDB map / PDB model pairs, split, downloaded and preprocessed.

    python fetch.py list  OUT                 # EMDB search -> OUT/entries.csv (single particle, 2-4.5 A, a fitted model)
    python fetch.py split OUT [--train 650]   # 30 % sequence clusters -> OUT/split.json (train / val / test)
    python fetch.py get   OUT [--split all]   # maps + models downloaded, preprocessed to OUT/prep/EMD-XXXX.npz
    python fetch.py aux   OUT [--split train] # sidecars OUT/prep/EMD-XXXX.aux.npz: C-alpha B-factors and crops of the
                                              # full map outside the prep box (whole-box negatives; aux_one)
    python fetch.py extend OUT [--cap 3]      # split.json "train_ext": more training entries (second stage of
                                              # structor-w2; manifest/split_ext.json holds that list)
    python fetch.py list OUT --res_lo 4.4 --res_hi 8.0 --quality    # the low-resolution search (entries.csv with the
                                              # EMDB validation fields: map-model FSC, Q-score, CCC, refinement protocol)
    python fetch.py check OUT [--split train]  # OUT/check.json: model-map correlation of each prepared entry (the
                                              # low-resolution filter keeps cc >= 0.5)
    python fetch.py lowres OUT --shipped manifest/split_ext.json     # low-resolution split (4.5-8.0 A): split.json
                                              # train / val / test, disjoint from the shipped lists' clusters
                                              # (manifest/lowres/ holds the lists)

The EMDB search and the RCSB cluster file change as entries are released, so `list` + `split` run today give another
split; manifest/split.json holds the one the released weights were trained and tested on (copy it to OUT/split.json
instead of running `list` and `split`).

Splits by release date: train before 2024-01-01, val in 2024, test from 2025-06-01 (after ModelAngelo 1.0's
release). Test entries share no RCSB 30 % sequence cluster with any training entry chosen (new to the training set);
training entries are chosen spread over five resolution bins, at most one entry per cluster set.

Preprocessing: the map read with its axis order, resampled by Fourier crop / pad to ~1 A voxels, normalised by the
full map's median and 99.99th percentile ((x - med) / (p99.99 - med), predict.normalise's rule; vol_q = 99.99 records
it - files without vol_q were stored as (x - med) / (p99.5 - med) and data.load_entry rescales them), cropped to the
model's box + MARGIN A, stored as float16 (z, y, x). The model's frame offset is checked against the map (origin record, nstart, 0: the one putting
C-alphas in the strongest density). Atoms in voxel index space (z, y, x) of the stored crop:
  ca (N, 3), n, c (N, 3) (NaN where the residue has no N / C; files without ca_all left such residues out),
  aa (N,) 0-19 / 20 other, nxt / prv (N,) index of the bonded neighbour or -1,
  p (M, 3) nucleic acid P, c4 (M, 3) C4', heavy (K, 3) all heavy atoms (for the unmodelled-density mask).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import io
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

AA = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
AA_INDEX = {a: i for i, a in enumerate(AA)}
MSE = {"MSE": "MET"}
NUC = {"A", "C", "G", "U", "DA", "DC", "DG", "DT"}
MARGIN = 10.0          # A around the model kept
SPACING = 1.0          # target voxel size (A)
MAX_KB = 250_000       # map size limit (~400^3 float32)
UA = {"User-Agent": "celeris-training/1.0"}
API = "https://www.ebi.ac.uk/emdb/api/search/"
PCTS = (50, 90, 95, 99, 99.5, 99.9, 99.95, 99.99)   # of the full resampled map (raw values), stored for renormalising
NORM_Q = 99.99         # = data.NORM_Q (the network's normalisation; the stored vol is in its units, vol_q)
BINS = [(2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 4.5)]
LOW_BINS = [(4.5, 5.5), (5.5, 6.5), (6.5, 8.0)]       # `lowres`: (lo, hi]; the shipped lists end at 4.5 inclusive
QUALITY_FIELDS = ("average_qscore_value,map_model_resolution_fsc_0143_value,map_model_resolution_fsc_05_value,"
                  "average_ccc_value,overall_atom_inclusion_value,modelling_refinement_protocol,modelling_software,"
                  "model_to_map_value")


def _get(url, tries=4, timeout=120):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:                     # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


def cmd_list(out, res_lo=2.0, res_hi=4.5, quality=False):
    os.makedirs(out, exist_ok=True)
    rows = []
    fl = "emdb_id,resolution,fitted_pdbs,release_date,map_size_kb" + ("," + QUALITY_FIELDS if quality else "")
    for y in range(2014, 2027):
        q = ('structure_determination_method:"singleParticle" AND '
             f'resolution:[{res_lo} TO {res_hi}] AND fitted_pdbs:[* TO *] '
             f'AND release_date:[{y}-01-01T00:00:00Z TO {y}-12-31T23:59:59Z]')
        url = API + urllib.parse.quote(q) + "?" + urllib.parse.urlencode(dict(rows=100000, fl=fl, wt="csv"))
        txt = _get(url, timeout=600).decode()
        r = list(csv.DictReader(io.StringIO(txt)))
        print(y, len(r), flush=True)
        rows += r
    with open(os.path.join(out, "entries.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("entries", len(rows))


def _clusters(out):
    path = os.path.join(out, "clusters-by-entity-30.txt")
    if not os.path.exists(path):
        open(path, "wb").write(_get("https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-30.txt",
                                    timeout=600))
    of = {}
    for k, line in enumerate(open(path)):
        for ent in line.split():
            of.setdefault(ent.split("_")[0].lower(), set()).add(k)
    return of


def cmd_split(out, n_train=650, n_val=25, n_test=40, seed=0):
    rows = list(csv.DictReader(open(os.path.join(out, "entries.csv"))))
    cl = _clusters(out)
    ok = []
    for r in rows:
        pdbs = [p for p in r["fitted_pdbs"].replace(";", ",").split(",") if p.strip()]
        try:
            kb = float(r["map_size_kb"] or 1e12)
            res = float(r["resolution"])
        except ValueError:
            continue
        if len(pdbs) != 1 or kb > MAX_KB or not 2.0 <= res <= 4.5:
            continue
        pdb = pdbs[0].strip().lower()
        if pdb not in cl:                          # no protein entity clustered (nucleic acid only, or not in RCSB)
            continue
        ok.append(dict(emdb=r["emdb_id"], pdb=pdb, res=res, date=r["release_date"][:10], kb=kb, cl=cl[pdb]))
    rng = random.Random(seed)
    rng.shuffle(ok)
    train_pool = [e for e in ok if e["date"] < "2024-01-01"]
    val_pool = [e for e in ok if "2024-01-01" <= e["date"] < "2025-01-01"]
    test_pool = [e for e in ok if e["date"] >= "2025-06-01"]

    def pick(pool, n, banned, per_bin):
        got, used = [], set(banned)
        for lo, hi in BINS:
            k = 0
            for e in pool:
                if k >= per_bin:
                    break
                if lo <= e["res"] < hi or (hi == 4.5 and e["res"] == 4.5):
                    if e["cl"] & used:
                        continue
                    got.append(e)
                    used |= e["cl"]
                    k += 1
        return got[:n], used

    train, used = pick(train_pool, n_train, set(), n_train // len(BINS))
    test, used_t = pick(test_pool, n_test, used, n_test // len(BINS))
    val, _ = pick(val_pool, n_val, used_t, n_val // len(BINS))        # (disjoint from train AND test: val chooses
    # the checkpoint and the threshold; picked from the earlier exclusions alone, val and test shared a cluster)
    js = {k: [{x: e[x] for x in ("emdb", "pdb", "res", "date", "kb")} for e in v]
          for k, v in (("train", train), ("val", val), ("test", test))}
    json.dump(js, open(os.path.join(out, "split.json"), "w"), indent=1)
    print({k: len(v) for k, v in js.items()}, "pool", len(train_pool), len(val_pool), len(test_pool))


def cmd_extend(out, cap=3, seed=0):
    """More training entries as split.json "train_ext", train / val / test unchanged: released before 2024 (as train),
    sharing no 30 % sequence cluster with val or test (the only leak that matters), not already in train, and at most
    `cap` entries per cluster counting train's (within-train redundancy is allowed up to it). Ordered by resolution
    bin, round robin, so a prefix keeps the bins balanced."""
    sp = json.load(open(os.path.join(out, "split.json")))
    cl = _clusters(out)
    held = set()
    for e in sp["val"] + sp["test"]:
        held |= cl.get(e["pdb"], set())
    per = {}
    for e in sp["train"]:
        for c in cl.get(e["pdb"], set()):
            per[c] = per.get(c, 0) + 1
    have = {e["emdb"] for e in sp["train"]}
    rows = list(csv.DictReader(open(os.path.join(out, "entries.csv"))))
    random.Random(seed).shuffle(rows)
    bins = {b: [] for b in BINS}
    for r in rows:
        pdbs = [p for p in r["fitted_pdbs"].replace(";", ",").split(",") if p.strip()]
        try:
            kb, res = float(r["map_size_kb"] or 1e12), float(r["resolution"])
        except ValueError:
            continue
        if (r["emdb_id"] in have or len(pdbs) != 1 or kb > MAX_KB or not 2.0 <= res <= 4.5
                or r["release_date"][:10] >= "2024-01-01"):
            continue
        pdb = pdbs[0].strip().lower()
        c = cl.get(pdb)
        if not c or c & held or any(per.get(x, 0) >= cap for x in c):
            continue
        for x in c:
            per[x] = per.get(x, 0) + 1
        b = next((b for b in BINS if b[0] <= res < b[1]), BINS[-1])
        bins[b].append(dict(emdb=r["emdb_id"], pdb=pdb, res=res, date=r["release_date"][:10], kb=kb))
    ext = []
    while any(bins.values()):
        for b in BINS:
            if bins[b]:
                ext.append(bins[b].pop(0))
    sp["train_ext"] = ext
    json.dump(sp, open(os.path.join(out, "split.json"), "w"), indent=1)
    print("train_ext", len(ext), {f"{b[0]}-{b[1]}": sum(1 for e in ext if b[0] <= e["res"] < b[1]) for b in BINS})


def _num(x):
    try:
        return float(x)
    except ValueError:
        return x[:60]


def _lowres_pool(out, shipped, cl):
    """Entries of OUT/entries.csv that pass the rule (one fitted PDB entry, map <= MAX_KB, a clustered protein entity)
    in LOW_BINS and are not in a shipped list, with the quality fields kept."""
    sh = json.load(open(shipped))
    have = {e["emdb"] for k in sh for e in sh[k]}
    pool = []
    for r in csv.DictReader(open(os.path.join(out, "entries.csv"))):
        pdbs = [p for p in r["fitted_pdbs"].replace(";", ",").split(",") if p.strip()]
        try:
            kb, res = float(r["map_size_kb"] or 1e12), float(r["resolution"])
        except ValueError:
            continue
        b = next((b for b in LOW_BINS if b[0] < res <= b[1]), None)
        if b is None or r["emdb_id"] in have or len(pdbs) != 1 or kb > MAX_KB:
            continue
        pdb = pdbs[0].strip().lower()
        if pdb not in cl:
            continue
        e = dict(emdb=r["emdb_id"], pdb=pdb, res=res, date=r["release_date"][:10], kb=kb)
        for k in QUALITY_FIELDS.split(","):
            if r.get(k):
                e[k.replace("_value", "")] = _num(r[k])
        pool.append(dict(e, cl=cl[pdb]))
    return sh, pool


def cmd_lowres(out, shipped, n_test=24, n_val=12, cap=3, seed=0, min_q=None, min_fsc=None, min_incl=None):
    """Low-resolution split (maps 4.5 < res <= 8.0 A, bins LOW_BINS) as split.json train / val / test (with the quality
    fields), same rule as `split` / `extend`. Test: from 2025-06-01, clusters disjoint from every cluster of the shipped
    lists (train, train_ext, val, test); val: 2024, disjoint from those and from test; train: before 2024, at most `cap`
    per cluster within this split, disjoint from the shipped val / test and this split's val / test; ordered by bin,
    round robin. Test and val: per bin, shuffled order, one entry per cluster. `min_q` (Q-score at least) / `min_fsc`
    (map-model FSC 0.143 resolution at most this x the map's resolution) / `min_incl` (EMDB atom inclusion at least) drop
    entries before picking."""
    cl = _clusters(out)
    sh, pool = _lowres_pool(out, shipped, cl)
    shipped_cl, held_cl = set(), set()
    for k in sh:
        for e in sh[k]:
            shipped_cl |= cl.get(e["pdb"], set())
            if k in ("val", "test"):
                held_cl |= cl.get(e["pdb"], set())

    def ok(e):
        if min_incl is not None and not (isinstance(e.get("overall_atom_inclusion"), float)
                                         and e["overall_atom_inclusion"] >= min_incl):
            return False
        if min_q is not None and not (isinstance(e.get("average_qscore"), float) and e["average_qscore"] >= min_q):
            return False
        if min_fsc is not None:
            f = e.get("map_model_resolution_fsc_0143")
            if not (isinstance(f, float) and f <= min_fsc * e["res"]):
                return False
        return True
    pool = [e for e in pool if ok(e)]
    random.Random(seed).shuffle(pool)

    def per_bin(entries, n, banned):
        got, used = [], set(banned)
        for lo, hi in LOW_BINS:
            k = 0
            for e in entries:
                if k >= n:
                    break
                if lo < e["res"] <= hi and not e["cl"] & used:
                    got.append(e)
                    used |= e["cl"]
                    k += 1
        return got, used
    test, used = per_bin([e for e in pool if e["date"] >= "2025-06-01"], n_test // len(LOW_BINS), shipped_cl)
    val, used = per_bin([e for e in pool if "2024-01-01" <= e["date"] < "2025-01-01"], n_val // len(LOW_BINS), used)
    banned = held_cl | {c for e in test + val for c in e["cl"]}
    per = {}
    bins = {b: [] for b in LOW_BINS}
    for e in pool:
        if e["date"] >= "2024-01-01" or e["cl"] & banned or any(per.get(c, 0) >= cap for c in e["cl"]):
            continue
        for c in e["cl"]:
            per[c] = per.get(c, 0) + 1
        bins[next(b for b in LOW_BINS if b[0] < e["res"] <= b[1])].append(e)
    train = []
    while any(bins.values()):
        for b in LOW_BINS:
            if bins[b]:
                train.append(bins[b].pop(0))
    js = {k: [{x: v for x, v in e.items() if x != "cl"} for e in L] for k, L in
          (("train", train), ("val", val), ("test", test))}
    json.dump(js, open(os.path.join(out, "split.json"), "w"), indent=1)
    cnt = {k: {f"{b[0]}-{b[1]}": sum(1 for e in L if b[0] < e["res"] <= b[1]) for b in LOW_BINS} for k, L in js.items()}
    print(cnt, {k: len(v) for k, v in js.items()}, "pool", len(pool))


# ---------------------------------------------------------------- preprocessing

def read_map(path):
    """(z, y, x) float32 array in the file's own sampling, voxel size (x, y, z) A, start offsets (A, x y z) to try."""
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        h = m.header
        d = np.asarray(m.data, dtype=np.float32)
        mapc, mapr, maps = int(h.mapc), int(h.mapr), int(h.maps)
        nx, ny, nz = int(h.mx), int(h.my), int(h.mz)
        vs = (float(h.cella.x) / nx, float(h.cella.y) / ny, float(h.cella.z) / nz)
        # n*start count columns / rows / sections: the spatial axis of each is mapc / mapr / maps
        nst = {int(h.mapc): int(h.nxstart), int(h.mapr): int(h.nystart), int(h.maps): int(h.nzstart)}
        org = (float(h.origin.x), float(h.origin.y), float(h.origin.z))
    # file axes: slow = maps, medium = mapr, fast = mapc -> want slow z(3), y(2), x(1)
    order = [maps, mapr, mapc]
    if order != [3, 2, 1]:
        perm = [order.index(3), order.index(2), order.index(1)]
        d = np.ascontiguousarray(np.transpose(d, perm))
    start = (nst[1] * vs[0], nst[2] * vs[1], nst[3] * vs[2])
    cands = [start, org, (0.0, 0.0, 0.0)]
    return d, vs, cands


def _resize_axis(F, ax, m):
    """One axis of a centred (fftshifted) spectrum cropped or padded to m. Frequency f sits at f + L // 2. Cropping to
    an even m: the new Nyquist bin (-m/2) also takes the +m/2 coefficient (both alias onto it). Padding from an even
    n: the old Nyquist coefficient is split between -n/2 and +n/2. (Keeping only the -m/2 coefficient halved a
    cosine at the new Nyquist.)"""
    n = F.shape[ax]
    if m == n:
        return F
    if m < n:
        lo = n // 2 - m // 2
        out = F.narrow(ax, lo, m).clone()
        if m % 2 == 0:
            out.narrow(ax, 0, 1).add_(F.narrow(ax, n // 2 + m // 2, 1))
        return out
    shape = list(F.shape)
    shape[ax] = m
    out = F.new_zeros(shape)
    lo = m // 2 - n // 2
    out.narrow(ax, lo, n).copy_(F)
    if n % 2 == 0:
        half = F.narrow(ax, 0, 1) / 2
        out.narrow(ax, lo, 1).copy_(half)
        out.narrow(ax, m // 2 + n // 2, 1).copy_(half)
    return out


def fourier_resize(vol, shape):
    """Exact Fourier crop / pad of a real 3D map to `shape` (values kept: scaled by the voxel-count ratio)."""
    import torch
    t = torch.from_numpy(np.array(vol, dtype=np.float32))
    if torch.cuda.is_available():
        t = t.cuda()
    F = torch.fft.fftshift(torch.fft.fftn(t))
    for ax, m in enumerate(shape):
        F = _resize_axis(F, ax, int(m))
    r = torch.fft.ifftn(torch.fft.ifftshift(F)).real * (np.prod(shape) / np.prod(vol.shape))
    return r.float().cpu().numpy()


def _conformer(res):
    """The atoms of one conformer of a residue: atoms without an altloc plus those of the altloc with the highest
    summed occupancy (ties: the first listed). Taking each atom's first conformer separately mixed conformers (CA of
    A, N of B)."""
    alts = {}
    for a in res:
        if a.altloc != "\0":
            alts[a.altloc] = alts.get(a.altloc, 0.0) + a.occ
    keep = max(alts, key=lambda k: (alts[k], -list(alts).index(k))) if alts else None
    return [a for a in res if a.altloc == "\0" or a.altloc == keep]


def _is_amino_acid(res, names):
    """A protein residue: an amino acid by the residue table (any modified one too), with CA - never an ion named
    CA (calcium) or a ligand atom called CA."""
    import gemmi
    if "CA" not in names:
        return False
    t = gemmi.find_tabulated_residue(res.name)
    if t is not None:
        return t.is_amino_acid()
    return "N" in names and "C" in names       # unknown component: backbone atoms make it one


def read_model(path, need_backbone=True):
    """The one reader for deposited models and built models alike (evaluate.py reads ModelAngelo's output with it).
    Protein residues (`_is_amino_acid`) with their chosen conformer (`_conformer`): ca / n / c (n, c NaN when absent;
    need_backbone drops such residues - training targets need them), aa, chain / seqnum, nxt / prv = the bonded
    neighbour (peptide bond C(i) - N(i+1) < 2.0 A, or, without those atoms, consecutive numbers with CA - CA < 4.2 A).
    Nucleic acids: P and C4'. heavy = every non-hydrogen atom of the chosen conformers."""
    import gemmi
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_hydrogens()
    ca, n, c, aa, chain_of, seq, b_ca = [], [], [], [], [], [], []
    p, c4, heavy, heavy_prot = [], [], [], []
    if len(st) == 0:                           # (ModelAngelo writes an empty file when it builds nothing)
        model = []
    else:
        model = st[0]
    nan3 = (np.nan, np.nan, np.nan)
    for ci, ch in enumerate(model):
        for res in ch:
            atoms = _conformer(res)
            names = {a.name: a for a in atoms}
            for a in atoms:
                heavy.append((a.pos.x, a.pos.y, a.pos.z))
            name = MSE.get(res.name, res.name)
            if _is_amino_acid(res, names):
                heavy_prot.extend(tuple(a.pos.tolist()) for a in atoms)
            if res.name.strip() in NUC or "P" in names and "C4'" in names:
                if "P" in names:
                    p.append(tuple(names["P"].pos.tolist()))
                if "C4'" in names:
                    c4.append(tuple(names["C4'"].pos.tolist()))
                continue
            if not _is_amino_acid(res, names):
                continue
            if need_backbone and not ("N" in names and "C" in names):
                continue
            ca.append(tuple(names["CA"].pos.tolist()))
            b_ca.append(float(names["CA"].b_iso))
            n.append(tuple(names["N"].pos.tolist()) if "N" in names else nan3)
            c.append(tuple(names["C"].pos.tolist()) if "C" in names else nan3)
            aa.append(AA_INDEX.get(name, 20))
            chain_of.append(ci)
            seq.append(res.seqid.num)
    ca, n, c = (np.array(v, dtype=np.float32).reshape(-1, 3) for v in (ca, n, c))
    nxt = -np.ones(len(ca), dtype=np.int32)
    prv = -np.ones(len(ca), dtype=np.int32)
    for i in range(len(ca) - 1):
        if chain_of[i] != chain_of[i + 1]:
            continue
        if np.all(np.isfinite(c[i])) and np.all(np.isfinite(n[i + 1])):
            bonded = np.linalg.norm(c[i] - n[i + 1]) < 2.0
        else:
            bonded = seq[i + 1] - seq[i] == 1 and np.linalg.norm(ca[i] - ca[i + 1]) < 4.2
        if bonded:
            nxt[i], prv[i + 1] = i + 1, i
    return dict(ca=ca, n=n, c=c, aa=np.array(aa, dtype=np.int8), nxt=nxt, prv=prv,
                chain=np.array(chain_of, dtype=np.int32), seqnum=np.array(seq, dtype=np.int32),
                b=np.array(b_ca, dtype=np.float32),             # each C-alpha's B-factor as deposited
                p=np.array(p, dtype=np.float32).reshape(-1, 3), c4=np.array(c4, dtype=np.float32).reshape(-1, 3),
                heavy=np.array(heavy, dtype=np.float32).reshape(-1, 3),
                heavy_prot=np.array(heavy_prot, dtype=np.float32).reshape(-1, 3))


def _sample(vol, xyz_vox):
    """vol (z, y, x) at points given as (z, y, x) voxel coordinates, nearest voxel, out of box -> nan."""
    q = np.rint(xyz_vox).astype(int)
    ok = np.all((q >= 0) & (q < np.array(vol.shape)), axis=1)
    v = np.full(len(q), np.nan, dtype=np.float32)
    v[ok] = vol[q[ok, 0], q[ok, 1], q[ok, 2]]
    return v


def preprocess(map_path, model_path, out_path, res):
    d, vs, cands = read_map(map_path)
    # every protein C-alpha (a residue missing N or C keeps its C-alpha with n / c NaN): evaluate.py scores those
    # C-alphas, so training must not make them negatives (need_backbone=True dropped the residue; its C-alpha, in
    # `heavy`, then sat in the negatives). data.targets masks the missing vectors. ca_all marks such files.
    mdl = read_model(model_path, need_backbone=False)
    if len(mdl["ca"]) + len(mdl["p"]) < 30:
        raise ValueError("model too small")
    shape = tuple(max(8, int(round(n * v / SPACING))) for n, v in zip(d.shape, (vs[2], vs[1], vs[0])))
    sp = np.array([d.shape[0] * vs[2] / shape[0], d.shape[1] * vs[1] / shape[1], d.shape[2] * vs[0] / shape[2]])
    vol = fourier_resize(d, shape) if tuple(shape) != d.shape else d
    qs = np.array(PCTS)
    pv = np.percentile(vol, qs)
    med = float(pv[0])
    p995 = float(pv[list(PCTS).index(99.5)])
    pn = float(pv[list(PCTS).index(NORM_Q)])
    zero_frac = float((vol == 0).mean())
    # stored in the network's units, (raw - med) / (p99.99 - med) with predict.normalise's floor (vol_q records it):
    # the old (raw - med) / max(p99.5 - med, 1e-6) overflowed float16 on low-amplitude maps where prediction stayed
    # finite. The fit gate below keeps its p99.5 units.
    vol = (vol - med) / max(pn - med, 1e-9)
    if not np.isfinite(vol).all() or float(np.abs(vol).max()) >= 65504.0:
        raise ValueError(f"map not representable in float16 after normalisation (p99.99 - median {pn - med:.3g})")
    gate = max(pn - med, 1e-9) / max(p995 - med, 1e-6)        # vol x gate = the old p99.5 units
    pts = mdl["ca"] if len(mdl["ca"]) else mdl["p"]
    best = None
    for o in cands:                             # model frame: x y z A -> (z, y, x) voxel index
        q = (pts[:, ::-1] - np.array(o[::-1])) / sp
        v = _sample(vol, q) * gate
        s = np.nanmean(v) if np.isfinite(v).mean() > 0.9 else -9
        if best is None or s > best[0]:
            best = (s, o)
    score, org = best
    if score < 0.25:
        raise ValueError(f"model does not sit in the map (mean density at atoms {score:.2f})")
    org_zyx = np.array(org[::-1], dtype=np.float64)

    def vox(a):
        return ((a[:, ::-1] - org_zyx) / sp).astype(np.float32) if len(a) else a.reshape(-1, 3)
    allpts = np.concatenate([vox(mdl["heavy"])])
    lo = np.maximum(np.floor(allpts.min(0) - MARGIN / sp).astype(int), 0)
    hi = np.minimum(np.ceil(allpts.max(0) + MARGIN / sp).astype(int) + 1, np.array(vol.shape))
    crop = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    out = dict(vol=crop.astype(np.float16), spacing=sp.astype(np.float32), res=np.float32(res),
               lo=lo.astype(np.int32), org=org_zyx, fit=np.float32(score), vol_q=np.float64(NORM_Q), ca_all=np.bool_(True),
               pct_q=qs.astype(np.float32), pct_v=pv.astype(np.float32), std=np.float32(vol.std()),
               zero_frac=np.float32(zero_frac), full_shape=np.array(vol.shape, dtype=np.int32))
    for k in ("ca", "n", "c", "p", "c4", "heavy"):
        out[k] = vox(mdl[k]) - lo
    for k in ("aa", "nxt", "prv"):
        out[k] = mdl[k]
    tmp = out_path[:-4] + f".tmp{os.getpid()}.npz"      # (np.savez adds .npz; an interrupted write must not be
    np.savez(tmp, **out)                                  # found later as a finished entry)
    os.replace(tmp, out_path)
    return dict(shape=crop.shape, n_ca=len(mdl["ca"]), n_p=len(mdl["p"]), fit=round(float(score), 3))


def _one(e, out):
    emdb, pdb = e["emdb"], e["pdb"]
    num = emdb.split("-")[1]
    raw = os.path.join(out, "raw")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(os.path.join(out, "prep"), exist_ok=True)
    prep = os.path.join(out, "prep", f"{emdb}.npz")
    if os.path.exists(prep):
        return emdb, "have"
    mp = os.path.join(raw, f"emd_{num}.map")
    cp = os.path.join(raw, f"{pdb}.cif")
    try:
        if not os.path.exists(mp):
            gz = _get(f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/{emdb}/map/emd_{num}.map.gz",
                      timeout=1200)
            open(mp + ".tmp", "wb").write(gzip.decompress(gz))
            os.replace(mp + ".tmp", mp)
        if not os.path.exists(cp):
            open(cp, "wb").write(gzip.decompress(_get(f"https://files.rcsb.org/download/{pdb}.cif.gz")))
        info = preprocess(mp, cp, prep, e["res"])
        return emdb, info
    except Exception as ex:                    # noqa: BLE001
        return emdb, f"FAIL {type(ex).__name__}: {str(ex)[:200]}"


OUT_K = 16             # whole-box negative crops kept per entry (aux)
OUT_CROP = 64          # = data.CROP
OUT_CAND = 64          # random candidate crops outside the prep box; half of OUT_K at random, half the densest


def _header_shape(npz_path, key):
    """Shape of one array of an npz file without reading it."""
    import zipfile
    with zipfile.ZipFile(npz_path) as zf, zf.open(key + ".npy") as f:
        v = np.lib.format.read_magic(f)
        return (np.lib.format.read_array_header_1_0(f) if v == (1, 0) else np.lib.format.read_array_header_2_0(f))[0]


def aux_one(e, out, keep_raw=False, seed=0):
    """prep/EMD-X.aux.npz for one entry made earlier by preprocess: `b` = the deposited B of each C-alpha (prep's
    order, checked against its positions) and whole-box negatives: OUT_K crops (OUT_CROP^3, float16) of the full map,
    resampled and normalised as preprocess (the stored crop is checked against it), lying wholly outside the prep box
    (heavy atoms + MARGIN: no atom within MARGIN A of any voxel), `out_lo` their corners in full-map voxels. Half are
    chosen at random among OUT_CAND random candidates, half are the candidates with the highest p99.9 (density outside
    the model, where whole-box false positives arise). An entry whose map leaves no room keeps b only."""
    emdb, pdb = e["emdb"], e["pdb"]
    num = emdb.split("-")[1]
    prep = os.path.join(out, "prep", f"{emdb}.npz")
    dst = os.path.join(out, "prep", f"{emdb}.aux.npz")
    if os.path.exists(dst):
        return emdb, "have"
    if not os.path.exists(prep):
        return emdb, "no prep"
    mp = os.path.join(out, "raw", f"emd_{num}.map")
    cp = os.path.join(out, "raw", f"{pdb}.cif")
    try:
        z = np.load(prep)
        lo, full, sp, org = z["lo"].astype(int), tuple(int(v) for v in z["full_shape"]), z["spacing"], z["org"]
        shp = np.array(_header_shape(prep, "vol"))
        if not os.path.exists(cp):
            open(cp, "wb").write(gzip.decompress(_get(f"https://files.rcsb.org/download/{pdb}.cif.gz")))
        mdl = read_model(cp, need_backbone="ca_all" not in z.files)     # (older files left out residues without N / C)
        ca = ((mdl["ca"][:, ::-1] - org) / sp - lo).astype(np.float32) if len(mdl["ca"]) else mdl["ca"]
        same = ca.shape == z["ca"].shape and (not len(ca) or float(np.abs(ca - z["ca"]).max()) <= 1e-2)
        # (a C-alpha list unlike the prep file's - a model revised since - gives no B; the crops still count)
        res = dict(b=mdl["b"].astype(np.float32) if same else np.zeros(0, np.float32), b_ok=np.bool_(same))
        crops, los = np.zeros((0,) + (OUT_CROP,) * 3, np.float16), np.zeros((0, 3), np.int32)
        n_cand = 0
        room = all(n >= OUT_CROP for n in full) and any(lo[a] >= OUT_CROP or full[a] - lo[a] - shp[a] >= OUT_CROP
                                                         for a in range(3))
        if room:
            if not os.path.exists(mp):
                gz = _get(f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/{emdb}/map/emd_{num}.map.gz",
                          timeout=1200)
                open(mp + f".tmp{os.getpid()}", "wb").write(gzip.decompress(gz))
                os.replace(mp + f".tmp{os.getpid()}", mp)
            d, vs, _ = read_map(mp)
            shape = tuple(max(8, int(round(n * v / SPACING))) for n, v in zip(d.shape, (vs[2], vs[1], vs[0])))
            if shape != full:
                raise ValueError(f"resampled shape {shape} is not the prep's full_shape {full}")
            vol = fourier_resize(d, shape) if tuple(shape) != d.shape else d
            del d
            pv = np.percentile(vol, (50, NORM_Q))
            vol = ((vol - pv[0]) / max(pv[1] - pv[0], 1e-9)).astype(np.float32)
            stored = z["vol"].astype(np.float32)
            mine = vol[lo[0]:lo[0] + shp[0], lo[1]:lo[1] + shp[1], lo[2]:lo[2] + shp[2]]
            r = float(np.corrcoef(stored.ravel(), mine.ravel())[0, 1])
            if not r > 0.999:
                raise ValueError(f"full map does not reproduce the prep crop (r {r:.4f})")
            rng = np.random.default_rng((seed, int(num)))
            hi = lo + shp
            cand = []
            for _ in range(5000):
                o = rng.integers(0, np.array(full) - OUT_CROP + 1)
                if np.all((o < hi) & (o + OUT_CROP > lo)):         # overlaps the prep box on every axis
                    continue
                cand.append(o)
                if len(cand) == OUT_CAND:
                    break
            n_cand = len(cand)
            if cand:
                cand = np.array(cand)
                q = np.array([np.percentile(vol[o[0]:o[0] + OUT_CROP, o[1]:o[1] + OUT_CROP, o[2]:o[2] + OUT_CROP], 99.9)
                              for o in cand])
                k = min(OUT_K // 2, len(cand))
                pick = list(rng.choice(len(cand), k, replace=False))
                rest = [i for i in np.argsort(-q) if i not in pick]
                pick += rest[: OUT_K - k]
                los = cand[pick].astype(np.int32)
                crops = np.stack([vol[o[0]:o[0] + OUT_CROP, o[1]:o[1] + OUT_CROP, o[2]:o[2] + OUT_CROP]
                                  for o in los]).astype(np.float16)
        res.update(out=crops, out_lo=los, n_cand=np.int32(n_cand), room=np.bool_(room))
        tmp = dst[:-4] + f".tmp{os.getpid()}.npz"
        np.savez(tmp, **res)
        os.replace(tmp, dst)
        return emdb, dict(n_out=len(los), n_cand=n_cand, room=bool(room), b_ok=bool(same))
    except Exception as ex:                    # noqa: BLE001
        return emdb, f"FAIL {type(ex).__name__}: {str(ex)[:200]}"
    finally:
        if not keep_raw and os.path.exists(mp):
            try:
                os.remove(mp)
            except OSError:
                pass


def cmd_aux(out, which="train", workers=6):
    sp = json.load(open(os.path.join(out, "split.json")))
    keep = {e["emdb"] for e in sp.get("test", []) + sp.get("val", [])}      # their raw maps stay (ModelAngelo, diag)
    todo = [e for k in which.split(",") for e in sp[k]]
    log = open(os.path.join(out, "aux.log"), "a")
    with cf.ThreadPoolExecutor(workers) as ex:
        for emdb, info in ex.map(lambda e: aux_one(e, out, keep_raw=e["emdb"] in keep), todo):
            print(emdb, info, flush=True)
            log.write(f"{emdb}\t{info}\n")
            log.flush()


def model_map_cc(prep_path, res):
    """Model-map consistency of one prep file: the correlation of the stored crop with a map simulated from the deposited
    model's heavy atoms (one unit per atom on the voxel grid, Gaussian sigma 0.225 x `res`, EMAN's convention), and the
    median normalised density at the C-alphas. The low-resolution filter (`check`) keeps entries with cc >= 0.5."""
    from scipy.ndimage import gaussian_filter
    z = np.load(prep_path)
    v = z["vol"].astype(np.float32)
    g = np.zeros(v.shape, np.float32)
    q = np.rint(z["heavy"]).astype(int)
    ok = np.all((q >= 0) & (q < v.shape), axis=1)
    np.add.at(g, tuple(q[ok].T), 1.0)
    sim = gaussian_filter(g, 0.225 * res / float(np.mean(z["spacing"])))
    cc = float(np.corrcoef(sim.ravel(), v.ravel())[0, 1])
    qc = np.rint(z["ca"]).astype(int)
    okc = np.all((qc >= 0) & (qc < v.shape), axis=1)
    dens = float(np.median(v[tuple(qc[okc].T)])) if okc.any() else float("nan")
    return dict(cc=round(cc, 3), ca_density=round(dens, 3), fit=round(float(z["fit"]), 3))


def cmd_check(out, which="all"):
    """OUT/check.json: model_map_cc of every prepared entry of the split (the low-resolution quality filter)."""
    sp = json.load(open(os.path.join(out, "split.json")))
    keys = list(sp) if which == "all" else which.split(",")
    res = {}
    for e in [e for k in keys for e in sp[k]]:
        p = os.path.join(out, "prep", f"{e['emdb']}.npz")
        if os.path.exists(p):
            res[e["emdb"]] = model_map_cc(p, e["res"])
            print(e["emdb"], e["res"], res[e["emdb"]], flush=True)
    json.dump(res, open(os.path.join(out, "check.json"), "w"), indent=1)


def cmd_get(out, which="all", workers=6, keep_raw=False):
    sp = json.load(open(os.path.join(out, "split.json")))
    os.makedirs(os.path.join(out, "prep"), exist_ok=True)
    keys = [k for k in ("test", "val", "train", "train_ext") if k in sp] if which == "all" else [which]
    todo = [e for k in keys for e in sp[k]]             # test / val first: ModelAngelo runs on their raw maps
    log = open(os.path.join(out, "get.log"), "a")
    with cf.ThreadPoolExecutor(workers) as ex:
        for emdb, info in ex.map(lambda e: _one(e, out), todo):
            print(emdb, info, flush=True)
            log.write(f"{emdb}\t{info}\n")
            log.flush()
            if not keep_raw:                   # raw maps of training entries are not needed again
                test_ids = {e["emdb"] for e in sp.get("test", []) + sp.get("val", [])}
                if emdb not in test_ids:
                    num = emdb.split("-")[1]
                    try:
                        os.remove(os.path.join(out, "raw", f"emd_{num}.map"))
                    except OSError:
                        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "split", "extend", "get", "aux", "lowres", "check"])
    ap.add_argument("--res_lo", type=float, default=2.0, help="list: lowest resolution searched (A)")
    ap.add_argument("--res_hi", type=float, default=4.5, help="list: highest resolution searched (A)")
    ap.add_argument("--quality", action="store_true", help="list: keep the EMDB map-model validation fields")
    ap.add_argument("--shipped", default=None, help="lowres: the shipped split (manifest/split_ext.json)")
    ap.add_argument("--n_test", type=int, default=24)
    ap.add_argument("--n_val", type=int, default=12)
    ap.add_argument("--min_q", type=float, default=None, help="lowres: drop entries with a Q-score below this")
    ap.add_argument("--min_incl", type=float, default=None,
                    help="lowres: drop entries whose EMDB atom inclusion (fraction of model atoms inside the contour) is "
                         "below this or not reported")
    ap.add_argument("--min_fsc", type=float, default=None,
                    help="lowres: drop entries whose map-model FSC 0.143 resolution exceeds this x the map's")
    ap.add_argument("--cap", type=int, default=3, help="extend: at most this many training entries per cluster")
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=650)
    ap.add_argument("--split", default="all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--keep_raw", action="store_true", help="get: keep the training entries' raw maps")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        cmd_list(a.out, a.res_lo, a.res_hi, a.quality)
    elif a.cmd == "check":
        cmd_check(a.out, a.split)
    elif a.cmd == "lowres":
        cmd_lowres(a.out, a.shipped, a.n_test, a.n_val, min_q=a.min_q, min_fsc=a.min_fsc, min_incl=a.min_incl)
    elif a.cmd == "split":
        cmd_split(a.out, a.train)
    elif a.cmd == "extend":
        cmd_extend(a.out, a.cap)
    elif a.cmd == "aux":
        cmd_aux(a.out, "train" if a.split == "all" else a.split, a.workers)
    else:
        cmd_get(a.out, a.split, a.workers, a.keep_raw)


if __name__ == "__main__":
    main()
    sys.exit(0)
