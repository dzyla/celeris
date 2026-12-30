# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking sets (training data of the general picker, celeris/picknet.pt) and their scores (docs/picking-benchmark.md).

$PICKBENCH (default ./picking) is the work folder:

    sets/<name>/meta.json   diameter_a, kv, cs_mm, q0, dark, role ("tune" / "hold")
    sets/<name>/mics.csv    stem, path (full size .mrc), apix, ny, nx, du, dv, ang, split, x0, x1, y0, y1 (the real area, px)
    sets/<name>/truth.csv   stem, x_a, y_a; excluded.csv (optional): particles curation threw out (CryoPPP)
    sets/<name>/b4/<stem>.npy   the micrograph Fourier-cropped to <= 4 A/px, its mean kept (made on first use)

Picks of one arm: arms/<set>/<arm>.npz, candidates of every micrograph as arrays stem (index), x_a, y_a, score, keep.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

ROOT = os.environ.get("PICKBENCH", "picking")
BIN_APIX = 4.0


@dataclass
class CTF:
    defocus_u: float
    defocus_v: float
    angle: float


def set_dir(name: str) -> str:
    return os.path.join(ROOT, "sets", name)


class BenchSet:
    def __init__(self, name: str):
        self.name, self.dir = name, set_dir(name)
        self.meta = json.load(open(os.path.join(self.dir, "meta.json")))
        self.mics = pd.read_csv(os.path.join(self.dir, "mics.csv"), dtype={"stem": str})
        self.diameter = float(self.meta["diameter_a"])
        t = os.path.join(self.dir, "truth.csv")
        self.truth = {}
        if os.path.exists(t):
            d = pd.read_csv(t, dtype={"stem": str})
            for s, g in d.groupby("stem"):
                self.truth[s] = g[["x_a", "y_a"]].to_numpy(np.float64)
        e = os.path.join(self.dir, "excluded.csv")
        self.excluded = {}
        if os.path.exists(e):
            d = pd.read_csv(e, dtype={"stem": str})
            for s, g in d.groupby("stem"):
                self.excluded[s] = g[["x_a", "y_a"]].to_numpy(np.float64)

    def optics(self):
        from celeris.engine import Optics
        return Optics(self.meta["kv"], self.meta["cs_mm"], self.meta["q0"])

    def stems(self, split: str | None = None) -> list:
        m = self.mics if split is None else self.mics[self.mics.split == split]
        return m.stem.tolist()

    def load(self, stem: str, device=None):
        """(micrograph at <= 4 A/px on the device, its pixel size, CTF, row)."""
        r = self.mics[self.mics.stem == stem].iloc[0]
        p = os.path.join(self.dir, "b4", stem + ".npy")
        if not os.path.exists(p):
            self._make_b4(r, p)
        a = np.load(p)
        apix = float(r.apix) * float(r.ny) / a.shape[0]
        t = torch.as_tensor(np.asarray(a, np.float32), device=device)
        return t, apix, CTF(float(r.du), float(r.dv), float(r.ang)), r

    def full(self, stem: str, device=None):
        import mrcfile
        r = self.mics[self.mics.stem == stem].iloc[0]
        with mrcfile.open(r.path, permissive=True) as f:
            t = torch.as_tensor(np.asarray(f.data, dtype=np.float32), device=device)
        return t, float(r.apix), CTF(float(r.du), float(r.dv), float(r.ang)), r

    def _make_b4(self, r, path):
        import mrcfile
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with mrcfile.open(r.path, permissive=True) as f:
            a = np.asarray(f.data, dtype=np.float32)
        ny, nx = a.shape
        my, mx = int(round(ny * r.apix / BIN_APIX / 2)) * 2, int(round(nx * r.apix / BIN_APIX / 2)) * 2
        if my < ny and mx < nx:
            F = torch.fft.rfft2(torch.as_tensor(a), norm="forward")
            hy, hx = my // 2, mx // 2 + 1
            G = torch.cat([F[:hy, :hx], F[-hy:, :hx]], 0)
            a = torch.fft.irfft2(G, s=(my, mx), norm="forward").numpy()
        tmp = f"{path}.{os.getpid()}.tmp.npy"
        np.save(tmp, a.astype(np.float32))
        os.replace(tmp, path)


def arm_path(set_name: str, arm: str) -> str:
    return os.path.join(ROOT, "arms", set_name, arm + ".npz")


def save_arm(set_name: str, arm: str, rows: dict, seconds: float = 0.0, **info):
    """rows: stem -> dict(xy_a, score, keep[, region])."""
    stems = sorted(rows)
    ix = np.concatenate([np.full(len(rows[s]["score"]), i) for i, s in enumerate(stems)]) if stems else np.zeros(0, int)
    out = dict(stems=np.array(stems), stem=ix.astype(np.int32),
               x_a=np.concatenate([rows[s]["xy_a"][:, 0] for s in stems]).astype(np.float32),
               y_a=np.concatenate([rows[s]["xy_a"][:, 1] for s in stems]).astype(np.float32),
               score=np.concatenate([rows[s]["score"] for s in stems]).astype(np.float32),
               keep=np.concatenate([rows[s]["keep"] for s in stems]).astype(bool),
               seconds=seconds, info=json.dumps(info))
    extra = set().union(*(set(rows[s]) for s in stems)) - {"xy_a", "score", "keep"} if stems else set()
    for k in extra:
        out[k] = np.concatenate([rows[s][k] for s in stems]).astype(np.float32)
    p = arm_path(set_name, arm)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, **out)
    return p


def load_arm(set_name: str, arm: str) -> dict:
    z = np.load(arm_path(set_name, arm), allow_pickle=False)
    out, stems = {}, z["stems"]
    cols = [k for k in z.files if k not in ("stems", "stem", "x_a", "y_a", "seconds", "info")]
    for i, s in enumerate(stems):
        m = z["stem"] == i
        d = {c: z[c][m] for c in cols}
        d["xy_a"] = np.stack([z["x_a"][m], z["y_a"][m]], 1)
        out[str(s)] = d
    return out


def match_ranked(xy: np.ndarray, ref: np.ndarray, radius: float) -> np.ndarray:
    """Candidates in score order (best first): is each the first to reach a reference particle? One-to-one."""
    from scipy.spatial import cKDTree
    hit = np.zeros(len(xy), bool)
    if not len(xy) or not len(ref):
        return hit
    taken = np.zeros(len(ref), bool)
    near = cKDTree(ref).query_ball_point(xy, radius)
    for i, q in enumerate(near):
        if not q:
            continue
        d = np.linalg.norm(ref[q] - xy[i], axis=1)
        for j in np.argsort(d):
            if not taken[q[j]]:
                taken[q[j]] = True
                hit[i] = True
                break
    return hit


def score_arm(rows: dict, truth: dict, stems: list, diameter: float, radius_frac: float = 0.25,
              excluded: dict | None = None) -> dict:
    """Pooled over the micrographs: AP of all candidates by score, recall at 1 x and 1.5 x the truth's count, and
    the recall / precision of the picks as the picker kept them. ap is rounded for display, ap_exact is the full
    value (means and comparisons use it); a set with truth but no candidate scores 0, one without truth NaN."""
    radius = radius_frac * diameter
    sc, hit, kept, junk = [], [], [], []
    n_truth = 0
    for s in stems:
        ref = truth.get(s, np.zeros((0, 2)))
        n_truth += len(ref)
        r = rows.get(s)
        if r is None or not len(r["score"]):
            continue
        o = np.argsort(-r["score"], kind="stable")
        xy = r["xy_a"][o]
        h = match_ranked(xy, ref, radius)
        sc.append(r["score"][o])
        hit.append(h)
        kept.append(r["keep"][o])
        if excluded is not None:
            junk.append(match_ranked(xy, excluded.get(s, np.zeros((0, 2))), radius))
    if not n_truth:                                     # no truth: no average precision (NaN; null in JSON)
        return dict(n_truth=0, ap=float("nan"), ap_exact=float("nan"))
    if not sc:                                          # truth but no candidate: nothing found, average precision 0
        return dict(n_truth=n_truth, candidates=0, ap=0.0, ap_exact=0.0, r1=0.0, r15=0.0, r_all=0.0, kept=0,
                    kept_recall=0.0, kept_precision=0.0, kept_per_truth=0.0)
    sc, hit, kept = np.concatenate(sc), np.concatenate(hit), np.concatenate(kept)
    o = np.argsort(-sc, kind="stable")
    h = hit[o]
    tp = np.cumsum(h)
    prec = tp / np.arange(1, len(h) + 1)
    ap = float((prec * h).sum() / n_truth)
    def rec_at(f):
        return float(tp[min(int(f * n_truth), len(tp)) - 1] / n_truth)
    out = dict(n_truth=n_truth, candidates=int(len(sc)), ap=round(ap, 3), ap_exact=ap, r1=round(rec_at(1.0), 3),
               r15=round(rec_at(1.5), 3), r_all=round(float(tp[-1] / n_truth), 3), kept=int(kept.sum()),
               kept_recall=round(float(hit[kept].sum() / n_truth), 3),
               kept_precision=round(float(hit[kept].sum() / max(kept.sum(), 1)), 3),
               kept_per_truth=round(float(kept.sum() / n_truth), 2))
    if junk:
        j = np.concatenate(junk)
        out["kept_on_excluded"] = round(float(j[kept].sum() / max(kept.sum(), 1)), 3)
    return out
