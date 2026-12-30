# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Training and inference features for opt-in C-alpha recovery and sequence assignment."""

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from torch import nn

from . import structor_stage2 as stage
from . import structor_trace as tr
from .structor_nets import frames


def windows(chain, radius=2):
    """Neighbours in the same continuous trace, -1 outside a fragment."""
    n = len(chain)
    cols = np.arange(n)[:, None] + np.arange(-radius, radius + 1)
    if not n:
        return cols
    group = np.r_[0, np.cumsum(np.diff(chain) != 0)]
    return np.where((cols >= 0) & (cols < n) & (group[cols.clip(0, n - 1)] == group[:, None]), cols, -1)


def trace_view(graph, sp, resolution, relaxed):
    """Read two operating points of one graph. No coordinate or label supervision."""
    ix = graph["order"]
    ix = ix[graph["keep"][ix] >= (0.015 if relaxed else 0.04)]
    fs = [
        ix[f]
        for f in tr.fragments(stage.links(graph, ix, 1.8 if relaxed else 0.75))
        if len(f) >= (2 if relaxed else 3)
    ]
    ids = np.concatenate(fs) if fs else np.empty(0, int)
    chain = np.repeat(np.arange(len(fs)), [len(f) for f in fs]).astype(int) if fs else np.empty(0, int)
    ca = graph["pos"][ids].astype(float)
    if relaxed and len(ca):
        gaps = np.linalg.norm(np.diff(ca, axis=0), axis=1) > tr.LINK_MAX
        chain = np.r_[0, np.cumsum(gaps | (np.diff(chain) != 0))]
    return {
        "ca": ca,
        "chain": chain,
        "n": graph["n"][ids].astype(float),
        "c": graph["c"][ids].astype(float),
        "aa_prob": graph["aa"][ids].astype(float),
        "keep": graph["keep"][ids],
        "res": resolution,
        "sp": sp,
    }


# Local-frame observations shared with the mapfit training data.
GRID = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)


def observe(trace, cloud, vol):
    ca = trace["ca"]
    if not len(ca):
        return (
            np.empty((0, 66), "f"),
            np.empty((0, len(GRID)), "f2"),
            np.empty((0, 3, 3), "f"),
        )
    if not len(cloud["ca"]):
        raise ValueError("nonempty trace requires W2 candidates")
    basis = frames(ca, trace["n"], trace["c"])
    geo = [trace["keep"], np.full(len(ca), float(trace["res"]) - 3.5), trace["aa_prob"]]
    for atom in ("n", "c"):
        geo.append(np.einsum("ni,nij->nj", trace[atom] - ca, basis))
    tree = cKDTree(cloud["ca"])
    dist, k = tree.query(ca)
    geo.extend([np.minimum(dist, 5), cloud["score"][k], cloud["feat"][k]])
    for atom in ("ca", "nxt", "prv"):
        geo.append(np.einsum("ni,nij->nj", cloud[atom][k] - ca, basis).clip(-8, 8))
    grid = np.empty((len(ca), len(GRID)), np.float32)
    for start in range(0, len(ca), 1024):
        s = slice(start, start + 1024)
        xyz = ca[s, None] + GRID @ basis[s].transpose(0, 2, 1)
        grid[s] = map_coordinates(
            vol,
            (xyz[..., ::-1] / trace["sp"]).transpose(2, 0, 1),
            order=1,
            mode="constant",
        )
    mu = grid.mean(1, keepdims=True)
    std = grid.std(1, keepdims=True)
    geo.extend([mu, std])
    grid = (grid - mu) / std.clip(1e-4)
    return np.column_stack(geo).astype("f"), grid.astype("f2"), basis.astype("f")


CONTEXT_FORMAT = 1
FLANK = (0.08, 0.14, 1.0, 0.14, 0.08)


class ContextNet(nn.Module):
    """Five-site density encoder. Independent fits for fragment support and sequence placement."""

    def __init__(self, task):
        super().__init__()
        if task not in ("sequence", "fragment"):
            raise ValueError("unknown context task")
        self.task = task
        self.width = 101 if task == "sequence" else 7
        self.register_buffer("mean", torch.zeros(409))
        self.register_buffer("scale", torch.ones(409))
        self.local = nn.Sequential(
            nn.Linear(409, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU()
        )
        self.window = nn.Sequential(
            nn.Linear(5 * 97, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, self.width),
        )

    def forward(self, x, mask):
        z = ((x.float() - self.mean) / self.scale).clamp(-6, 6)
        h = self.local(z) * mask[..., None]
        out = self.window(torch.cat((h, mask[..., None].float()), dim=-1).flatten(1))
        if self.task == "sequence":
            # Central emission starts from W2. Neighbouring logits predict residues at sequence offsets.
            prior = x[:, 2, 2:22].float().clamp_min(0.0001).log()
            return torch.cat((out[:, :40], out[:, 40:60] + prior, out[:, 60:]), 1)
        return out


def features(geo, grid):
    return np.column_stack((geo, grid)).astype(np.float32)


@torch.no_grad()
def infer(model, x, chain):
    dev = next(model.parameters()).device
    if not len(x):
        return np.empty((0, model.width), np.float32)
    ids = windows(chain)
    output = []
    for i in range(0, len(ids), 2048):
        win = ids[i : i + 2048]
        z = torch.as_tensor(x[win.clip(min=0)], device=dev)
        output.append(model(z, torch.as_tensor(win >= 0, device=dev)).cpu().numpy())
    return np.concatenate(output)


def load(path, task, device):
    from .safeload import torch_load

    ck = torch_load(str(path), map_location="cpu")
    if ck.get("context_format") != CONTEXT_FORMAT or ck.get("task") != task:
        raise ValueError("unexpected Structor context checkpoint")
    model = ContextNet(task)
    model.load_state_dict(ck["state"])
    return model.eval().to(device)


def recover(base, xyz, chain, q, minimum=2, threshold=0.5):
    """Pick additional runs without cutting an existing chain or spanning a rejected site."""
    if not len(xyz):
        return []
    free = q[:, 2] >= threshold
    if len(base):
        free &= cKDTree(base).query(xyz)[0] >= tr.LINK_MIN
    dist = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    breaks = (np.diff(chain) != 0) | (dist < tr.LINK_MIN) | (dist > tr.LINK_MAX) | ~free[1:] | ~free[:-1]
    breaks |= q[:-1, 3] < 0.15
    possible = [
        g
        for g in np.split(np.arange(len(xyz)), np.flatnonzero(breaks) + 1)
        if len(g) >= minimum and free[g[0]]
    ]
    used = np.zeros(len(xyz), bool)
    tree = cKDTree(xyz)
    accepted = []
    for g in sorted(possible, key=lambda f: -q[f, 2].mean()):
        if cKDTree(xyz[g]).query_pairs(tr.LINK_MIN - 1e-6):
            continue
        if any(used[js].any() for js in tree.query_ball_point(xyz[g], tr.LINK_MIN - 1e-6)):
            continue
        used[g] = True
        accepted.append(g.tolist())
    return accepted


def refine_ca(ca, basis, pred):
    from scipy.special import expit

    q = expit(pred[:, :4])
    shift = np.einsum("nij,nj->ni", basis, np.tanh(pred[:, 4:])) * 0.8
    return ca + shift, q


def window_scores(odds, idx):
    """Score query amino-acid windows without wrapping around ends or unknown central letters."""
    result = np.zeros((len(odds), len(idx)), np.float64)
    for j, w in enumerate(FLANK):
        col = np.arange(len(idx)) + j - 2
        good = (col >= 0) & (col < len(idx)) & (idx >= 0)
        good[good] &= idx[col[good]] >= 0
        result[:, good] += w * odds[:, j, idx[col[good]]]
    return result


def register(fs, ca, prob, seqs, pred, weight=0.5, flanks=True):
    """Mix learned emissions with W2. Keep its Viterbi, unassigned state and copy placement."""
    from scipy.special import expit, softmax

    params = tr.RegisterParams()
    if weight == 0:
        return tr.assign(fs, ca, prob, seqs, params)
    base = tr.logodds(prob, params)
    p = softmax(pred[:, :100].reshape(-1, 5, 20), axis=-1)
    reliability = expit(pred[:, 100])[:, None, None]
    p = p * reliability + (1 - reliability) * tr.BG
    odds = np.log((p + params.floor) / (tr.BG + params.floor))
    if not flanks:
        odds[:, [0, 1, 3, 4]] = 0
    idx = {e: np.array([tr.AA1_INDEX.get(a, -1) for a in s], int) for e, s in seqs.items()}
    regs = []
    for f in fs:
        if len(f) < params.min_len:
            regs.append(None)
            continue
        em = {}
        for e, q in idx.items():
            orig = np.where(q[None, :] >= 0, base[f][:, q.clip(min=0)], 0.0)
            em[e] = (1 - weight) * orig + weight * window_scores(odds[f], q)
        regs.append(tr.align(base[f], ca[f], idx, params, ems=em))
    return tr.place(fs, ca, regs, params), regs


def groups(chain):
    if not len(chain):
        return []
    return [g.tolist() for g in np.split(np.arange(len(chain)), np.flatnonzero(np.diff(chain)) + 1)]


def sequence_chain(ca, chain):
    """Apply the W2 register's gap rule without changing the exported base chain IDs."""
    split = (np.diff(chain) != 0) | (np.linalg.norm(np.diff(ca, axis=0), axis=1) > tr.LINK_MAX)
    return np.r_[0, np.cumsum(split)] if len(ca) else np.empty(0, int)


def layers(base, ca, chain, q, companion=None, minimum=2):
    """Disjoint companion triples, supported runs and isolated sites, indexed in their own input arrays."""
    occupied = base
    paired = []
    if companion is not None:
        b = companion["ca"]
        paired = recover(base, b, companion["chain"], np.ones((len(b), 4)), minimum=3)
        occupied = np.vstack([occupied, b[[i for f in paired for i in f]]])
    runs = recover(occupied, ca, chain, q, minimum=minimum)
    occupied = np.vstack([occupied, ca[[i for f in runs for i in f]]])
    # Disable all links. A single well-supported site should survive even in a clashing group.
    singles = recover(occupied, ca, np.arange(len(ca)), q, minimum=1, threshold=0.8)
    return paired, runs, singles
