# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reversal-equivariant five-site windows for assessing geometry-constrained traces."""

import numpy as np
import torch
from torch import nn

from . import structor_context as ctx
from . import structor_trace as trace


def edges(r):
    """Log odds of linking vs leaving two ends open for both directions of each physical pair."""
    ix = r["order"][r["keep"][r["order"]] >= 0.04]
    n = len(r["pos"])
    if not len(ix):
        return ix, np.empty((0, 2), int), np.empty((0, 2)), np.empty(0)
    loc = np.full(n, -1, int)
    loc[ix] = np.arange(len(ix))
    src, dst = loc[r["src"]], loc[r["dst"]]
    drop = (src >= 0) & (dst < 0)

    def open_mass(k, edge):
        mass = np.exp(r[k][ix].astype(float))
        np.add.at(mass, src[drop], np.exp(r[edge][drop].astype(float)))
        return np.log(mass.clip(min=1e-30))

    out, inc = open_mass("lns", "ls"), open_mass("lnp", "lp")
    ids = np.flatnonzero((src >= 0) & (src < dst))
    a, b = src[ids], dst[ids]
    d = np.linalg.norm(r["pos"][ix[a]] - r["pos"][ix[b]], axis=1)
    physical = (d >= trace.LINK_MIN) & (d <= trace.LINK_MAX)
    ids, a, b, d = ids[physical], a[physical], b[physical], d[physical]
    keys = r["src"].astype(np.int64) * n + r["dst"]
    reverse = r["dst"][ids].astype(np.int64) * n + r["src"][ids]
    rev = np.searchsorted(keys, reverse)
    if (rev >= len(keys)).any() or not np.array_equal(keys[rev], reverse):
        raise ValueError("Graph must be symmetric and ordered")
    fwd = r["ls"][ids] + r["lp"][rev] - out[a] - inc[b]
    back = r["ls"][rev] + r["lp"][ids] - out[b] - inc[a]
    return ix, np.column_stack((a, b)), np.column_stack((fwd, back)), d


def assemble(xyz, pair, odds, penalty):
    """Build disjoint open paths by decreasing support, then vote on whole-path orientation."""
    n = len(xyz)
    adj = [[] for _ in range(n)]
    # For each endpoint, record the opposite endpoint of its current path.
    other = np.arange(n)
    gain = np.logaddexp(odds[:, 0], odds[:, 1]) - penalty

    def fits(a, b):
        if not adj[a]:
            return True
        x = xyz[adj[a][0][0]] - xyz[a]
        y = xyz[b] - xyz[a]
        return x @ y <= 0.35 * np.linalg.norm(x) * np.linalg.norm(y)

    for k in np.argsort(-gain, kind="stable"):
        if gain[k] <= 0:
            break
        a, b = pair[k]
        if len(adj[a]) >= 2 or len(adj[b]) >= 2 or other[a] == b or not fits(a, b) or not fits(b, a):
            continue
        left, right = other[a], other[b]
        other[left], other[right] = right, left
        bias = odds[k, 0] - odds[k, 1]
        adj[a].append((b, bias))
        adj[b].append((a, -bias))
    found = []
    for start, links in enumerate(adj):
        if len(links) != 1 or other[start] < start:
            continue
        path = [start]
        margin = 0.0
        prev, cur = -1, start
        while True:
            step = next(((j, m) for j, m in adj[cur] if j != prev), None)
            if step is None:
                break
            prev, cur = cur, step[0]
            path.append(cur)
            margin += step[1]
        if len(path) >= 3:
            found.append(path if margin >= 0 else path[::-1])
    return found


def supported(r, u, strength, distance, confidence=None, packed=None):
    """Downweight joins involving unlikely sites and orient once per chain."""
    ix, pair, odds, d = edges(r) if packed is None else packed
    if len(pair) < 2:
        return []
    p = (r["keep"] if confidence is None else confidence)[ix]
    penalty = distance * ((d - 3.8) / 0.55) ** 2 - 2 * u
    penalty -= strength * np.log(np.maximum(p[pair], 1e-6)).sum(axis=1)
    return [ix[g].tolist() for g in assemble(r["pos"][ix], pair, odds, penalty)]


def describe(g, c, vol, sp, res, fs):
    """Input sites share detector indices. Each side has eight directional features."""
    ids = np.concatenate(fs)
    chain = np.repeat(np.arange(len(fs)), list(map(len, fs)))
    ca = g["pos"][ids].astype(float)
    ix = np.flatnonzero(c["score"] >= 0.05)[ids]
    shift = ca - c["ca"][ix]
    trace = {
        "ca": ca,
        "keep": g["keep"][ids],
        "sp": sp,
        "res": res,
        "aa_prob": c["aa_prob"][ix],
        "n": c["n"][ix] + shift,
        "c": c["c"][ix] + shift,
    }
    geo, grid, basis = ctx.observe(trace, c, vol)
    x = ctx.features(geo, grid)
    n = len(g["pos"])
    keys = g["src"].astype(np.int64) * n + g["dst"]
    sides = []
    for sign in (-1, 1):
        j = np.arange(len(ids)) + sign
        ok = (j >= 0) & (j < len(ids)) & (chain == chain[j.clip(0, len(ids) - 1)])
        a = ids[ok]
        b = ids[j[ok]]
        ij = np.searchsorted(keys, a * n + b)
        ji = np.searchsorted(keys, b * n + a)
        if not np.array_equal(keys[ij], a * n + b) or not np.array_equal(keys[ji], b * n + a):
            raise ValueError("Unknown edge")
        delta = ca[j[ok]] - ca[ok]
        f = np.zeros((len(ca), 8), "f")
        f[ok] = np.column_stack(
            [
                np.einsum("bi,bij->bj", delta, basis[ok]),
                np.linalg.norm(delta, axis=1),
                g["ls"][ij],
                g["lp"][ij],
                g["ls"][ji],
                g["lp"][ji],
            ]
        )
        sides.append(f)
    return ca, chain, np.column_stack((x, g["lns"][ids], g["lnp"][ids], *sides)).astype("f")


def reverse(x):
    return torch.cat((x[..., :-16], x[..., -8:], x[..., -16:-8]), -1).flip(1)


class Scorer(nn.Module):
    width = 5

    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.site = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU())
        self.window = nn.Sequential(nn.Linear(5 * 65, 96), nn.SiLU(), nn.Linear(96, 5))

    def one(self, x, m):
        h = self.site(((x - self.mean) / self.sd).clamp(-6, 6)) * m[..., None]
        return self.window(torch.cat((h, m.float()[..., None]), -1).flatten(1))

    def forward(self, x, mask):
        a = self.one(x, mask)
        b = self.one(reverse(x), mask.flip(1))
        return (a + b[:, [0, 1, 2, 4, 3]]) * 0.5


def orient(chain, q, threshold):
    ordered = []
    for f in ctx.groups(chain):
        if len(f) < 3 or q[f, 2].mean() < threshold:
            continue
        cores = q[f[1:-1], 3:5].sum(axis=0)
        ordered.append(f if cores[0] >= cores[1] else f[::-1])
    return ordered


B2 = "7b219f9ae2c70c7e5bcccded6472610b379ce89e073c91d409ae9e9b9a711b99"
TRAINING_GRAPH = "2c370c3c6bd3b370e897eb9c8ff30642bbadfeb0eceeaf5557eed70e2c0a75ae"


def load(path, weights):
    from .safeload import torch_load

    return _scorer(torch_load(str(path), map_location="cpu"), weights)


def load_bundle(path, weights):
    """Read the operating point and scorer paired with this model's graph."""
    from .safeload import torch_load

    data = torch_load(str(path), map_location="cpu").get("ca_trace", {})
    cut = data.get("min_support")
    graph = weights.info["provenance"].get("stage2_sha256")
    if (
        data.get("format") != 1
        or not graph
        or data.get("graph_sha256") != graph
        or not isinstance(cut, float)
        or not 0 <= cut <= 1
    ):
        raise ValueError("Invalid low-resolution C-alpha model or graph mismatch")
    return _scorer(data.get("ranker", {}), weights), cut


def _scorer(ck, weights):
    if weights.info["provenance"].get("detector_sha256") != B2 or weights.stage2.floor != 0.05:
        raise ValueError("Path scorer requires a B2 detector and a graph trained at floor 0.05")
    if ck.get("format") != 1 or ck.get("sha") != TRAINING_GRAPH or ck.get("width") != 427:
        raise ValueError("Invalid Structor backbone scorer checkpoint")
    m = Scorer(427)
    m.load_state_dict(ck["state"])
    return m.eval()


def ranked(g, c, vol, sp, res, model, threshold):
    """Return original graph indices. Score and orient complete fragments only."""
    fs = supported(g, 2.25, 1.0, 0)
    if not fs:
        return []
    _, chain, x = describe(g, c, vol, sp, res, fs)
    q = ctx.infer(model, x, chain)
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite fragment scores")
    ids = np.concatenate(fs)
    return [ids[f].tolist() for f in orient(chain, 1 / (1 + np.exp(-q.clip(-50, 50))), threshold)]


def _sharp_outliers(pos, chain):
    d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    return (np.diff(chain) == 0) & ((d < 2.8) | (d > 4.5))


def blend_sharp(base, pos, keep, chain, fraction=0.5):
    """Average close mutual matches without introducing new out-of-range links."""
    from scipy.spatial import cKDTree

    result = base.copy()
    if not len(base) or not len(pos):
        return result
    d, neighbor = cKDTree(pos).query(base)
    reverse = cKDTree(base).query(pos)[1]
    ok = (d <= 1.5) & (keep[neighbor] >= 0.5) & (reverse[neighbor] == np.arange(len(base)))
    result[ok] += fraction * (pos[neighbor[ok]] - base[ok])
    # Reverting an endpoint can expose another stretched link next to it.
    original = _sharp_outliers(base, chain)
    while True:
        bad = np.flatnonzero(_sharp_outliers(result, chain) & ~original)
        if not len(bad):
            return result
        result[bad], result[bad + 1] = base[bad], base[bad + 1]
