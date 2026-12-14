# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Active sets in the converged iterations of a 3D refinement (refine_particles active_set; Refine3D active_set).

Once the poses have settled at the finest angular step, the refinement goes on with passes over every particle until
few of them still move. Whether such a pass still improves the map depends on the set: on some every pass gains, on
others the poses only wander within their flat posteriors and the map gets no better, or worse. With an active set
that is measured on a share of the particles before the others are searched:

- a **probe** searches one block of a random partition of the particles (chunks of consecutive particles, which the
  store reads as runs; another block every time). The others keep their pose, their scored support, their contrast
  scale and their place in the half maps;
- the half maps' accumulators are kept between reconstructions, and the reconstruction after the probe replaces the
  terms of the particles it searched - the insertion a particle had is taken out with the opposite weight and its new
  one put in (`delta`). This is incremental expectation-maximisation (Neal & Hinton 1998): the references are made
  from every particle after the block;
- the half maps' FSC in one mask and one band, before and after the probe, gives the probe's gain; scaled to the
  whole set (gain / share) it is what a pass over every particle would be expected to add. Above `gain` the other
  particles are searched as well (the **rest** of the pass) and the next probe follows; at or under it the poses have
  converged and the hard refinement ends - a share of one pass was spent to find that out, not a pass.

What stays as the last pass over every particle left it while a probe or a rest is searched: the noise spectra and the
median of the contrast scales (the searched particles' scales are divided by it). The gold-standard split is untouched:
a block holds particles of both half sets, each searched against its own half's reference and inserted into its own
half's accumulators, and the judge compares the two half maps.
"""
from __future__ import annotations

import math

import torch

DEFAULTS = dict(
    share=0.25,         # the share of the particles a probe searches
    sweeps=0,           # the most passes over every particle (probe + rest) after the first pass at the finest step;
                        # 0: as many as the iterations left allow (n_iter). The probes begin only where two or more
                        # such passes could follow
    judge=True,         # the rest of a pass follows its probe only when the probe's gain in the half maps' FSC, scaled
                        # to all particles, is above `gain`. False: always (the passes are then only split in two)
    gain=0.001,
    min_particles=0,    # sets smaller than this are refined as without the option
    keep=True,          # the half maps' accumulators are kept between the reconstructions and only the particles whose
                        # insertion changed are inserted (delta); False: every particle inserted at each reconstruction
                        # (and no judge: the passes go on as without the option, in two parts)
    rebuild=0.5,        # (keep) with more than this share of the particles changed, the accumulators are made anew
    seed=11,
)


def settings(active) -> dict | None:
    """refine_particles' active_set argument (None / False / 0: off; True; a share in (0, 1); a dict over DEFAULTS)
    as a full dict with `blocks` (passes per sweep); None when off."""
    if not active:
        return None
    a = dict(DEFAULTS)
    if isinstance(active, dict):
        unknown = set(active) - set(a)
        if unknown:
            raise ValueError(f"active_set: unknown settings {sorted(unknown)}")
        a.update(active)
    elif active is not True:
        a["share"] = float(active)
    a["share"] = float(a["share"])
    if not 0.0 < a["share"] < 1.0:
        return None
    a["blocks"] = int(math.ceil(1.0 / a["share"] - 1e-9))
    return a


def blocks(half: torch.Tensor, n_blocks: int, seed: int = 11, chunk: int | None = None) -> torch.Tensor:
    """(n,) block of every particle, 0 .. n_blocks - 1: a random partition of chunks of consecutive particles (chunk:
    their length; None: n / (8 n_blocks), 1 to 2048), so a block's particles are read from the store as runs. Chunks
    are dealt to the blocks in a random order, one after the other, so the blocks differ by at most one chunk; with
    chunk 1 the partition is drawn inside each half set and every block holds the same share of both."""
    half = torch.as_tensor(half).long().cpu()
    n, nb = len(half), int(n_blocks)
    g = torch.Generator().manual_seed(int(seed))
    c = int(chunk) if chunk else max(1, min(2048, n // (8 * nb)))
    if c <= 1:
        out = torch.zeros(n, dtype=torch.long)
        for h in torch.unique(half).tolist():
            w = torch.nonzero(half == h).squeeze(1)
            out[w[torch.randperm(len(w), generator=g)]] = torch.arange(len(w)) % nb
        return out
    n_ch = (n + c - 1) // c
    of = torch.empty(n_ch, dtype=torch.long)
    of[torch.randperm(n_ch, generator=g)] = torch.arange(n_ch) % nb
    return of[torch.arange(n) // c]


def pick(block: torch.Tensor, k: int, n_blocks: int, mover: torch.Tensor | None = None):
    """The rows pass k searches: block k mod n_blocks, and (mover given) every row that left the grid centre in its
    last search. Returns (rows, sorted; weight (len(rows),): how many particles each stands for when a share of the
    searched rows is extrapolated to the set - 1 for a row searched as a mover, the stratum's size over its sample for
    the block's other rows)."""
    inb = block == (int(k) % int(n_blocks))
    if mover is None:
        rows = torch.nonzero(inb).squeeze(1)
        w = torch.full((len(rows),), len(block) / max(1, len(rows)), dtype=torch.float32, device=rows.device)
        return rows, w
    mover = mover.to(block.device).bool()
    rows = torch.nonzero(inb | mover).squeeze(1)
    still = ~mover
    n_still, n_samp = int(still.sum()), int((inb & still).sum())
    w = torch.where(mover[rows], torch.ones(len(rows), device=rows.device),
                    torch.full((len(rows),), n_still / max(1, n_samp), device=rows.device))
    return rows, w.float()


def delta(rec: dict | None, A: torch.Tensor, t: torch.Tensor, wv: torch.Tensor, wd: torch.Tensor,
          rebuild: float = 0.5, tol_w: float = 0.0, tol_t: float = 0.0, tol_a: float = 0.0):
    """What a reconstruction with kept accumulators inserts. A (n, K, 3, 3), t (n, K, 2), wv, wd (n, K): every
    particle's insertion now (its K support points: rotation, shift, the weights of the value and of ctf^2; wd 0: the
    point is left out). rec: the same four as the accumulators hold them (None: they hold nothing).
    Returns (rows, Ar, tr, vr, dr, rec_new, info): the particles to insert and their points - for a changed particle
    its recorded points with the opposite weights, then its new ones (2K points); for empty or rebuilt accumulators
    every particle with a point, at its new points (K) - and the record afterwards. info: n (particles), changed,
    rebuilt (the accumulators must be cleared first). A particle counts as changed when any point that carries weight
    in either differs (by more than the tolerances)."""
    n = len(wd)
    new = dict(A=A.clone(), t=t.clone(), wv=wv.clone(), wd=wd.clone())
    fresh = rec is None or rec["wd"].shape != wd.shape
    if not fresh:
        live = (wd != 0) | (rec["wd"] != 0)
        dif = ((A - rec["A"]).abs().flatten(2).amax(2) > tol_a) | ((t - rec["t"]).abs().amax(2) > tol_t) \
            | ((wv - rec["wv"]).abs() > tol_w) | ((wd - rec["wd"]).abs() > tol_w)
        ch = (dif & live).any(1)
        n_ch = int(ch.sum())
        fresh = n_ch > float(rebuild) * n
    if fresh:
        rows = torch.nonzero((wd != 0).any(1)).squeeze(1)
        return rows, A[rows], t[rows], wv[rows], wd[rows], new, dict(n=n, changed=int(len(rows)), rebuilt=True)
    rows = torch.nonzero(ch).squeeze(1)
    Ar = torch.cat([rec["A"][rows], A[rows]], 1)
    tr = torch.cat([rec["t"][rows], t[rows]], 1)
    vr = torch.cat([-rec["wv"][rows], wv[rows]], 1)
    dr = torch.cat([-rec["wd"][rows], wd[rows]], 1)
    if tol_w > 0 or tol_t > 0 or tol_a > 0:         # unchanged rows stay as the accumulators hold them
        keep = ~ch
        for k_ in new:
            new[k_][keep] = rec[k_][keep]
    return rows, Ar, tr, vr, dr, new, dict(n=n, changed=n_ch, rebuilt=False)


def extrapolate(off: torch.Tensor, weight: torch.Tensor) -> float:
    """The number of particles of the whole set off the grid centre, from the searched rows' counts `off` (per row:
    0, 0.5 or 1 - rotation and shift each count a half) and their weights (pick)."""
    return float((off.float() * weight.to(off.device)).sum())
