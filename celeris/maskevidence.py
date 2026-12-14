# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Which alignment mask fits the particles better, measured on frequencies the alignment did not use (research).

refine_particles' membrane check turns on a graded alignment mask for the rest of a run. This module compares reference
variants (plain solvent mask, graded, graded with its low frequencies given back) at one iteration, on a sample of the
particles: each particle is aligned to each variant of its own half's reference with one part of the Fourier shells, and
the pose found is scored on the shells left out, against the other half's plain reference. The noise of the left-out
shells took no part in choosing the pose and the other half's map does not hold the particle, so a higher score means a
better pose and not a closer fit of noise. The scores are paired: the same particles, shells and scoring map for
every variant.
"""
from __future__ import annotations

import math

import torch

from .engine import ctf_2d, freqs, has_bfactor

TWO_PI = 2 * math.pi
OUT = 1e30                      # noise variance of a shell left out (its weight 1 / sigma2 is then nothing)


def shell_blocks(k_top: int, width: int, gap: int) -> torch.Tensor:
    """Block number of each shell 0 .. k_top: consecutive blocks of `width` shells with `gap` shells between them that
    belong to none (-1; the soft circle about an image mixes neighbouring shells); shell 0 belongs to none."""
    out = torch.full((k_top + 1,), -1, dtype=torch.long)
    k, b = 1, 0
    while k <= k_top:
        out[k:min(k_top + 1, k + width)] = b
        k += width + gap
        b += 1
    return out


def splits(k_top: int, k_half: float, width: int, gap: int) -> dict:
    """{name: (shells aligned with, shells scored)}: boolean masks over shells 0 .. k_top. even / odd: the blocks of
    shell_blocks alternate; low: aligned below k_half, scored above it."""
    bl = shell_blocks(k_top, width, gap)
    k = torch.arange(k_top + 1)
    e, o = (bl >= 0) & (bl % 2 == 0), (bl >= 0) & (bl % 2 == 1)
    return dict(even=(e, o), odd=(o, e), low=((k >= 1) & (k <= k_half), k > k_half + gap))


def masked_sigma2(sigma2: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """sigma2 with every shell outside keep (bool over shells 0 .. k_top; later shells are outside) left out."""
    s = torch.full_like(sigma2, OUT)
    m = torch.nonzero(keep).squeeze(1).to(sigma2.device)
    m = m[m < len(sigma2)]
    s[m] = sigma2[m]
    return s


def shell_scores(clf, idx, A, t, refs, half, sigma2, box: int, k_top: int, scales=None, chunk: int = 512):
    """The log-likelihood terms of one pose per particle, shell by shell: (cross (n, k_top + 1), power (n, k_top + 1)),
    score_poses' objective = cross - power summed over the shells. half: the reference each particle is scored with."""
    dev, box_a, b = clf.dev, clf.box_a, box
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    sh = torch.round(kr).long()
    band = (kr >= 1) & (sh <= k_top)
    fxb, fyb = fx[None, :].expand_as(kr)[band], fy[:, None].expand_as(kr)[band]
    w = torch.where(fxb == 0, 0.5, 1.0) / sigma2.to(dev)[sh[band]]
    shb = sh[band]
    n = len(idx)
    cr, pw = torch.zeros(n, k_top + 1), torch.zeros(n, k_top + 1)
    half = half.cpu()
    for h in (0, 1):
        rows = torch.nonzero(half == h).squeeze(1)
        for i in range(0, len(rows), chunk):
            r = rows[i:i + chunk]
            j = idx[r]
            x = clf._fetch_align(j, dev, b, kmax=float(k_top))
            c = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))[:, band]
            if scales is not None:
                c = c * scales[r.to(scales.device)].to(dev)[:, None]
            tt = t[r.to(t.device)].to(dev).float()
            e = torch.exp(-1j * (TWO_PI / box_a) * (fxb[None] * tt[:, :1] + fyb[None] * tt[:, 1:]))
            P = refs[h].project(A[r.to(A.device)].to(dev).float(), band).reshape(len(r), -1) * c
            xc = (x[:, band].conj() * e * P).real * w
            pp = 0.5 * (P.real ** 2 + P.imag ** 2) * w
            z = torch.zeros(len(r), k_top + 1, device=dev)
            cr[r] = z.index_add(1, shb, xc.float()).cpu()
            pw[r] = z.index_add(1, shb, pp.float()).cpu()
    return cr, pw


def local_window(clf, idx, A, t, refs, half, sigma2, res_a: float, diam_a: float, box: int, scales=None):
    """Each particle's best pose within +-1.2 angular resolution elements and +-res/2 of its pose, the window searched
    whole and then finer (3 levels): (A, t) on the host."""
    from . import abinitio as ab
    s = 0.6 * math.degrees(2 * res_a / diam_a)
    A, t = A.cpu().float(), t.cpu().float()
    for lv, (nr, ns, sd, st) in enumerate(((2, 2, s, res_a / 4), (1, 1, s / 2, res_a / 8), (1, 1, s / 4, res_a / 16))):
        R = (ab.rotz(torch.arange(-nr, nr + 1, dtype=torch.float32) * sd)[:, None]
             @ ab.local_rotations(sd, nr)[None]).reshape(-1, 3, 3)
        g = torch.arange(-ns, ns + 1, dtype=torch.float32) * st
        sh = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
        c = ab._Cands(A[:, None], R)
        _, A, t = ab.score_poses_multi(clf, idx, c, t, refs, half, res_a, sigma2=sigma2, box=box, shifts=sh,
                                       particle_scales=scales, reduce=ab._best_of(c))
    return A, t


def basin(clf, idx, A, t, refs, half, sigma2, res_a: float, diam_a: float, box: int, ops=None, scales=None, opts=None):
    """Each particle's best pose over all orientations, shifts near its own (fastsearch.bounded_search): (A, t)."""
    from . import abinitio as ab, fastsearch as fs
    step = ab.global_step(res_a, diam_a, n_ops=len(ops) if ops is not None else 1)
    Ac, _, _, tc = fs.bounded_search_multi(clf, idx, A, t, refs, half, res_a, step, sigma2, particle_scales=scales,
                                           box=box, log=lambda *_: None, ops=ops, opts=opts)
    return Ac.cpu(), tc.cpu()


def variant_refs(maps, masks, fractions, apix: float, res_a: float, b: int, rb: int, dev, floor: float = 0.6,
                 names=("plain", "graded", "band2")) -> dict:
    """{name: [reference of half 0, of half 1]}: the halves' regularised maps under each alignment mask, on box rb."""
    from . import abinitio as ab
    out = {}
    for nm in names:
        rs = []
        for h in (0, 1):
            if nm == "plain":
                x = maps[h] * masks[h]
            else:
                x, _ = ab.graded_reference(maps[h], masks[h], floor + (1 - floor) * fractions[h], apix,
                                           2.0 * res_a if nm == "band2" else 0.0)
            v = ab.Volume(rb, dev, pad=2, grid_correct=True, spectrum=False)
            v.set_real(ab._to_box(x, rb, dev) * (rb / b) ** 2)
            rs.append(v.projection_layout())
            del x, v
        out[nm] = rs
    return out


def paired(d: torch.Tensor) -> tuple:
    """(mean, standard error) of paired differences."""
    d = d.double()
    return float(d.mean()), float(d.std() / math.sqrt(max(1, len(d))))


SAMPLE = 20_000                 # particles compared (all of a smaller set)
AGAINST_SE = 2.0                # the graded mask is refused when it is worse than the plain one by this many standard errors


def graded_against_plain(clf, idx, half, A, t, maps, masks, fractions, res_a: float, sigma2, b: int, diam_a: float,
                         floor: float, scales=None, sample: int = SAMPLE, seed: int = 11) -> dict:
    """The graded alignment mask (weight floor + (1 - floor) x signal fraction) against the plain solvent mask: a random
    sample of the particles aligned to each reference of their own half with the frequencies below 1 / (2 res_a) (the
    window of local_window about the pose A (n, 3, 3), t (n, 2)), the poses scored at the frequencies above it, to
    1 / res_a, against the other half's plain reference. {diff (graded - plain, mean per particle, half
    log-likelihood), se, n, against (diff < -AGAINST_SE x se)}. maps / masks / fractions: per half, box b."""
    dev, box_a = clf.dev, clf.box_a
    n = len(A)
    pick = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:int(sample)].sort().values
    at = lambda x: x[pick.to(x.device)]                                         # noqa: E731
    ix, hf, A0, t0 = at(idx).cpu(), at(half).cpu().long(), at(A).float(), at(t).float()
    sc = None if scales is None else at(scales)
    k_top, k_low = int(box_a / res_a), box_a / (2 * res_a)
    gap = max(1, int(round(box_a / (1.5 * diam_a))))
    rb = min(b, 2 * (k_top + 8))
    s2 = sigma2.to(dev)
    k = torch.arange(k_top + 1)
    s_al = masked_sigma2(s2, (k >= 1) & (k <= k_low))
    held = k > k_low + gap
    if not bool(held.any()) or int(k_low) < 2:
        return {}
    refs = variant_refs(maps, masks, fractions, box_a / b, res_a, b, rb, dev, floor=floor, names=("plain", "graded"))
    L = {}
    for nm in ("plain", "graded"):
        Ab, tb = local_window(clf, ix, A0, t0, refs[nm], hf, s_al, 2 * res_a, diam_a, rb, scales=sc)
        cr, pw = shell_scores(clf, ix, Ab, tb, refs["plain"], 1 - hf, s2, rb, k_top, scales=sc)
        L[nm] = (cr - pw)[:, held].sum(1)
    m, se = paired(L["graded"] - L["plain"])
    return dict(diff=round(m, 5), se=round(se, 5), n=len(pick), aligned_to_a=round(2 * res_a, 2), scored_to_a=round(res_a, 2),
                against=bool(m < -AGAINST_SE * se))
