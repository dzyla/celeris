# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.


"""Rank-aware complete state maps for held-out particles (ModeMaps kind "kernel", kernel_method "ranked").

The default kernel_method for particle-UID targets (measured numbers: modes.ModeMapsSettings.kernel_method). Policy
"M": on three frozen covariance fits (the union of both halves and each half alone, each
at the rank its own held-out images choose - covariance_reconstruction.fit_family) every target gets ONE complete map,
chosen among three alternatives on held-out neighbouring images, never on the target's own image:

  S  the selected linear map: union mean + the target's posterior coordinates on the selected modes;
  I  the innovation: S + the neighbourhood's residual detail, R = mean of the two halves' local raw maps minus the
     linear map at the neighbourhood centre, shrunk shell by shell by a Wiener gain from the two halves' residuals
     (each half against its own centre: no union map enters the gain);
  W  the direct local map: the two halves' local constant reconstructions combined by their FSC.

Choice: the smallest mean held-out excess error (|s x|^2 - 2 Re(y* s x) over the prediction annulus, contrast s fitted
below it, as the scorer) on a screening fold; S wins a tie. A local winner (I or W) is kept only if it is also better
than S in both halves of a disjoint audit fold. W is in addition kept only if its mean excess error is negative - it
beats a zero prediction - in all four groups (two screen halves, two audit halves); otherwise S (Phase M: W replacing
the whole map on a lower annular error alone removed well-estimated detail inside the fitted band). At union rank zero
every target gets the same upsampled training mean (one tensor, hashed): no motion, no states.

Local constant reconstruction follows Gilles & Singer (RECOVAR, PNAS 2025, doi 10.1073/pnas.2419140122); their
code was not consulted. Prefix selection, the shared null map, the residual estimator and the whole-map choice
are Celeris's own, on fixed poses; none updates a component through coordinate-weighted projection and
back-projection, refines poses or learns deformations.
"""
import hashlib
import math
from types import SimpleNamespace

import numpy as np
import torch

from . import covariance_reconstruction as cr, modes

POLICY = "M"          # recorded in each map's record (summary kernel_maps[].policy)
MIN_ROWS = 4          # held-out rows needed in every half of both folds, else S
HELD_OUT_ROWS = 96    # held-out neighbours of a target per half of each fold (screen, audit), at any output box


# ------------------------------------------------------------------------------------------------ the alternatives
def shells(v):
    """Rounded shell index of each point on a real FFT grid."""
    b = v.shape[-1]
    k = torch.fft.fftfreq(b, device=v.device)*b
    return (k[:, None, None]**2 + k[None, :, None]**2 + k[None, None, :b//2+1]**2).sqrt().round().long()


def linear(p, fit, code):
    """The linear map of a fit at coordinates code, on the output grid."""
    v = fit.model["mean"]
    if fit.rank:
        values = torch.as_tensor(code, device=v.device)*fit.model["sd"].to(v.device)
        v = v+torch.einsum("k,kxyz->xyz", values, fit.model["basis"])
    return modes.upsample(v, p.output)


def scaled(v, ref, low):
    """v in ref's units: the least-squares (nonnegative) scale over the low shells, per half before differencing."""
    x, y = torch.fft.rfftn(v)[low], torch.fft.rfftn(ref)[low]
    return v*((x.conj()*y).real.sum()/x.abs().square().sum().clamp_min(1e-30)).clamp_min(0.)


def gain(left, right, index, *, stats=None):
    """Wiener coefficient for the mean residual from two independent half residuals, adjacent shells pooled."""
    b = len(left)
    x, y = torch.fft.rfftn(left), torch.fft.rfftn(right)
    # Real FFT omits one copy except on the DC and (even box) Nyquist planes.
    mult = left.new_full((b//2+1,), 2.)
    mult[0] = 1.
    if b % 2 == 0:
        mult[-1] = 1.

    def pool(power):
        sums = left.new_zeros(b).scatter_add_(0, index.flatten(), (power*mult).flatten())
        sums[0] = 0.
        sums[b//2:] = 0.
        return torch.nn.functional.avg_pool1d(sums[None, None], 3, 1, 1)[0, 0]

    cross = pool((x.conj()*y).real)
    signal = cross.clamp_min(0.)
    noise = pool((x-y).abs().square())*.25
    if stats is not None:
        stats.update(cross=cross[:b//2].tolist(), noise=noise[:b//2].tolist())
    g = signal/(signal+noise).clamp_min(1e-30)
    g[0] = 0.
    g[b//2:] = 0.
    return g


def transport(base, centre, raw, low, index, g):
    """At unit gain this translates the local map by the linear motion from centre to target."""
    residual = scaled(raw, centre, low)-centre
    return base+torch.fft.irfftn(torch.fft.rfftn(residual)*g[index], s=base.shape)


def _estimate(p, train, ids, w, width):
    return dict(raw=cr.raw_map(p, train[ids], w), k=len(ids), width=width, effective=float(w.sum()**2/(w@w)))


def alternatives(p, families, parts, queries, count, full):
    """Per target: {wide: (W, sphere, meta, halves), linear: (S, ..), innovation: (I, None, info, None)}. Each fit
    in families / full is used in its selected space throughout (centres, neighbours, residual spectrum)."""
    train = np.concatenate([part[0] for part in parts])
    rank = np.concatenate([part[1] for part in parts])
    rows = np.concatenate([train, rank, queries, *(part[2] for part in parts)])
    if (len(families) != 2 or len(parts) != 2 or not len(queries) or count < 1
            or len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= len(p.idx)):
        raise ValueError("Expected two independent halves and disjoint targets")
    ref = full.selected
    if (not np.array_equal(np.sort(ref.train), np.sort(train))
            or not np.array_equal(np.sort(ref.rank_validation), np.sort(rank))):
        raise ValueError("Full fit must match both training and rank panels")
    for family, (tr, vr, _) in zip(families, parts):
        fit = family.selected
        if not np.array_equal(fit.train, tr) or not np.array_equal(fit.rank_validation, vr):
            raise ValueError("Model does not match its training half")

    pos = np.full(len(p.idx), -1, dtype=int)
    pos[ref.train] = np.arange(len(train))
    codes = cr.embed(p, ref, queries)['z']
    anchors = [cr.embed(p, f.selected, queries)['z'] for f in families]
    for j, code in enumerate(codes):
        base = linear(p, ref, code)
        if j == 0:
            index = shells(base)
            low = (index > 0) & (index <= max(2, math.floor(.5*p.limit)))
        pair, centres, joint = [], [], []
        for family, z in zip(families, anchors):
            fit = family.selected
            if fit.rank:
                ids, w, width = cr.neighbors(fit.z, z[j], min(count, len(fit.train)))
            else:
                ids, w, width = np.arange(len(fit.train)), np.ones(len(fit.train), np.float32), None
            pair.append(_estimate(p, fit.train, ids, w, width))
            weights = w/w.sum()
            centres.append(linear(p, fit, weights @ fit.z[ids]))
            joint.append(weights @ ref.z[pos[fit.train[ids]]])
        v, mask, meta = cr.combine(p, *pair)
        # No full-fit map enters either half residual. Common coordinates enter only the final sum.
        residuals = [scaled(r['raw']*mask, c, low)-c for r, c in zip(pair, centres)]
        info = {}
        g = gain(*residuals, index, stats=info)
        centre = linear(p, ref, .5*(joint[0]+joint[1]))
        raw = .5*(pair[0]['raw']+pair[1]['raw'])*mask
        out = transport(base, centre, raw, low, index, g)
        info.update(gain=g[:p.output//2].tolist(), use_kernel=bool(g.any()),
                    centroid_distance=float(np.linalg.norm(code-.5*(joint[0]+joint[1]))))
        yield dict(wide=(v, mask, meta, pair), linear=(base, None, {}, None), innovation=(out, None, info, None))


# ---------------------------------------------------------------------------------------------------- the choice
def risk(p, choices, halves):
    """Mean held-out excess error per half (equal weight per half), with the final scorer's contrast fit and
    continuous prediction annulus."""
    rows = np.concatenate(halves)
    result = {}
    for name, v in choices.items():
        errors = cr.prediction_error(p, v, rows).astype(float)
        if not np.isfinite(errors).all():
            raise ValueError('Nonfinite map validation')
        result[name] = [float(x.mean()) for x in np.split(errors, [len(halves[0])])]
    return result


def beats_zero(info):
    """W's four held-out group means (screen and audit, both halves) all finite and negative."""
    for fold in ('screen', 'audit'):
        pair = info.get(fold, {}).get('local')
        if pair is None or len(pair) != 2 or any(x is None or not math.isfinite(x) or x >= 0 for x in pair):
            return False
    return True


def choose(p, choices, screen, audit):
    """Policy M. Select once on the screen, audit only that pair; linear (S) wins a tie and is the fallback. info:
    choice (the map returned), proposal (the screen's winner), screen / audit risks, and for a local winner
    `audit_passed`; for W `beats_zero` (the zero check that decides it)."""
    info = dict(choice='linear', policy=POLICY)
    if min(map(len, [*screen, *audit])) < MIN_ROWS:
        return dict(info, reason='insufficient support')
    scores = info['screen'] = risk(p, choices, screen)
    pick = min(scores, key=lambda k: (sum(scores[k]), k != 'linear'))
    info['proposal'] = pick
    if pick != 'linear':
        check = info['audit'] = risk(p, {k: choices[k] for k in ('linear', pick)}, audit)
        info['audit_passed'] = all(x < y for x, y in zip(check[pick], check['linear']))
        if info['audit_passed']:
            info['choice'] = pick
        if pick == 'local':
            info['beats_zero'] = beats_zero(info)
            if not info['beats_zero']:
                info['choice'] = 'linear'
    return info


def reconstructions(p, families, parts, queries, count, full, *, save_candidate=None):
    """Yield (maps, info) per target: maps holds linear (S), innovation (I), local (W) and ranked (the chosen one,
    the same tensor). The selector never sees a target's own image. families: the two halves' fit families, full the
    union's (covariance_reconstruction.fit_family); parts: covariance_reconstruction.split."""
    rows = np.concatenate([queries, *(ids for part in parts for ids in part)])
    if (len(parts) != 2 or not len(queries) or len(np.unique(rows)) != len(rows)
            or rows.min() < 0 or rows.max() >= len(p.idx)):
        raise ValueError("Targets must be disjoint from both halves' fitting and validation rows")
    ref = full.selected
    if not ref.rank:
        shared = modes.upsample(ref.model['mean'], p.output)
        digest = hashlib.sha256(memoryview(shared.detach().cpu().contiguous().numpy()).cast('B')).hexdigest()
        info = dict(choice='shared', policy=POLICY, shared_sha256=digest, motion=False, states=[])
        for _ in queries:
            yield dict.fromkeys(('linear', 'innovation', 'local', 'ranked'), shared), info
        return

    # Present only selected fits to the residual estimator: both centroid systems, the query, the residual power and
    # the additive baseline use the selected posteriors.
    def selected(f):
        return SimpleNamespace(selected=f.selected, default=f.selected)

    codes = cr.embed(p, ref, queries)['z']
    # The same number of held-out rows at every output box (as measured: 96 per fold half); prediction_error projects
    # them in batches that fit the GPU.
    limit = HELD_OUT_ROWS
    folds = []
    for step in (0, 1):
        halves = []
        for _, _, part in parts:
            ids = part[step::2]
            halves.append((ids, cr.embed(p, ref, ids)['z'] if len(ids) > limit else None))
        folds.append(halves)

    def near(fold, code):
        return [ids if z is None else ids[cr.neighbors(z, code, limit)[0]] for ids, z in fold]

    stream = alternatives(p, list(map(selected, families)), parts, queries, count, selected(full))
    for i, (code, maps) in enumerate(zip(codes, stream, strict=True)):
        v, sphere, meta, pair = maps['wide']
        if save_candidate is not None:
            save_candidate(i, v, sphere, pair)
        choices = dict(linear=maps['linear'][0], innovation=maps['innovation'][0], local=v*sphere)
        screen, audit = [near(fold, code) for fold in folds]
        info = choose(p, choices, screen, audit)
        info.update(local=meta, residual=maps['innovation'][2], screen_rows=[x.tolist() for x in screen],
                    audit_rows=[x.tolist() for x in audit])
        choices['ranked'] = choices[info['choice']]
        yield choices, info
