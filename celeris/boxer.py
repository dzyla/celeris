# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An interactive, non-neural particle detector built from accepted and rejected examples.

Particle templates propose evidence; rotationally invariant image statistics and a bank of rejected examples
distinguish plausible particles from lookalikes. A small regularized linear discriminant is fitted locally.
Grouped cross-validation must improve discrimination before it is enabled. No pretrained weights are used.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from . import pathmap
from . import picking as pk

SCHEMA = 1
FEATURES = ("particle_match", "reject_match", "core", "shell", "core_energy", "log_power", "power_tail", "background")
MIN_POS, MIN_NEG = 20, 6
MAX_NEG = 400


def fingerprint(templates, apix):
    a = np.asarray(templates, dtype="<f4")
    return hashlib.sha256(a.tobytes() + np.asarray([round(float(apix), 4)], dtype="<f8").tobytes()).hexdigest()


def feature_maps(img, wa, score, var, rr, Fi, diameter_a, negatives=None, template_apix=None, batch=32):
    """Eight scalar maps. Keep maps separate to avoid an image-sized feature matrix or per-particle image crops."""
    if negatives is not None and len(negatives):
        reject = pk.template_score_maps(img, wa, diameter_a, negatives, template_apix, batch=batch,
                                        shared_stats=(var, rr, Fi))[0]
    else:
        reject = torch.zeros_like(score)
    def mean(radius, spectrum=Fi):
        kernel = (rr <= radius * diameter_a).float()
        return pk._conv(spectrum, kernel, img.shape) / kernel.sum().clamp_min(1)
    sd = var.sqrt()
    core, body, wide = mean(0.2), mean(0.45), mean(1.0)
    core_power = (mean(0.2, torch.fft.rfft2(img.square())) - core.square()).clamp_min(1e-6)
    log_power = torch.log(sd / sd.median().clamp_min(1e-6)).clamp(-4, 4)
    return (score, reject, (core - body) / sd, (body - wide) / sd,
            torch.log(core_power / var).clamp(-6, 6), log_power, log_power.square(), wide.abs())


def sample(maps, score, xy_a, wa, radius_a):
    """Features at each annotation's strongest raw-template response in a physical circular neighborhood."""
    xy = pk.xy_to_px(np.asarray(xy_a, np.float64).reshape(-1, 2), wa)
    out = np.empty((len(xy), len(maps)), np.float32)
    h, w = score.shape
    r = int(np.ceil(radius_a / min(float(wa), getattr(wa, "x", wa))))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (yy * float(wa)) ** 2 + (xx * getattr(wa, "x", wa)) ** 2 <= radius_a ** 2
    dy = torch.as_tensor(yy[disk], device=score.device)
    dx = torch.as_tensor(xx[disk], device=score.device)
    chunk = max(1, (1 << 18) // max(1, len(dx)))
    for i in range(0, len(xy), chunk):
        p = torch.as_tensor(np.round(xy[i:i + chunk]), device=score.device, dtype=torch.long)
        y, x = p[:, 1:2] + dy, p[:, 0:1] + dx
        valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        yc, xc = y.clamp(0, h - 1), x.clamp(0, w - 1)
        values = score[yc, xc].masked_fill(~valid, -float("inf"))
        best, j = values.max(1)
        k = torch.arange(len(p), device=score.device)
        yb, xb = yc[k, j], xc[k, j]
        rows = torch.stack([m[yb, xb] for m in maps], 1)
        rows[~torch.isfinite(best)] = float("nan")
        out[i:i + len(p)] = rows.cpu().numpy()
    return out


def _solve(x, y, penalty):
    """Class-balanced logistic regression with L2 regularization and monotonic template evidence."""
    from scipy.optimize import minimize
    center = np.median(x, axis=0)
    scale = np.maximum(np.std(x, axis=0), 0.05)
    z = np.clip((x - center) / scale, -8, 8)
    weight = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    def objective(theta):
        value = z @ theta[:-1] + theta[-1]
        loss = np.dot(weight, np.logaddexp(0, value) - y * value) + 0.5 * penalty * np.dot(theta[:-1], theta[:-1])
        prob = 1 / (1 + np.exp(-np.clip(value, -60, 60)))
        residual = weight * (prob - y)
        grad = np.r_[z.T @ residual + penalty * theta[:-1], residual.sum()]
        return loss, grad
    bounds = [(0, None), (None, 0)] + [(None, None)] * (x.shape[1] - 1)
    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                      options=dict(maxiter=150, ftol=1e-10))
    if not result.success or not np.isfinite(result.x).all():
        return None
    return dict(center=center.tolist(), scale=scale.tolist(), coef=result.x[:-1].tolist(), bias=float(result.x[-1]))


def predict(model, x):
    z = np.clip((x - model["center"]) / model["scale"], -8, 8)
    logit = z @ np.asarray(model["coef"]) + model["bias"]
    # A bounded quality factor modulates template evidence. This is a ranking score, not a calibrated probability.
    return np.clip(x[:, 0], 0, 1) / (1 + np.exp(-np.clip(logit, -60, 60)))


def score_map(model, maps):
    out = torch.full_like(maps[0], model["bias"])
    for m, c, s, w in zip(maps, model["center"], model["scale"], model["coef"]):
        if w:
            out.add_(((m - c) / s).clamp(-8, 8), alpha=w)
    return maps[0].clamp(0, 1) * out.sigmoid_()


def metrics(y, score):
    """Average precision and false acceptances at a threshold retaining >=90% of labelled positives."""
    order = np.argsort(-score, kind="stable")
    ys = y[order]
    # Evaluate tied scores together, avoiding annotation-order-dependent AP.
    ends = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(y) - 1]
    tp = np.cumsum(ys)[ends]
    ap = np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / y.sum()
    positives = np.sort(score[y])
    threshold = positives[int(np.floor(0.1 * (len(positives) - 1)))]
    return dict(ap=float(ap), false_accept=float(np.mean(score[~y] >= threshold)), threshold=float(threshold))


def fit(pos, neg, pos_groups, neg_groups):
    """Select a correction using out-of-fold predictions, or retain the original template score.

    Whole annotation groups stay together. Groups normally identify spatial blocks within micrographs; this
    checks the feature classifier, while template half-sets separately avoid matching an example to itself.
    """
    pos, neg = np.asarray(pos, float).reshape(-1, len(FEATURES)), np.asarray(neg, float).reshape(-1, len(FEATURES))
    x = np.concatenate([pos, neg])
    y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    groups = np.asarray(list(pos_groups) + list(neg_groups))
    valid = np.isfinite(x).all(1)
    if y[valid].sum() < MIN_POS or (~y[valid]).sum() < MIN_NEG:
        return None, None, dict(active=False, reason="more accepted and rejected examples needed")
    xv, yv, gv = x[valid], y[valid], groups[valid]
    unique = np.unique(gv)
    if len(unique) < 2:
        return None, None, dict(active=False, reason="examples needed in more than one spatial region")
    # Balanced deterministic group assignment; retry fold counts when a class occupies few groups.
    folds = None
    for count in (min(3, len(unique)), 2):
        rng = np.random.default_rng(0)
        for _ in range(16):
            assignment = rng.permutation(len(unique)) % count
            trial = assignment[np.searchsorted(unique, gv)]
            if all(yv[trial != k].sum() >= 3 and (~yv[trial != k]).sum() >= 3 for k in range(count)):
                folds = trial
                break
        if folds is not None:
            break
    if folds is None:
        return None, None, dict(active=False, reason="corrections needed in more independent regions")
    base = metrics(yv, xv[:, 0])
    best = None
    for penalty in (0.02, 0.1, 0.5):
        scores = np.empty(len(xv))
        for k in np.unique(folds):
            train = folds != k
            model = _solve(xv[train], yv[train], penalty)
            if model is None:
                break
            scores[~train] = predict(model, xv[~train])
        else:
            quality = metrics(yv, scores)
            improves = ((quality["false_accept"] <= base["false_accept"] - 0.05 and quality["ap"] >= base["ap"] - 0.01)
                        or (quality["ap"] >= base["ap"] + 0.02 and quality["false_accept"] <= base["false_accept"] + 0.01))
            rank = quality["ap"] - 0.25 * quality["false_accept"]
            if improves and (best is None or rank > best[0]):
                best = rank, penalty, scores.copy(), quality
    if best is None:
        return None, None, dict(active=False, reason="correction did not improve grouped validation", baseline=base)
    _, penalty, scores, quality = best
    model = _solve(xv, yv, penalty)
    if model is None:
        return None, None, dict(active=False, reason="final fit did not converge")
    out = np.full(len(x), np.nan)
    out[valid] = scores
    return model, out, dict(active=True, baseline=base, validation=quality, folds=int(folds.max()) + 1,
                           positives=int(yv.sum()), negatives=int((~yv).sum()), penalty=penalty)


def save(path, model, negatives, apix, templates, version):
    """One atomic, pickle-free bundle; bind the model to the exact positive templates and training generation."""
    import os
    meta = dict(schema=SCHEMA, version=int(version), apix=float(apix), fingerprint=fingerprint(templates, apix),
                features=FEATURES, model=model)
    temp = path + ".tmp"
    with open(temp, "wb") as f:
        np.savez_compressed(f, metadata=json.dumps(meta), negatives=np.asarray(negatives, np.float32))
    pathmap.replace(temp, path)


def load(path, templates, apix, version):
    if path is None:
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            if (meta["schema"] != SCHEMA or meta["version"] != version or tuple(meta["features"]) != FEATURES
                    or meta["fingerprint"] != fingerprint(templates, apix)):
                return None
            model = meta["model"]
            if model is None:
                return None
            values = np.r_[model["center"], model["scale"], model["coef"], model["bias"]]
            if len(values) != 3 * len(FEATURES) + 1 or not np.isfinite(values).all() or min(model["scale"]) <= 0:
                return None
            negatives = z["negatives"]
            if (negatives.ndim != 3 or negatives.shape[-2:] != np.asarray(templates).shape[-2:]
                    or not np.isfinite(negatives).all() or not np.isfinite(meta["apix"]) or meta["apix"] <= 0):
                return None
            return dict(model=model, negatives=negatives.copy(), apix=float(meta["apix"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
