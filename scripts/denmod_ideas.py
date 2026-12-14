# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Experimental density-modification candidates. Imported by research tools only; no production defaults change.

Patches are local to a single process and restored on exit. Do not run experiments concurrently in one process.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from unittest.mock import patch

import torch

from celeris import denmod, gpu


ARMS = {
    'baseline': {},
    'half_gate': {'gate': True},
    'half_noise': {'noise': True},
    'half_both': {'gate': True, 'noise': True},
    'rest2_half': {'rest_components': 2, 'rest_strength': .5},
    'rest2': {'rest_components': 2, 'rest_strength': 1.0},
    'rest3_half': {'rest_components': 3, 'rest_strength': .5},
    'multiscale_0_16': {'scales': (0.0, 16.0)},
    'multiscale_8_32': {'scales': (8.0, 32.0)},
    'center16': {'center': 16.0},
    'loo_diagonal': {'loo': 'diagonal'},
    'loo_jacobian': {'loo': 'jacobian'},
    'adaptive_multiscale_half': {'gate': 'adaptive', 'noise': 'adaptive',
                                 'scales': (0., 8., 32.), 'scale_weights': (.5, .25, .25)},
    'adaptive_multiscale_quarter': {'gate': 'adaptive', 'noise': 'adaptive',
                                    'scales': (0., 8., 32.), 'scale_weights': (.75, .125, .125)},
    'adaptive_precision': {'gate': 'adaptive', 'noise': 'adaptive', 'scales': (0., 8., 32.),
                           'scale_weights': (.5, .25, .25), 'precision_average': True},
}


def input_half_quality(X, P, sh, nsh, smooth=2, sel=None):
    """P / Var(A_i) under a common unit-scale signal; compare with FSC only when powers match."""
    power = X[0].abs().square()
    if sel is not None:
        power = power * sel
    auto = denmod._smooth(denmod._ssum(power, sh, nsh), smooth)
    return (P / auto.clamp_min(1e-30)).clamp(0, 1)


def noise_ratio(x, other, selection, minimum_share=.05):
    """Scalar variance ratio of half i's noise to their mean noise, assuming equal signal transfer.

    Three moments from many voxels, not voxel-level mixing. A positive floor avoids unstable subtraction in
    essentially noise-free regions. Unequal signal scaling invalidates this estimate and is tested separately.
    """
    if int(selection.sum()) < 32:
        return 1.0
    a, b = x[selection].to(gpu.wide(x)), other[selection].to(gpu.wide(x))
    a, b = a - a.mean(), b - b.mean()
    va, vb, covariance = a.square().mean(), b.square().mean(), (a * b).mean()
    mean_noise = (va + vb - 2 * covariance) * .5
    if float(mean_noise) <= 1e-12 * max(float(va + vb), 1e-30):
        return 1.0
    return math.sqrt(max(float((va - covariance) / mean_noise), minimum_share))


@contextmanager
def experiment(arm, envelope=None):
    options = ARMS[arm]
    original_modify, original_combine = denmod.modify, denmod.combine
    counter = 0
    context = dict(arm=arm, noise_sd=[])

    def modify(x, noise, mask, k=3, apix=1., scale_a=0., scale_floor=.1, center_a=0.):
        nonlocal counter
        half = counter % 2
        counter += 1
        if options.get('noise'):
            other = x + (math.sqrt(2) if half else -math.sqrt(2)) * noise
            rp = noise_ratio(x, other, mask >= .5)
            rs = noise_ratio(x, other, mask <= .02)
            if options['noise'] == 'adaptive':
                rp = rp if abs(rp * rp - 1) > .2 else 1.
                rs = rs if abs(rs * rs - 1) > .2 else 1.
            noise = noise * torch.where(mask >= .5, rp, rs)
        centers = options.get('scales', (options.get('center', center_a),))
        if options.get('loo'):
            responses = []
            original_posterior = denmod.posterior_mean

            def posterior(value, prior, sigma, **kwargs):
                result = original_posterior(value, prior, sigma, **kwargs)
                derivative = torch.empty_like(value).reshape(-1)
                values = value.reshape(-1)
                hetero = torch.is_tensor(sigma) and sigma.numel() > 1
                for start in range(0, value.numel(), 1_000_000):
                    end = min(start + 1_000_000, value.numel())
                    sd = sigma.reshape(-1)[start:end] if hetero else sigma
                    derivative[start:end] = posterior_response(values[start:end], prior, sd)
                responses.append(derivative.reshape(value.shape))
                return result

            with patch.object(denmod, 'posterior_mean', posterior):
                d, info = original_modify(x, noise, mask, k, apix, scale_a, scale_floor, center_a)
            response = mask * responses[0] + (1 - mask) * responses[-1]
            D, X = torch.fft.rfftn(d), torch.fft.rfftn(x)
            correction = response.mean() * X
            if options['loo'] == 'jacobian':
                n = x.shape[0]
                R = torch.fft.fftn(response) / x.numel()
                kyz = (2 * torch.arange(n, device=x.device)) % n
                kx = (2 * torch.arange(n // 2 + 1, device=x.device)) % n
                correction += R[kyz[:, None, None], kyz[None, :, None], kx[None, None, :]] * X.conj()
            correction[..., 0] = 0
            if x.shape[0] % 2 == 0:
                correction[..., -1] = 0
            return torch.fft.irfftn(D - correction, s=x.shape), info
        maps, infos = zip(*(original_modify(x, noise, mask, k, apix, scale_a, scale_floor, center)
                           for center in centers))
        weights = options.get('scale_weights', [1 / len(maps)] * len(maps))
        result = sum(weight * value for weight, value in zip(weights, maps))
        info = dict(infos[0])
        if options.get('rest_components'):
            if envelope is None:
                raise ValueError('regional prior requires the outer solvent mask')
            inside, outside = mask >= .5, mask <= .02
            rest = outside & (envelope >= .5)
            if int(rest.sum()) >= 2048 and bool(outside.any()):
                sigma = float(noise[outside].std())
                prior = denmod.fit_prior(x, rest.float(), sigma, options['rest_components'])
                regional = denmod.posterior_mean(x, prior, sigma)
                solvent = denmod.posterior_mean(x, denmod.fit_prior(x, outside.float(), sigma, 1), sigma)
                result = result + options['rest_strength'] * envelope * (1 - mask) * (regional - solvent)
        context['noise_sd'].append(info['sigma_noise_protein'])
        return result, info

    def combine(X, g, P, q_in, sh, nsh, smooth=2, sel=None, floor=None):
        if options.get('gate'):
            per_half = input_half_quality(X, P, sh, nsh, smooth, sel)
            if options['gate'] == 'adaptive':
                ratio = (q_in.clamp_min(0) / per_half.clamp_min(1e-30)).square()
                use = ((ratio > 1.5) | (ratio < 1 / 1.5)) & (q_in > .02) & (per_half > 0)
                q_in = torch.where(use, per_half, q_in)
            else:
                q_in = per_half
        return original_combine(X, g, P, q_in, sh, nsh, smooth, sel, floor)

    with patch.object(denmod, 'modify', modify), patch.object(denmod, 'combine', combine):
        yield context


def average_halves(result, context):
    """Research-only full-map weighting; the stored half-map FSC remains a half-map diagnostic.

    The filtered scalar noise variances are measured before modification. Weight only clear imbalances and
    retain equal weighting otherwise. This does not model all cross-correlated prior errors or unequal signal
    transfer; independent truth/quality checks are required before any production use.
    """
    weights = (.5, .5)
    if ARMS[context['arm']].get('precision_average') and len(context['noise_sd']) == 2:
        variances = [value ** 2 for value in context['noise_sd']]
        if min(variances) > 0 and max(variances) / min(variances) > 1.5:
            weights = (variances[1] / sum(variances), variances[0] / sum(variances))
    return weights[0] * result['half1'] + weights[1] * result['half2'], weights


def posterior_response(x, prior, sigma):
    """Derivative of the scalar posterior mean, with prior and noise held fixed: Var(y | x) / sigma²."""
    pi, mu, variance = [p.to(x) for p in prior]
    s2 = sigma.square().clamp_min(1e-30) if torch.is_tensor(sigma) else max(sigma ** 2, 1e-30)
    expanded = s2[..., None] if torch.is_tensor(s2) and s2.ndim else s2
    total = variance + expanded
    lp = pi.log() - .5 * total.log() - .5 * (x[..., None] - mu).square() / total
    responsibility = lp.softmax(-1)
    means = mu + variance / total * (x[..., None] - mu)
    mean = (responsibility * means).sum(-1)
    posterior_var = (responsibility * (variance * expanded / total + means.square())).sum(-1) - mean.square()
    return posterior_var.clamp_min(0) / s2


def omitted_coefficient(x, mask, protein_prior, solvent_prior, sigma, index):
    """Slow exact omission of one non-boundary Fourier coefficient and its Hermitian mate.

    Frozen nuisance fields, scalar Gaussian noise, no local scaling. This is a predictor audit, not a full
    implementation of maximum-likelihood map phasing. Returns the original, first-order excluded and explicitly
    excluded candidate coefficient. Subtracting a linear multiple of the input alone adds no new linear span.
    """
    n = x.shape[0]
    if not (0 < index[2] < n // 2):
        raise ValueError('audit uses non-boundary Hermitian pairs')

    def predict(value):
        return mask * denmod.posterior_mean(value, protein_prior, sigma) + (1 - mask) * denmod.posterior_mean(value, solvent_prior, sigma)

    spectrum = torch.fft.rfftn(x)
    omitted = spectrum.clone()
    omitted[index] = 0
    without = torch.fft.irfftn(omitted, s=x.shape)
    original = torch.fft.rfftn(predict(x))[index]
    coefficient = torch.fft.rfftn(predict(without))[index]
    response = (mask * posterior_response(x, protein_prior, sigma)
                + (1 - mask) * posterior_response(x, solvent_prior, sigma))
    approximation = original - response.mean() * spectrum[index]
    jacobian = original - torch.fft.rfftn(response * (x - without))[index]
    return original, approximation, jacobian, coefficient
