# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""FSC weighting modes: "half" (default: every stored rfftn coefficient once)
and "full" (each coefficient with its Friedel mate; the kx = 0 and Nyquist planes once) = the FSC of the complete
spectrum, which does not depend on the axis order."""

import pytest
import torch

from celeris import abinitio as ab


def _pair(n=32, width=0.5, amp=3.0, seed=0):
    """Half maps whose signal lies in a slab about the kx = 0 plane (strongly anisotropic), isotropic noise."""
    g = torch.Generator().manual_seed(seed)
    kx = torch.fft.rfftfreq(n) * n
    sig = torch.fft.irfftn(torch.fft.rfftn(torch.randn(n, n, n, generator=g))
                           * torch.exp(-0.5 * (kx[None, None, :] / width) ** 2) * amp, s=(n, n, n))
    return sig + torch.randn(n, n, n, generator=g), sig + torch.randn(n, n, n, generator=g)


def _full_spectrum_fsc(a, b):
    """FSC over the complete fftn spectrum, shells by rounded |k| (an independent count)."""
    n = a.shape[0]
    fa, fb = torch.fft.fftn(a.double()), torch.fft.fftn(b.double())
    k = torch.fft.fftfreq(n) * n
    sh = torch.round(torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)).long().reshape(-1)
    nb = n // 2 + 1
    m = sh < nb
    acc = lambda x: torch.zeros(nb, dtype=torch.float64).index_add_(0, sh[m], x.reshape(-1)[m])   # noqa: E731
    return acc((fa * fb.conj()).real) / torch.sqrt(acc(fa.abs() ** 2) * acc(fb.abs() ** 2))


@pytest.mark.parametrize("n", [32, 33])
def test_full_is_the_complete_spectrum_and_axis_free(n):
    a, b = _pair(n)
    full = ab.fsc_maps(a, b, weight="full")
    assert torch.allclose(full.double(), _full_spectrum_fsc(a, b), atol=1e-5)
    p = lambda x: x.permute(2, 1, 0).contiguous()                                     # noqa: E731
    assert torch.allclose(ab.fsc_maps(p(a), p(b), weight="full"), full, atol=1e-5)
    half, half_p = ab.fsc_maps(a, b, weight="half"), ab.fsc_maps(p(a), p(b), weight="half")
    assert float((half[8:12] - half_p[8:12]).abs().max()) > 0.05                    # the half count depends on it


def test_default_is_half_and_env_selects(monkeypatch):
    a, b = _pair()
    monkeypatch.delenv("CELERIS_FSC_WEIGHT", raising=False)
    half = ab.fsc_maps(a, b)
    assert torch.equal(half, ab.fsc_maps(a, b, weight="half"))
    monkeypatch.setenv("CELERIS_FSC_WEIGHT", "full")
    assert torch.equal(ab.fsc_maps(a, b), ab.fsc_maps(a, b, weight="full"))
    m = ab.sphere_mask(32, 12, 3, "cpu")
    assert torch.allclose(ab.corrected_masked_fsc(a, b, m), ab.corrected_masked_fsc(a, b, m, weight="full"))
    with pytest.raises(ValueError):
        ab.fsc_maps(a, b, weight="both")
