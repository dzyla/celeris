# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The per-tilt CTF fits build their CTFs in chunks of particles sized from the device's free memory (a bin-1,
box-384 tilt of a few thousand particles ran a 24 GB card out of memory in offset_sums' ctf_2d): with a budget that
forces chunks of a few particles, ctf_band equals ctf_2d's band to the bit, and offset_sums equals the unchunked sums
to the bit with one chunk and to float32 rounding with several (CPU)."""

import numpy as np
import pytest
import torch

from celeris import tomo_ctfrefine_core as tcc
from celeris.engine import Optics, ctf_2d, freqs

B, BOX_A = 48, 96.0


def _case(n=23, seed=0):
    g = torch.Generator().manual_seed(seed)
    fy, fx = freqs(B, "cpu")
    kk = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kk > 2) & (kk < B // 2 - 2)
    F = int(band.sum())
    x = torch.randn(n, F, generator=g) + 1j * torch.randn(n, F, generator=g)
    mm = torch.randn(n, F, generator=g) + 1j * torch.randn(n, F, generator=g)
    mo = mm + 0.3 * (torch.randn(n, F, generator=g) + 1j * torch.randn(n, F, generator=g))
    p = torch.zeros(n, 6)
    p[:, 0] = 15000 + 3000 * torch.rand(n, generator=g)
    p[:, 1] = p[:, 0] - 400
    p[:, 2] = 180 * torch.rand(n, generator=g)
    p[:, 5] = 1.0
    h1 = (torch.arange(n) % 2).float()
    isig = 0.5 + torch.rand(F, generator=g)
    shb = torch.round(kk[band]).long()
    return dict(x=x, mm=mm, mo=mo, p=p, h1=h1, isig=isig, fy=fy, fx=fx, band=band, shb=shb, ns=int(shb.max()) + 1,
                dw=torch.exp(-kk[band] / 30), cw=0.5 + 0.5 * torch.rand(F, generator=g))


def _old_offset_sums(x, mm, isig, h1, p, optics, fy, fx, box_a, band, dw, deltas, shb=None, ns=0, mo=None, cw=None,
                     var=False):
    """offset_sums as it was before the chunks (base 2813a89fb), for the bit comparison."""
    xm = x.conj() * mm * isig
    if cw is not None:
        xm = xm * cw
    m2 = (mm * mo.conj()).real * isig if mo is not None else mm.abs() ** 2 * isig
    v2 = (mm.abs() * (cw if cw is not None else 1.0)) ** 2 * isig if var else None
    nc = 6 if var else 4
    wd = torch.float64
    acc = torch.zeros((len(deltas), nc) + ((ns,) if shb is not None else ()), dtype=wd)
    for j, dlt in enumerate(deltas):
        q = p.clone()
        q[:, 0] += float(dlt)
        q[:, 1] += float(dlt)
        w = ctf_2d(q, optics, fy, fx, box_a, bfactor=None)[:, band] * dw
        if shb is not None:
            a_ = (xm * w).real
            b_ = m2 * w * w
            vs = (a_.sum(0), b_.sum(0), (a_ * h1[:, None]).sum(0), (b_ * h1[:, None]).sum(0))
            if var:
                c_ = v2 * w * w
                vs = vs + (c_.sum(0), (c_ * h1[:, None]).sum(0))
            for i, v in enumerate(vs):
                acc[j, i] = torch.zeros(ns, dtype=wd).index_add_(0, shb, v.to(wd))
            continue
        a_ = (xm * w).real.sum(1)
        b_ = (m2 * w * w).sum(1)
        vs = [a_.sum(), b_.sum(), (a_ * h1).sum(), (b_ * h1).sum()]
        if var:
            c_ = (v2 * w * w).sum(1)
            vs += [c_.sum(), (c_ * h1).sum()]
        acc[j] = torch.stack(vs).to(wd)
    return acc.double().numpy()


def _budget(monkeypatch, rows):
    """A plan budget that holds `rows` particles of offset_sums' terms on this case's grid."""
    nb = int(_case()["band"].sum())
    per = 4.0 * (tcc.CTF_GRIDS * B * (B // 2 + 1) + tcc.OFFSET_BAND_ARRAYS * nb)
    monkeypatch.setattr(tcc, "_plan_free", lambda dev: 2.0 * per * rows + 1.0)


def test_ctf_band_in_chunks_is_ctf_2d_to_the_bit(monkeypatch):
    c = _case()
    o = Optics(300.0, 2.7, 0.1)
    full = ctf_2d(c["p"], o, c["fy"], c["fx"], BOX_A, bfactor=None)[:, c["band"]]
    calls = []
    real = tcc.ctf_2d
    monkeypatch.setattr(tcc, "ctf_2d", lambda p, *a, **k: (calls.append(len(p)), real(p, *a, **k))[1])
    monkeypatch.setattr(tcc, "_plan_free", lambda dev: 1.0)              # one particle per chunk
    got = tcc.ctf_band(c["p"], o, c["fy"], c["fx"], BOX_A, c["band"])
    assert calls == [1] * len(c["p"]) and torch.equal(got, full)
    calls.clear()
    monkeypatch.setattr(tcc, "_plan_free", lambda dev: 1e12)             # one chunk
    assert torch.equal(tcc.ctf_band(c["p"], o, c["fy"], c["fx"], BOX_A, c["band"]), full) and calls == [len(c["p"])]


@pytest.mark.parametrize("shells", [False, True])
def test_offset_sums_in_chunks_match_the_unchunked_sums(monkeypatch, shells):
    c = _case()
    o = Optics(300.0, 2.7, 0.1)
    deltas = np.arange(-400.0, 401.0, 200.0)
    kw = dict(shb=c["shb"], ns=c["ns"]) if shells else {}
    args = (c["x"], c["mm"], c["isig"], c["h1"], c["p"], o, c["fy"], c["fx"], BOX_A, c["band"], c["dw"], deltas)
    for extra in ({}, dict(mo=c["mo"], cw=c["cw"], var=True)):
        ref = _old_offset_sums(*args, **kw, **extra)
        monkeypatch.setattr(tcc, "_plan_free", lambda dev: 1e12)         # one chunk: the old sums to the bit
        assert np.array_equal(tcc.offset_sums(*args, **kw, **extra), ref)
        calls = []
        real = tcc.ctf_2d
        monkeypatch.setattr(tcc, "ctf_2d", lambda p, *a, **k: (calls.append(len(p)), real(p, *a, **k))[1])
        _budget(monkeypatch, 4)                                          # chunks of 4 particles (23 = 5 x 4 + 3)
        got = tcc.offset_sums(*args, **kw, **extra)
        monkeypatch.setattr(tcc, "ctf_2d", real)
        assert calls[:6] == [4, 4, 4, 4, 4, 3] and len(calls) == 6 * len(deltas)
        np.testing.assert_allclose(got, ref, rtol=2e-6, atol=1e-6 * np.abs(ref).max())
