# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression tests for small Euler tilts and phase-plate CTF shifts (CPU, < 1 s).

- abinitio.matrix_to_euler keeps small tilts: tilt from atan2(hypot(A20, A21), A22), not acos(A22), which in float32
  read a 0.01 deg tilt as 0 and moved its rot into psi.
- picking.ctf_value carries a phase plate's shift: phase flipping a micrograph with a 90 deg phase shift uses the CTF
  with that shift (sin(chi + 90 deg) = cos(chi)), and no shift leaves the result unchanged.

    CELERIS_DEVICE=cpu pytest -q tests/test_review_smalls.py
"""
import math
from types import SimpleNamespace

import torch

from celeris import abinitio as ab
from celeris import picking as pk


def test_small_and_near_pole_tilts_survive_the_round_trip():
    for rot, tilt, psi in [(37.0, 0.01, -13.0), (37.0, 0.05, -13.0), (37.0, 179.95, -13.0), (120.0, 63.0, 41.0)]:
        A = ab.euler_to_matrix(torch.tensor([rot]), torch.tensor([tilt]), torch.tensor([psi]))
        r, t, p = ab.matrix_to_euler(A)
        assert abs(float(t[0]) - tilt) < 2e-3, (tilt, float(t[0]))
        B = ab.euler_to_matrix(r, t, p)
        assert float((A - B).abs().max()) < 1e-5


def test_exact_poles_still_resolve_to_one_pose():
    for tilt in (0.0, 180.0):
        A = ab.euler_to_matrix(torch.tensor([30.0]), torch.tensor([tilt]), torch.tensor([20.0]))
        B = ab.euler_to_matrix(*ab.matrix_to_euler(A))
        assert float((A - B).abs().max()) < 1e-5


def test_picking_ctf_takes_the_phase_shift():
    optics = SimpleNamespace(wavelength=0.0197, cs_mm=2.7, q0=0.1)
    args = (64, 64, 2.0, 15000.0, 14000.0, 30.0, optics, torch.device("cpu"))
    c0 = pk.ctf_value(*args)
    c90 = pk.ctf_value(*args, 90.0)
    ky, kx = pk._grid(64, 64, 2.0, torch.device("cpu"))
    s2 = ky * ky + kx * kx
    a = torch.atan2(ky.expand_as(s2), kx.expand_as(s2))
    df = 14500.0 + 500.0 * torch.cos(2 * (a - math.radians(30.0)))
    chi = (math.pi * 0.0197 * df * s2 - 0.5 * math.pi * 2.7e7 * 0.0197 ** 3 * s2 * s2
           + math.atan(0.1 / math.sqrt(1 - 0.01)))
    assert torch.allclose(c0, torch.sin(chi), atol=1e-5)
    assert torch.allclose(c90, torch.cos(chi), atol=1e-5)
    assert torch.equal(pk.ctf_sign(*args), pk.ctf_sign(*args, 0.0))


def test_imported_phase_shift_reaches_the_pickers_fit():
    from celeris.pipeline_movie import _phase_shift_of
    assert _phase_shift_of({"meta": '{"phase_shift_deg": 90.0}'}) == 90.0
    assert _phase_shift_of({"meta": '{}'}) == 0.0
    assert _phase_shift_of({"meta": None}) == 0.0
    assert _phase_shift_of({}) == 0.0
