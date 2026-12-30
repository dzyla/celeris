# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CPU-sized noise-only check of refine_particles' half-map FSC (tests/test_refine_honesty.py at box 40, 1,500
particles, 8 iterations): pure-noise images refined from a map low-passed to 15 A with Refine3D's dynamic solvent mask
report no resolution past the start, without and with local regularisation (Refine3D's default).

Without per-half reference masks (abinitio.REF_MASK_SOFT_RES) and the second leakage correction of the corrected FSC
(abinitio.LEAK_TH) both cases fail; with them both pass. Reported (unmasked) resolution, A, without / with them, seeds
0 / 1 / 2 of _run:
  local_reg off:  10.1 (11.0) / 15.2 (16.1);  10.1 (11.8) / 14.9 (14.4);  -
  local_reg on:   13.6 (15.0) / 15.6 (15.2);  15.5 (17.6) / 15.9 (16.6);  11.7 (12.9) / 15.5 (15.9)
At this size the leak with local regularisation depends on the seed (seed 1 showed none), so that case runs seed 2,
where it shows; the case without it runs seed 0. Other sizes tried sat too close to the limit on the fixed code
(box 40: 1,000 particles 13.6 A; 2,000 x 10 iterations with local_reg 13.5 A; box 44 x 10 iterations with local_reg
14.05 A; box 48 x 6 iterations 13.7 A) or did not leak without them (box 40 x 12 iterations with local_reg 14.8 A).

    CELERIS_DEVICE=cpu pytest -q tests/test_refine_honesty_cpu.py    (~35 s for both on 4 cores, 2 threads)
"""
import pytest

from test_refine_honesty import _noise_reads_nothing_past_the_start, _run

B, N, ITERS = 40, 1500, 8


@pytest.mark.parametrize("local_reg, seed", [(False, 0), (True, 2)])
def test_noise_with_the_dynamic_mask_reports_nothing_past_the_start_small(local_reg, seed):
    r = _run(6.0, signal=False, b=B, n=N, n_iter=ITERS, local_reg=local_reg, seed=seed)
    assert _noise_reads_nothing_past_the_start(r), r
