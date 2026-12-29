# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Triton search kernels. Loaded only when the GPU backend is enabled."""

from collections.abc import Callable


def register(kernel: Callable) -> None:
    import triton
    import triton.language as tl

    @triton.jit
    def _store_max(
        value: 'tl.tensor', index: 'tl.tensor', scores: 'tl.tensor', indices: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # Match torch.max's first tie and first NaN, even in a row containing +inf.
        best = tl.max(value, 0)
        nan = tl.min(tl.where(value != value, index, BLOCK), 0)
        first = tl.min(tl.where(value == best, index, BLOCK), 0)
        tl.store(scores, tl.where(nan < BLOCK, float("nan"), best))
        tl.store(indices, tl.where(nan < BLOCK, nan, first))

    @kernel
    def read_spectra(
        values: 'tl.tensor', scales: 'tl.tensor', shells: 'tl.tensor', rows: 'tl.tensor', packed: 'tl.tensor',
        out: 'tl.tensor', width: 'tl.tensor', nsh: 'tl.tensor', count: 'tl.tensor', stride: 'tl.tensor',
        inv_scale: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # The packed store can exceed 2^31 elements even for small batches.
        row = tl.program_id(0).to(tl.int64)
        src = tl.load(rows + row)
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        k = tl.load(packed + i, i < stride, count)
        valid = k < count
        q = values + (src * width + k) * 2
        re = tl.load(q, valid, 0).to(tl.float32)
        im = tl.load(q + 1, valid, 0).to(tl.float32)
        if scales is not None:
            shell = tl.load(shells + k, valid, 0)
            factor = tl.load(scales + src * nsh + shell, valid, 0.)
        else:
            factor = inv_scale
        dst = out + (row * stride + i) * 2
        tl.store(dst, re * factor, i < stride)
        tl.store(dst + 1, im * factor, i < stride)

    @kernel(do_not_specialize=["particles", "pitch", "n", "height", "stride"])
    def class_shift(
        phase: 'tl.tensor', spectra: 'tl.tensor', dst: 'tl.tensor', power: 'tl.tensor', prior: 'tl.tensor',
        particles: 'tl.tensor', pitch: 'tl.tensor', n: 'tl.tensor', height: 'tl.tensor', stride: 'tl.tensor',
        T: tl.constexpr, Q: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Each column holds a reference, a particle and an x shift.
        # Reuse the spectrum across y shifts and keep only the real dot
        # product. Match complex GEMM's real then imaginary FMA order.
        j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        t = tl.arange(0, Q)
        cc = tl.full((Q, BLOCK), 0., tl.float32)
        for k in tl.range(0, height, loop_unroll_factor=8 if T == 9 else 4):
            p = phase + 2 * (t * height + k)
            a = spectra + 2 * (k * n + j)
            r = tl.load(p, t < T, 0.)[:, None]
            i = tl.load(p + 1, t < T, 0.)[:, None]
            x = tl.load(a, j < n, 0.)[None, :]
            y = tl.load(a + 1, j < n, 0.)[None, :]
            cc = tl.fma(-i, y, tl.fma(r, x, cc))
        if power is not None:
            # j flattens reference, particle and x. The score correction
            # is the same for every y shift in this column.
            ref = (j // T) // particles
            particle = (j // T) % particles
            d = tl.load(power + particle * pitch + ref, j < n, 0.)
            lp = tl.load(prior + ref, j < n, 0.)
            cc = (cc + cc) - d[None, :] + lp[None, :]
        tl.store(dst + t[:, None] * stride + j[None, :], cc, (t[:, None] < T) & (j[None, :] < n))

    @kernel
    def class_pose(
        cross: 'tl.tensor', power: 'tl.tensor', prior: 'tl.tensor', scores: 'tl.tensor', poses: 'tl.tensor',
        rows: 'tl.tensor', n: 'tl.tensor', rotations: 'tl.tensor', stride: 'tl.tensor', T: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        # Read the shift kernel's (y, class * rotation, particle, x)
        # layout directly. Pose order for ties is rotation, then y, then x.
        particle = tl.program_id(0)
        k = tl.program_id(1)
        pose = tl.arange(0, BLOCK)
        r = pose // (T * T)
        m = k * rotations + r
        valid = r < rotations
        y, x = pose // T % T, pose % T
        j = ((x * rows + m) * n + particle) * T + y
        cc = tl.load(cross + j, valid, 0.)
        d = tl.load(power + particle * stride + m, valid, 0.)
        lp = tl.load(prior + m, valid, 0.)
        value = tl.where(valid, (2. * cc - d) + lp, -float("inf"))
        offset = k * n + particle
        _store_max(value, pose, scores + offset, poses + offset, BLOCK)

    @kernel
    def ctf(
        out: 'tl.tensor', s2: 'tl.tensor', angle: 'tl.tensor', quartic: 'tl.tensor', du: 'tl.tensor',
        dv: 'tl.tensor', da: 'tl.tensor', phase: 'tl.tensor', scale: 'tl.tensor', pi_lam: 'tl.tensor',
        k3: 'tl.tensor', F: 'tl.tensor', INTACT: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        live = i < F
        u, v = tl.load(du + row), tl.load(dv + row)
        theta = tl.load(angle + i, live, 0.0) - tl.load(da + row)
        df = 0.5 * (u + v) + 0.5 * (u - v) * tl.cos(2.0 * theta)
        chi = pi_lam * df * tl.load(s2 + i, live, 0.0) + tl.load(quartic + i, live, 0.0)
        chi = chi + k3 + tl.load(phase + row)
        sc = tl.load(scale + row)
        value = sc * tl.sin(chi)
        if INTACT:
            value = tl.where(tl.abs(chi) < 1.5707963267948966, sc, value)
        tl.store(out + row * F + i, value, live)
