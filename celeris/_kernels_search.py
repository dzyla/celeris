# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Triton search kernels. Loaded only when the GPU backend is enabled."""

from collections.abc import Callable


def register(kernel: Callable) -> None:
    import triton
    import triton.language as tl

    @kernel
    def shift_pack(
        x: 'tl.tensor', phases: 'tl.tensor', out: 'tl.tensor', m: 'tl.tensor', f: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # Each row is one (offset, particle) pair. Read both complex
        # operands once and write [real, -imag] directly into the GEMM input.
        row = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        ok = j < f
        a = x + 2 * ((row % m) * f + j)
        b = phases + 2 * ((row // m) * f + j)
        xr = tl.load(a, ok, 0.)
        xi = tl.load(a + 1, ok, 0.)
        pr = tl.load(b, ok, 0.)
        pi = tl.load(b + 1, ok, 0.)
        # Match the order of rounding in the torch complex product.
        dst = out + row * (2 * f) + j
        tl.store(dst, tl.fma(xr, pr, -xi * pi), ok)
        tl.store(dst + f, -tl.fma(xr, pi, xi * pr), ok)

    @kernel
    def projection_pack(
        src: 'tl.tensor', rows: 'tl.tensor', power: 'tl.tensor', h: 'tl.tensor', f: 'tl.tensor',
        TILE: tl.constexpr, TRANSPOSE: tl.constexpr,
    ) -> None:
        # Preserve each search's GEMM layout without a second transpose pass.
        i = tl.program_id(0) * TILE + tl.arange(0, TILE)
        j = tl.program_id(1) * TILE + tl.arange(0, TILE)
        valid = (i[:, None] < h) & (j[None, :] < f)
        at = 2 * (i[:, None].to(tl.int64) * f + j[None, :])
        re = tl.load(src + at, valid, 0.)
        im = tl.load(src + at + 1, valid, 0.)
        offset = j[:, None].to(tl.int64) * h + i[None, :]
        if TRANSPOSE:
            tl.store(rows + offset, tl.trans(re), tl.trans(valid))
            tl.store(rows + offset + f.to(tl.int64) * h, tl.trans(im), tl.trans(valid))
        else:
            dst = rows + i[:, None].to(tl.int64) * (2 * f) + j[None, :]
            tl.store(dst, re, valid)
            tl.store(dst + f, im, valid)
        tl.store(power + offset, tl.trans(re * re + im * im), tl.trans(valid))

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
    def orientation_max(
        cross: 'tl.tensor', power: 'tl.tensor', scores: 'tl.tensor', indices: 'tl.tensor', width: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        i = row.to(tl.int64) * width + col
        x = tl.load(cross + i, col < width, 0.)
        p = tl.load(power + i, col < width, 1.)
        x = tl.maximum(x, 0., propagate_nan=tl.PropagateNan.ALL)
        den = 4. * tl.maximum(p, 1.e-30, propagate_nan=tl.PropagateNan.ALL)
        value = tl.div_rn(x * x, den)
        _store_max(value, col, scores + row, indices + row, BLOCK)

    @kernel
    def read_spectra(
        values: 'tl.tensor', scales: 'tl.tensor', shells: 'tl.tensor', rows: 'tl.tensor', packed: 'tl.tensor',
        out: 'tl.tensor', width: 'tl.tensor', nsh: 'tl.tensor', count: 'tl.tensor', stride: 'tl.tensor',
        BLOCK: tl.constexpr,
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
        shell = tl.load(shells + k, valid, 0)
        factor = tl.load(scales + src * nsh + shell, valid, 0.)
        dst = out + (row * stride + i) * 2
        tl.store(dst, re * factor, i < stride)
        tl.store(dst + 1, im * factor, i < stride)

    @kernel(do_not_specialize=["n", "width", "imag", "power"])
    def half_turn(
        real: 'tl.tensor', imag: 'tl.tensor', power: 'tl.tensor', scores: 'tl.tensor', indices: 'tl.tensor',
        n: 'tl.tensor', width: 'tl.tensor', S: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Re<X,P> and Re<X,conj(P)> have the same real term and opposite
        # imaginary terms. Keep both shift maxima in registers.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        p = tl.load(power + i, valid, 1.) * 0.5
        den = 4. * tl.maximum(p, 1.e-30, propagate_nan=tl.PropagateNan.ALL)
        j = i + (i // width) * width
        if indices is None:
            # The shortlist needs only scores. For a fixed denominator the
            # rounded score is monotone in the nonnegative cross term.
            # Rescoring later determines the first shift among rounded ties.
            a = tl.full((BLOCK,), 0., tl.float32)
            b = tl.full((BLOCK,), 0., tl.float32)
            for s in tl.static_range(S):
                u = tl.load(real + i + s * n, valid, 0.)
                v = tl.load(imag + i + s * n, valid, 0.)
                a = tl.maximum(a, u + v, propagate_nan=tl.PropagateNan.ALL)
                b = tl.maximum(b, u - v, propagate_nan=tl.PropagateNan.ALL)
            tl.store(scores + j, tl.div_rn(a * a, den), valid)
            tl.store(scores + j + width, tl.div_rn(b * b, den), valid)
        else:
            a = tl.full((BLOCK,), -float("inf"), tl.float32)
            b = tl.full((BLOCK,), -float("inf"), tl.float32)
            ia = tl.full((BLOCK,), 0, tl.int32)
            ib = tl.full((BLOCK,), 0, tl.int32)
            for s in tl.static_range(S):
                u = tl.load(real + i + s * n, valid, 0.)
                v = tl.load(imag + i + s * n, valid, 0.)
                x = tl.maximum(u + v, 0., propagate_nan=tl.PropagateNan.ALL)
                y = tl.maximum(u - v, 0., propagate_nan=tl.PropagateNan.ALL)
                x = tl.div_rn(x * x, den)
                y = tl.div_rn(y * y, den)
                use_x = (x > a) | ((x != x) & (a == a))
                use_y = (y > b) | ((y != y) & (b == b))
                a, ia = tl.where(use_x, x, a), tl.where(use_x, s, ia)
                b, ib = tl.where(use_y, y, b), tl.where(use_y, s, ib)
            tl.store(scores + j, a, valid)
            tl.store(scores + j + width, b, valid)
            tl.store(indices + j, ia, valid)
            tl.store(indices + j + width, ib, valid)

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
    def shift_max(
        cross: 'tl.tensor', power: 'tl.tensor', scores: 'tl.tensor', indices: 'tl.tensor', n: 'tl.tensor',
        scale: 'tl.tensor', S: 'tl.tensor', start: 'tl.tensor', PROFILE: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Compare after rounding each score. Equal scores, including
        # nonpositive profiled contrasts, select the first shift, just like torch.max.
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        p = tl.load(power + i, valid, 1.) * scale
        den = 4. * tl.maximum(p, 1.e-30, propagate_nan=tl.PropagateNan.ALL)
        # None specializes the ordinary one-pass scan without any reads
        # of the uninitialized output buffers.
        if start is None:
            first = 0
            best = tl.full((BLOCK,), -float("inf"), tl.float32)
            winner = tl.full((BLOCK,), 0, tl.int32)
        else:
            first = start
            best = tl.load(scores + i, valid, 0.)
            winner = tl.load(indices + i, valid, 0).to(tl.int32)
        # Share one compiled loop across shift grids. Fully unrolling long
        # grids increases register pressure and compilation time.
        for s in tl.range(S, loop_unroll_factor=4):
            x = tl.load(cross + i + s * n.to(tl.int64), valid, 0.)
            if PROFILE:
                x = tl.maximum(x, 0., propagate_nan=tl.PropagateNan.ALL)
                value = tl.div_rn(x * x, den)
            else:
                # Fixed particle scales. Rounding the difference can turn
                # distinct cross terms into a tie, so subtract before max.
                value = x - p
            take = (value > best) | ((value != value) & (best == best))
            best = tl.where(take, value, best)
            winner = tl.where(take, first + s, winner)
        tl.store(scores + i, best, valid)
        tl.store(indices + i, winner, valid)
