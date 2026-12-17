# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Triton search kernels. Loaded only when the GPU backend is enabled."""

from collections.abc import Callable


def register(kernel: Callable, multiply: Callable) -> None:
    global _cmul, _store_max, _pose_score, _first_max
    _cmul = multiply
    import triton
    import triton.language as tl

    @kernel(do_not_specialize=["count", "freqs", "rotations", "width"])
    def tomo_spectrum(
        x: 'tl.tensor', projection: 'tl.tensor', inverse: 'tl.tensor', out: 'tl.tensor', count: 'tl.tensor',
        freqs: 'tl.tensor', rotations: 'tl.tensor', width: 'tl.tensor', FUSE_XI: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # The inverse lookup maps each dense DFT cell to its band frequency
        # or -1 for zero padding. Write every complex value exactly once.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = i // width
        k = tl.load(inverse + i % width, i < count, -1)
        live = (i < count) & (k >= 0)
        a = 2 * ((row // rotations) * freqs + k)
        b = 2 * (row * freqs + k)
        real, imag = _cmul(tl.load(x + a, live, 0.), tl.load(x + a + 1, live, 0.),
                           tl.load(projection + b, live, 0.), tl.load(projection + b + 1, live, 0.), FUSE_XI)
        tl.store(out + 2 * i, real, i < count)
        tl.store(out + 2 * i + 1, imag, i < count)

    @kernel(do_not_specialize=["count", "rotations", "origins", "width"])
    def tomo_origins(
        grid: 'tl.tensor', index: 'tl.tensor', fraction: 'tl.tensor', out: 'tl.tensor', count: 'tl.tensor',
        rotations: 'tl.tensor', origins: 'tl.tensor', width: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # One bilinear sample per (tilt image, rotation, candidate origin).
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < count
        row, origin = i // origins, i % origins
        image = row // rotations
        start = tl.load(index + image * origins + origin, valid, 0)
        xy = fraction + 2 * image * origins + origin
        x = tl.load(xy, valid, 0.)
        y = tl.load(xy + origins, valid, 0.)
        src = grid + row * width * width + start
        total = tl.full((BLOCK,), 0., tl.float32)
        for dy in tl.static_range(2):
            for dx in tl.static_range(2):
                weight = (x if dx else 1. - x) * (y if dy else 1. - y)
                total += tl.load(src + dy * width + dx, valid, 0.) * weight
        tl.store(out + i, total, valid)

    @kernel(do_not_specialize=["count", "width"])
    def tilt_cross(
        g: 'tl.tensor', d: 'tl.tensor', kx: 'tl.tensor', ky: 'tl.tensor', grad: 'tl.tensor', out: 'tl.tensor',
        dy: 'tl.tensor', count: 'tl.tensor', width: 'tl.tensor', SHARED: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One coefficient per lane. Keep PyTorch's row sums and the exact
        # order of its FP32 products, including the incoming gradient.
        j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = j < count
        row, k = j // width, j % width
        x, y = tl.load(kx + k, ok, 0.), tl.load(ky + k, ok, 0.)
        u, v = tl.load(d + 2 * row, ok, 0.), tl.load(d + 2 * row + 1, ok, 0.)
        src = k if SHARED else j
        re, im = tl.load(g + 2 * src, ok, 0.), tl.load(g + 2 * src + 1, ok, 0.)
        angle = (u * x + v * y) * -6.283185307179586
        c, s = tl.cos(angle), tl.sin(angle)
        if grad is None:
            tl.store(out + j, re * c - im * s, ok)
        else:
            w = tl.load(grad + row, ok, 0.)
            slope = ((-w * im) * c + (w * re) * (-s)) * -6.283185307179586
            tl.store(out + j, slope * x, ok)
            tl.store(dy + j, slope * y, ok)

    @kernel
    def complex_power(x: 'tl.tensor', out: 'tl.tensor', N: 'tl.tensor', BLOCK: tl.constexpr) -> None:
        i = tl.program_id(0) * BLOCK
        k = 2 * i + tl.arange(0, 2 * BLOCK)
        values = tl.load(x + k, k < 2 * N, 0.)
        re, im = tl.split(tl.reshape(values, (BLOCK, 2)))
        j = i + tl.arange(0, BLOCK)
        tl.store(out + j, re * re + im * im, j < N)

    @kernel
    def score_inputs(
        x: 'tl.tensor', phase: 'tl.tensor', ctf: 'tl.tensor', inv: 'tl.tensor', q: 'tl.tensor', power: 'tl.tensor',
        n: 'tl.tensor', width: 'tl.tensor', SHARED: tl.constexpr, BLOCK: tl.constexpr, FUSE_XI: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = i < n
        c = tl.load(ctf + i, ok, 0.)
        weight = c * tl.load(inv + (i % width if SHARED else i), ok, 0.)
        tl.store(power + i, c * weight, ok)
        a = tl.load(x + 2 * i, ok, 0.)
        b = tl.load(x + 2 * i + 1, ok, 0.)
        r = tl.load(phase + 2 * i, ok, 0.)
        s = tl.load(phase + 2 * i + 1, ok, 0.)
        re, im = _cmul(a, -b, r, s, FUSE_XI)
        tl.store(q + 2 * i, re * weight, ok)
        tl.store(q + 2 * i + 1, im * weight, ok)

    @kernel
    def shifted_spectra(
        q: 'tl.tensor', fx: 'tl.tensor', fy: 'tl.tensor', d: 'tl.tensor', out: 'tl.tensor', ph: 'tl.tensor',
        F: 'tl.tensor', S: tl.constexpr, N: 'tl.tensor', BLOCK: tl.constexpr, FUSE_XI: tl.constexpr,
    ) -> None:
        # Each image has a separate set of candidate translations. Keep the
        # phase in registers and write directly into the batched GEMM input.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = i < N
        row = i // S
        k = row % F
        j = (row // F) * (2 * S) + i % S
        dx = tl.load(d + j, ok, 0.)
        dy = tl.load(d + j + S, ok, 0.)
        angle = -ph * (tl.load(fx + k, ok, 0.) * dx + tl.load(fy + k, ok, 0.) * dy)
        a = tl.load(q + 2 * row, ok, 0.)
        b = tl.load(q + 2 * row + 1, ok, 0.)
        re, im = _cmul(a, b, tl.cos(angle), tl.sin(angle), FUSE_XI)
        tl.store(out + 2 * i, re, ok)
        tl.store(out + 2 * i + 1, im, ok)

    @kernel
    def shift_pack(
        x: 'tl.tensor', phases: 'tl.tensor', out: 'tl.tensor', m: 'tl.tensor', f: 'tl.tensor', BLOCK: tl.constexpr,
        PAIRED: tl.constexpr, FUSE_XI: tl.constexpr,
    ) -> None:
        # Each row is one (offset, particle) pair. Read both complex
        # operands once and write [real, -imag] directly into the GEMM input.
        row = tl.program_id(0).to(tl.int64)
        start = tl.program_id(1) * BLOCK
        j = start + tl.arange(0, BLOCK)
        ok = j < f
        a = x + 2 * ((row % m) * f)
        b = phases + 2 * ((row // m) * f)
        if PAIRED:
            # Read contiguous complex pairs before separating the two FP32 lanes.
            t = 2 * start + tl.arange(0, 2 * BLOCK)
            u = tl.load(a + t, t < 2 * f, 0.)
            v = tl.load(b + t, t < 2 * f, 0.)
            xr, xi = tl.split(tl.reshape(u, (BLOCK, 2)))
            pr, pi = tl.split(tl.reshape(v, (BLOCK, 2)))
        else:
            xr = tl.load(a + 2 * j, ok, 0.)
            xi = tl.load(a + 2 * j + 1, ok, 0.)
            pr = tl.load(b + 2 * j, ok, 0.)
            pi = tl.load(b + 2 * j + 1, ok, 0.)
        # Match the order of rounding in the torch complex product.
        dst = out + row * (2 * f) + j
        real, imag = _cmul(xr, xi, pr, pi, FUSE_XI)
        tl.store(dst, real, ok)
        tl.store(dst + f, -imag, ok)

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

    @triton.jit
    def _pose_score(x: 'tl.tensor', p: 'tl.tensor', PROFILE: tl.constexpr) -> tl.tensor:
        if PROFILE:
            x = tl.maximum(x, 0., propagate_nan=tl.PropagateNan.ALL)
            return tl.div_rn(x * x, 4. * tl.maximum(p, 1.e-30, propagate_nan=tl.PropagateNan.ALL))
        return x - p

    @triton.jit
    def _first_max(
        best: 'tl.tensor', winner: 'tl.tensor', value: 'tl.tensor', index: 'tl.tensor',
    ) -> 'tuple[tl.tensor, tl.tensor]':
        # Like torch.max, keep the first tie or the first NaN.
        take = (value > best) | ((value != value) & (best == best))
        return tl.where(take, value, best), tl.where(take, index, winner)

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
        _store_max(_pose_score(x, p, True), col, scores + row, indices + row, BLOCK)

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
        j = i + (i // width) * width
        a = tl.full((BLOCK,), -float("inf"), tl.float32)
        b = a
        ia = tl.full((BLOCK,), 0, tl.int32)
        ib = ia
        for s in tl.static_range(S):
            u = tl.load(real + i + s * n, valid, 0.)
            v = tl.load(imag + i + s * n, valid, 0.)
            if indices is None:
                # Shortlist scores are monotone in the cross term. Exact
                # rescoring later determines the first shift among rounded ties.
                a = tl.maximum(a, u + v, propagate_nan=tl.PropagateNan.ALL)
                b = tl.maximum(b, u - v, propagate_nan=tl.PropagateNan.ALL)
            else:
                a, ia = _first_max(a, ia, _pose_score(u + v, p, True), s)
                b, ib = _first_max(b, ib, _pose_score(u - v, p, True), s)
        if indices is None:
            a, b = _pose_score(a, p, True), _pose_score(b, p, True)
        else:
            tl.store(indices + j, ia, valid)
            tl.store(indices + j + width, ib, valid)
        tl.store(scores + j, a, valid)
        tl.store(scores + j + width, b, valid)

    try:
        from triton.language.extra.cuda import libdevice
    except ImportError:
        libdevice = None

    @kernel(do_not_specialize=["width", "count"])
    def class_add_rows(
        dst: 'tl.tensor', ids: 'tl.tensor', src: 'tl.tensor', width: 'tl.tensor', count: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        # The compact denominator visits each row once. Keep the FP32
        # addition and avoid both an atomic and a full gathered copy.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < count
        row = tl.load(ids + i // width, valid, 0)
        pos = row * width + i % width
        value = tl.load(src + i, valid, 0.).to(tl.float32)
        tl.store(dst + pos, tl.load(dst + pos, valid, 0.) + value, valid)

    @kernel(do_not_specialize=["n", "count"])
    def class_group_max(
        scores: 'tl.tensor', out: 'tl.tensor', n: 'tl.tensor', count: 'tl.tensor', G: tl.constexpr,
        T: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Combine consecutive rotations before reducing the short x-shift axis.
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.arange(0, W)
        base = ((row // n) * G * n + row % n) * T
        valid = (row[:, None] < count) & (x[None, :] < T)
        best = tl.full((BLOCK, W), -float("inf"), tl.float32)
        for g in tl.static_range(G):
            v = tl.load(scores + base[:, None] + g * n * T + x[None, :], valid, -float("inf"))
            best = tl.maximum(best, v, propagate_nan=tl.PropagateNan.ALL)
        # tl.max ignores NaNs. Preserve torch.amax's bad-particle handling.
        bad = tl.max((best != best).to(tl.int32), 1)
        tl.store(out + row, tl.where(bad != 0, float("nan"), tl.max(best, 1)), row < count)

    @kernel(do_not_specialize=["size", "n", "t"])
    def class_posterior(
        ll: 'tl.tensor', lse: 'tl.tensor', dst: 'tl.tensor', size: 'tl.tensor', n: 'tl.tensor', t: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        # [y shift, class-angle, particle, x shift]. Use CUDA expf to
        # retain torch.exp rounding, including the low-probability tail.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(ll + i, i < size, 0.)
        offset = tl.load(lse + (i // t) % n)
        tl.store(dst + i, libdevice.exp(x - offset), i < size)

    @kernel(do_not_specialize=["rows", "n"])
    def class_marginal(
        ll: 'tl.tensor', lse: 'tl.tensor', out: 'tl.tensor', rows: 'tl.tensor', n: 'tl.tensor', T: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        # Sum shifts while the posterior is in registers. Match the CUDA
        # sum over (y,x): strided lane totals then descending shuffle offsets.
        W: tl.constexpr = 16 if T == 5 else 32
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        norm = tl.load(lse + row % n)
        total = tl.full((BLOCK, W), 0., tl.float32)
        for start in tl.static_range(0, T * T, W):
            k = start + tl.arange(0, W)
            addr = ((k // T)[None, :] * rows + row[:, None]) * T + (k % T)[None, :]
            valid = (row[:, None] < rows) & (k[None, :] < T * T)
            score = tl.load(ll + addr, valid, -float("inf"))
            weight = libdevice.exp(score - norm[:, None])
            tl.store(ll + addr, weight, valid)
            total += weight
        # tl.sum can change the addition order with the launch layout.
        for level in tl.static_range(4 if W == 16 else 5):
            pairs = tl.reshape(total, (BLOCK, 2, (W >> level) // 2))
            left, right = tl.split(tl.permute(pairs, (0, 2, 1)))
            total = left + right
        tl.store(out + row, tl.reshape(total, (BLOCK,)), row < rows)

    @kernel(do_not_specialize=["n", "b", "F", "T"])
    def class_rows(
        y: 'tl.tensor', phase: 'tl.tensor', g1: 'tl.tensor', g2: 'tl.tensor', n: 'tl.tensor', b: 'tl.tensor',
        F: 'tl.tensor', T: 'tl.tensor', FUSE_XI: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One spectrum row per particle and vertical frequency. Each lane
        # writes the same complex product into both real GEMM layouts.
        row = tl.program_id(0)
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        ok = i < T * F
        src = ((row % n) * b + row // n) * F + i % F
        ph = (i % F) * T + i // F
        re, im = _cmul(tl.load(y + 2 * src, ok, 0.), tl.load(y + 2 * src + 1, ok, 0.),
                       tl.load(phase + 2 * ph, ok, 0.), -tl.load(phase + 2 * ph + 1, ok, 0.), FUSE_XI)
        dst = row * (2 * T * F) + i + (i // F) * F
        tl.store(g1 + dst, re, ok)
        tl.store(g1 + dst + F, im, ok)
        tl.store(g2 + dst, -im, ok)
        tl.store(g2 + dst + F, re, ok)

    @kernel(do_not_specialize=["particles", "pitch", "n", "height", "stride"])
    def class_shift(
        phase: 'tl.tensor', spectra: 'tl.tensor', dst: 'tl.tensor', power: 'tl.tensor', prior: 'tl.tensor',
        particles: 'tl.tensor', pitch: 'tl.tensor', n: 'tl.tensor', height: 'tl.tensor', stride: 'tl.tensor',
        T: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # A column holds one reference, particle and x shift. Keep exactly
        # T accumulators per column, avoiding a padded 16 for nine shifts.
        j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        pair = tl.program_id(0) * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
        cc = ()
        for t in tl.static_range(T):
            cc += (tl.full((BLOCK,), 0., tl.float32),)
        for k in tl.range(0, height, loop_unroll_factor=2):
            xy = tl.load(spectra + 2 * k * n + pair, pair < 2 * n, 0.)
            x, y = tl.split(tl.reshape(xy, (BLOCK, 2)))
            # Preserve complex GEMM's real then imaginary FMA order.
            updated = ()
            for t in tl.static_range(T):
                p = phase + 2 * (t * height + k)
                updated += (tl.fma(-tl.load(p + 1), y, tl.fma(tl.load(p), x, cc[t])),)
            cc = updated
        if power is not None:
            # j flattens reference, particle and x. The score correction
            # is the same for every y shift in this column.
            ref = (j // T) // particles
            particle = (j // T) % particles
            d = tl.load(power + particle * pitch + ref, j < n, 0.)
            lp = tl.load(prior + ref, j < n, 0.)
        for t in tl.static_range(T):
            score = cc[t]
            if power is not None:
                score = (score + score) - d + lp
            tl.store(dst + t * stride + j, score, j < n)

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
        cross: 'tl.tensor', power: 'tl.tensor', prior: 'tl.tensor', scores: 'tl.tensor', indices: 'tl.tensor',
        n: 'tl.tensor', width: 'tl.tensor', scale: 'tl.tensor', S: 'tl.tensor', start: 'tl.tensor',
        PROFILE: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Compare after rounding each score. Equal scores, including
        # nonpositive profiled contrasts, select the first shift, just like torch.max.
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        p = tl.load(power + i, valid, 1.) * scale
        if prior is not None:
            bias = tl.load(prior + i % width, valid, 0.)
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
            value = _pose_score(x, p, PROFILE)
            # Adding the prior can create a rounded tie. Compare only afterwards.
            if prior is not None:
                value += bias
            best, winner = _first_max(best, winner, value, first + s)
        tl.store(scores + i, best, valid)
        tl.store(indices + i, winner, valid)
