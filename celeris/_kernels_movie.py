# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Triton movie kernels. Loaded only when the GPU backend is enabled."""

from collections.abc import Callable


def register(kernel: Callable, multiply: Callable) -> None:
    global _cmul, _shift, _apply_phases, _add_four, _store_four
    _cmul = multiply
    import triton
    import triton.language as tl
    try:
        from triton.language.extra.cuda import libdevice
    except ImportError:
        libdevice = None

    @kernel
    def ctf(
        out: 'tl.tensor', s2: 'tl.tensor', angle: 'tl.tensor', quartic: 'tl.tensor', du: 'tl.tensor',
        dv: 'tl.tensor', da: 'tl.tensor', phase: 'tl.tensor', scale: 'tl.tensor', bf: 'tl.tensor',
        pi_lam: 'tl.tensor', k3: 'tl.tensor', F: 'tl.tensor', INTACT: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        live = i < F
        u, v = tl.load(du + row), tl.load(dv + row)
        theta = tl.load(angle + i, live, 0.0) - tl.load(da + row)
        df = 0.5 * (u + v) + 0.5 * (u - v) * tl.cos(2.0 * theta)
        radius2 = tl.load(s2 + i, live, 0.0)
        chi = pi_lam * df * radius2
        q = tl.load(quartic + i, live, 0.0)
        if scale is None:
            # Defocus search supplies the unsigned quartic and needs squared CTF.
            chi = chi - q + k3
            if phase is not None:
                chi += tl.load(phase + row)
            c = tl.sin(chi)
            value = c * c
        else:
            chi = chi + q + k3 + tl.load(phase + row)
            sc = tl.load(scale + row)
            value = sc * tl.sin(chi)
            if INTACT:
                value = tl.where(tl.abs(chi) < 1.5707963267948966, sc, value)
            if bf is not None:
                value *= libdevice.exp(-tl.load(bf + row) * radius2 * 0.25)
        tl.store(out + row * F + i, value, live)

    @kernel
    def pack_strips(
        data: 'tl.tensor', offsets: 'tl.tensor', lengths: 'tl.tensor', out: 'tl.tensor', stride: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        start = tl.load(offsets + row)
        valid = i < tl.load(lengths + row)
        x = tl.load(data + start + i, valid, 0)
        tl.store(out + row * stride + i, x, valid)

    @triton.jit
    def _shift(
        src: 'tl.tensor', x: 'tl.tensor', y: 'tl.tensor', shift: 'tl.tensor', live: 'tl.tensor',
        FUSE_XI: tl.constexpr,
    ) -> 'tuple[tl.tensor, tl.tensor]':
        angle = (y * tl.load(shift + 1) + x * tl.load(shift)) * (-6.283185307179586)
        return _cmul(tl.load(src, live, 0.), tl.load(src + 1, live, 0.), tl.cos(angle), tl.sin(angle), FUSE_XI)

    @triton.jit
    def _apply_phases(
        a: 'tl.tensor', b: 'tl.tensor', px: 'tl.tensor', py: 'tl.tensor', live: 'tl.tensor', FUSE_XI: tl.constexpr,
    ) -> 'tuple[tl.tensor, tl.tensor]':
        # Apply horizontal then vertical phase, rounding after each product.
        r, i = _cmul(a, b, tl.load(px, live, 0.), tl.load(px + 1, live, 0.), FUSE_XI)
        return _cmul(r, i, tl.load(py, live, 0.), tl.load(py + 1, live, 0.), FUSE_XI)

    @triton.jit
    def _add_four(sums: 'tl.tuple', re: 'tl.tensor', im: 'tl.tensor') -> 'tuple[tuple[tl.tensor, tl.tensor], ...]':
        # Rotate the four independent complex accumulators in PyTorch sum order.
        return sums[1], sums[2], sums[3], (sums[0][0] + re, sums[0][1] + im)

    @triton.jit
    def _store_four(dst: 'tl.tensor', sums: 'tl.tuple', live: 'tl.tensor') -> None:
        for j in tl.static_range(2):
            tl.store(dst + j, sums[0][j] + sums[1][j] + sums[2][j] + sums[3][j], live)

    @kernel
    def motion_sum(
        ft: 'tl.tensor', shifts: 'tl.tensor', weights: 'tl.tensor', ky: 'tl.tensor', kx: 'tl.tensor',
        out: 'tl.tensor', frames: 'tl.tensor', tile_stride: 'tl.tensor', frame_stride: 'tl.tensor',
        H: tl.constexpr, W: tl.constexpr, FUSE_XI: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One lane per Fourier sample. Match the four interleaved partial
        # sums of each complex reduction, including the two half movies.
        tile = tl.program_id(1)
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = p < H * W
        y = tl.load(ky + p // W, live, 0.)
        x = tl.load(kx + p % W)
        zero = tl.full((BLOCK,), 0., tl.float32)
        empty = ((zero, zero),) * 4
        plain, total, even, odd = empty, empty, empty, empty
        for start in range(0, frames, 8):
            for j in tl.static_range(8):
                f = start + j
                shift = shifts + 2 * (tile * frames + f)
                src = ft + 2 * (tile * tile_stride + f * frame_stride + p)
                re, im = _shift(src, x, y, shift, live, FUSE_XI)
                plain = _add_four(plain, re, im)
                w = tl.load(weights + f * H * W + p, live, 0.)
                total = _add_four(total, re * w, im * w)
                if j % 2 == 0:
                    even = _add_four(even, re * w, im * w)
                else:
                    odd = _add_four(odd, re * w, im * w)
        for channel in tl.static_range(4):
            dst = out + 2 * ((tile * 4 + channel) * H * W + p)
            _store_four(dst, (plain, total, even, odd)[channel], live)

    @kernel(do_not_specialize=["index"])
    def cut_frame(
        frame: 'tl.tensor', centres: 'tl.tensor', boxes: 'tl.tensor', ny: 'tl.tensor', nx: 'tl.tensor',
        frames: 'tl.tensor', index: 'tl.tensor', H: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        particle = tl.program_id(1)
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        centre = centres + 2 * (particle * frames + index)
        x = tl.maximum(0, tl.minimum(nx - 1, tl.load(centre) + (i % H - H // 2)))
        y = tl.maximum(0, tl.minimum(ny - 1, tl.load(centre + 1) + (i // H - H // 2)))
        frame = frame + index.to(tl.int64) * ny * nx
        values = tl.load(frame + y * nx + x, i < H * H, 0.)
        tl.store(boxes + particle * H * H + i, values, i < H * H)

    @kernel(do_not_specialize=["index"])
    def cut_phase(
        src: 'tl.tensor', px: 'tl.tensor', py: 'tl.tensor', dst: 'tl.tensor', frames: 'tl.tensor',
        index: 'tl.tensor', H: tl.constexpr, W: tl.constexpr, FULL: tl.constexpr, FUSE_XI: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        # Read only retained frequencies, including the negative rows of the crop.
        particle = tl.program_id(1)
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = i < H * W
        row = i // W
        col = i % W
        y = tl.where(row < (H + 1) // 2, row, row + FULL - H)
        f = src + 2 * ((particle * FULL + y) * (FULL // 2 + 1) + col)
        a = tl.load(f, live, 0.)
        b = tl.load(f + 1, live, 0.)
        offset = particle * frames + index
        xphase = px + 2 * (offset * W + col)
        yphase = py + 2 * (offset * H + row)
        re, im = _apply_phases(a, b, xphase, yphase, live, FUSE_XI)
        out = dst + 2 * (offset * H * W + i)
        tl.store(out, re, live)
        tl.store(out + 1, im, live)

    @kernel
    def add_moment(
        mom: 'tl.tensor', flat: 'tl.tensor', neg: 'tl.tensor', weight: 'tl.tensor', out: 'tl.tensor',
        size: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # Gather a moment at the nearest frequency, reflecting negative
        # horizontal frequencies, then accumulate without a gathered batch.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = tl.program_id(1) * size
        live = i < size
        j = tl.load(flat + i, live, 0)
        flip = tl.load(neg + i, live, False)
        src = mom + 2 * (row + j)
        a = tl.load(src, live, 0.)
        b = tl.load(src + 1, live, 0.)
        b = tl.where(flip, -b, b)
        u = tl.load(weight + 2 * i, live, 0.)
        v = tl.load(weight + 2 * i + 1, live, 0.)
        dst = out + 2 * (row + i)
        re = tl.load(dst, live, 0.)
        im = tl.load(dst + 1, live, 0.)
        tl.store(dst, re + tl.fma(a, u, -b * v), live)
        tl.store(dst + 1, im + tl.fma(a, v, b * u), live)

    @kernel
    def polish_sum(
        x: 'tl.tensor', weights: 'tl.tensor', px: 'tl.tensor', py: 'tl.tensor', out: 'tl.tensor',
        size: 'tl.tensor', frames: 'tl.tensor', H: tl.constexpr, W: tl.constexpr, FUSE_XI: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        # Each lane owns one output frequency for one particle. Apply the
        # two phase factors in order, then reduce four interleaved streams.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = i < size
        p = i % (H * W)
        particle = i // (H * W)
        zero = tl.full((BLOCK,), 0., tl.float32)
        sums = ((zero, zero),) * 4
        for start in range(0, frames, 4):
            for lane in tl.static_range(4):
                f = start + lane
                row = particle * frames + f
                src = x + 2 * (row * (H * W) + p)
                weight = tl.load(weights + f * (H * W) + p, live, 0.)
                a = tl.load(src, live, 0.) * weight
                b = tl.load(src + 1, live, 0.) * weight
                col_phase = px + 2 * (row * W + p % W)
                row_phase = py + 2 * (row * H + p // W)
                r, z = _apply_phases(a, b, col_phase, row_phase, live, FUSE_XI)
                sums = _add_four(sums, r, z)
        _store_four(out + 2 * i, sums, live)

    @kernel
    def pack_pixels(
        x: 'tl.tensor', hot: 'tl.tensor', prefix: 'tl.tensor', out: 'tl.tensor', n: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        tile = tl.program_id(0)
        i = tile * BLOCK + tl.arange(0, BLOCK)
        before = tl.load(prefix + tile)
        after = tl.load(prefix + tile + 1)
        value = tl.load(x + i, i < n, 0.)
        if before == after:
            tl.store(out + i - before, value, i < n)
        else:
            bad = tl.load(hot + i, i < n, 0).to(tl.int32)
            dest = i - before - tl.cumsum(bad, 0)
            tl.store(out + dest, value, (i < n) & (bad == 0))

    @kernel
    def defocus_terms(
        phase: 'tl.tensor', env: 'tl.tensor', radius2: 'tl.tensor', offsets: 'tl.tensor', q: 'tl.tensor',
        r: 'tl.tensor', num: 'tl.tensor', den: 'tl.tensor', f: 'tl.tensor', count: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        # Reuse one frequency strip for all trial offsets in this tile.
        row = tl.program_id(0)
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        valid = j < f
        i = row * f + j
        base = tl.load(phase + i, valid, 0.)
        scale = tl.load(env + i, valid, 0.)
        s2 = tl.load(radius2 + j, valid, 0.)
        cross = tl.load(q + i, valid, 0.)
        power = tl.load(r + i, valid, 0.)
        for k in range(count):
            delta = tl.load(offsets + row * count + k)
            c = scale * tl.sin(base + delta * s2)
            dst = (row * count + k) * f + j
            tl.store(num + dst, cross * c, valid)
            tl.store(den + dst, power * (c * c), valid)

    @kernel
    def cross_spectrum(
        ref: 'tl.tensor', batch: 'tl.tensor', out: 'tl.tensor', count: 'tl.tensor', width: 'tl.tensor',
        FUSE_XI: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < count
        j = i % width
        a = tl.load(ref + 2*j, valid, 0.)
        b = tl.load(ref + 2*j + 1, valid, 0.)
        c = tl.load(batch + 2*i, valid, 0.)
        d = tl.load(batch + 2*i + 1, valid, 0.)
        re, im = _cmul(a, b, c, -d, FUSE_XI)
        tl.store(out + 2*i, re, valid)
        tl.store(out + 2*i + 1, im, valid)
