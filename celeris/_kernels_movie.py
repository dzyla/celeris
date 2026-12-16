# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Triton movie kernels. Loaded only when the GPU backend is enabled."""

from collections.abc import Callable


def register(kernel: Callable) -> None:
    import triton
    import triton.language as tl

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
    def _add_four(sums: 'tl.tuple', x: 'tl.tensor') -> 'tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]':
        return (sums[1], sums[2], sums[3], sums[0] + x)

    @kernel
    def motion_sum(
        ft: 'tl.tensor', shifts: 'tl.tensor', weights: 'tl.tensor', ky: 'tl.tensor', kx: 'tl.tensor',
        out: 'tl.tensor', frames: 'tl.tensor', tile_stride: 'tl.tensor', frame_stride: 'tl.tensor',
        H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One lane per Fourier sample. Match the four interleaved partial
        # sums of each complex reduction, including the two half movies.
        tile = tl.program_id(1)
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = p < H * W
        y = tl.load(ky + p // W, live, 0.)
        x = tl.load(kx + p % W)
        zero = tl.full((BLOCK,), 0., tl.float32)
        plain_r = (zero, zero, zero, zero)
        plain_i = (zero, zero, zero, zero)
        total_r = (zero, zero, zero, zero)
        total_i = (zero, zero, zero, zero)
        even_r = (zero, zero, zero, zero)
        even_i = (zero, zero, zero, zero)
        odd_r = (zero, zero, zero, zero)
        odd_i = (zero, zero, zero, zero)
        for start in range(0, frames, 8):
            for j in tl.static_range(8):
                f = start + j
                shift = shifts + 2 * (tile * frames + f)
                angle = (y * tl.load(shift + 1) + x * tl.load(shift)) * (-6.283185307179586)
                c = tl.cos(angle)
                s = tl.sin(angle)
                src = ft + 2 * (tile * tile_stride + f * frame_stride + p)
                a = tl.load(src, live, 0.)
                b = tl.load(src + 1, live, 0.)
                re = tl.fma(a, c, -b * s)
                im = tl.fma(a, s, b * c)
                plain_r = _add_four(plain_r, re)
                plain_i = _add_four(plain_i, im)
                w = tl.load(weights + f * H * W + p, live, 0.)
                total_r = _add_four(total_r, re * w)
                total_i = _add_four(total_i, im * w)
                if j % 2 == 0:
                    even_r = _add_four(even_r, re * w)
                    even_i = _add_four(even_i, im * w)
                else:
                    odd_r = _add_four(odd_r, re * w)
                    odd_i = _add_four(odd_i, im * w)
        for channel in tl.static_range(4):
            dst = out + 2 * ((tile * 4 + channel) * H * W + p)
            r = (plain_r, total_r, even_r, odd_r)[channel]
            z = (plain_i, total_i, even_i, odd_i)[channel]
            tl.store(dst, r[0] + r[1] + r[2] + r[3], live)
            tl.store(dst + 1, z[0] + z[1] + z[2] + z[3], live)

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
        index: 'tl.tensor', H: tl.constexpr, W: tl.constexpr, FULL: tl.constexpr, BLOCK: tl.constexpr,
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
        r = tl.load(xphase, live, 0.)
        s = tl.load(xphase + 1, live, 0.)
        u = tl.load(yphase, live, 0.)
        v = tl.load(yphase + 1, live, 0.)
        ar = tl.fma(a, r, -b * s)
        ai = tl.fma(a, s, b * r)
        out = dst + 2 * (offset * H * W + i)
        tl.store(out, tl.fma(ar, u, -ai * v), live)
        tl.store(out + 1, tl.fma(ar, v, ai * u), live)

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
        size: 'tl.tensor', frames: 'tl.tensor', H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Each lane owns one output frequency for one particle. Apply the
        # two phase factors in order, then reduce four interleaved streams.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = i < size
        p = i % (H * W)
        particle = i // (H * W)
        zero = tl.full((BLOCK,), 0., tl.float32)
        re = (zero, zero, zero, zero)
        im = (zero, zero, zero, zero)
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
                r = tl.load(col_phase, live, 0.)
                s = tl.load(col_phase + 1, live, 0.)
                u = tl.load(row_phase, live, 0.)
                v = tl.load(row_phase + 1, live, 0.)
                ar = tl.fma(a, r, -b * s)
                ai = tl.fma(a, s, b * r)
                re = (re[1], re[2], re[3], re[0] + tl.fma(ar, u, -ai * v))
                im = (im[1], im[2], im[3], im[0] + tl.fma(ar, v, ai * u))
        tl.store(out + 2 * i, re[0] + re[1] + re[2] + re[3], live)
        tl.store(out + 2 * i + 1, im[0] + im[1] + im[2] + im[3], live)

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
        BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < count
        j = i % width
        a = tl.load(ref + 2*j, valid, 0.)
        b = tl.load(ref + 2*j + 1, valid, 0.)
        c = tl.load(batch + 2*i, valid, 0.)
        d = tl.load(batch + 2*i + 1, valid, 0.)
        # (a + ib)(c - id), with the FP32 FMA order of torch CUDA.
        tl.store(out + 2*i, tl.fma(a, c, b*d), valid)
        tl.store(out + 2*i + 1, tl.fma(-a, d, b*c), valid)
