# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Triton filter kernels. Loaded only when the GPU backend is enabled."""

from collections.abc import Callable


def register(kernel: Callable) -> None:
    import triton
    import triton.language as tl

    @kernel
    def distance_axis(
        src: 'tl.tensor', dst: 'tl.tensor', n: 'tl.tensor', tiles: 'tl.tensor', WIDTH: tl.constexpr,
        ROWS: tl.constexpr,
    ) -> None:
        # The nearest squared distance along a line is min_j(d[j] + (i-j)^2).
        # Rotate x to the front on write so the next pass reads contiguous lines.
        block = tl.program_id(0)
        line = block // tiles
        i = block % tiles * ROWS + tl.arange(0, ROWS)
        j = tl.arange(0, WIDTH)
        d = tl.load(src + line * n + j, j < n, 1 << 25)
        delta = i[:, None] - j[None, :]
        best = tl.min(d[None, :] + delta * delta, axis=1)
        tl.store(dst + i * n * n + line, best, i < n)

    try:
        from triton.language.extra.cuda import libdevice
    except ImportError:
        libdevice = None
    cuda_kernel = kernel if libdevice is not None else triton.jit

    @triton.jit
    def _fft_radius(
        i: 'tl.tensor', valid: 'tl.tensor', k2: 'tl.tensor', n: 'tl.tensor', TRANSPOSED: tl.constexpr,
        INTEGER_Z: tl.constexpr = False,
    ) -> tl.tensor:
        # cuFFT often returns contiguous (z, x, y) storage for logical
        # (x, y, z). Traverse physical order and reconstruct |k| from
        # one short axis table, retaining the x + y + z addition order.
        if TRANSPOSED:
            z, xy = i // (n * n), i % (n * n)
        else:
            width = n // 2 + 1
            z, xy = i % width, i // width
        a = tl.load(k2 + xy // n, valid, 0.)
        b = tl.load(k2 + xy % n, valid, 0.)
        # kgrid3 uses integer coordinates along its short axis. The filter
        # grid instead uses fftfreq(n) * n, which may round differently.
        if INTEGER_Z:
            coord = z.to(tl.float32)
            c = coord * coord
        else:
            c = tl.load(k2 + z, valid, 0.)
        return tl.sqrt_rn((a + b) + c)

    @cuda_kernel
    def gaussian(
        ft: 'tl.tensor', k2: 'tl.tensor', scale: 'tl.tensor', inv_n: 'tl.tensor', size: 'tl.tensor',
        n: 'tl.tensor', TRANSPOSED: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < size
        radius = _fft_radius(i, valid, k2, n, TRANSPOSED)
        # Keep both multiplications and use CUDA expf to match torch.exp.
        x = (radius * scale) * inv_n
        w = libdevice.exp(-2. * (x * x))
        re = tl.load(ft + 2 * i, valid, 0.)
        im = tl.load(ft + 2 * i + 1, valid, 0.)
        tl.store(ft + 2 * i, re * w, valid)
        tl.store(ft + 2 * i + 1, im * w, valid)

    @triton.jit
    def _shell_value(x: 'tl.tensor', curve: 'tl.tensor', last: 'tl.tensor', LINEAR: tl.constexpr) -> tl.tensor:
        # The low band interpolates weights. Noise uses the nearest
        # shell (ties to even), with unit noise beyond the last shell.
        if LINEAR:
            j = tl.minimum(x.to(tl.int32), last)
            a = x - j
            left = tl.load(curve + j)
            right = tl.load(curve + tl.minimum(j + 1, last))
            val = tl.where(x < last, left * (1. - a) + right * a, 0.)
        else:
            j = tl.minimum(libdevice.rint(x).to(tl.int32), last)
            val = tl.where(x < last, tl.load(curve + j), 1.)
        return val

    @cuda_kernel
    def shell_curve(
        kk: 'tl.tensor', curve: 'tl.tensor', last: 'tl.tensor', out: 'tl.tensor', n: 'tl.tensor',
        LINEAR: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(kk + i, i < n, 0.)
        val = _shell_value(x, curve, last, LINEAR)
        tl.store(out + i, val, i < n)

    @triton.jit
    def _band_weight(
        x: 'tl.tensor', inv_low: 'tl.tensor', inv_log_ratio: 'tl.tensor', j: 'tl.tensor', last: 'tl.tensor',
    ) -> tl.tensor:
        d = tl.log(tl.maximum(x, 1.0e-6) * inv_low) * inv_log_ratio - j
        w = tl.cos(1.5707963267948966 * tl.maximum(-1.0, tl.minimum(d, 1.0)))
        flat = ((j == 0) & (d < 0)) | ((last != 0) & (d > 0))
        return tl.where(flat, 1.0, w * w)

    @kernel
    def band_filter(
        kk: 'tl.tensor', inv_low: 'tl.tensor', inv_log_ratio: 'tl.tensor', j: 'tl.tensor', last: 'tl.tensor',
        out: 'tl.tensor', n: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(kk + i, i < n, 0.0)
        tl.store(out + i, _band_weight(x, inv_low, inv_log_ratio, j, last), i < n)

    @cuda_kernel
    def band_product(
        ft: 'tl.tensor', k2: 'tl.tensor', inv_low: 'tl.tensor', inv_log_ratio: 'tl.tensor', j: 'tl.tensor',
        last: 'tl.tensor', curve: 'tl.tensor', end: 'tl.tensor', out: 'tl.tensor', size: 'tl.tensor',
        n: 'tl.tensor', LINEAR: tl.constexpr, TRANSPOSED: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < size
        x = _fft_radius(i, valid, k2, n, TRANSPOSED)
        w = _band_weight(x, inv_low, inv_log_ratio, j, last)
        re = tl.load(ft + 2 * i, valid, 0.) * w
        im = tl.load(ft + 2 * i + 1, valid, 0.) * w
        if curve is not None:
            # Match (spectrum * band) * curve, including both roundings.
            scale = _shell_value(x, curve, end, LINEAR)
            re, im = re * scale, im * scale
        tl.store(out + 2 * i, re, valid)
        tl.store(out + 2 * i + 1, im, valid)

    @kernel
    def octant_product(
        ft: 'tl.tensor', index: 'tl.tensor', weights: 'tl.tensor', out: 'tl.tensor', B: tl.constexpr,
        TRANSPOSED: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        H: tl.constexpr = B // 2 + 1
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < B * B * H
        if TRANSPOSED:
            z, x, y = i // (B * B), i // B % B, i % B
        else:
            x, y, z = i // (B * H), i // H % B, i % H
        x = tl.minimum(x, B - x)
        y = tl.minimum(y, B - y)
        if TRANSPOSED:
            j = (z * H + x) * H + y
        else:
            j = (x * H + y) * H + z
        shell = tl.load(index + j, valid, 0)
        w = tl.load(weights + shell, valid, 0.)
        re = tl.load(ft + 2 * i, valid, 0.)
        im = tl.load(ft + 2 * i + 1, valid, 0.)
        tl.store(out + 2 * i, re * w, valid)
        tl.store(out + 2 * i + 1, im * w, valid)

    @kernel
    def blend(
        lr: 'tl.tensor', lp: 'tl.tensor', out: 'tl.tensor', wsum: 'tl.tensor', left: 'tl.tensor',
        centre: 'tl.tensor', right: 'tl.tensor', up: 'tl.tensor', down: 'tl.tensor', first: 'tl.tensor',
        last: 'tl.tensor', n: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # Avoid contracting the weighted product with the following addition.
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        x = tl.load(lr + i, valid, 0.)
        w = tl.where(x <= centre, (x - left) * up, (right - x) * down)
        w = tl.minimum(1., tl.maximum(0., w))
        w = tl.where(((first != 0) & (x <= centre)) | ((last != 0) & (x >= centre)), 1., w)
        value = tl.load(lp + i, valid, 0.)
        total = tl.load(out + i, valid, 0.)
        weight = tl.load(wsum + i, valid, 0.)
        tl.store(out + i, total + value * w, valid)
        tl.store(wsum + i, weight + w, valid)

    @kernel
    def resize_band(
        src: 'tl.tensor', dst: 'tl.tensor', sx: 'tl.tensor', sy: 'tl.tensor', sz: 'tl.tensor', n: 'tl.tensor',
        m: 'tl.tensor', PAD: tl.constexpr, TILE: tl.constexpr,
    ) -> None:
        # Tile the two axes that can be contiguous in cuFFT and torch layouts.
        x = tl.program_id(2)
        y = tl.program_id(1) * TILE + tl.arange(0, TILE)[:, None]
        z = tl.program_id(0) * TILE + tl.arange(0, TILE)[None, :]
        valid = (y < n) & (z <= n // 2)
        if PAD:
            # Retain the negative Nyquist plane on each wrapped axis.
            keep = ((x < m // 2) | (x >= n - m // 2)) & ((y < m // 2) | (y >= n - m // 2)) & (z <= m // 2)
        else:
            # Cropping removes all three Nyquist planes.
            keep = (x != n // 2) & (y != n // 2) & (z != n // 2)
        a = tl.where(x < n // 2, x, x + m - n)
        b = tl.where(y < n // 2, y, y + m - n)
        bits = tl.load(src + a * sx + b * sy + z * sz, valid & keep, other=0)
        if PAD:
            # Match rfftn output for the next inverse transform.
            tl.store(dst + (z * n + x) * n + y, bits, valid)
        else:
            tl.store(dst + (x * n + y) * (n // 2 + 1) + z, bits, valid)

    @kernel
    def gridding_iv(axis: 'tl.tensor', out: 'tl.tensor', N: tl.constexpr, BLOCK: tl.constexpr) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = i < N * N * N
        xy = tl.load(axis + i // (N * N), live, 1.) * tl.load(axis + i // N % N)
        k = xy * tl.load(axis + i % N)
        one = tl.full((BLOCK,), 1., tl.float32)
        variance = tl.div_rn(one, k * k)
        tl.store(out + i, tl.div_rn(one, tl.where(variance < 1.e-6, 1.e-6, variance)), live)

    @kernel
    def masked_power(
        band: 'tl.tensor', mask: 'tl.tensor', iv: 'tl.tensor', norm: 'tl.tensor', size: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < size
        x = tl.load(band + i, valid, 0.) * norm
        power = x * x
        if iv is not None:
            power *= tl.load(iv + i, valid, 0.)
        if mask is not None:
            m = tl.load(mask + i, valid, 0.)
            power *= m * m
        tl.store(band + i, power, valid)

    @kernel
    def local_gain(
        power: 'tl.tensor', power_norm: 'tl.tensor', band_norm: 'tl.tensor', scale: 'tl.tensor',
        inv_noise: 'tl.tensor', bias: 'tl.tensor', rho: 'tl.tensor', out: 'tl.tensor', k: 'tl.tensor',
        resolution: 'tl.tensor', band: 'tl.tensor', result: 'tl.tensor', keep: 'tl.tensor', n: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        p = tl.load(power + i, i < n, 0.0)
        p = (p * power_norm) * scale
        s = p * inv_noise - 1.0 - bias
        v = 2.0 * (tl.where(s < 0.0, 0.0, s) * rho)
        g = tl.div_rn(v, 1.0 + v)
        if keep:
            tl.store(out + i, g, i < n)
        if band is not None:
            x = tl.load(band + i, i < n, 0.)
            acc = tl.load(result + i, i < n, 0.)
            tl.store(result + i, acc + g * (x * band_norm), i < n)
        # Each voxel belongs to one lane. Keep previous bands below threshold.
        if resolution is not None:
            tl.store(resolution + i, k, (i < n) & (g >= 0.5))

    @kernel
    def slab_planes(
        src: 'tl.tensor', dst: 'tl.tensor', depth: 'tl.tensor', plane: 'tl.tensor', rows: 'tl.tensor',
        scale: 'tl.tensor', TILE: tl.constexpr,
    ) -> None:
        # cuFFT stores z samples together. Each block transposes one tile,
        # keeping both reads and writes contiguous along the fastest axis.
        xy = tl.program_id(0) * TILE + tl.arange(0, TILE)
        z = tl.program_id(1) * TILE + tl.arange(0, TILE)
        step = tl.program_id(2)
        src_idx = (step * plane + xy[:, None]) * depth + z[None, :]
        values = tl.load(src + src_idx, (xy[:, None] < plane) & (z[None, :] < rows), 0.)
        dst_idx = (step * rows + z[:, None]) * plane + xy[None, :]
        tl.store(dst + dst_idx, tl.trans(values * scale), (z[:, None] < rows) & (xy[None, :] < plane))

    @kernel
    def inverse_crop(
        src: 'tl.tensor', dst: 'tl.tensor', weights: 'tl.tensor', start: 'tl.tensor', scale: 'tl.tensor',
        b: 'tl.tensor', G: 'tl.tensor', PRE: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One complex row per program. Crop directly in centred order.
        row = tl.program_id(0)
        x = tl.arange(0, BLOCK)
        col = tl.where(x < b // 2, G + x - b // 2, x - b // 2)
        value = tl.load(src + 2 * (row * G + col), x < b, 0.) * scale
        factor = tl.load(weights + start + row // b) * tl.load(weights + row % b)
        factor *= tl.load(weights + x, x < b, 1.)
        if PRE:
            value *= factor
        else:
            value = tl.div_rn(value, factor)
        tl.store(dst + row * b + x, value, x < b)

    @kernel
    def corrected_slab(
        src: 'tl.tensor', weights: 'tl.tensor', out: 'tl.tensor', start: 'tl.tensor', b: 'tl.tensor',
        G: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # Unshift the last axis into cuFFT order and zero the padded gap.
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mid = b // 2
        x = tl.where(col < b - mid, col + mid, col - G + mid)
        live = (col < G) & ((col < b - mid) | (col >= G - mid))
        z = start + row // b
        factor = tl.load(weights + z) * tl.load(weights + row % b)
        factor *= tl.load(weights + x, live, 1.)
        value = tl.load(src + row.to(tl.int64) * b + x, live, 0.)
        at = 2 * (row.to(tl.int64) * G + col)
        tl.store(out + at, tl.div_rn(value, factor), col < G)
        tl.store(out + at + 1, 0., col < G)

    @kernel
    def lowpass(
        ft: 'tl.tensor', weights: 'tl.tensor', G: 'tl.tensor', CHANNELS: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One row belongs to one (z, y) pair. Planar spectra repeat the
        # rows for the second channel. Interleaved rows have two floats per x.
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        valid = col < G * CHANNELS
        ptr = ft + row.to(tl.int64) * (G * CHANNELS) + col
        value = tl.load(ptr, valid, 0.)
        value *= tl.load(weights + (row // G) % G)
        value *= tl.load(weights + row % G)
        value *= tl.load(weights + col // CHANNELS, valid, 0.)
        tl.store(ptr, value, valid)

    @kernel
    def filter_slab(
        slab: 'tl.tensor', weights: 'tl.tensor', cube: 'tl.tensor', G: tl.constexpr, radius: 'tl.tensor',
        start: 'tl.tensor', width: tl.constexpr, scale: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # The inverse consumes the entire unshifted slab. Only frequencies
        # in the centred window need a second copy for later projections.
        j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        z = j // (2 * width * G)
        y = j // (2 * width) % G
        x = start + j // 2 % width
        live = z < G
        value = tl.load(slab + j, live, 0.) * scale
        value *= tl.load(weights + z, live, 0.)
        value *= tl.load(weights + y)
        value *= tl.load(weights + x)
        tl.store(slab + j, value, live)
        iz = tl.where(z < G // 2, z, z - G) + radius
        iy = tl.where(y < G // 2, y, y - G) + radius
        ix = tl.where(x < G // 2, x, x - G) + radius
        w = 2 * radius
        keep = live & (iz >= 0) & (iz < w) & (iy >= 0) & (iy < w) & (ix >= 0) & (ix < w)
        tl.store(cube + 2 * ((iz * w + iy) * w + ix) + j % 2, value, keep)

    @cuda_kernel
    def fsc_grid(
        k2: 'tl.tensor', out: 'tl.tensor', count: 'tl.tensor', n: 'tl.tensor', TRANSPOSED: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < count
        radius = _fft_radius(i, valid, k2, n, TRANSPOSED, INTEGER_Z=True)
        tl.store(out + i, libdevice.rint(radius).to(tl.int16), valid)
