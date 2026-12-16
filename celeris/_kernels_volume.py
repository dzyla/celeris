# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Triton volume kernels. Loaded only when the GPU backend is enabled."""

from collections.abc import Callable


def register(kernel: Callable, sampler: Callable) -> None:
    # Keep the lazy JIT helper visible to Triton's CPU interpreter.
    global trilinear
    trilinear = sampler
    import triton
    import triton.language as tl

    @triton.jit
    def _source_coord(
        x: 'tl.tensor', y: 'tl.tensor', z: 'tl.tensor', row: 'tl.tensor', inv: 'tl.tensor', N: 'tl.tensor',
    ) -> tl.tensor:
        # Preserve the FP32 normalization round trip used by grid_sample.
        v = x * tl.load(row)
        v = tl.fma(y, tl.load(row + 1), v)
        v = tl.fma(z, tl.load(row + 2), v)
        g = ((v + (N // 2)) + 0.5) * inv * 2.0 - 1.0
        return tl.fma(g + 1.0, N * 1.0, -1.0) * 0.5

    @kernel
    def rotate(
        src: 'tl.tensor', rot: 'tl.tensor', shift: 'tl.tensor', dst: 'tl.tensor', inv: 'tl.tensor', N: 'tl.tensor',
        C: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Output voxel coordinates and their eight trilinear weights stay in registers.
        batch = tl.program_id(1)
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = i < (N * N * N)
        x = (i % N - N // 2).to(tl.float32) - tl.load(shift + batch * 3)
        y = (i // N % N - N // 2).to(tl.float32) - tl.load(shift + batch * 3 + 1)
        z = (i // (N*N) - N // 2).to(tl.float32) - tl.load(shift + batch * 3 + 2)
        matrix = rot + 9 * batch
        px = _source_coord(x, y, z, matrix, inv, N)
        py = _source_coord(x, y, z, matrix + 3, inv, N)
        pz = _source_coord(x, y, z, matrix + 6, inv, N)
        x0 = tl.floor(px).to(tl.int32)
        y0 = tl.floor(py).to(tl.int32)
        z0 = tl.floor(pz).to(tl.int32)
        for channel in tl.static_range(C):
            result = tl.full((BLOCK,), 0., tl.float32)
            for corner in tl.static_range(8):
                ix = x0 + corner % 2
                iy = y0 + (corner // 2) % 2
                iz = z0 + corner // 4
                wx = px - x0 if corner % 2 else (x0 + 1) - px
                wy = py - y0 if (corner // 2) % 2 else (y0 + 1) - py
                wz = pz - z0 if corner // 4 else (z0 + 1) - pz
                ok = (ix >= 0) & (ix < N) & (iy >= 0) & (iy < N) & (iz >= 0) & (iz < N)
                a = tl.load(src + ((channel * N + iz) * N + iy) * N + ix, ok, 0.)
                result = tl.fma(a, wx * wy * wz, result)
            tl.store(dst + (batch * C + channel) * (N * N * N) + i, result, live)

    @kernel
    def envelope(
        samples: 'tl.tensor', edge: 'tl.tensor', inverse: 'tl.tensor', mean: 'tl.tensor', first: 'tl.tensor',
        second: 'tl.tensor', width: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(1)
        j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i = row * width + j
        a = tl.load(samples + i, j < width, 0.) - edge
        w = tl.minimum(tl.maximum(a * inverse - 0.5, 0., propagate_nan=tl.PropagateNan.ALL),
                       1., propagate_nan=tl.PropagateNan.ALL)
        if mean is None:
            left, right = w, w * a
        else:
            y = a - tl.load(mean + row)
            left = w * y
            right = left * y
        tl.store(first + i, left, j < width)
        tl.store(second + i, right, j < width)

    @kernel
    def translation_peak(
        num: 'tl.tensor', spread: 'tl.tensor', den: 'tl.tensor', positions: 'tl.tensor', values: 'tl.tensor',
        indices: 'tl.tensor', stride: 'tl.tensor', width: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(1)
        tile = tl.program_id(0)
        j = tile * BLOCK + tl.arange(0, BLOCK)
        valid = j < width
        p = tl.load(positions + j, valid, 0).to(tl.int32)
        a = tl.load(num + row * stride + p, valid, 0.)
        b = tl.load(den + p, valid, 1.) * tl.load(spread + row)
        score = tl.where(valid, tl.div_rn(a, b), -float("inf"))
        best = tl.max(score, 0)
        # As in torch.max, keep the first NaN, otherwise the first maximum.
        nan = tl.min(tl.where(score != score, j, width), 0)
        first = tl.min(tl.where(score == best, j, width), 0)
        out = row * tl.num_programs(0) + tile
        tl.store(values + out, tl.where(nan < width, float("nan"), best))
        tl.store(indices + out, tl.where(nan < width, nan, first))

    @kernel
    def density(
        vol: 'tl.tensor', centres: 'tl.tensor', radii: 'tl.tensor', factors: 'tl.tensor', amplitude: 'tl.tensor',
        n: 'tl.tensor', H: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One atom per row. Retain the per-axis exp factors and form only the
        # products inside this atom's clipped sphere, directly in registers.
        atom = tl.program_id(0)
        h = tl.load(radii + atom)
        L: tl.constexpr = 2 * H + 1
        start = tl.program_id(1) * BLOCK
        p = start + tl.arange(0, BLOCK)
        z = p // (L * L)
        y = p // L % L
        x = p % L
        dx, dy, dz = x - H, y - H, z - H
        valid = (tl.abs(dx) <= h) & (tl.abs(dy) <= h) & (tl.abs(dz) <= h)
        valid &= dx * dx + dy * dy + dz * dz <= (h + 1) * (h + 1)
        ix = dx + tl.load(centres + atom * 3)
        iy = dy + tl.load(centres + atom * 3 + 1)
        iz = dz + tl.load(centres + atom * 3 + 2)
        valid &= (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (iz >= 0) & (iz < n)
        value = tl.full((BLOCK,), 0., tl.float32)
        for term in tl.static_range(5):
            e = factors + (atom * 5 + term) * L * 3
            a = tl.load(amplitude + atom * 5 + term)
            ez = tl.load(e + z * 3 + 2, z < L, 0.)
            ey = tl.load(e + y * 3 + 1)
            ex = tl.load(e + x * 3)
            value += ((ez * a) * ey) * ex
        tl.atomic_add(vol + (iz * n + iy) * n + ix, value, mask=valid, sem="relaxed")

    @kernel
    def extent(src: 'tl.tensor', maxima: 'tl.tensor', G: tl.constexpr, BLOCK: tl.constexpr) -> None:
        # A non-finite entry requires the general eight-corner path (0 * NaN).
        H: tl.constexpr = G // 2
        block = tl.program_id(0)
        i = block * BLOCK + tl.arange(0, BLOCK)
        live = i < G * G * H
        occupied = tl.full((BLOCK,), False, tl.int1)
        bad = tl.full((BLOCK,), False, tl.int1)
        for c in tl.static_range(3):
            v = tl.load(src + i.to(tl.int64) * 3 + c, live, 0.)
            occupied |= v != 0.
            bad |= ~(tl.abs(v) < float("inf"))
        x, y, z = i % H, i // H % G - H, i // (G * H) - H
        r2 = tl.where(occupied, x*x + y*y + z*z, -1)
        tl.store(maxima + block, tl.max(tl.where(bad, 2147483647, r2), 0))

    @kernel
    def axial(
        src: 'tl.tensor', points: 'tl.tensor', planes: 'tl.tensor', dst: 'tl.tensor', reach2: 'tl.tensor',
        G: tl.constexpr, N: tl.constexpr, IDENTITIES: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Rotation and Friedel reflection map each plane into its own +/- z pair.
        H: tl.constexpr = G // 2
        P: tl.constexpr = G * H
        plane = tl.program_id(1)
        z = tl.load(planes + plane).to(tl.int32) - H
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x, y = i % H, i // H - H
        live = (i < P) & (x*x + y*y + z*z <= reach2)
        offset = (i + (z + H) * P).to(tl.int64) * 3
        re = tl.load(src + offset, live, 0.) * IDENTITIES
        im = tl.load(src + offset + 1, live, 0.) * IDENTITIES
        den = tl.load(src + offset + 2, live, 0.) * IDENTITIES
        if tl.max(live.to(tl.int32), 0) != 0:
            for op in range(N):
                q = points + (op * P + i) * 3
                qx = tl.load(q, live, 0.)
                qy = tl.load(q + 1, live, 0.)
                qz = z * tl.load(points + op * P * 3 + 2).to(tl.int32)
                a, b, c = trilinear(src, qx, qy, qz, live, G, 0, 1, P * 3, H * 3, 3, HALF=True, AXIAL=True)
                re += a
                im += b
                den += c
        out = dst + (plane * P + i) * 3
        tl.store(out, re, i < P)
        tl.store(out + 1, im, i < P)
        tl.store(out + 2, den, i < P)

    @kernel
    def symmetry(
        src: 'tl.tensor', points: 'tl.tensor', out: 'tl.tensor', n: 'tl.tensor', G: 'tl.tensor', H: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        # Coordinates come from the original matmul, including near-grid roundoff.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = i < n
        x = tl.load(points + 3*i, live, 0.)
        y = tl.load(points + 3*i + 1, live, 0.)
        z = tl.load(points + 3*i + 2, live, 0.)
        re, im, den = trilinear(src, x, y, z, live, G, 0, 1, G.to(tl.int64) * H * 3, H * 3, 3, HALF=True)
        tl.store(out + 3*i, re, live)
        tl.store(out + 3*i + 1, im, live)
        tl.store(out + 3*i + 2, den, live)

    @triton.jit
    def _nearest_shell(
        z: 'tl.tensor', y: 'tl.tensor', x: 'tl.tensor', PAD: tl.constexpr, n_shells: 'tl.tensor',
    ) -> tl.tensor:
        r2 = z * z + y * y + x * x
        radius = tl.sqrt_rn(r2.to(tl.float32)) / PAD
        # torch.round uses nearest even at half-integers.
        lo = tl.floor(radius).to(tl.int32)
        up = (radius > lo + 0.5) | ((radius == lo + 0.5) & ((lo & 1) != 0))
        return tl.minimum(lo + up.to(tl.int32), n_shells - 1)

    @kernel
    def row_lengths(acc: 'tl.tensor', lengths: 'tl.tensor', H: tl.constexpr, B: tl.constexpr) -> None:
        # Test all three words per coefficient, including the sign bit of zero.
        row = tl.program_id(0)
        i = tl.arange(0, B)
        word = tl.load(acc + row.to(tl.int64) * (3 * H) + i, i < 3 * H, 0)
        size = tl.max(tl.where(word != 0, i // 3 + 1, 0), 0)
        tl.store(lengths + row, size)

    @triton.jit
    def _friedel_value(
        src: 'tl.tensor', offsets: 'tl.tensor', size: 'tl.tensor', z: 'tl.tensor', y: 'tl.tensor', x: 'tl.tensor',
        live: 'tl.tensor', G: tl.constexpr, C: tl.constexpr,
    ) -> tl.tensor:
        # Missing Nyquist is zero. Negative x takes its conjugate mate.
        h = G // 2
        y = tl.where(x < h, (G - y) % G, y)
        z = tl.where(x < h, (G - z) % G, z)
        row = z.to(tl.int64) * G + y
        if offsets is None:
            j = row * h + tl.abs(x - h)
            channel = C * G * G * h
        else:
            j = tl.load(offsets + row, live, 0).to(tl.int64) + tl.abs(x - h)
            live = live & (j < tl.load(offsets + row + 1, live, 0))
            channel = C * size
        v = tl.load(src + channel + j, live & (x != 0), 0.)
        if C == 1:
            v = tl.where((x < h) & (x != 0), -v, v)
        return v

    @kernel
    def merge(
        a: 'tl.tensor', b: 'tl.tensor', a_rows: 'tl.tensor', b_rows: 'tl.tensor', a_size: 'tl.tensor',
        b_size: 'tl.tensor', factors: 'tl.tensor', out: 'tl.tensor', start: 'tl.tensor', width: tl.constexpr,
        n_shells: 'tl.tensor', G: tl.constexpr, PAD: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Write the three-axis ifftshift directly in cuFFT input order.
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        live = (i // width) < G * G
        row = i // width
        x = ((i % width + start + G // 2) % G).to(tl.int32)
        y = ((row + G // 2) % G).to(tl.int32)
        z = ((row // G + G // 2) % G).to(tl.int32)
        src = (z.to(tl.int64) * G + y) * G + x
        if factors is not None:
            shell = _nearest_shell(z - G // 2, y - G // 2, x - G // 2, PAD, n_shells)
            weight = tl.load(factors + shell, live, 0.)
        for c in tl.static_range(2):
            if HALF:
                v = _friedel_value(a, a_rows, a_size, z, y, x, live, G, c)
                w = _friedel_value(b, b_rows, b_size, z, y, x, live, G, c)
            else:
                j = src + c * G * G * G
                v = tl.load(a + j, live, 0.)
                w = tl.load(b + j, live, 0.)
            mean = (v + w) * 0.5
            if factors is not None:
                mean *= weight
            tl.store(out + 2 * i + c, mean, live)

    @kernel(do_not_specialize=["start", "size", "G"])
    def shell_inputs(
        acc: 'tl.tensor', bins: 'tl.tensor', weighted: 'tl.tensor', start: 'tl.tensor', size: 'tl.tensor',
        G: 'tl.tensor', PAD: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One flat slab, in the original bincount order. Each x > 0
        # represents both signs. The missing x Nyquist plane has no weight.
        h = G // 2
        j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i = start + j
        x, y, z = i % h, i // h % G, i // (h * G)
        shell = _nearest_shell(z - h, y - h, x, PAD, G)
        den = tl.load(acc + 3 * i + 2, j < size, 0.)
        tl.store(bins + j, shell, j < size)
        tl.store(weighted + j, tl.where(x == 0, den, den + den), j < size)

    @kernel
    def solve(
        acc: 'tl.tensor', reg: 'tl.tensor', out: 'tl.tensor', offsets: 'tl.tensor', size: 'tl.tensor',
        n_shells: 'tl.tensor', G: tl.constexpr, PAD: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # One lane owns a positive-x sample and its negative-x Friedel mate.
        h = G // 2
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        live = i < G * G * h
        x = (i % h).to(tl.int32)
        y = ((i // h) % G).to(tl.int32)
        z = (i // (G * h)).to(tl.int32)
        if offsets is not None:
            dest = tl.load(offsets + i // h, live, 0) + x
            live = live & (dest < tl.load(offsets + i // h + 1, live, 0))
        shell = _nearest_shell(z - h, y - h, x, PAD, n_shells)
        den = tl.load(acc + 3 * i + 2, live, 1.) + tl.load(reg + shell, live, 0.)
        pos = (i // h) * G + h + x
        neg = (((G - z) % G).to(tl.int64) * G + (G - y) % G) * G + h - x
        for c in tl.static_range(2):
            value = tl.div_rn(tl.load(acc + 3 * i + c, live, 0.), den)
            if offsets is not None:
                tl.store(out + c * size + dest, value, live)
            elif HALF:
                tl.store(out + c * G * G * h + i, value, live)
            else:
                channel = out + c * G * G * G
                tl.store(channel + pos, value, live)
                tl.store(channel + neg, value if c == 0 else -value, live & (x != 0))

    @kernel
    def friedel(
        src: 'tl.tensor', offsets: 'tl.tensor', size: 'tl.tensor', dst: 'tl.tensor', start: 'tl.tensor',
        width: tl.constexpr, G: tl.constexpr, SHIFT: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Read the stored positive frequencies or their conjugates. The
        # absent x Nyquist plane is zero even if a neighbour is nonfinite.
        h = G // 2
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        live = (i // width) < G * G
        row = i // width
        x = (i % width + start).to(tl.int32)
        y = (row % G).to(tl.int32)
        z = (row // G).to(tl.int32)
        if SHIFT:
            x = (x + h) % G
            y = (y + h) % G
            z = (z + h) % G
        for c in tl.static_range(2):
            v = _friedel_value(src, offsets, size, z, y, x, live, G, c)
            if SHIFT:
                tl.store(dst + 2 * i + c, v, live)
            else:
                tl.store(dst + c * G * G * G + i, v, live)

    @triton.jit
    def _magnitude(x: 'tl.tensor', y: 'tl.tensor') -> tl.tensor:
        # CUDA hypotf squares the smaller component first. Scale by powers
        # of two outside the interval where direct squaring is safe.
        small = tl.minimum(tl.abs(x), tl.abs(y))
        large = tl.maximum(tl.abs(x), tl.abs(y))
        up = large < 2.0 ** -50
        down = large > 2.0 ** 63
        scale = tl.where(up, 2.0 ** 96, tl.where(down, 2.0 ** -64, 1.))
        undo = tl.where(down, 2.0 ** 64, tl.where(up, 2.0 ** -96, 1.))
        a, b = large * scale, small * scale
        mag = tl.sqrt_rn(tl.fma(a, a, b * b)) * undo
        return tl.where((x != x) | (y != y), float("nan"), mag)

    @kernel
    def phase_product(
        ft: 'tl.tensor', ph: 'tl.tensor', replace: 'tl.tensor', n: 'tl.tensor', plane: 'tl.tensor',
        width: 'tl.tensor', REORDER: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < n
        x = tl.load(ft + 2 * i, valid, 0.)
        y = tl.load(ft + 2 * i + 1, valid, 0.)
        r = tl.load(ph + 2 * i, valid, 0.)
        s = tl.load(ph + 2 * i + 1, valid, 0.)
        # cuFFT can store the last axis outermost while the cutoff mask
        # is in logical order. Remap its byte offset without a transpose.
        j = (i % plane) * width + i // plane if REORDER else i
        change = tl.load(replace + j, valid, 0)
        mag = _magnitude(r, s)
        inv = tl.div_rn(tl.full((BLOCK,), 1., tl.float32), tl.where(mag < 1.e-30, 1.e-30, mag))
        amplitude = _magnitude(x, y)
        tl.store(ph + 2 * i, tl.where(change, amplitude * (r * inv), x), valid)
        tl.store(ph + 2 * i + 1, tl.where(change, amplitude * (s * inv), y), valid)

    @kernel
    def fsc(
        a: 'tl.tensor', b: 'tl.tensor', shells: 'tl.tensor', sums: 'tl.tensor', count: 'tl.tensor',
        N: tl.constexpr, FULL: tl.constexpr, COPIES: tl.constexpr, X_FIRST: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # Spread the three reductions across copies of each shell as in gpu.bin_add.
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        nb = N // 2 + 1
        shell = tl.load(shells + i, i < count, nb).to(tl.int32)
        valid = shell < nb
        ar = tl.load(a + 2*i, valid, 0.)
        ai = tl.load(a + 2*i + 1, valid, 0.)
        br = tl.load(b + 2*i, valid, 0.)
        bi = tl.load(b + 2*i + 1, valid, 0.)
        w = 1.
        if FULL:
            x = i // (N * N) if X_FIRST else i % nb
            w = tl.where((x == 0) | (2*x == N), 1., 2.)
        j = shell * COPIES + i % COPIES
        stride = nb * COPIES
        tl.atomic_add(sums + j, (ar*br + ai*bi) * w, mask=valid, sem="relaxed")
        tl.atomic_add(sums + stride + j, (ar*ar + ai*ai) * w, mask=valid, sem="relaxed")
        tl.atomic_add(sums + 2*stride + j, (br*br + bi*bi) * w, mask=valid, sem="relaxed")

    @triton.jit
    def _cubic_axis(
        x: 'tl.tensor', n: 'tl.tensor',
    ) -> 'tuple[tl.tensor, tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]]':
        # Invalid or far-out coordinates have no taps. Avoid undefined float-to-int casts.
        x = tl.where((x >= -2.) & (x < n + 1), x, -4.)
        base = tl.floor(x)
        t = x - base
        t2 = t * t
        t3 = t2 * t
        return base.to(tl.int32), ((-t3 + 2*t2 - t)*0.5, (3*t3 - 5*t2 + 2)*0.5,
                                   (-3*t3 + 4*t2 + t)*0.5, (t3 - t2)*0.5)

    @kernel
    def cubic(
        vol: 'tl.tensor', points: 'tl.tensor', out: 'tl.tensor', count: 'tl.tensor', n: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        # Keep the z, y, x accumulation order of modelval._cubic.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = i < count
        x, wx = _cubic_axis(tl.load(points + 3*i, live, 0.).to(tl.float32), n)
        y, wy = _cubic_axis(tl.load(points + 3*i + 1, live, 0.).to(tl.float32), n)
        z, wz = _cubic_axis(tl.load(points + 3*i + 2, live, 0.).to(tl.float32), n)
        total = tl.full((BLOCK,), 0., tl.float32)
        for a in range(4):
            weight = tl.where(a == 0, wz[0], tl.where(a == 1, wz[1], tl.where(a == 2, wz[2], wz[3])))
            iz = z + a - 1
            for b in tl.static_range(4):
                iy = y + b - 1
                inside = (iz >= 0) & (iz < n) & (iy >= 0) & (iy < n)
                row = (iz * n + iy) * n
                wzy = weight * wy[b]
                for c in tl.static_range(4):
                    ix = x + c - 1
                    valid = inside & (ix >= 0) & (ix < n)
                    v = tl.load(vol + row + ix, valid, 0.)
                    total += tl.where(valid, wzy * wx[c] * v, 0.)
        tl.store(out + i, total, live)

    @kernel
    def axial_warp(
        xy: 'tl.tensor', values: 'tl.tensor', dst: 'tl.tensor', n: 'tl.tensor', width: 'tl.tensor',
        height: 'tl.tensor', apix: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        px = tl.load(xy + 2 * i, i < n, 0.)
        py = tl.load(xy + 2 * i + 1, i < n, 0.)
        # Round pixel coordinates once as in the NumPy projection, then
        # evaluate the linear spline and both displacements in FP64.
        x = (tl.div_rn(px, apix).to(tl.float64) + width // 2) / (width - 1)
        y = (tl.div_rn(py, apix).to(tl.float64) + height // 2) / (height - 1)
        x, y = tl.clamp(x, 0., 1.), tl.clamp(y, 0., 1.)
        dx = tl.full((BLOCK,), 0., tl.float64)
        dy = tl.full((BLOCK,), 0., tl.float64)
        for j in tl.static_range(4):
            wx = x if j % 2 else 1. - x
            wy = y if j // 2 else 1. - y
            dx = tl.fma(wy * wx, tl.load(values + 2 * j), dx)
            dy = tl.fma(wy * wx, tl.load(values + 2 * j + 1), dy)
        tl.store(dst + 2 * i, px + dx.to(tl.float32), i < n)
        tl.store(dst + 2 * i + 1, py + dy.to(tl.float32), i < n)

    @triton.jit
    def _holdout_coord(x: 'tl.tensor', scale: 'tl.tensor', size: 'tl.tensor', recip: 'tl.tensor') -> tl.tensor:
        # Keep the rounding of grid_sample's align_corners=True coordinate round trip.
        g = 2.0 * (x * scale + size // 2) * recip - 1.0
        u = ((g + 1.0) * 0.5) * (size - 1)
        # Match CUDA grid_sample rounding at the first pixel and its padded neighbour.
        return tl.where(tl.abs(u) < 1., (u - 1.) + 1., u)


    @kernel
    def holdout(
        img: 'tl.tensor', centers: 'tl.tensor', offsets: 'tl.tensor', dst: 'tl.tensor', scale: 'tl.tensor',
        rx: 'tl.tensor', ry: 'tl.tensor', w: 'tl.tensor', h: 'tl.tensor', n: 'tl.tensor', SUB: tl.constexpr,
        B: tl.constexpr,
    ) -> None:
        j = tl.program_id(0) * B + tl.arange(0, B)
        i = tl.program_id(1)
        x = tl.load(centers + 2 * i) + tl.load(offsets + 2 * j, j < n, 0.)
        y = tl.load(centers + 2 * i + 1) + tl.load(offsets + 2 * j + 1, j < n, 0.)
        x = _holdout_coord(x, scale, w, rx)
        y = _holdout_coord(y, scale, h, ry)
        x0, y0 = tl.floor(x).to(tl.int32), tl.floor(y).to(tl.int32)
        acc = tl.full((B,), 0., tl.float32)
        # CUDA reference contracts the NW and SW terms only. Start with NE.
        for step in tl.static_range(4):
            k = step ^ (step < 2)
            a, b = x0 + (k % 2), y0 + (k // 2)
            valid = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            v = tl.load(img + b * w + a, valid, 0.)
            wx = x - x0 if k % 2 else (x0 + 1) - x
            wy = y - y0 if k // 2 else (y0 + 1) - y
            if k % 2 == 0:
                acc = tl.where(valid, tl.fma(v, wx * wy, acc), acc)
            else:
                acc = tl.where(valid, v * (wx * wy) + acc, acc)
        ptr = dst + i * n + j
        prev = tl.load(ptr, j < n, 0.)
        tl.store(ptr, prev - acc if SUB else prev + acc, j < n)
