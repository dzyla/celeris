# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Panel packing, shortlist rescoring and top-k reduction for global orientation search."""
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING
import math
import os

import torch

from . import gpu, splat

if TYPE_CHECKING:
    from .abinitio import Volume


def _scan_rows(x: torch.Tensor, phases: torch.Tensor | None) -> torch.Tensor:
    """Form [Re X, -Im X] for all offsets without retaining complex shifted rows."""
    if phases is not None:
        if (x.dtype == phases.dtype == torch.complex64 and x.is_contiguous() and phases.is_contiguous()
                and not (x.requires_grad or phases.requires_grad or x.is_conj() or phases.is_conj())
                and gpu.uses_cuda(x.device) and not gpu.is_rocm() and splat.enabled(x)):
            with gpu.optional_kernel("global shift packing", fallback_on_oom=True):
                rows = splat.shift_pack(x, phases)
                if rows is not None:
                    return rows
        x = (x[None] * phases[:, None]).flatten(0, 1)
    return torch.cat([x.real, -x.imag], 1)


def _stream_projections(n: int, shifts: int, orientations: int, tile: int, batch: int | None = None) -> bool:
    """Retain shifted particle rows only when cheaper than all projection rows.

    Per frequency, one shifted particle uses two floats per shift plus its power.
    Reserve room for two projection tiles including packing temporaries.
    """
    particles = n * (2 * shifts + 1)
    if batch is not None and _defer_shifts(n, shifts, batch):
        # Store complex spectra and power, expanding offsets one batch at a time.
        particles = 3 * n + 2 * batch * shifts
    return particles + 6 * tile < 3 * orientations


def _defer_shifts(n: int, shifts: int, batch: int) -> bool:
    """Keep unshifted particles plus one expanded batch if smaller than all expanded rows."""
    return shifts > 1 and n + batch * shifts < n * shifts


def _pack_projections(p: torch.Tensor, *, transpose: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if (p.dtype == torch.complex64 and p.is_contiguous() and not (p.requires_grad or p.is_conj() or p.is_neg())
            and gpu.nvidia_arch(p.device) is not None and splat.enabled(p)):
        with gpu.optional_kernel("projection packing", fallback_on_oom=True):
            return splat.projection_pack(p, transpose=transpose)
    rows = torch.cat((p.real, p.imag), 1).T
    return (rows.contiguous() if transpose else rows), (p.real.square() + p.imag.square()).T.contiguous()


def _direct_panel(
    ref: 'Volume', angles: torch.Tensor, band: torch.Tensor | None, transpose: bool,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse Volume.project with packing when no residual centring phase is needed."""
    from .abinitio import Volume

    if (type(ref) is not Volume or ref.cres is not None or angles.requires_grad or not gpu.uses_cuda(angles.device)
            or not len(angles) or os.environ.get("CELERIS_DIRECT_PANEL", "1") == "0"):
        return None
    ft = ref._projection_storage()
    if (ft is None or ft.device != angles.device or ft.dtype != torch.float32 or ft.requires_grad
            or not splat.enabled(ft)):
        return None
    kx, ky, checker = ref._kxy(band)
    # Output indexing uses int32. Retained matrices can span multiple tiles.
    width = len(angles) if out is None else out[1].stride(0)
    if not len(kx) or width * len(kx) >= 2**30:
        return None
    ft, origin = ref._projection_grid(angles, kx, ky)
    with gpu.optional_kernel("direct projection panel"):
        return splat.project_panel(ft, angles, kx, ky, checker, origin=origin, transpose=transpose, out=out)
    return None


def _panel(
    ref: 'Volume', angles: torch.Tensor, band: torch.Tensor | None, transpose: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    panel = _direct_panel(ref, angles, band, transpose)
    if panel is None:
        return _pack_projections(ref.project(angles, band), transpose=transpose)
    return panel


def _merge_top_poses(
    scores: torch.Tensor, orientations: torch.Tensor, offsets: torch.Tensor | None,
    ll: torch.Tensor, sb: torch.Tensor | None,
    start: int, half: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Merge a contiguous tile or two tiles separated by a half rotation."""
    topk = scores.shape[1]
    scores, k = torch.topk(torch.cat([scores, ll], 1), topk, dim=1)
    old = k < topk
    prev = k.clamp_max(topk - 1)
    col = (k - topk).clamp_min(0)
    h = col + start
    if half is not None:
        width = ll.shape[1] // 2
        h = h + (col >= width) * (half - width)
    orientations = torch.where(old, orientations.gather(1, prev), h)
    if sb is not None:
        offsets = torch.where(old, offsets.gather(1, prev), sb.gather(1, col))
    return scores, orientations, offsets


def _half_turn_scan(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], ref: 'Volume', angles: torch.Tensor,
    band: torch.Tensor, tile: int, shifts: int, tops: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *, phases: torch.Tensor | None = None,
) -> bool:
    """Optionally revisit the shortlist at the actual sampled angles."""
    k = tops[0].shape[1]
    if os.environ.get("CELERIS_HALF_TURN") != "rescore":
        _paired_scan(batches, ref, angles, band, tile, shifts, tops, phases=phases)
        return True
    # Very short particle batches can split even full-width dot products
    # across thread blocks. Leave their original GEMM shapes intact.
    small = [batch for batch in batches if len(batch[1]) < 32]
    if small:
        _scan_panels(small, ref, angles, band, tile, shifts, True, None, tops, phases=phases)
        batches = [batch for batch in batches if len(batch[1]) >= 32]
        if not batches:
            return False
    if len(angles) >= k + 4 and batches:
        shape = (len(tops[0]), k + 4)
        wide = (tops[0].new_full(shape, -torch.inf), tops[1].new_zeros(shape), None)
        _paired_scan(batches, ref, angles, band, tile, shifts, wide, phases=phases)
        if _rescore_poses(batches, ref, angles, band, tile, shifts, tops, wide, phases):
            return True
    _scan_panels(batches, ref, angles, band, tile, shifts, True, None, tops, phases=phases)
    return False


def _shortlist_dots(
    rows: torch.Tensor, c2: torch.Tensor, phases: torch.Tensor | None, ids: torch.Tensor, shifts: int, ref: 'Volume',
    angles: torch.Tensor, band: torch.Tensor, power_width: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project each finalist once. Optionally collect powers for one full-width GEMM."""
    n, f = c2.shape
    cross = c2.new_empty((n, shifts, ids.size(1)))
    powers = c2.new_empty((f, power_width)) if power_width else None
    # Balance groups of at most 128 so the last particle never degenerates
    # to a single GEMM with a different accumulation order.
    chunks = (n + 127) // 128
    particles = rows if phases is not None else rows.view(shifts, n, -1).transpose(0, 1)
    column = 0
    for x, group, out in zip(particles.tensor_split(chunks), ids.tensor_split(chunks), cross.tensor_split(chunks)):
        subset = angles[group.flatten()]
        dst = None
        if powers is not None:
            block = powers[:, column:column + group.numel()]
            dst = (c2.new_empty((len(subset), 2 * f)).T, block)
            column += group.numel()
        panel = _direct_panel(ref, subset, band, False, out=dst)
        del dst
        if panel is None:
            panel = _pack_projections(ref.project(subset, band))
            if powers is not None:
                block.copy_(panel[1])
        projections = panel[0].T.reshape(*group.shape, -1)
        if phases is not None:
            x = _scan_rows(x, phases).view(shifts, len(x), -1).transpose(0, 1)
        # The shift rows already have unit inner stride. Let cuBLAS read
        # their leading dimension directly without repacking each chunk.
        torch.bmm(x, projections.transpose(1, 2), out=out)
        del panel, projections, x
    pw = None
    if powers is not None:
        # Pad the unused columns to keep the original cuBLAS reduction.
        powers[:, column:].zero_()
        cols = torch.arange(column, device=ids.device).view_as(ids)
        pw = torch.mm(c2, powers).gather(1, cols)
    return cross.transpose(0, 1).contiguous(), pw


def _reuse_tail_cross(particles: int, shifts: int, tail: int) -> bool:
    """Opt in only after checking the local cuBLAS reduction with check_half_turn.py."""
    # Small output matrices can trigger split-K. The largest mismatch in
    # the H200 D2 replay had 7,725 rows by 906 columns. Require at least
    # 8 Mi elements and a wide panel. This is an empirical guard.
    return (tail >= 896 and particles * shifts * tail >= 8 * 1024**2
            and os.environ.get("CELERIS_REUSE_TAIL") == "1")


def _rescore_poses(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], ref: 'Volume', angles: torch.Tensor,
    band: torch.Tensor, tile: int, shifts: int, tops: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    wide: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None], phases: torch.Tensor | None,
) -> bool:
    """Keep original power GEMM shapes because split reductions affect rounding."""
    approx, chosen, _ = wide
    power = torch.zeros_like(approx)
    tail = len(angles) % tile
    tail_panel = None
    # Columns of a power GEMM are independent. When the shortlist fits in
    # one full tile per batch, fill its columns during the cross-term pass.
    # Keep the partial tile separate to preserve its cuBLAS reduction.
    full = len(angles) - tail
    packed = len(batches) * tile < full and all(len(c2) * chosen.size(1) <= tile for _, c2, _ in batches)
    for start in range(full if packed else 0, len(angles), tile):
        subset = angles[start:start + tile]
        panel = _panel(ref, subset, band)
        for _, c2, sel in batches:
            idx = chosen[sel] - start
            pw = torch.mm(c2, panel[1]).gather(1, idx.clamp(0, len(subset) - 1))
            power[sel] = torch.where((idx >= 0) & (idx < len(subset)), pw, power[sel])
        if len(subset) < tile:
            tail_panel = panel[0]
        del panel

    k = tops[0].shape[1]
    pending, unsafe = [], []
    for rows, c2, sel in batches:
        ids = chosen[sel]
        cross, pw = _shortlist_dots(rows, c2, phases, ids, shifts, ref, angles, band, tile if packed else 0)
        if packed:
            power[sel] = torch.where(ids < full, pw, power[sel])
        # A narrow final panel can trigger a split-K GEMM. Preserve that
        # reduction order by computing this panel at its original shape.
        if tail_panel is not None and not _reuse_tail_cross(len(c2), shifts, tail):
            X = _scan_rows(rows, phases) if phases is not None else rows
            idx = ids - full
            dense = torch.mm(X, tail_panel)
            exact = dense.view(shifts, len(c2), tail).gather(2, idx.clamp_min(0).expand_as(cross))
            cross = torch.where(idx >= 0, exact, cross)
            del dense, exact, X
        scores, offsets = splat.shift_max(cross, power[sel], consume_raw_power=True)
        values, order = scores.topk(k + 1, dim=1)
        # Empirical guard only. Errors outside the shortlist remain unknown.
        delta = (scores - approx[sel]).abs().amax(dim=1)
        narrow = values[:, k - 1] <= approx[sel, -1] + 2 * delta
        unsafe.append((narrow | (values.diff(dim=1) == 0).any(1) | ~torch.isfinite(delta)).any())
        order = order[:, :k]
        pending.append((sel, values[:, :k], ids.gather(1, order), offsets.gather(1, order)))
    if torch.stack(unsafe).any():
        return False
    for sel, scores, ids, offsets in pending:
        tops[0][sel], tops[1][sel], tops[2][sel] = scores, ids, offsets.to(tops[2].dtype)
    return True


def _rebalance_scan(batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], shifts: int) -> bool:
    """Would balancing two particle batches save more than copying their inputs?"""
    # Keep the same number of products, but reduce the largest shifted
    # spectrum and both cross terms. Rescoring keeps the original batches.
    # Limit the extra copy to two batches of unshifted data.
    count = len(batches)
    if count != 2:
        return False
    first, last = (len(sel) for _, _, sel in batches)
    # Each shifted row has two floats per frequency. Require the rows
    # saved alone to cover the copied complex input, power and int64 ID.
    saved = (first - last) // 2
    return saved * shifts * 2 > 5 * (first + last)


def _balance_scan_batches(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], shifts: int,
) -> Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Balance unexpanded particles for the preliminary half-turn scan."""
    if not _rebalance_scan(batches, shifts):
        return batches
    columns = (torch.cat(parts).tensor_split(2) for parts in zip(*batches))
    return list(zip(*columns))


def _paired_blocks(batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], shifts: int) -> Callable | None:
    """Split the two cross terms independently of the much smaller power product."""
    if len(batches) != 2:
        return None
    # Target roughly 8192 shifted rows per cuBLAS batch. Smaller matrices
    # underfill the device. Only the preliminary search uses these blocks.
    count = round(sum(len(sel) for _, _, sel in batches) * shifts / 8192)
    if count <= len(batches):
        return None
    rows, powers, ids = zip(*batches)
    # Keep the original power GEMM shapes, including any rebalancing.
    # A different split can change the order of FP32 summation.
    if _rebalance_scan(batches, shifts):
        powers = torch.cat(powers).tensor_split(2)
    data = torch.cat(rows).tensor_split(count)
    indices = torch.cat(ids).tensor_split(count)

    def blocks(power: torch.Tensor) -> Iterator:
        pw = torch.cat([torch.mm(c2, power) for c2 in powers])
        return zip(data, pw.tensor_split(count), indices)

    return blocks


def _paired_scan(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], ref: 'Volume', angles: torch.Tensor,
    band: torch.Tensor, tile: int, shifts: int, tops: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    *, phases: torch.Tensor | None = None,
) -> None:
    """Score both in-plane half turns of real-map SGD projections in FP32."""
    half = len(angles) // 2
    tile //= 2  # two cross-term matrices have the previous tile's footprint
    if tops[2] is None and half > tile:
        # Balance the preliminary panels without adding GEMMs. Round up
        # to 128 columns and keep the original tile for exact rescoring.
        panels = math.ceil(half / tile)
        tile = min(tile, 128 * math.ceil(half / (128 * panels)))
    blocks = None
    if tops[2] is None and phases is not None:
        blocks = _paired_blocks(batches, shifts)
        if blocks is None:
            batches = _balance_scan_batches(batches, shifts)
    for start in range(0, half, tile):
        stop = min(start + tile, half)
        subset = angles[start:stop]
        P, power = _panel(ref, subset, band)
        f = len(power)
        if blocks is not None:
            work = blocks(power)
        else:
            work = ((rows, torch.mm(c2, power), sel) for rows, c2, sel in batches)
        for rows, pw, sel in work:
            X = _scan_rows(rows, phases) if phases is not None else rows
            if tops[2] is None:
                # Both component matrices are views of the packed inputs.
                real, imag = torch.bmm(X.view(len(X), 2, f).transpose(0, 1), P.view(2, f, -1)).unbind()
            else:
                real = torch.mm(X[:, :f], P[:f])
                imag = torch.mm(X[:, f:], P[f:])
            del X
            ll, sb = splat.half_turn_max(real, imag, pw, shifts, offsets=tops[2] is not None)
            del real, imag, pw
            current = (t[sel] if t is not None else None for t in tops)
            tops[0][sel], tops[1][sel], offsets = _merge_top_poses(*current, ll, sb, start, half)
            if offsets is not None:
                tops[2][sel] = offsets
            del ll, sb
        del work, P, power


def _scan_tile(
    current: tuple[torch.Tensor, ...], rows: torch.Tensor, projections: torch.Tensor, power: torch.Tensor,
    shifts: int, scaled: bool, prior: torch.Tensor | None, start: int, tf32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score one particle batch against one orientation tile in either scan layout."""
    from .abinitio import _mm

    width = projections.shape[1]
    # Smaller cross products can change the cuBLAS algorithm. Keep them opt-in.
    if (shifts == 49 and width == 8192 and len(power) >= 256 and current[0].ndim == 2
            and not scaled and prior is None and not tf32 and os.environ.get("CELERIS_SHIFT_CHUNKS") == "1"
            and all(t.dtype == torch.float32 and not t.requires_grad for t in (rows, projections, power))
            and not torch.is_autocast_enabled() and not torch.are_deterministic_algorithms_enabled()
            and torch.get_float32_matmul_precision() == "highest" and gpu.is_gpu(rows.device) and splat.enabled(rows)):
        with gpu.optional_kernel("chunked fixed-scale shifts"):
            ll, sb = splat.shift_chunks(rows, projections, power, shifts, 17)
            return _merge_top_poses(*current, ll, sb, start)
    cross = _mm(rows, projections, tf32)
    bias = None if prior is None else prior[start:start + width]
    return _reduce_tile(current, cross, power, shifts, scaled, bias, start, packed=True)


def _scan_panels(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], ref: 'Volume', angles: torch.Tensor,
    band: torch.Tensor | None, tile: int, shifts: int, scaled: bool, prior: torch.Tensor | None,
    results: tuple[torch.Tensor, ...],
    *, phases: torch.Tensor | None = None,
) -> None:
    """Keep each disjoint batch's winners local until the last orientation tile."""
    winners = [tuple(t[sel] for t in results) for _, _, sel in batches]
    particles = sum(len(sel) for _, _, sel in batches)
    for start in range(0, len(angles), tile):
        projections, power = _panel(ref, angles[start:start + tile], band, shifts == 1)
        # When all batch products together are smaller than the frequency
        # panel, release it before expanding shifts and allocating cross terms.
        # Preserve the individual GEMM shapes and their FP32 reduction order.
        products = None
        if particles < len(power):
            products = [torch.mm(c2, power) for _, c2, _ in batches]
            power = None
        for i, (rows, c2, _) in enumerate(batches):
            pw = products[i] if products is not None else torch.mm(c2, power)
            x = rows if phases is None else _scan_rows(rows, phases)
            winners[i] = _scan_tile(winners[i], x, projections, pw, shifts, scaled, prior, start)
            del x, pw
        del projections, power, products
    for (_, _, sel), current in zip(batches, winners):
        for dst, value in zip(results, current):
            dst[sel] = value


def _global_scan_kept(
    Xs: torch.Tensor, C2: torch.Tensor, Pk: torch.Tensor, P2k: torch.Tensor, hc: int, S: int, sel: torch.Tensor,
    scaled: bool, lp_Ah: torch.Tensor | None, results: tuple[torch.Tensor, ...], tf32: bool = False,
    phases: torch.Tensor | None = None,
    *, packed: bool = False, start: int = 0,
) -> None:
    """Scan retained projection matrices with complex or prepacked particle rows."""
    from .abinitio import _mm
    rows = Xs if packed else _scan_rows(Xs, phases)
    current = tuple(t[sel] for t in results)
    for c in range(0, Pk.shape[1], hc):
        power = _mm(C2, P2k[:, c:c + hc], False)
        current = _scan_tile(current, rows, Pk[:, c:c + hc], power, S, scaled, lp_Ah, start + c, tf32)
        del power
    for dst, value in zip(results, current):
        dst[sel] = value


def _reduce_tile(
    current: tuple[torch.Tensor, ...], cross: torch.Tensor, power: torch.Tensor, shifts: int, scaled: bool,
    prior: torch.Tensor | None, start: int,
    *, packed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce disposable GEMM results in either search layout, preserving rounded ties."""
    scores, orientations, offsets = current
    single_best = scores.ndim == 1
    width = power.shape[1]
    sb = winner = None
    # Keep the two-GEMM path on PyTorch for small panels. The two cross
    # terms together can occupy the device cache on larger panels.
    fuse = packed or cross.nbytes >= 24 << 20
    if shifts == 1:
        power.mul_(0.5)
        fuse = packed and scaled and single_best and prior is None and width <= 8192
    else:
        cross = cross.view(shifts, len(scores), width)
    if (fuse and gpu.is_gpu(cross.device)
            and (prior is None or (torch.is_tensor(prior) and prior.shape == (width,) and prior.device == cross.device))
            and all(t.dtype == torch.float32 and t.is_contiguous() and not t.requires_grad and not t.is_neg()
                    for t in (cross, power, prior) if t is not None) and splat.enabled(cross)):
        with gpu.optional_kernel("global score maximum", fallback_on_oom=True):
            if shifts == 1:
                winner = splat.orientation_max(cross, power)
            else:
                cross, sb = splat.shift_max(cross, power, consume_raw_power=True, scaled=scaled, prior=prior)
    if sb is None and winner is None:
        if shifts > 1:
            power.mul_(0.5)
        if scaled:
            # Cross terms dominate memory. Reuse the temporary unless autograd needs it.
            if cross.requires_grad or power.requires_grad or cross.dtype != power.dtype:
                cross = cross.clamp_min(0).square() / (4 * power.clamp_min(1e-30))
            else:
                cross.clamp_min_(0).square_().div_(power.clamp_min_(1e-30).mul_(4))
        else:
            cross.sub_(power)
        if prior is not None:
            cross.add_(prior)
        if shifts > 1:
            cross, sb = cross.max(0)
    if not single_best:
        return _merge_top_poses(*current, cross, sb, start)
    values, at = winner if winner is not None else cross.max(1)
    update = values > scores
    if sb is not None:
        offsets = torch.where(update, sb.gather(1, at[:, None])[:, 0], offsets)
    return torch.where(update, values, scores), torch.where(update, at + start, orientations), offsets
