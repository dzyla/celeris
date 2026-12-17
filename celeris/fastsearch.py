# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Multiresolution beam search over orientations: every orientation screened at low resolution, the best candidates
refined coarse to fine.

refine_particles' global search (abinitio.global_search) scores every orientation of its grid over the whole band to
the alignment resolution: at 3.5 A with a 3.3 deg grid ~2 x 10^5 orientations x ~1.5 x 10^4 frequencies per particle.
This module screens a grid twice as coarse on the band to 12 A (a few hundred frequencies: one GEMM per batch), keeps
the best 32 distinct poses per particle, and refines them through finer angular steps at finer bands (6 A, 4.5 A, then
the alignment resolution: the local search's fused scoring kernel, splat.score, with a 3 x 3 shift grid, on a float16
copy of the reference except for the last level), keeping the best 16 / 8 / 2 / 1 - a beam search: a fixed number of
top-scoring candidates carried from level to level, a diversity filter at each (candidates more than an angle or a
shift apart: distinct poses), the last levels a local polish, the final candidates scored again. Candidates are kept
by rank alone; a pose outside the beam at the screen is not recovered (wiki refine3d.md, "Global searches: grid and
beam", has the agreement with the exhaustive search). Hierarchical alignment keeping several candidates per level:
Galaz-Montoya et al. 2016.

The objective is global_search's, ll = Re<ctf conj(x) e_t, P> / sigma2 - <ctf^2 / sigma2, |P|^2> / 2 over the band to
res_a. The screen, the levels and the polish search with the whole band; low_weight (!= 1) weights the frequencies
coarser than low_split_a only in the final choice among choice_keep polished survivors. Every candidate comes from the
grid (keep_current off): a start pose's score against the reference it helped make holds that reference's fit to its
noise. beam_search returns what global_search returns for topk = 1 (best A, its score, the current pose's score)
plus the refined shifts; exhaustive=True is the reference it is measured against (every orientation of the grid at
res_a, the best 8 distinct polished). scripts/fastglobal_bench.py measures both.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from . import gpu, splat
from .engine import TWO_PI, ctf_2d, freqs, has_bfactor


@dataclass
class BeamOptions:
    """Settings of beam_search (the defaults are the measured ones: wiki refine3d.md "Global searches: grid and beam")."""
    screen_res_a: float = 12.0      # band of the screen over the whole grid (A; never finer than res_a)
    screen_step_deg: float = 0.0    # the screen grid's step (deg); 0: the search's step_deg x screen_coarsen
    screen_coarsen: float = 2.0     # (screen_step_deg 0) the screen grid's step over the exhaustive step
    keep: tuple = (32, 16, 8)       # survivors after the screen and after each level of level_res_a
    level_res_a: tuple = (6.0, 4.5)  # bands of the refinement levels between the screen and the polish (A; a level at
                                     # or finer than res_a is left out)
    final_step_deg: float = 0.5     # the polish at res_a halves the step until it is at or below this
    polish_keep: tuple = (2, 1)     # survivors after each polish level (the last value for any further level)
    children: int = 27              # poses per survivor at a level: 27 (3 x 3 x 3 at the step), 8 (the cell split
                                    # in 8), 15 (the centre, the 6 neighbours along the axes, the 8 corners) or 7
                                    # (the centre and the 6 along the axes)
    level_children: tuple = ()      # poses per survivor level by level (the levels, then the polish; the last value
                                    # for any further level); empty: children at every level
    topk_factor: float = 2.0        # (topk > 1) every level but the last keeps at least topk_factor x topk survivors
    shift_step_a: float = 0.0       # the first level's shift step (A; 0: a quarter of its resolution); halved per level
    low_weight: float = 1.0         # weight of the frequencies coarser than low_split_a in the final choice among the
                                    # polished survivors (and the returned scores); the screen, the levels and the polish
                                    # search and prune with the whole band (1: the likelihood throughout). Without the
                                    # coarse band a search finds nothing on noisy images: it is only down-weighted here
    low_split_a: float = 10.0
    choice_keep: int = 4            # (low_weight != 1) polished survivors the final choice is made among
    tf32: bool = True               # the screen's cross terms on TF32 tensor cores (every survivor is scored again)
    half_levels: bool = True        # every level but the last samples a float16 copy of the reference (half the memory
                                    # traffic of the scoring kernel; the last polish level float32)
    half_last: bool = True          # the last polish level samples the float16 copy too, and the survivors are scored
                                    # again from float32 projections (C2 set at 3.5 A, RTX PRO 4000: 1.17 -> 1.13 ms,
                                    # the same poses. A copy cut to the band's cube, or the copy as float16 (re, im)
                                    # pairs read with one load per corner, gained nothing: the reference is already
                                    # interleaved, Volume.projection_layout)
    keep_current: bool = False      # the current pose joins the screen's survivors. Off: every candidate comes from the
                                    # whole grid, so a pose fitted to the noise of the reference it was refined against
                                    # (its in-sample fit) is not carried into the search


def _free(dev) -> float:
    from .abinitio import _free as f
    return f(dev)


def _fetch(clf, j, dev, b, kmax):
    from .abinitio import _kband
    return clf._fetch_align(j, dev, b, **_kband(clf, kmax))


def freq_weights(b: int, box_a: float, res_a: float, sigma2, low_weight: float, low_split_a: float, dev):
    """The per-frequency weight W (b, b//2+1) of every score of the search: 1 / sigma2 at the shell, half on the kx = 0
    column (abinitio.half_plane_weight), low_weight below |k| = box_a / low_split_a, 0 outside the band 1 <= |k| <=
    box_a / res_a. Returns (W, kr)."""
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= box_a / res_a)
    W = torch.ones_like(kr) if sigma2 is None else 1.0 / sigma2.to(dev)[torch.round(kr).long().clamp_max(len(sigma2) - 1)]
    W = W * torch.where(fx[None, :] == 0, 0.5, 1.0)
    if low_weight != 1.0:
        W = W * torch.where(kr < box_a / low_split_a, float(low_weight), 1.0)
    return W * band, kr


def _neighbours(h_deg: float, children: int = 27) -> torch.Tensor:
    """Small rotations R (applied as R @ A). 27: out-of-plane tilts on a 3 x 3 grid of step h, each with in-plane -h, 0,
    h (the polish's neighbourhood). 8: the cell's children - the corners (+-h/2)^3 of a cube of side h about the
    centre (rotations about x, y and the beam), so a cell of side 2h splits into 8 of side h."""
    from .abinitio import local_rotations, rotz
    if children in (7, 15):         # the centre, its 6 neighbours along the axes (7), and the cube's 8 corners (15)
        pts = [(0, 0, 0)] + [tuple(sg if i == ax else 0 for i in range(3)) for ax in range(3) for sg in (-1, 1)]
        if children == 15:
            pts += [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        return torch.stack([rotz(torch.tensor([z * h_deg]))[0] @ local_rotations_xy(x * h_deg, y * h_deg)
                            for x, y, z in pts])
    if children == 8:
        a = h_deg / 2
        s = torch.tensor([-a, a])
        ax, ay, az = torch.meshgrid(s, s, s, indexing="ij")
        R = []
        for x, y, z in zip(ax.reshape(-1), ay.reshape(-1), az.reshape(-1)):
            R.append(rotz(z[None])[0] @ local_rotations_xy(float(x), float(y)))
        return torch.stack(R)
    return (rotz(torch.tensor([-h_deg, 0.0, h_deg]))[:, None] @ local_rotations(h_deg, 1)[None]).reshape(-1, 3, 3)


def local_rotations_xy(ax_deg: float, ay_deg: float) -> torch.Tensor:
    """Rx(ax) @ Ry(ay) (abinitio.local_rotations' convention)."""
    ax, ay = math.radians(ax_deg), math.radians(ay_deg)
    Rx = torch.tensor([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = torch.tensor([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    return (Rx @ Ry).float()


def _shift_phase(t: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, ph: float) -> torch.Tensor:
    """exp(-i ph (fx t_x + fy t_y)) for shifts t (..., 2) at the frequencies fx, fy (F,): (..., F)."""
    return torch.exp(-1j * ph * (t[..., 0, None] * fx + t[..., 1, None] * fy))


SCORE_ROWS_SHARE = 0.2     # _score_rows' torch path: the share of the free GPU memory its projections may hold at a time


def score_row_bytes(J: int, F: int) -> int:
    """GPU memory one row takes in _score_rows' torch path: its J projections (complex64, J F) and their squares (the
    power's GEMM operand, J F x 8 bytes), the row's 9 shifted image rows as complex and as real GEMM operand (9 F x
    16 bytes), its q and c2 (F x 12) and outputs."""
    return J * F * 16 + F * (9 * 16 + 12) + J * 10 * 4


def score_rows_chunk(budget: float, J: int, F: int) -> int:
    """Rows per pass of _score_rows' torch path so that one pass holds at most budget bytes (at least one row)."""
    return int(max(1, budget // max(1, score_row_bytes(J, F))))


def shift_grid9(ex: torch.Tensor, ey: torch.Tensor) -> torch.Tensor:
    """The 3 x 3 shift grid's phase rows (9, F) in splat.score's layout, s = (ay + 1) 3 + ax + 1: ey^ay ex^ax."""
    one = torch.ones_like(ex)
    eys = (ey.conj(), one, ey)
    exs = (ex.conj(), one, ex)
    return torch.stack([eys[a] * exs[b] for a in range(3) for b in range(3)])


def _score_block(P, q, c2, E9):
    """cross (r, J, 9) = Re sum_f P q E9[s] and power (r, J) = sum_f |P|^2 c2 of projections P (r, J, F) as two
    float32 GEMMs per row on (Re P, Im P) interleaved - no (r, J, F) product per shift. q, c2, E9 are taken in P's
    precision (a float64 sigma2 makes them double): float32 outputs, as the fused kernel's."""
    r, J, F = P.shape
    Pri = torch.view_as_real(P).reshape(r, J, 2 * F)                             # [Re P, Im P] per frequency
    w = q.to(P.dtype)[:, None, :] * E9.to(P.dtype)[None]                         # (r, 9, F)
    wri = torch.stack([w.real, -w.imag], -1).reshape(r, 9, 2 * F)                # Re(P w) = Re P Re w - Im P Im w
    del w
    cross = torch.bmm(Pri, wri.transpose(1, 2))                                  # (r, J, 9)
    del wri
    pw = torch.bmm(Pri.square(), c2.to(Pri.dtype).repeat_interleave(2, -1)[:, :, None]).squeeze(-1)   # (r, J)
    return cross, pw


def _score_rows(vol, A, keep, rows, q, c2, ex, ey, ft16=None, budget=None, _mps_retry=False):
    """cross (R, J, 9) and power (R, J) of rows at orientations A (R, J, 3, 3) over the 3 x 3 shift grid (splat.score's
    layout, s = (ay + 1) 3 + ax + 1): the fused kernel where it runs, else the same numbers from projections. ft16: a
    float16 copy of vol.ft the kernel samples instead (half the memory traffic). budget: bytes the torch path (ROCm by
    default, the CPU) may hold at a time - its projections (R, J, F) are made and reduced in blocks of rows within it
    (default SCORE_ROWS_SHARE of the free memory); the fused kernel holds no projections."""
    if vol.ft is not None and vol.ft.dtype == torch.float32 and splat.enabled(vol.ft, score=True):
        try:
            if ft16 is not None:
                kx, ky, chk = vol._kxy(keep)
                cr = vol._masked(keep)[6]
                return splat.score(ft16, A.to(vol.dev), rows.to(vol.dev).long(), q if cr is None else q * cr, c2, kx,
                                   ky, chk, ex, ey)
            return vol.score_local(A, keep, rows, q, c2, ex, ey)
        except gpu.OutOfMemoryError:
            raise
        except Exception as e:                       # noqa: BLE001 - the torch path from now on
            splat.disable(e)
            print(f"[3d] fused scoring kernel unavailable ({e}): torch path", flush=True)
    from .abinitio import _free as free_
    R, J = A.shape[:2]
    F = q.shape[1]
    if budget is None:
        budget = SCORE_ROWS_SHARE * free_(q.device, release=False)
    rc = gpu.limit_batch(q.device, score_rows_chunk(budget, J, F), score_row_bytes(J, F))
    if _mps_retry:      # even a single particle's survivors can fill a scoring block
        rc = max(1, min(R, rc) // 2)
    E9 = shift_grid9(ex, ey)
    cross = torch.empty((R, J, 9), device=q.device)
    pw = torch.empty((R, J), device=q.device)
    for r0 in range(0, R, rc):
        r1 = min(R, r0 + rc)
        rr = rows[r0:r1]
        P = vol.project(A[r0:r1].reshape(-1, 3, 3), keep).reshape(r1 - r0, J, F)   # centring phase included
        cross[r0:r1], pw[r0:r1] = _score_block(P, q[rr], c2[rr], E9)
        del P
    return cross, pw


def _level(vol, keep, flat, kxr, kyr, ph, Qf, C2f, A_c, t_c, valid, t0, h_deg, g_a, ori_prior, inside, children=27,
           ft16=None, scaled=False, budget=None, _mps_retry=False):
    """One refinement level: each valid one of the m x K candidates (A_c (m, K, 3, 3), absolute shifts t_c (m, K, 2),
    valid (m, K) bool) scored at its 27 neighbouring rotations (step h_deg) x 3 x 3 shifts (step g_a) on the band keep;
    returns every neighbour with its best shift (ll (m, K J), A (m, K J, 3, 3), t (m, K J, 2); -inf for the children
    of invalid candidates): the children of all survivors compete for the next level's places (a survivor's
    second-best child may hold the finer band's peak). Qf (m, b bh) = ctf conj(x) e_{t0} W, C2f = ctf^2 W.
    scaled: each pose at its best contrast scale (c^2 / 2p for c > 0, else 0: abinitio.global_search scaled=True)
    instead of c - p / 2. budget: _score_rows' (bytes its torch path may hold at a time; None: from the free memory)."""
    m, K = A_c.shape[:2]
    dev = Qf.device
    R = _neighbours(h_deg, children).to(dev)
    J = len(R)
    pi, ci = torch.nonzero(valid).unbind(1)
    q = Qf[:, flat][pi] * _shift_phase(t_c[pi, ci] - t0[pi], kxr, kyr, ph)                   # (Rn, F)
    c2 = C2f[:, flat][pi]
    An = R[None] @ A_c[pi, ci][:, None]                                                       # (Rn, J, 3, 3)
    ex, ey = torch.exp(-1j * ph * g_a * kxr), torch.exp(-1j * ph * g_a * kyr)
    cross, pw = _score_rows(vol, An, keep, torch.arange(len(pi), device=dev), q, c2, ex, ey, ft16, budget,
                            _mps_retry=_mps_retry)
    if scaled:
        ll = cross.clamp_min(0) ** 2 / (2 * pw[..., None].clamp_min(1e-30))
    else:
        ll = cross - 0.5 * pw[..., None]                                                     # (Rn, J, 9)
    if ori_prior is not None:
        ll = ll + ori_prior(An.reshape(-1, 3, 3)).reshape(len(pi), J, 1)
    if inside is not None:
        ll = ll.masked_fill(~inside(An.reshape(-1, 3, 3)).reshape(len(pi), J, 1), -float("inf"))
    v, ks_ = ll.max(2)                                                                       # (Rn, J): best shift
    off = torch.stack([(ks_ % 3 - 1).float(), (ks_ // 3 - 1).float()], -1) * g_a
    llo = torch.full((m, K, J), -float("inf"), device=dev)
    Ao = A_c[:, :, None].expand(m, K, J, 3, 3).clone()
    to = t_c[:, :, None].expand(m, K, J, 2).clone()
    llo[pi, ci], Ao[pi, ci], to[pi, ci] = v, An, t_c[pi, ci][:, None] + off
    return llo.reshape(m, K * J), Ao.reshape(m, K * J, 3, 3), to.reshape(m, K * J, 2)


def _band_keep(vol, kr, kmax):
    keep = (kr >= 1) & (kr <= kmax)
    flat = vol._masked(keep)[0]
    return keep, flat


def _top_distinct(ll, A_c, t_c, k, ops, min_deg, min_shift):
    """The best k of each particle's candidates (ll (m, C)) that are distinct (abinitio.distinct_candidates, among the
    best 4 k); returns (ll, A, t, valid) of the kept ones (m, k), best first; valid False where fewer than k distinct
    finite candidates exist (distinct_candidates pads with the best)."""
    from .abinitio import distinct_candidates
    m, C = ll.shape
    o = torch.topk(ll, min(C, max(4 * k, k + 8)), 1).indices
    ar = torch.arange(m, device=ll.device)[:, None]
    ll, A_c, t_c = ll[ar, o], A_c[ar, o], t_c[ar, o]
    C = ll.shape[1]
    if k >= C:
        return ll, A_c, t_c, torch.isfinite(ll)
    kk = distinct_candidates(A_c, t_c, ops, k, min_deg, min_shift)
    pad = torch.zeros_like(kk, dtype=torch.bool)
    pad[:, 1:] = kk[:, 1:] == kk[:, :1]
    ll = ll[ar, kk]
    return ll, A_c[ar, kk], t_c[ar, kk], torch.isfinite(ll) & ~pad


def beam_search(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, refs, half: torch.Tensor, res_a: float,
                step_deg: float, sigma2: torch.Tensor | None = None, box: int | None = None, log=print,
                shifts: torch.Tensor | None = None, dev=None, particle_scales=None, ops: torch.Tensor | None = None,
                ori_prior=None, tilt_limit=0.0, opts: BeamOptions | None = None, exhaustive: bool = False,
                stats: dict | None = None, exhaustive_keep: int = 8, topk: int = 1, top_min_deg: float = 5.0,
                top_min_shift: float = 4.0, _mps_retry: bool = False):
    """Global orientation search of particles idx (current poses A (n, 3, 3), shifts t (n, 2) A) against the half-set
    references refs = [ref_half0, ref_half1] (abinitio.Volume), as global_search with topk = 1, in stages:

    1. screen: every orientation of global_grid(screen step, ops, tilt_limit) at the band to opts.screen_res_a
       (GEMMs on projections made once per half set; the shift offsets `shifts` (S, 2) A about t searched with each),
       the best opts.keep[0] distinct poses kept per particle, the current pose with them (keep_current);
    2. levels: each survivor's 27 neighbouring rotations (half the previous step) x 3 x 3 shifts scored at the band
       of opts.level_res_a[l] (splat.score), each survivor moved to its best neighbour, the best opts.keep[l + 1]
       distinct ones kept;
    3. polish: the same at res_a, the step halved until <= opts.final_step_deg, the best survivor returned.

    exhaustive: stage 1 on the grid of step_deg at the band to res_a, its best pose polished as in 3 (the reference the
    beam search is measured against, same objective and polish). Returns (A (n, 3, 3), ll (n,), current ll (n,),
    t (n, 2)); scores in the search's objective at res_a (low_weight applied). stats: filled with seconds per stage.
    topk > 1: the best topk polished survivors that are distinct (more than top_min_deg apart in any symmetry copy, or
    more than top_min_shift A) instead of the best one: A (n, topk, 3, 3), ll (n, topk; -inf where fewer were found),
    current ll (n,), t (n, topk, 2), best first; every level then keeps at least topk survivors."""
    from .abinitio import _search_particle_scales, global_grid, tilt_inside, _tf32, _is_limit
    o = opts or BeamOptions()
    dev = dev or clf.dev
    box_a, b = clf.box_a, box or clf.bmax
    n = len(idx)
    scales = _search_particle_scales(particle_scales, n, dev)
    ph = TWO_PI / box_a
    W, kr = freq_weights(b, box_a, res_a, sigma2, 1.0, o.low_split_a, dev)              # search and pruning
    Wc = freq_weights(b, box_a, res_a, sigma2, o.low_weight, o.low_split_a, dev)[0]       # the final choice
    choose = float(o.low_weight) != 1.0
    fy, fx = freqs(b, dev)
    v0 = refs[0]
    has_lim = _is_limit(tilt_limit) or bool(tilt_limit)
    inside = (lambda X: tilt_inside(X, tilt_limit)) if has_lim else None
    # screen
    s_res = res_a if exhaustive else max(res_a, o.screen_res_a)
    Wf = W.reshape(-1)
    s_step = step_deg if exhaustive else (o.screen_step_deg or step_deg * o.screen_coarsen)
    Ah = global_grid(s_step, ops, tilt_limit, dev, refine=True)
    H = len(Ah)
    keep0, flat0 = _band_keep(v0, kr, box_a / s_res)
    F0 = len(flat0)
    fx0 = fx[None, :].expand_as(kr).reshape(-1)[flat0]
    fy0 = fy[:, None].expand_as(kr).reshape(-1)[flat0]
    sh = torch.zeros(1, 2, device=dev) if shifts is None else shifts.to(dev).float()
    S = len(sh)
    Es = _shift_phase(sh, fx0, fy0, ph)                                                # (S, F0)
    lp_Ah = ori_prior(Ah) if ori_prior is not None else None
    # exhaustive: the best exhaustive_keep distinct grid poses all polished (a single polished argmax of a grid coarser
    # than the resolution's peaks lands on a neighbouring local maximum ~10 % of the time); stats["gap"] = the best
    # polished score over the best one more than 2 deg away
    K0 = int(exhaustive_keep) if exhaustive else int(o.keep[0])
    T = min(H, max(4 * K0, K0 + 8))
    # levels: (band, step, shift step, survivors after it)
    lv = []
    h = s_step / 2
    if not exhaustive:
        g = o.shift_step_a
        for li, r_ in enumerate(o.level_res_a):
            r_ = max(res_a, float(r_))
            if r_ <= res_a:
                break
            g_ = g or r_ / 4
            lv.append((r_, h, g_, int(o.keep[li + 1]) if li + 1 < len(o.keep) else 1))
            h, g = h / 2, g_ / 2
    else:
        g = 0.0
    g_ = g or (res_a / 4 if not lv else lv[-1][2] / 2)
    pk = 0
    while True:                                                                        # the polish at res_a
        lv.append((res_a, h, g_, K0 if exhaustive else int(o.polish_keep[min(pk, len(o.polish_keep) - 1)])))
        pk += 1
        if h <= o.final_step_deg:
            break
        h, g_ = h / 2, g_ / 2
    if choose and not exhaustive:       # the choice is among choice_keep distinct polished poses: every polish level
        lv = [x if x[0] > res_a else x[:3] + (max(x[3], int(o.choice_keep)),) for x in lv]   # keeps that many
    topk = max(1, int(topk))
    if topk > 1 and not exhaustive:
        # (survivors moving to their best neighbours merge: twice as many kept until the last level)
        lv = [x[:3] + (max(x[3], topk if i_ + 1 == len(lv) else int(math.ceil(o.topk_factor * topk))),)
              for i_, x in enumerate(lv)]
    from .abinitio import symmetry_ops
    ops_d = ops.to(dev).float() if ops is not None else symmetry_ops("C1").to(dev).float()
    free = _free(dev)
    Kmax = max([K0 + 1] + [x[3] for x in lv])
    full = b * (b // 2 + 1)
    kmax_f = box_a / res_a
    Fmax = int(((kr >= 1) & (kr <= kmax_f)).sum())
    per = full * 48 + S * F0 * 8 + Kmax * 27 * 9 * 4 * 2 + Kmax * Fmax * 16 + T * 64
    # the levels' scoring without the fused kernel (ROCm by default, the CPU) makes each row's 27 projections: those are
    # held in blocks of rows within rows_budget (_score_rows), not per particle - the polish levels carry K survivors x
    # 27 x the whole band per particle (K = 2 topk with topk > 1: tens of GB for a block of particles at 3.7 A)
    rows_budget = SCORE_ROWS_SHARE * free
    # the grid's projections kept once per half set when they fit in a quarter of the free memory (the screen: a few
    # hundred frequencies); else (the exhaustive search at res_a) made again per chunk of particles and orientations
    keep_proj = H * F0 * 12 <= 0.25 * free
    hc = 8192 if keep_proj else int(max(256, min(H, 0.05 * free / (F0 * 24))))
    hc = gpu.limit_batch(dev, hc, F0 * 24)
    npc = int(max(16, min(n, 0.3 * (free - (H if keep_proj else 2 * hc) * F0 * 12) / (per + S * hc * 12))))
    npc = gpu.limit_batch(dev, npc, per + S * hc * 12)
    if _mps_retry:
        hc = max(1, min(H, hc) // 2)
    multi = topk > 1 and not exhaustive
    out_A = torch.empty((n, topk, 3, 3) if multi else (n, 3, 3), device=dev)
    out_ll = torch.full((n, topk) if multi else (n,), -float("inf"), device=dev)
    out_t = torch.empty((n, topk, 2) if multi else (n, 2), device=dev)
    cur_ll = torch.zeros(n, device=dev)
    gap = torch.full((n,), float("inf"), device=dev)
    A, t = A.to(dev).float(), t.to(dev).float()
    keepf, flatf = _band_keep(v0, kr, kmax_f)
    kxf = fx[None, :].expand_as(kr).reshape(-1)[flatf]
    kyf = fy[:, None].expand_as(kr).reshape(-1)[flatf]
    rows_sum, rows_w = None, 0
    lvk = []
    for (r_, h_, g_, k_) in lv:
        keep_, flat_ = _band_keep(v0, kr, box_a / r_)
        lvk.append((keep_, flat_, fx[None, :].expand_as(kr).reshape(-1)[flat_], fy[:, None].expand_as(kr).reshape(-1)[flat_],
                    h_, g_, k_))
    tm = dict(screen=0.0, refine=0.0, prep=0.0, proj=0.0)
    lt = [0.0] * len(lvk)
    for hs in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == hs).squeeze(1)
        if not len(sel_h):
            continue
        vol = refs[hs]
        ft16 = vol.ft.half() if (o.half_levels and not exhaustive and vol.ft is not None and vol.ft.dtype == torch.float32
                                 and splat.enabled(vol.ft, score=True)) else None
        ts = time.perf_counter()
        def proj(c, c1):
            P = vol.project(Ah[c:c1], keep0)                                           # (Hc, F0)
            return torch.cat([P.real.T, P.imag.T]), (P.real ** 2 + P.imag ** 2).T
        if keep_proj:
            Pk = torch.empty((2 * F0, H), device=dev)
            P2k = torch.empty((F0, H), device=dev)
            for c in range(0, H, hc):
                Pk[:, c:c + hc], P2k[:, c:c + hc] = proj(c, min(H, c + hc))
        gpu.synchronize(dev) if stats is not None else None
        tm["proj"] += time.perf_counter() - ts
        batch = max(1, min(len(sel_h), npc) // 2) if _mps_retry else npc
        for p0 in range(0, len(sel_h), batch):
            ts = time.perf_counter()
            sel = sel_h[p0:p0 + batch]
            m = len(sel)
            j = idx[sel.cpu()]
            x = _fetch(clf, j, dev, b, kmax_f)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
            t0 = t[sel]
            e_t = torch.exp(-1j * ph * (fx[None, None, :] * t0[:, 0, None, None] + fy[None, :, None] * t0[:, 1, None, None]))
            Qb = (x.conj() * e_t * ctf).flatten(1)                                        # (m, b bh)
            C2b = (ctf * ctf).flatten(1)
            del x, e_t
            if scales is not None:
                a = scales[sel, None]
                Qb, C2b = Qb * a, C2b * a.square()
            Qf, C2f = Qb * Wf, C2b * Wf
            X0, C20 = Qf[:, flat0], C2f[:, flat0]
            Wcf = Wc.reshape(-1)[flatf]
            Qc, C2c = Qb[:, flatf] * Wcf, C2b[:, flatf] * Wcf                              # the choice's weights
            del Qb, C2b
            # the current pose's score at res_a
            Pc = vol.project(A[sel], keepf)
            cur_ll[sel] = (Qc * Pc).real.sum(1) - 0.5 * (C2c * (Pc.real ** 2 + Pc.imag ** 2)).sum(1)
            if ori_prior is not None:
                cur_ll[sel] += ori_prior(A[sel])
            del Pc
            if stats is not None:
                gpu.synchronize(dev)
            tm["prep"] += time.perf_counter() - ts
            ts = time.perf_counter()
            # 1. screen
            Xs = (X0[None] * Es[:, None]).reshape(S * m, F0)
            Xc = torch.cat([Xs.real, -Xs.imag], 1)
            del Xs, X0
            topv = torch.full((m, T), -float("inf"), device=dev)
            toph = torch.zeros((m, T), dtype=torch.long, device=dev)
            tops = torch.zeros((m, T), dtype=torch.long, device=dev)
            for c in range(0, H, hc):
                c1 = min(H, c + hc)
                Pc_, P2c_ = (Pk[:, c:c1], P2k[:, c:c1]) if keep_proj else proj(c, c1)
                pw = torch.mm(C20, P2c_).mul_(0.5)
                with _tf32(o.tf32 and not exhaustive):
                    ll = torch.mm(Xc, Pc_).view(S, m, -1)
                del Pc_, P2c_
                ll = ll - pw
                if lp_Ah is not None:
                    ll = ll + lp_Ah[c:c1]
                ll, sb = ll.max(0)
                vv, kk = torch.topk(torch.cat([topv, ll], 1), T, dim=1)
                hh = torch.cat([toph, torch.arange(c, c1, device=dev).expand(m, -1)], 1)
                ss = torch.cat([tops, sb], 1)
                topv, toph, tops = vv, hh.gather(1, kk), ss.gather(1, kk)
                del ll, pw, sb
                gpu.finish_mps_batch(dev)
            del Xc
            A_c = Ah[toph]                                                              # (m, T, 3, 3)
            t_c = t0[:, None] + sh[tops]
            valid = torch.isfinite(topv)
            if T > K0:
                topv, A_c, t_c, valid = _top_distinct(topv, A_c, t_c, K0, ops_d, 1.0 * s_step, 2.0)
            if stats is not None and "screen_cands" in stats:      # (diagnostics: the screen's survivors per particle)
                stats["screen_cands"].append((sel.cpu(), topv.cpu(), A_c.cpu(), t_c.cpu()))
            if o.keep_current and not exhaustive:
                A_c = torch.cat([A[sel][:, None], A_c], 1)
                t_c = torch.cat([t0[:, None], t_c], 1)
                valid = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
            n_rows = [float(valid.sum()) / m] if stats is not None else None
            if stats is not None:
                gpu.synchronize(dev)
            tm["screen"] += time.perf_counter() - ts
            ts = time.perf_counter()
            # 2-3. levels and polish
            ll_c = None
            for li_, (keep_, flat_, kxr, kyr, h_, g_, k_) in enumerate(lvk):
                tl_ = time.perf_counter()
                ch_ = o.level_children[min(li_, len(o.level_children) - 1)] if o.level_children else o.children
                ll_c, A_c, t_c = _level(vol, keep_, flat_, kxr, kyr, ph, Qf, C2f, A_c, t_c, valid, t0, h_, g_, ori_prior,
                                        inside, 27 if exhaustive else ch_,
                                        ft16 if (li_ + 1 < len(lvk) or o.half_last) else None, budget=rows_budget,
                                        _mps_retry=_mps_retry)
                if multi:       # each survivor moves to its best neighbour, and those that are still distinct basins
                    Kp_ = valid.shape[1]                                 # (top_min_deg / top_min_shift) keep their place
                    Jc_ = ll_c.shape[1] // Kp_
                    ll_c, bj_ = ll_c.view(m, Kp_, Jc_).max(2)
                    ar_ = torch.arange(m, device=dev)[:, None]
                    od_ = torch.argsort(ll_c, 1, descending=True)
                    bj_ = (bj_ + torch.arange(Kp_, device=dev)[None] * Jc_).gather(1, od_)
                    ll_c, A_c, t_c = ll_c.gather(1, od_), A_c[ar_, bj_], t_c[ar_, bj_]
                    kk_ = distinct_candidates_k(A_c, t_c, ops_d, min(k_, Kp_), max(1.5 * h_, top_min_deg),
                                                max(1.5 * g_, top_min_shift))
                    pad_ = torch.zeros_like(kk_, dtype=torch.bool)
                    pad_[:, 1:] = kk_[:, 1:] == kk_[:, :1]
                    ll_c, A_c, t_c = ll_c.gather(1, kk_), A_c[ar_, kk_], t_c[ar_, kk_]
                    valid = torch.isfinite(ll_c) & ~pad_
                elif A_c.shape[1] > k_:
                    ll_c, A_c, t_c, valid = _top_distinct(ll_c, A_c, t_c, k_, ops_d, 1.5 * h_, 1.5 * g_)
                else:
                    valid = torch.isfinite(ll_c)
                if n_rows is not None:
                    n_rows.append(float(valid.sum()) / m)
                if stats is not None:
                    gpu.synchronize(dev)
                    lt[li_] += time.perf_counter() - tl_
            if n_rows is not None:
                rows_sum = n_rows if rows_sum is None else [a_ + b_ for a_, b_ in zip(rows_sum, n_rows)]
                rows_w += 1
            if multi:
                ll_c = ll_c.masked_fill(~valid, -float("inf"))
            if choose or (o.half_last and ft16 is not None):    # the survivors' scores from float32 projections (in
                                                                # the choice's objective when it has its own weights)
                fin_ = torch.isfinite(ll_c)
                P_ = vol.project(A_c.reshape(-1, 3, 3), keepf).reshape(m, A_c.shape[1], -1)
                q_ = Qc[:, None] * _shift_phase(t_c - t0[:, None], kxf, kyf, ph)
                ll_c = (q_ * P_).real.sum(-1) - 0.5 * (C2c[:, None] * (P_.real ** 2 + P_.imag ** 2)).sum(-1)
                if ori_prior is not None:
                    ll_c = ll_c + ori_prior(A_c.reshape(-1, 3, 3)).reshape(m, -1)
                ll_c = ll_c.masked_fill(~fin_, -float("inf"))
                del P_, q_
            kb = ll_c.argmax(1)
            ar = torch.arange(m, device=dev)
            if exhaustive and ll_c.shape[1] > 1:
                from .abinitio import distinct_candidates  # noqa: F401
                Ab_ = A_c[ar, kb]
                Q_ = Ab_.transpose(-1, -2)[:, None, None] @ (A_c[:, :, None] @ ops_d[None, None])
                d_ = torch.rad2deg(torch.arccos(((Q_.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))).min(2).values
                gap[sel] = ll_c[ar, kb] - ll_c.masked_fill(d_ <= 2.0, -float("inf")).max(1).values
            if multi:
                od_ = torch.argsort(ll_c, 1, descending=True)
                ll_c, A_c, t_c = ll_c.gather(1, od_), A_c[ar[:, None], od_], t_c[ar[:, None], od_]
                kk_ = distinct_candidates_k(A_c, t_c, ops_d, topk, top_min_deg, top_min_shift)
                pad_ = torch.zeros_like(kk_, dtype=torch.bool)
                pad_[:, 1:] = kk_[:, 1:] == kk_[:, :1]
                out_A[sel], out_t[sel] = A_c[ar[:, None], kk_], t_c[ar[:, None], kk_]
                out_ll[sel] = ll_c.gather(1, kk_).masked_fill(pad_, -float("inf"))
            else:
                out_A[sel], out_ll[sel], out_t[sel] = A_c[ar, kb], ll_c[ar, kb], t_c[ar, kb]
            del Qf, C2f
            if stats is not None:
                gpu.synchronize(dev)
            else:
                gpu.finish_mps_batch(dev)
            tm["refine"] += time.perf_counter() - ts
        Pk = P2k = ft16 = None
    if stats is not None:
        stats.update({k: round(v, 3) for k, v in tm.items()}, H=H, F0=F0, gap=gap,
                     survivors=None if rows_sum is None else [round(x / max(1, rows_w), 2) for x in rows_sum],
                     levels=[(round(r, 2), round(h_, 3), round(g, 3), k, round(x, 3)) for (r, h_, g, k), x in zip(lv, lt)])
    return out_A, out_ll, cur_ll, out_t


def distinct_candidates_k(A, t, ops, k, min_deg, min_shift):
    """abinitio.distinct_candidates for any number of candidates (padded with the best when fewer than k exist)."""
    from .abinitio import distinct_candidates
    C = A.shape[1]
    if C < k:
        pad = k - C
        A = torch.cat([A, A[:, :1].expand(-1, pad, -1, -1)], 1)
        t = torch.cat([t, t[:, :1].expand(-1, pad, -1)], 1)
        kk = distinct_candidates(A, t, ops, k, min_deg, min_shift)
        return torch.where(kk >= C, torch.zeros_like(kk), kk)
    return distinct_candidates(A, t, ops, k, min_deg, min_shift)


def pose_scores(clf, idx, A, t, refs, half, res_a, sigma2=None, box=None, low_res_a=None, low_weight=1.0,
                low_split_a=10.0, particle_scales=None, dev=None):
    """The search's objective at given poses A (n, 3, 3), shifts t (n, 2): (ll (n,), power (n,)) over the band to
    res_a (low_res_a: only frequencies finer than it), power = <ctf^2 W, |P|^2> (twice the score a perfect fit gains)."""
    from .abinitio import _search_particle_scales
    dev = dev or clf.dev
    box_a, b = clf.box_a, box or clf.bmax
    n = len(idx)
    scales = _search_particle_scales(particle_scales, n, dev)
    W, kr = freq_weights(b, box_a, res_a, sigma2, low_weight, low_split_a, dev)
    if low_res_a:
        W = W * (kr > box_a / low_res_a)
    fy, fx = freqs(b, dev)
    ph = TWO_PI / box_a
    keep, flat = _band_keep(refs[0], kr, box_a / res_a)
    ll, pw = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    A, t = A.to(dev).float(), t.to(dev).float()
    for hs in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == hs).squeeze(1)
        for p0 in range(0, len(sel_h), 512):
            sel = sel_h[p0:p0 + 512]
            j = idx[sel.cpu()]
            x = _fetch(clf, j, dev, b, box_a / res_a)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
            e_t = torch.exp(-1j * ph * (fx[None, None, :] * t[sel, 0, None, None] + fy[None, :, None] * t[sel, 1, None, None]))
            Q = (x.conj() * e_t * ctf * W).flatten(1)[:, flat]
            C2 = (ctf * ctf * W).flatten(1)[:, flat]
            if scales is not None:
                Q, C2 = Q * scales[sel, None], C2 * scales[sel, None].square()
            P = refs[hs].project(A[sel], keep)
            p_ = (C2 * (P.real ** 2 + P.imag ** 2)).sum(1)
            ll[sel], pw[sel] = (Q * P).real.sum(1) - 0.5 * p_, p_
    return ll, pw


def polish(clf, idx, A, t, refs, half, res_a, steps=(0.5, 0.25, 0.125), sigma2=None, box=None, low_weight=1.0,
           low_split_a=10.0, particle_scales=None, dev=None):
    """Local polish of poses A (n, 3, 3), shifts t (n, 2) at res_a: per step h, the 27 rotations of step h x 3 x 3
    shifts of step res_a / 16 (halved with h) about the pose, the best taken. Returns (A, t, ll). (A common finish for
    comparing searches by score: a search polished to a coarser final step reads lower by the remaining climb.)"""
    from .abinitio import _search_particle_scales
    dev = dev or clf.dev
    box_a, b = clf.box_a, box or clf.bmax
    n = len(idx)
    scales = _search_particle_scales(particle_scales, n, dev)
    W, kr = freq_weights(b, box_a, res_a, sigma2, low_weight, low_split_a, dev)
    fy, fx = freqs(b, dev)
    ph = TWO_PI / box_a
    keep, flat = _band_keep(refs[0], kr, box_a / res_a)
    kxr = fx[None, :].expand_as(kr).reshape(-1)[flat]
    kyr = fy[:, None].expand_as(kr).reshape(-1)[flat]
    A, t = A.to(dev).float().clone(), t.to(dev).float().clone()
    ll = torch.full((n,), -float("inf"), device=dev)
    for hs in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == hs).squeeze(1)
        for p0 in range(0, len(sel_h), 256):
            sel = sel_h[p0:p0 + 256]
            m = len(sel)
            j = idx[sel.cpu()]
            x = _fetch(clf, j, dev, b, box_a / res_a)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
            t0 = t[sel]
            e_t = torch.exp(-1j * ph * (fx[None, None, :] * t0[:, 0, None, None] + fy[None, :, None] * t0[:, 1, None, None]))
            Qf = (x.conj() * e_t * ctf * W).flatten(1)
            C2f = (ctf * ctf * W).flatten(1)
            if scales is not None:
                Qf, C2f = Qf * scales[sel, None], C2f * scales[sel, None].square()
            A_c, t_c = A[sel][:, None], t0[:, None]
            g = res_a / 16
            for h in steps:
                v, A_n, t_n = _level(refs[hs], keep, flat, kxr, kyr, ph, Qf, C2f, A_c, t_c,
                                     torch.ones(m, 1, dtype=torch.bool, device=dev), t0, h, g, None, None)
                k = v.argmax(1)
                ar = torch.arange(m, device=dev)
                A_c, t_c, best = A_n[ar, k][:, None], t_n[ar, k][:, None], v[ar, k]
                g /= 2
            A[sel], t[sel], ll[sel] = A_c[:, 0], t_c[:, 0], best
    return A, t, ll


def beam_search_multi(clf, idx, A, t, refs, half, res_a, step_deg, sigma2=None, particle_scales=None, **kw):
    """beam_search with the particles shared among clf's GPUs (refs copied to each); results on clf.dev."""
    from .abinitio import _cat_to, _search_particle_scales, on_devices
    particle_scales = _search_particle_scales(particle_scales, len(idx), clf.dev)

    def work(lo, hi, d):
        def search(retry):
            return beam_search(clf, idx[lo:hi], A[lo:hi], t[lo:hi], [r.on(d) for r in refs], half[lo:hi], res_a,
                               step_deg, None if sigma2 is None else sigma2.to(d), dev=d, _mps_retry=retry,
                               particle_scales=None if particle_scales is None else particle_scales[lo:hi], **kw)

        if not gpu.is_mps(d):
            return search(False)
        # Like global_search, restart the whole share once, including its screen diagnostics.
        candidates = (kw.get("stats") or {}).get("screen_cands")
        start = len(candidates) if candidates is not None else 0
        try:
            return search(False)
        except RuntimeError as e:
            if not gpu.is_mps_watchdog(e, d):
                raise
        if candidates is not None:
            del candidates[start:]
        kw.get("log", print)("[3d] macOS stopped the GPU during beam search, retrying with smaller batches")
        return search(True)
    return _cat_to(on_devices(clf, len(idx), work), clf.dev)


def shift_screen(clf, idx, t, refs, half, res_a: float = 25.0, step_deg: float = 12.0, radius_a: float = 30.0,
                 step_a: float = 7.5, sigma2=None, box=None, dev=None, particle_scales=None, ops=None, tilt_limit=0.0):
    """Where else in the box a particle may be centred: every orientation of global_grid(step_deg) x a square grid of
    shifts (step step_a, within radius_a of the stored shift t (n, 2)) scored at the band to res_a against the half-set
    references - a few hundred frequencies, GEMMs as beam_search's screen. Per particle: the best score with the
    shift within 1.4 steps of t (near (n,)), and the best elsewhere (far (n,)) with its shift (t_far (n, 2), absolute,
    the peak refined by a parabola through its grid neighbours along x and y). The candidates of a wide translation
    range for beam_search, which itself searches shifts only within a few A of the shift it is given."""
    from .abinitio import _search_particle_scales, global_grid, _tf32
    dev = dev or clf.dev
    box_a, b = clf.box_a, box or clf.bmax
    n = len(idx)
    scales = _search_particle_scales(particle_scales, n, dev)
    ph = TWO_PI / box_a
    W, kr = freq_weights(b, box_a, res_a, sigma2, 1.0, 10.0, dev)
    Wf = W.reshape(-1)
    fy, fx = freqs(b, dev)
    v0 = refs[0]
    Ah = global_grid(step_deg, ops, tilt_limit, dev, refine=True)
    H = len(Ah)
    keep0, flat0 = _band_keep(v0, kr, box_a / res_a)
    F0 = len(flat0)
    fx0 = fx[None, :].expand_as(kr).reshape(-1)[flat0]
    fy0 = fy[:, None].expand_as(kr).reshape(-1)[flat0]
    r = max(1, int(round(radius_a / step_a)))
    g1 = torch.arange(-r, r + 1, device=dev).float() * step_a
    G = len(g1)
    sy, sx = torch.meshgrid(g1, g1, indexing="ij")
    sh = torch.stack([sx.reshape(-1), sy.reshape(-1)], 1)                               # (S, 2): index gy G + gx
    rad = sh.norm(dim=1)
    ok = rad <= radius_a + 1e-3
    isnear = rad < 1.4 * step_a
    S = len(sh)
    Es = _shift_phase(sh, fx0, fy0, ph)
    free = _free(dev)
    per = S * (H * 4 + F0 * 24) + b * (b // 2 + 1) * 48
    npc = gpu.limit_batch(dev, int(max(8, min(n, 0.25 * free / per))), per)
    near = torch.full((n,), -float("inf"), device=dev)
    far = torch.full((n,), -float("inf"), device=dev)
    t_far = torch.zeros((n, 2), device=dev)
    t = t.to(dev).float()
    neg = -float("inf")
    for hs in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == hs).squeeze(1)
        if not len(sel_h):
            continue
        P = refs[hs].project(Ah, keep0)
        Pk, P2k = torch.cat([P.real.T, P.imag.T]), (P.real ** 2 + P.imag ** 2).T
        del P
        for p0 in range(0, len(sel_h), npc):
            sel = sel_h[p0:p0 + npc]
            m = len(sel)
            j = idx[sel.cpu()]
            x = _fetch(clf, j, dev, b, box_a / res_a)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
            t0 = t[sel]
            e_t = torch.exp(-1j * ph * (fx[None, None, :] * t0[:, 0, None, None] + fy[None, :, None] * t0[:, 1, None, None]))
            Qb = (x.conj() * e_t * ctf).flatten(1)
            C2b = (ctf * ctf).flatten(1)
            del x, e_t
            if scales is not None:
                a = scales[sel, None]
                Qb, C2b = Qb * a, C2b * a.square()
            X0, C20 = (Qb * Wf)[:, flat0], (C2b * Wf)[:, flat0]
            del Qb, C2b
            Xs = (X0[None] * Es[:, None]).reshape(S * m, F0)
            Xc = torch.cat([Xs.real, -Xs.imag], 1)
            del Xs
            with _tf32(True):
                ll = torch.mm(Xc, Pk).view(S, m, H)
            ll -= torch.mm(C20, P2k).mul_(0.5)
            sm = ll.max(2).values.T.contiguous()                                         # (m, S)
            del ll, Xc
            sm = sm.masked_fill(~ok[None], neg)
            near[sel] = sm.masked_fill(~isnear[None], neg).max(1).values
            fv, fi = sm.masked_fill(isnear[None], neg).max(1)
            far[sel] = fv
            g = sm.view(m, G, G)
            gy, gx = fi // G, fi % G
            ar = torch.arange(m, device=dev)
            off = torch.zeros((m, 2), device=dev)
            for ax in (0, 1):
                lo_ = g[ar, gy, (gx - 1).clamp_min(0)] if ax == 0 else g[ar, (gy - 1).clamp_min(0), gx]
                hi_ = g[ar, gy, (gx + 1).clamp_max(G - 1)] if ax == 0 else g[ar, (gy + 1).clamp_max(G - 1), gx]
                c_ = gx if ax == 0 else gy
                curv = lo_ - 2 * fv + hi_
                o_ = 0.5 * (lo_ - hi_) / curv.clamp(max=-1e-9)
                good = (c_ > 0) & (c_ < G - 1) & torch.isfinite(lo_) & torch.isfinite(hi_) & (curv < 0)
                off[:, ax] = torch.where(good, o_.clamp(-0.5, 0.5), torch.zeros_like(o_)) * step_a
            t_far[sel] = t0 + sh[fi] + off
        del Pk, P2k
    return near, far, t_far


def basin_candidates(clf, idx, A, t, refs, half, res_a, step_deg, sigma2=None, particle_scales=None, k: int = 8,
                     min_deg: float = 5.0, min_shift: float = 4.0, shift_radius_a: float = 30.0,
                     shift_step_a: float = 7.5, shift_res_a: float = 25.0, shift_step_deg: float = 12.0,
                     far_frac: float = 0.3, far_margin: float = 2.0, ops=None, ori_prior=None, tilt_limit=0.0,
                     box=None, log=print, opts: BeamOptions | None = None, stats: dict | None = None):
    """The distinct poses a particle may have, over all orientations and a wide range of shifts (annealed multi-basin
    marginalisation, abinitio.refine_particles anneal): beam_search's best k distinct polished survivors about the
    stored shift, the same about another centre for the particles whose shift_screen finds one (shift_radius_a > 0: the
    best score further than 1.4 shift_step_a from the stored shift, taken when it is within far_margin of the best
    near it, for at most the share far_frac of the particles, best first), and the current pose with its own score.
    Returns (A (n, k, 3, 3), t (n, k, 2), ll (n, k) best first, -inf where fewer distinct poses exist, cur (n, k) bool:
    the candidate that is the current pose or took its place - within min_deg and min_shift of it); scores are the
    search's objective at res_a, comparable between the candidates of a particle. Each half set against its own
    reference."""
    from .abinitio import on_devices, _cat_to, _search_particle_scales, symmetry_ops
    dev = clf.dev
    n = len(idx)
    o = opts or BeamOptions()
    st = stats if stats is not None else {}
    ts = time.perf_counter()
    kw = dict(box=box, log=log, ops=ops, ori_prior=ori_prior, tilt_limit=tilt_limit, opts=o, topk=k,
              top_min_deg=min_deg, top_min_shift=min_shift)
    Ac, llc, cur, tc = beam_search_multi(clf, idx, A, t, refs, half, res_a, step_deg, sigma2,
                                         particle_scales=particle_scales, **kw)
    st["search_s"] = round(time.perf_counter() - ts, 1)
    parts_A, parts_t, parts_ll = [Ac, A.to(dev).float()[:, None]], [tc, t.to(dev).float()[:, None]], [llc, cur[:, None]]
    st["far"] = 0
    if shift_radius_a > 0 and far_frac > 0:
        ts = time.perf_counter()
        ps = _search_particle_scales(particle_scales, n, dev)

        def work(lo, hi, d):
            return shift_screen(clf, idx[lo:hi], t[lo:hi], [r.on(d) for r in refs], half[lo:hi], shift_res_a,
                                shift_step_deg, shift_radius_a, shift_step_a, None if sigma2 is None else sigma2.to(d),
                                box=box, dev=d, particle_scales=None if ps is None else ps[lo:hi], ops=ops,
                                tilt_limit=tilt_limit)
        near, far, t_far = _cat_to(on_devices(clf, n, work), dev)
        gain = far - near
        take = gain >= -float(far_margin)
        cap = int(far_frac * n)
        if int(take.sum()) > cap:
            thr = torch.topk(gain, max(1, cap)).values[-1]
            take = gain >= thr
        w = torch.nonzero(take).squeeze(1)
        st.update(screen_s=round(time.perf_counter() - ts, 1), far=len(w), far_gain_median=float(gain.median()))
        if st.get("keep_far"):                 # (diagnostics) every particle's second centre and whether it was searched
            st["_far"] = (t_far.cpu(), take.cpu(), gain.cpu())
        if len(w):
            ts = time.perf_counter()
            wc = w.cpu()
            Af, llf, _, tf_ = beam_search_multi(clf, idx[wc], A[wc] if A.device.type == "cpu" else A[w], t_far[w],
                                                refs, half[wc] if half.device.type == "cpu" else half[w], res_a,
                                                step_deg, sigma2,
                                                particle_scales=None if ps is None else ps[w], **kw)
            Afa = Ac[:, :1].expand(-1, k, -1, -1).clone()
            tfa = tc[:, :1].expand(-1, k, -1).clone()
            lfa = torch.full((n, k), -float("inf"), device=dev)
            Afa[w], tfa[w], lfa[w] = Af, tf_, llf
            parts_A.append(Afa), parts_t.append(tfa), parts_ll.append(lfa)
            st["far_search_s"] = round(time.perf_counter() - ts, 1)
    return merge_candidates(torch.cat(parts_A, 1), torch.cat(parts_t, 1), torch.cat(parts_ll, 1), A.to(dev).float(),
                            t.to(dev).float(), ops, k, min_deg, min_shift)


def merge_candidates(A_all, t_all, ll_all, A0, t0, ops, k: int, min_deg: float, min_shift: float):
    """The best k distinct of each particle's scored poses (A_all (n, C, 3, 3), t_all (n, C, 2), ll_all (n, C)), best
    first, and which of them stands for the particle's pose A0 (n, 3, 3), t0 (n, 2): (A (n, k, 3, 3), t (n, k, 2),
    ll (n, k; -inf: fewer distinct poses), cur (n, k) bool)."""
    from .abinitio import symmetry_ops
    dev = A_all.device
    n = len(A_all)
    od = torch.argsort(ll_all, 1, descending=True)
    ar = torch.arange(n, device=dev)[:, None]
    A_all, t_all, ll_all = A_all[ar, od], t_all[ar, od], ll_all.gather(1, od)
    ops_d = (ops if ops is not None else symmetry_ops("C1")).to(dev).float()
    kk = distinct_candidates_k(A_all, t_all, ops_d, k, min_deg, min_shift)
    pad = torch.zeros_like(kk, dtype=torch.bool)
    pad[:, 1:] = kk[:, 1:] == kk[:, :1]
    A_k, t_k = A_all[ar, kk], t_all[ar, kk]
    ll_k = ll_all.gather(1, kk).masked_fill(pad, -float("inf"))
    tr = torch.full((n, k), -3.0, device=dev)
    for S_ in ops_d:
        tr = torch.maximum(tr, torch.einsum("nxy,nkxy->nk", A0, A_k @ S_))
    is_cur = (tr >= 1 + 2 * math.cos(math.radians(min_deg))) & ((t_k - t0[:, None]).norm(dim=-1) <= min_shift) \
        & torch.isfinite(ll_k)
    first = is_cur.float().cumsum(1)
    is_cur &= first == 1                                   # (one candidate at most: the best of those near it)
    return A_k, t_k, ll_k, is_cur


def rescore_candidates(clf, idx, A_k, t_k, valid, refs, half, res_a, step_deg: float = 1.0, sigma2=None, box=None,
                       dev=None, particle_scales=None, ori_prior=None):
    """Candidate poses kept from an earlier search (A_k (n, K, 3, 3), t_k (n, K, 2), valid (n, K)) scored again against
    the present references at res_a, each moved to the best of its 27 neighbouring rotations (step_deg) x 3 x 3 shifts
    (res_a / 8): (A (n, K, 3, 3), t (n, K, 2), ll (n, K); -inf where not valid), in beam_search's objective. A
    fraction of a search's cost (K x 27 rotations at the band, no screen and no coarser levels). step_deg 0: the poses
    scored where they are (one projection each)."""
    from .abinitio import _search_particle_scales
    dev = dev or clf.dev
    box_a, b = clf.box_a, box or clf.bmax
    n, K = A_k.shape[:2]
    scales = _search_particle_scales(particle_scales, n, dev)
    W, kr = freq_weights(b, box_a, res_a, sigma2, 1.0, 10.0, dev)
    fy, fx = freqs(b, dev)
    ph = TWO_PI / box_a
    keep, flat = _band_keep(refs[0], kr, box_a / res_a)
    kxr = fx[None, :].expand_as(kr).reshape(-1)[flat]
    kyr = fy[:, None].expand_as(kr).reshape(-1)[flat]
    A_o, t_o = A_k.to(dev).float().clone(), t_k.to(dev).float().clone()
    valid = valid.to(dev)
    ll = torch.full((n, K), -float("inf"), device=dev)
    F_ = len(flat)
    if step_deg <= 0:       # one projection per candidate, not its 27 neighbours: larger batches of particles
        per = b * (b // 2 + 1) * 48 + K * F_ * 16 * 4
        npc = int(max(8, min(2048, 0.2 * _free(dev) / per)))
    else:
        per = b * (b // 2 + 1) * 48 + K * 27 * (F_ * 16 + 9 * 8)
        npc = int(max(8, min(512, 0.2 * _free(dev) / per)))
    npc = gpu.limit_batch(dev, npc, per)
    for hs in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == hs).squeeze(1)
        vol = refs[hs]
        for p0 in range(0, len(sel_h), npc):
            sel = sel_h[p0:p0 + npc]
            m = len(sel)
            j = idx[sel.cpu()]
            x = _fetch(clf, j, dev, b, box_a / res_a)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
            t0 = t_o[sel, 0]
            e_t = torch.exp(-1j * ph * (fx[None, None, :] * t0[:, 0, None, None] + fy[None, :, None] * t0[:, 1, None, None]))
            Qf = (x.conj() * e_t * ctf * W).flatten(1)
            C2f = (ctf * ctf * W).flatten(1)
            del x, e_t
            if scales is not None:
                Qf, C2f = Qf * scales[sel, None], C2f * scales[sel, None].square()
            if step_deg <= 0:                                  # the poses as they are: one projection each
                pi, ci = torch.nonzero(valid[sel]).unbind(1)
                Ap, tp = A_o[sel][pi, ci], t_o[sel][pi, ci]
                # rows per pass from the free memory (projections, the shifted image rows and their products: ~6 complex
                # arrays of rows x F), at least 2048: fewer, larger kernel launches
                nrow = int(max(2048, min(32768, 0.2 * _free(dev) / (F_ * 8 * 6))))
                nrow = gpu.limit_batch(dev, nrow, F_ * 8 * 6)
                for c0 in range(0, len(pi), nrow):
                    c1 = slice(c0, c0 + nrow)
                    q = Qf[:, flat][pi[c1]] * _shift_phase(tp[c1] - t0[pi[c1]], kxr, kyr, ph)
                    P = vol.project(Ap[c1], keep)
                    v_ = (q * P).real.sum(1) - 0.5 * (C2f[:, flat][pi[c1]] * (P.real ** 2 + P.imag ** 2)).sum(1)
                    if ori_prior is not None:
                        v_ = v_ + ori_prior(Ap[c1])
                    ll[sel[pi[c1]], ci[c1]] = v_
                continue
            v, A_n, t_n = _level(vol, keep, flat, kxr, kyr, ph, Qf, C2f, A_o[sel], t_o[sel], valid[sel], t0, step_deg,
                                 res_a / 8, ori_prior, None)
            J = v.shape[1] // K
            v, bj = v.view(m, K, J).max(2)
            bj = bj + torch.arange(K, device=dev)[None] * J
            ar = torch.arange(m, device=dev)[:, None]
            A_o[sel], t_o[sel], ll[sel] = A_n[ar, bj], t_n[ar, bj], v
    return A_o, t_o, ll


def rescore_candidates_multi(clf, idx, A_k, t_k, valid, refs, half, res_a, step_deg=1.0, sigma2=None,
                             particle_scales=None, **kw):
    """rescore_candidates with the particles shared among clf's GPUs; results on clf.dev."""
    from .abinitio import _cat_to, _search_particle_scales, on_devices
    particle_scales = _search_particle_scales(particle_scales, len(idx), clf.dev)

    def work(lo, hi, d):
        return rescore_candidates(clf, idx[lo:hi], A_k[lo:hi], t_k[lo:hi], valid[lo:hi], [r.on(d) for r in refs],
                                  half[lo:hi], res_a, step_deg, None if sigma2 is None else sigma2.to(d), dev=d,
                                  particle_scales=None if particle_scales is None else particle_scales[lo:hi], **kw)
    return _cat_to(on_devices(clf, len(idx), work), clf.dev)
