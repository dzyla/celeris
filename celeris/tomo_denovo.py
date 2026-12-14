# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Several short de novo starts of a subtomogram refinement, the first map chosen by a gold-standard score.

A TomoRefine3D from picks without poses (start: the reconstruction at the picks' poses, global_iters > 0) begins
from a featureless map: which lattice register and in-plane phase the first iterations settle on is decided by
noise. On the RELION 5 HIV-1 tutorial data (sphere picks on a hexagonal Gag lattice, C6) one such start in two left
most particles off the six-fold or turned by about 30 deg in-plane; the later local refinements cannot leave that
(the chain ended at 5.6 instead of 3.6 Å).

select_start: `starts` short runs (the global iterations and START_LOCAL_ITERS local ones) on one random subset of
`particles` particles (at most n / starts, so the starts together see the particles once), the first from the picks'
own angles (template picks keep what their in-plane angles know),
each other one from its own random in-plane angles (the particles' frames turned about the map's z axis, as a
different pick seed would); each is scored by its half maps' FSC above the resolution where the halves share
their references (join_halves_a: the halves are independent there, so a register only one half settles on, or a
mixture of registers, scores low) down to 2.2 pixels. The best start's half maps are the next run's references
(TomoRefine3D: every particle from its picks, MAIN_GLOBAL_ITERS global iterations against them)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import abinitio as ab

START_LOCAL_ITERS = 3       # local iterations of each start after its global ones (its score is read after them)
MAIN_GLOBAL_ITERS = 1       # global iterations of the run on all particles from the chosen start's maps (2 in the
                            # first held-out test: 1.61 x the de novo time of one start, over the 1.6 x budget)
SUBSET_SHARE = 1.0          # the starts together see at most this many times the particles (each start
                            # min(particles, SUBSET_SHARE x n / starts)): with fewer particles than `particles` every
                            # start was a full run (EMPIAR-10499, 3,866 particles: 4.0-4.5 x the time)
SCORE_FINEST_PX = 2.2       # the score's band ends at this many pixels of the stacks (refine's alignment floor)
MIN_START_PARTICLES = 100   # fewer particles per start (and per half set at least a quarter of it): no starts, one
                            # run as with denovo_starts 1 (a few particles give no half-map FSC to choose by)


def subset_rows(S, n_sub: int, seed: int) -> np.ndarray:
    """n_sub particle rows of S drawn at random (seeded), each half set its share (at least one particle of each
    half set that has any), n_sub in all; sorted. All when n_sub >= S.n."""
    if n_sub >= S.n:
        return np.arange(S.n)
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x5DE])
    half = S.half.cpu().numpy() if isinstance(S.half, torch.Tensor) else np.asarray(S.half)
    r0, r1 = np.flatnonzero(half == 0), np.flatnonzero(half == 1)
    k0 = int(round(n_sub * len(r0) / S.n))
    k0 = min(len(r0), max(k0, 1 if len(r0) else 0, n_sub - len(r1)))
    k1 = min(len(r1), n_sub - k0)
    if len(r1) and k1 < 1:                         # (a one-particle subset: one of each half set when there are two)
        k0, k1 = max(0, k0 - 1), 1
    return np.sort(np.concatenate([rng.choice(r0, k0, replace=False), rng.choice(r1, k1, replace=False)]))


def spin_frames(Mp: torch.Tensor, seed: int, start: int) -> torch.Tensor:
    """Mp with each particle's map frame turned about its z axis by a random angle (seeded per start)."""
    from .abinitio import rotz
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(start), 0x5DE])
    a = torch.as_tensor(rng.uniform(0.0, 360.0, len(Mp)), dtype=torch.float32)
    return Mp @ rotz(a).to(Mp.dtype)


def score_band(box_a: float, apix: float, lo_a: float) -> tuple[int, int]:
    """Shells (first, last) of the start score: from the first shell finer than lo_a to SCORE_FINEST_PX pixels."""
    k0 = int(math.floor(box_a / lo_a)) + 1
    k1 = int(math.floor(box_a / (SCORE_FINEST_PX * apix)))
    return k0, k1                                  # (k1 < k0: no shell, every start scores -inf)


def start_score(fsc, box_a: float, apix: float, lo_a: float, kmax: float | None = None) -> float:
    """Mean FSC of a start's half maps over score_band (the halves independent there), ending at the last shell the
    reconstruction measured (kmax: refine's kmax_final; past it the FSC is set to 0); -inf when that leaves no shell
    (never chosen over a start that has one)."""
    f = torch.as_tensor(fsc).float().cpu()
    k0, k1 = score_band(box_a, apix, lo_a)
    k1 = min(k1, len(f) - 1, int(kmax) if kmax is not None else len(f) - 1)
    v = float(f[k0:k1 + 1].mean()) if k1 >= k0 else float("nan")
    return v if math.isfinite(v) else -math.inf


def select_start(S, run, starts: int, particles: int, seed: int, join_halves_a: float, res_start_a: float,
                 global_iters: int, log=print, save=None) -> tuple[list, float, dict]:
    """The best of `starts` short de novo runs on a subset of S. run(S_sub, n_iter=, global_iters=) -> refine()'s
    output (the job's settings otherwise). save(start number, half maps, pixel size): each start's half maps kept
    (diagnostics). Returns ([half 1, half 2] real maps on the last working box, the chosen start's resolution (Å),
    record for the summary); (None, None, record) when no start can be scored (too few particles, or no shell in the
    band): the caller then runs one start as before."""
    t0 = time.perf_counter()
    rows = subset_rows(S, max(1, min(int(particles), int(SUBSET_SHARE * S.n / max(1, int(starts))))), seed)
    hs = S.half.cpu().numpy()[rows] if isinstance(S.half, torch.Tensor) else np.asarray(S.half)[rows]
    lo_a = float(join_halves_a) if join_halves_a and join_halves_a > 0 else float(res_start_a)
    k0, k1 = score_band(S.box_a, S.apix, lo_a)
    if k1 < k0:
        log("[tomo de novo] no shell between the join resolution and 2.2 pixels to score starts by: one start, as with "
            "denovo_starts 1")
        return None, None, dict(starts=int(starts), of=int(S.n), skipped="no shell to score")
    if len(rows) < MIN_START_PARTICLES or min((hs == 0).sum(), (hs == 1).sum()) < MIN_START_PARTICLES // 4:
        log(f"[tomo de novo] {len(rows):,} particles per start ({S.n:,} in all) are too few for {starts} starts: one "
            "start, as with denovo_starts 1")
        return None, None, dict(starts=int(starts), particles=int(len(rows)), of=int(S.n), skipped="too few particles")
    sub = S.subset(rows)
    Mp0, off0 = sub.Mp.clone(), sub.off.clone()
    n_it = int(global_iters) + START_LOCAL_ITERS
    log(f"[tomo de novo] {starts} starts on {sub.n:,} of {S.n:,} particles ({n_it} iterations each, "
        f"{global_iters} global), scored by the half maps' FSC {S.box_a / k0:.1f} - {S.box_a / k1:.1f} Å")
    rec = dict(starts=int(starts), particles=int(sub.n), of=int(S.n), seed=int(seed), iterations=n_it,
               band_a=[round(S.box_a / k0, 1), round(S.box_a / k1, 1)], runs=[])
    best = None
    for j in range(int(starts)):
        t1 = time.perf_counter()
        sub.Mp, sub.off = (Mp0.clone() if j == 0 else spin_frames(Mp0, seed, j)), off0.clone()
        sub.ishift = torch.zeros_like(sub.ishift)

        def quiet(m, j=j):
            if "resolution" in m or "warning" in m:
                log(f"[tomo de novo] start {j + 1}: {m.replace('[tomo 3d] ', '')}")
        out = run(sub, n_iter=n_it, global_iters=int(global_iters), log=quiet)
        sc = start_score(out["fsc"], S.box_a, S.apix, lo_a, out.get("kmax_final"))   # (shell k = box_a / k Å)
        # the start's alignment resolution (refine's own rule for the next alignment, not the reported one)
        res_al = float(out.get("res_align") or ab.resolution_from_fsc(out["fsc"], S.box_a, rule="first_below"))
        r = dict(start=j + 1, score=round(sc, 4) if math.isfinite(sc) else None, resolution_a=round(float(out["res"]), 2),
                 seconds=round(time.perf_counter() - t1, 1))
        rec["runs"].append(r)
        log(f"[tomo de novo] start {j + 1}/{starts}: score {sc:.4f}, {out['res']:.2f} Å ({r['seconds']:.0f} s)")
        if save is not None:
            try:
                save(j + 1, out["halves"], S.box_a / int(out["b"]))
            except Exception as e:                    # noqa: BLE001 - diagnostics only
                log(f"[tomo de novo] start {j + 1}: maps not kept ({e})")
        if best is None or sc > best[0]:
            best = (sc, j, [h.detach().clone() for h in out["halves"]], res_al)
        del out
    sc, j, halves, res = best
    if not math.isfinite(sc):
        log("[tomo de novo] no start could be scored (no shell of the score's band measured): one start, as with "
            "denovo_starts 1")
        rec.update(skipped="no start scored", seconds=round(time.perf_counter() - t0, 1))
        return None, None, rec
    rec.update(chosen=j + 1, res_start_main_a=round(res, 2), seconds=round(time.perf_counter() - t0, 1))
    log(f"[tomo de novo] start {j + 1} chosen (score {sc:.4f}, {res:.2f} Å); {time.perf_counter() - t0:.0f} s for the "
        "starts")
    del sub
    return halves, res, rec
