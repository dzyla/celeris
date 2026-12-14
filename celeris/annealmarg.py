# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Annealed multi-basin marginalisation: the weights of a particle's distinct candidate poses and their temperature.

refine_particles(anneal=...) gives every particle, in its early iterations, the distinct poses a global search finds
(fastsearch.basin_candidates) and inserts it at each of them with the weight

    w_k = exp(2 (l_k - l_max) / T) / sum_j exp(2 (l_j - l_max) / T),

l the 3D score (half the log-likelihood, abinitio.posterior_scale), T the temperature of the iteration: T = 2 is the
weight the local marginalisation uses (marginalize), T = 1 the posterior of the full likelihood, T > 2 flatter - poses
whose scores differ by a few units share the particle. The schedule falls geometrically from t_start at the first
annealed iteration to t_end at the last (deterministic annealing: Rose 1998). Weights under `prune` are left out and
the rest renormalised, so a particle is inserted at a bounded number of poses.
"""
from __future__ import annotations

import torch

DEFAULTS = dict(
    iters=3,            # annealed iterations (the first `iters` iterations unless `at` lists them, 1-based)
    at=None,
    k=6,                # distinct candidate poses kept per particle (our C2 set, 4-3 A / time: 8 with 30 %
                        # second centres and prune 0.01 0.328 / 1.38x, 6 / 15 % / 0.02 0.322 / 1.18x, 4 / 15 % /
                        # 0.03 0.3145 / 1.16x)
    t_start=4.0,        # temperature of the first annealed iteration (T = 2: the local marginalisation's)
    t_end=4.0,          # ... of the last, and of the kept iterations (hold)
    min_deg=5.0,        # two candidates are distinct when further apart than this (any symmetry copy) ...
    min_shift=4.0,      # ... or than this (A)
    prune=0.01,         # weights below this are left out
    adopt=0.0,          # the particle's pose (the centre of its local search) becomes the best candidate when that
                        # scores more than this above the current pose's candidate
    shift_radius_a=30.0,  # translation range of the candidates (0: only near the stored shift)
    shift_step_a=7.5,
    shift_res_a=25.0,
    shift_step_deg=12.0,
    far_frac=0.15,      # at most this share of the particles is searched about a second centre
    far_margin=2.0,
    final_step_deg=1.0,  # the candidates are polished down to this angular step (the local search refines the pose)
    from_res_a=6.0,     # (without `at`) the annealed iterations begin with the first one whose alignment resolution is
                        # finer than this (never, if none is): candidates of a coarse band are many
                        # and nearly equal, and sharing a particle among them only blurs a start that is already fine
    hold=True,          # after the annealed iterations every later iteration scores the kept candidates (and the
                        # current pose) again at t_end, where they are, and the particle stays inserted at each with
                        # its weight - into the final reconstruction too (multi-pose marginalisation to the end)
    hold_prune=0.02,    # (hold) weights below this are left out in the kept iterations (0: prune)
    insert_others=True,  # False: the particle is inserted only at its pose, with that pose's weight (the other
                        # candidates only take weight away: a particle counts by how decided its pose is)
    min_decided=0.165,  # the option turns itself off when, at its first search, the poses are not decided well enough:
                        # decided() of the median particle's largest weight at T = 2 is below this
                        # (scripts/anneal_truth_eval.py, 8 candidates, largest weight / decided: sets that gained
                        # 0.28 - 0.67 / 0.18 - 0.62; sets at 17 - 19 A with a tenth of the poses right, which did
                        # not, 0.22 - 0.25 / 0.11 - 0.15; our C2 set 0.72, HCN1 0.84 - 0.94, CB1 0.64 - 0.87,
                        # beta-galactosidase 1.0)
    min_shared=0.05,    # ... and when they are decided already: before the first search the candidates of a random
                        # sample of `probe` particles are searched, and where the candidates other than the best
                        # hold less than this share of a particle's weight on average (at the search's temperature)
                        # the option is off for the run - there is nothing to share and the search would cost a
                        # millisecond per particle for the map of the run without it (sets with ~1.1 poses per
                        # particle: 1.9 times the time, the same resolution). Our C2 set 0.47
    max_decided=1.0,    # ... and when the median particle's best candidate is decided at least this much (decided()
                        # at T = 2) in that sample, or at the first search of a set too small for one: its poses
                        # are clear (1: never). A Refine3D start from a map alone (jobs.MAP_START_ANNEAL) sets it:
                        # there the option is a recovery for starts whose poses are not decided, off elsewhere
    extend_to=0,        # > n_iter: when the first annealed search keeps the option on, the refinement runs this many
                        # iterations, and annealed iterations that reached the one before the last go on to the new one
                        # before the last (a Refine3D start from a map alone at its default n_iter: jobs.MAP_START_N_ITER)
    auto=False,         # set by a job that turns the option on by itself: a run it does not support turns it off
                        # without a line
    probe=4000,         # particles of that sample (sets under four times as many are searched at once)
    searches=0,         # annealed iterations that search (the first this many); the later ones score the kept
                        # candidates and the current pose again against the new references (0: every one searches)
    res_a=0.0,          # band of the candidate search (A); 0: the iteration's alignment resolution
    min_res_a=0.0,      # ... never finer than this
    peak_weight=0.0,    # > 0: after the last annealed iteration a particle counts (its largest weight at t_end) **
                        # peak_weight in the reconstructions (an undecided particle counts less)
    ambiguous=0.0,      # > 0: from the second annealed iteration only the particles whose largest weight in the last
                        # one was below this are searched again (the others keep one pose)
    single_above=0.0,   # > 0: a particle whose largest weight at a search is at least this keeps its best candidate
                        # alone (weight 1; no other insertion, nothing scored again in the kept iterations). Off: the
                        # gain is not in the undecided particles alone - the C2 set with 0.5 (45 % of the particles
                        # at one pose, 84 % of those far from an independent refinement's poses among the rest) read
                        # 0.312 at 4-3 A against 0.321, for 6 % of the time
    rescue=False,       # True: the refinement's rescues (rescue_iters, late rescues) run in the iterations that
                        # search or keep candidates too. Left out, since the search has covered every orientation
                        # and the shift range and a rescue puts the local search's step back to 1.5 deg (the C2 set
                        # 0.8576 / 0.8008 / 0.3224 with them, 0.8567 / 0.7993 / 0.3210 without, 31 s of 816 less)
    rescore_every=1,    # (hold) the kept candidates are scored again in every this-many-th kept iteration (the
                        # first one always); in the others they keep their weights. 1: with the weights of the
                        # first kept iteration to the end the C2 set read 0.853 / 0.789 / 0.315 (0.857 / 0.799 / 0.322)
    search=dict(level_children=(27, 27, 7), topk_factor=1.5),
                        # fastsearch.BoundedOptions fields of the candidate search, with final_step_deg above (None:
                        # that search's defaults). The last level scores 7 poses about each survivor (the pose and
                        # its 6 neighbours along the axes) instead of 27 and the levels carry 1.5 x k survivors
                        # instead of 2 x: 0.73 of the search's time, the candidates hold 0.979 of the weight of the
                        # default search's (C2 set, 20,000 particles at 3.5 A), 0.320 / 0.3195 at 4-3 A either way
    still_stop=False,   # with kept candidates, a second pass at the finest step whose median pose change is under
                        # half a step ends the hard refinement (the share of particles off the grid centre, the usual
                        # rule, stays at 15 - 30 % for several passes when every particle is inserted at several
                        # poses). Off: the C2 set ended three iterations earlier, 0.855 / 0.792 / 0.315
    soft_confirm=True,  # (with the refinement's one soft final iteration) from the second pass at the finest step
                        # each local search also keeps the soft support; the pass that shows the poses converged is
                        # then the soft iteration, and the last reconstruction follows it (one iteration fewer; the
                        # C2 set 0.8566 / 0.7986 / 0.3220 -> 0.8559 / 0.7970 / 0.3201, 711 -> 675 s)
    alt_cache=True,     # the other candidates' insertions are kept between the reconstructions (their poses do not
                        # move after the search): each back-projection inserts only the rows whose weight changed by
                        # more than alt_tol, with the difference (alt_delta), into accumulators of their own that are
                        # added to the half maps' - the same sums to within alt_tol per row (the C2 set: 59 % of the
                        # rows inserted again in the second kept iteration, 11 % in the last; 785 -> 711 s, 0.3210 ->
                        # 0.3220 at 4-3 A). False: every row inserted at every reconstruction
    alt_tol=0.02,       # (alt_cache) a kept row's weight is left as inserted while it is within this of the new one
)


POLICY = 2              # the option as DEFAULTS above make it (the cost lowered - probe / min_shared, no
                        # rescues beside the search, the cheaper search, soft_confirm, alt_cache)
# 1: the option as first made: rescues beside the search, the search's own levels, every
# candidate inserted at each reconstruction, no sample probe, no soft confirmation. A Refine3D stored before the policy
# was (settings version 2) gets the policy of the code its runs recorded (jobs.anneal_policy_of_runs: commits holding
# POLICY_COMMIT 2, earlier ones 1); when that is not known the job asks for an explicit choice.
POLICY_COMMIT = "f50028dde931de62eb6de556fc3697845e9df478"   # the commit that made policy 2
POLICIES = {1: dict(min_shared=0.0, rescue=True, search=None, soft_confirm=False, alt_cache=False, still_stop=False,
                    rescore_every=1, single_above=0.0),
            2: {}}


UNKNOWN_POLICY = ("anneal_policy: this Refine3D was made before the annealing policy was stored, and the code its runs "
                  "recorded does not tell which policy it ran with (no run recorded, local changes, a commit this "
                  "checkout does not hold, or runs on both sides): set anneal_policy 1 (the option as first made) "
                  "or 2 (the current one)")


def policy(n) -> dict:
    """The settings over DEFAULTS that annealing policy n (POLICIES) stands for."""
    n = int(n)
    if n not in POLICIES:
        raise ValueError(UNKNOWN_POLICY if n == 0 else f"anneal_policy {n}: it must be one of {sorted(POLICIES)}")
    return dict(POLICIES[n])


def settings(anneal) -> dict | None:
    """refine_particles' anneal_basins argument (None / False / 0: off; True; an int: annealed iterations; a dict over
    DEFAULTS) as a full dict with `n` (annealed iterations), `temps` (their temperatures, a list of n) and `at` (the
    1-based iterations when given, else None: the first n iterations whose alignment is finer than from_res_a); None
    when off."""
    if not anneal:
        return None
    a = dict(DEFAULTS)
    if isinstance(anneal, dict):
        unknown = set(anneal) - set(a) - {"temps"}
        if unknown:
            raise ValueError(f"anneal: unknown settings {sorted(unknown)}")
        a.update(anneal)
    elif anneal is not True:
        a["iters"] = int(anneal)
    a["at"] = tuple(sorted(int(x) for x in a["at"])) if a["at"] else None
    n = len(a["at"]) if a["at"] else int(a["iters"])
    if n <= 0:
        return None
    a["n"] = n
    if a.get("temps"):
        tt = [float(x) for x in a["temps"]]
        a["temps"] = [tt[min(j, len(tt) - 1)] for j in range(n)]
    else:
        a["temps"] = schedule(n, a["t_start"], a["t_end"])
    return a


def search_options(a: dict):
    """The candidate search's fastsearch.BoundedOptions from the settings (final_step_deg, and `search` laid over)."""
    from .fastsearch import BoundedOptions
    o = dict(final_step_deg=float(a["final_step_deg"]))
    o.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in (a.get("search") or {}).items()})
    return BoundedOptions(**o)


def schedule(n: int, t_start: float, t_end: float) -> list:
    """n temperatures falling geometrically from t_start to t_end (one iteration: t_end)."""
    if n <= 1:
        return [float(t_end)] * max(0, n)
    return [float(t_start) * (float(t_end) / float(t_start)) ** (i / (n - 1)) for i in range(n)]


def basin_weights(ll: torch.Tensor, temperature: float, prune: float = 0.01) -> torch.Tensor:
    """Weights (n, K) of candidate poses with 3D scores ll (n, K; -inf: no candidate) at a temperature (see the module
    docstring); weights under prune are 0 and the rest sum to 1. A row without a finite score gets weight 1 on its
    first candidate."""
    f = 2.0 / max(float(temperature), 1e-6)
    top = ll.max(1, keepdim=True).values
    none = ~torch.isfinite(top)
    x = (ll - torch.where(none, torch.zeros_like(top), top)) * f
    w = torch.softmax(torch.where(torch.isfinite(x), x, torch.full_like(x, -float("inf"))), 1)
    w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
    w = torch.where(w >= prune, w, torch.zeros_like(w))
    s = w.sum(1, keepdim=True)
    w = torch.where(s > 0, w / s.clamp_min(1e-30), torch.zeros_like(w))
    if bool(none.any()) or bool((s <= 0).any()):
        bad = (none | (s <= 0)).squeeze(1)
        w[bad] = 0.0
        w[bad, 0] = 1.0
    return w


def decided(top_weight: float, k: int) -> float:
    """How far a largest weight lies from equal weights among k candidates (0) towards one pose (1)."""
    u = 1.0 / max(1, int(k))
    return (float(top_weight) - u) / max(1e-9, 1.0 - u)


def alt_delta(cache, A: torch.Tensor, t: torch.Tensor, wv: torch.Tensor, wd: torch.Tensor, tol: float = 0.02,
              chunk: int = 65536):
    """The insertions that turn accumulators holding the rows `cache` into ones holding the target rows.

    A row is a particle inserted at rotation A (n, K, 3, 3), shift t (n, K, 2) with value weight wv and weight wd
    (n, K; wd 0: not inserted). cache: None (empty accumulators) or the tuple (A, t, wv, wd) this function returned as
    the accumulators' content last time (any K). A target row at a cached row's pose is inserted with the difference
    of the weights, or not at all while both differences are within tol (the cached weights then stay the content);
    cached rows without a target row are taken out (inserted with minus their weights), and so is a cached row whose
    value weight changes while its weight does not (the target row then inserted in full: the insertion kernels leave
    out rows with weight 0). Returns
    (rows (A, t, wv, wd) to insert, (n, K + K_cache, ...), wd 0 where nothing is to do; content (A, t, wv, wd) (n, K)
    after them; the number of rows to insert)."""
    if cache is None:
        return (A, t, wv, wd), (A.clone(), t.clone(), wv.clone(), wd.clone()), int((wd != 0).sum())
    cA, ct, cwv, cwd = cache
    n = len(A)
    dv, dd, ev, ed = torch.empty_like(wv), torch.empty_like(wd), torch.empty_like(wv), torch.empty_like(wd)
    rv, rd = torch.empty_like(cwv), torch.empty_like(cwd)
    for i in range(0, n, chunk):
        s = slice(i, i + chunk)
        live = cwd[s] != 0
        eq = ((A[s][:, :, None] - cA[s][:, None]).abs().flatten(3).amax(3) < 1e-4) \
            & ((t[s][:, :, None] - ct[s][:, None]).abs().amax(3) < 1e-3) & live[:, None, :]          # (m, K, Kc)
        eq &= eq.long().cumsum(2) == 1                    # one cached row per target row ...
        eq &= eq.long().cumsum(1) == 1                    # ... and one target row per cached row (the first)
        mv, md = (eq * cwv[s][:, None]).sum(2), (eq * cwd[s][:, None]).sum(2)
        dv_, dd_ = wv[s] - mv, wd[s] - md
        hit = eq.any(2)
        keep = (hit & (dv_.abs() <= tol) & (dd_.abs() <= tol)) | (~hit & (wd[s] == 0))   # (an empty slot: skipped)
        # a value weight that changes while the weight does not: the insertion kernels leave out rows with weight 0,
        # so the cached row is taken out and the target row inserted in full
        split = hit & ~keep & (dd_ == 0)
        dv_ = torch.where(split, wv[s], dv_).masked_fill(keep, 0.0)
        dd_ = torch.where(split, wd[s], dd_).masked_fill(keep, 0.0)
        dv[s], dd[s] = dv_, dd_
        ev[s] = torch.where(keep, mv, wv[s])
        ed[s] = torch.where(keep, md, wd[s])
        gone = (live & ~eq.any(1)) | (eq & split[:, :, None]).any(1)
        rv[s], rd[s] = torch.where(gone, -cwv[s], torch.zeros_like(cwv[s])), torch.where(gone, -cwd[s], torch.zeros_like(cwd[s]))
    rows = (torch.cat([A, cA], 1), torch.cat([t, ct], 1), torch.cat([dv, rv], 1), torch.cat([dd, rd], 1))
    return rows, (A.clone(), t.clone(), ev, ed), int((rows[3] != 0).sum())
