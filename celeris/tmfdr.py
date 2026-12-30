# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TemplateMatch picks kept by a false-discovery rate measured against decoys (TemplateMatchSettings threshold_by "fdr").

The z threshold (tm2d: ~1 noise peak per micrograph expected among its pixels x trials) assumes stationary Gaussian
noise and ranks by z = (max - mean) / sd over the search. At a particle the correlation rises over many orientations
and planes, so the mean and sd over the search rise with it and z is divided down; the best correlation itself in units
of the whitened micrograph's noise (snr, tm2d_search.STAT_COLUMNS) is not. Here the picks are ranked by snr and the
cut is set from decoys:

  decoys      the job also searches a phase-randomised copy (null_image: the micrograph's Fourier amplitudes, random
              phases) of a share of its micrographs (decoy_share; movie id m with m % round(1 / share) == 0, at least
              one), with the same search, CTF and settings; their candidates go to the job's "decoys" table (never read
              as picks). A copy keeps the power spectrum, so the whitening and every stage of the search see the same
              noise level and no particle.
  exposure    a decoy search covers the same area as its micrograph's: the copy is randomised inside the micrograph's
              valid bounds (picking.valid_bounds: a padded border stays as it is) and searched with those bounds given
              (Search.run bounds), and the "searched" table holds each micrograph's searched pixels and its decoy
              search's (one row per micrograph, decoy or not; a decoy search with no candidate counts too).
  estimate    at a cut t: FDR(t) = pi D(t) / T(t), T the eligible candidates of the real micrographs with snr >= t, D the
              decoy candidates with snr >= t, pi = pixels searched on the micrographs / pixels searched on the decoy
              copies (about 1 / decoy_share).
  cut         the lowest t at which the conservative bound pi (D(t) + 1) / T(t) <= fdr: the largest set of picks whose
              bound holds (target-decoy rule with the +1 correction). No cut holds unless at least pi (D + 1) / fdr
              candidates lie at or above it, D the decoys there - pi / fdr with none, e.g. 80 at pi 4 and 5 %.
              Reported beside it: the point estimate pi D / T at the cut, D, T, pi, the decoy micrographs.
  eligible    the same limits on both sides: a candidate inside the job's rules (pickthreshold) and, with a P(ice)
              limit on, a decoy at a position whose P(ice) in the source micrograph passes it. Decoys carry every
              column a pick carries (tm2d.decoy_columns); a rule on a value the decoys lack is refused, never applied
              to the picks alone (rule_gap).

What a decoy cannot model: structured junk (ice contamination, carbon edges, membranes, other molecules) the phase
randomisation removes. Such false picks are counted as particles: the estimate is the rate on unstructured noise, a lower
bound of the false share when the real micrographs hold structure that the template matches. Planted particles in
phase-randomised micrographs: 98.9 / 95.1 / 90.4 % true at 1 / 5 / 10 % (calibrated there); a small protein's real
micrographs (2,439): the 5,274 picks at 5 % behaved as 40-47 % particles in planted-particle mixtures, ~10x more false
picks than estimated. A structured decoy (the mirrored-hand template, or another fold of similar size, on the same real
micrographs) would measure that part; it is not built. Hence threshold_by z stays the default and fdr is opt-in. The z detection gates of the cascade (site_z, screen_z, mid_z, min_z) stay as they are; only the
stored candidates are ranked by snr.

While a job runs, every micrograph is kept by z (the cut is the whole job's: it moves with every micrograph), and the
cut is applied when the run ends - or when a stopped job is finalized (finish). Picks taken as they are made (an
Extract following the job, a Live session) are never re-flagged under their reader: then the job ends kept by z,
threshold_by becomes "z", its summary says why and the FDR can be applied on the finished job (consumers)."""
from __future__ import annotations

import numpy as np

NO_CUT = "no cut reaches FDR"                       # the start of the warning when none holds (reflag replaces it)
SCOPE = ("rate against phase-randomised decoys: false picks on unstructured noise only - contamination, edges and other "
         "molecules the template matches are not counted (a small protein's picks at 5 % behaved as 40-47 % particles)")
SCORE = "snr"                                       # the column the cut is set on (tm2d_search.STAT_COLUMNS)
LEVELS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)    # the summary's picks-per-FDR table


def by(params: dict) -> str:
    """How a TemplateMatch job keeps its picks: "z" (the z threshold; jobs made before threshold_by) or "fdr"."""
    return "fdr" if str(params.get("threshold_by") or "z").lower() == "fdr" else "z"


def share_of(params: dict) -> float:
    """The job's decoy_share (0: no decoys; jobs made before it: 0)."""
    try:
        return max(0.0, float(params.get("decoy_share") or 0.0))
    except (TypeError, ValueError):
        return 0.0


def every(share: float) -> int:
    """Every how many movie ids one gets a decoy (0: none)."""
    if not share or share <= 0:
        return 0
    return max(1, int(round(1.0 / min(float(share), 1.0))))


def decoy_movies(movies, share: float) -> set:
    """The movie ids of a job's micrographs whose phase-randomised copy is searched too: m % every(share) == 0, and the
    first micrograph when none of them is (a small job still gets one)."""
    k = every(share)
    if not k:
        return set()
    ms = [int(m) for m in movies]
    out = {m for m in ms if m % k == 0}
    if not out and ms:
        out = {ms[0]}
    return out


def null_image(img, seed: int, bounds=None):
    """A phase-randomised copy of a micrograph (2D torch tensor, any device): inside bounds ((x0, x1, y0, y1) px,
    half-open; None: picking.valid_bounds of img - the area the search of img covers) its Fourier amplitudes with
    random phases, the mean (F[0, 0]) kept; outside them (a padded border) the micrograph as it is. The phases are
    those of white Gaussian noise (CPU generator seeded by seed: the same copy on any device), so they are Hermitian
    like a real image's and every amplitude is kept exactly - uniform phases drawn per rfft bin broke the symmetry on
    the kx = 0 and Nyquist columns, and the inverse transform changed those amplitudes (one kept 72 % of its power).
    The power spectrum, and so the whitening of the search, is the micrograph's."""
    import torch
    if bounds is None:
        from .picking import valid_bounds
        bounds = valid_bounds(img)
    x0, x1, y0, y1 = (int(v) for v in bounds)
    out = img.float().clone()
    x = out[y0:y1, x0:x1]
    if x.numel() < 4:
        return out.to(img.dtype)
    F_ = torch.fft.rfft2(x)
    g = torch.Generator().manual_seed(int(seed))
    from .gpu import exact_device
    nz = torch.fft.rfft2(torch.randn(tuple(x.shape), generator=g, dtype=torch.float64)).to(exact_device(F_.device))
    ph = (nz / nz.abs().clamp_min(1e-30)).to(F_.dtype).to(F_.device)     # (MPS: on the host, which has float64)
    G = F_.abs() * ph
    G[0, 0] = F_[0, 0]
    out[y0:y1, x0:x1] = torch.fft.irfft2(G, s=tuple(x.shape))
    return out.to(img.dtype)


# ------------------------------------------------------------------------------------------------- the estimate
def fdr_cut(targets, decoys, pi: float, fdr: float) -> dict:
    """The cut on the score for a false-discovery rate fdr (module docstring): {cut (None: no cut holds - nothing kept),
    picks (targets >= cut), decoys (decoys >= cut), estimate (pi D / T at the cut), bound (pi (D + 1) / T), pi}."""
    t = np.sort(np.asarray(targets, np.float64)[np.isfinite(targets)])[::-1]
    d = np.sort(np.asarray(decoys, np.float64)[np.isfinite(decoys)])
    out = dict(cut=None, picks=0, decoys=0, estimate=None, bound=None, pi=round(float(pi), 4), fdr=float(fdr),
               targets=int(len(t)), decoys_all=int(len(d)))
    if not len(t) or not (pi > 0):
        return out
    k = np.arange(1, len(t) + 1)                     # the top k targets: cut t[k - 1]
    D = len(d) - np.searchsorted(d, t, side="left")  # decoys >= each cut
    bound = pi * (D + 1.0) / k
    ok = np.flatnonzero(bound <= float(fdr) + 1e-12)
    if not len(ok):
        return out
    i = int(ok[-1])
    cut = float(t[i])
    n = int((t >= cut).sum())                        # (ties at the cut: all kept, counted again)
    nd = int(len(d) - np.searchsorted(d, cut, side="left"))
    out.update(cut=cut, picks=n, decoys=nd, estimate=round(float(pi * nd / max(n, 1)), 5),
               bound=round(float(pi * (nd + 1.0) / max(n, 1)), 5))
    return out


def fdr_levels(targets, decoys, pi: float, levels=LEVELS) -> list[dict]:
    """[{fdr, cut, picks, decoys, estimate}] at each level (the summary's table, the page's curve)."""
    return [dict({k: v for k, v in fdr_cut(targets, decoys, pi, f).items() if k in ("cut", "picks", "decoys", "estimate")},
                 fdr=f) for f in levels]


# ------------------------------------------------------------------------------------------------- a job's scores
def decoy_table(project, job):
    return project.table(job, "decoys")


def searched_table(project, job):
    """One row per micrograph searched by a job with decoys: n_pixels (its search's), decoy_n_pixels (its decoy
    search's; NaN when it is not a decoy micrograph), decoys (candidates of that search)."""
    return project.table(job, "searched")


def searches(project, job) -> dict:
    """{movie: (n_pixels, decoy_n_pixels)} of the micrographs the catalog says were searched (a forgotten search's
    row is out)."""
    import os
    if not os.path.isdir(os.path.join(job.path, "searched")):
        return {}
    tab = searched_table(project, job)
    if not tab.columns:
        return {}
    z = tab.read(["n_pixels", "decoy_n_pixels"])
    done = {int(m) for m in project.pick_table(job)["movie_id"]}
    out = {}
    for m, a, b in zip(*(np.asarray(v) for v in (z["movie"], z["n_pixels"], z["decoy_n_pixels"]))):
        if int(m) in done:
            out[int(m)] = (float(a), float(b))
    return out


def has_decoys(project, job) -> bool:
    """The job searched at least one decoy copy (a search with no candidate counts)."""
    try:
        return any(np.isfinite(d) for _, d in searches(project, job).values())
    except (OSError, KeyError, ValueError):          # (no readable searched table; any other failure is raised: read
        return False                                 # as "no decoys" it ended an fdr job by z without a word)


def rule_gap(project, job, rules, params: dict | None = None) -> list:
    """The columns rules name that the decoys have no value of (after rule_values): an FDR with such a rule would
    filter the picks and not the decoys, so it is refused."""
    from .pickthreshold import rule_values
    need = {r["col"] for r in rules or [] if r.get("col") not in (None, "score")}
    if not need:
        return []
    tab = decoy_table(project, job)
    from .tm2d import DECOY_COLUMNS                  # (no decoy candidate yet: the table has no columns, the decoys
    have = set(tab.columns) if tab.columns else set(DECOY_COLUMNS)    # have every value of a pick once they come)
    miss = need - have
    if miss:                                         # (values rule_values makes from the job / micrograph: ice, ...)
        probe = dict(score=np.zeros(1, np.float32), movie=np.zeros(1, np.uint32), x_a=np.zeros(1, np.float32),
                     y_a=np.zeros(1, np.float32))
        try:
            got = rule_values(project, job, probe, dict(params or job.params, rules=list(rules)))
        except Exception:                            # noqa: BLE001 - not computable: missing
            got = {}
        miss -= set(got)
    return sorted(miss)


def consumers(project, job) -> list[str]:
    """Who takes this job's picks as they are made: a Live session (param live), an Extract (or any job) following it
    (param follow, queued or started), a job that started on it while it ran. Their picks must not be re-flagged under
    them."""
    from .pickthreshold import users
    out = ["the Live session"] if job.params.get("live") else []
    for u in users(project, job):                    # (at the end of a run, or of a stopped one, a job that has started
        if u.get("follow") or u.get("live") or u.get("started"):     # on its picks read them before that end)
            out.append(u["name"])
    return out


def finish(project, job, log=None) -> tuple[dict | None, list[str]]:
    """The end of a run (and Finalize of a stopped job): the picks by the whole job's cut (threshold_by fdr), unless
    they were taken as they were made (consumers) - then the job keeps them by z, as each micrograph was written, and
    threshold_by becomes "z". A threshold_by fdr job that searched no decoy (stopped before its first decoy
    micrograph) keeps them by z the same way, threshold_by "z" and a warning: its settings never say fdr over picks
    kept by z. Holds the job's threshold lock. Returns (job_estimate or None, warnings)."""
    from .pickthreshold import lock, reflag
    decoys = has_decoys(project, job)
    if not decoys and by(project.job(job.id).params) != "fdr":
        return None, []
    warns = []
    with lock(job):
        jj = project.job(job.id)
        if by(jj.params) == "fdr" and not decoys:
            project.set_params(jj, threshold_by="z")
            jj = project.job(job.id)
            warns.append("picks kept by z, not by the false-discovery rate: the job searched no decoy micrograph "
                         "before it ended, so no rate can be measured; once it has searched one, Keep by FDR applies the cut")
            if log:
                log("[tm] " + warns[-1])
            reflag(project, jj, log)
        elif by(jj.params) == "fdr":
            who = consumers(project, jj)
            if who:
                project.set_params(jj, threshold_by="z", fdr_deferred=who)
                jj = project.job(job.id)
                warns.append(f"picks kept by z, not by the false-discovery rate: {', '.join(who)} took them as they "
                             "were made, and a cut applied now would change them under it; the FDR of these picks is "
                             "below; Keep by FDR on the finished job applies the cut")
                if log:
                    log("[tm] " + warns[-1])
                reflag(project, jj, log)
            else:
                reflag(project, jj, log, apply_fdr=True)
        est = job_estimate(project, project.job(job.id))
    return est, warns


def decoy_values(project, job, params: dict, columns=None) -> dict:
    """The decoy table's rows with the values the job's limits read (pickthreshold.rule_values: rules' columns, and the
    P(ice) of the SOURCE micrograph at each decoy's position while a limit is on)."""
    from .pickthreshold import rule_values
    tab = decoy_table(project, job)
    have = set(tab.columns)
    if not have:
        return dict(score=np.zeros(0, np.float32), movie=np.zeros(0, np.uint32))
    z = tab.read([c for c in columns if c in have] if columns else None)
    if not len(z.get("score", ())):
        return z
    return rule_values(project, job, z, params)


def eligible_mask(job, params: dict, z: dict) -> np.ndarray:
    """Rows passing every limit but the score (pickthreshold.eligible's rule with the given params, P(ice) limit
    included)."""
    from .pickthreshold import keep_for
    p = dict(params, threshold=-np.inf, threshold_by="z")
    return keep_for(job, p, z, None)[0]


def job_estimate(project, job, params: dict | None = None, z: dict | None = None, levels=LEVELS) -> dict:
    """The job's cut under params (default the job's): fdr_cut over its eligible candidates (z: its picks table as
    pickthreshold.rule_values gave it; read when None) and its eligible decoys, with the micrograph counts, and the
    picks at each of levels. {"available": False, "note"} when the job has no decoys."""
    from .pickthreshold import rule_values
    p = job.params if params is None else params
    fdr = float(p.get("fdr") or 0.05)
    srch = searches(project, job)
    dm = {m for m, (_, d) in srch.items() if np.isfinite(d)}
    n_d = len(dm)
    if not n_d:
        return dict(available=False, fdr=fdr, note="no decoys: the job was made with decoy_share 0 (or has not "
                    "searched a decoy micrograph yet), so no false-discovery rate can be measured")
    from .particlesets import parse_rules
    gap = rule_gap(project, job, parse_rules(p.get("rules") or []), p)
    if gap:
        return dict(available=False, fdr=fdr, note=f"rules on {', '.join(gap)}: the decoys have no such value, so "
                    "the false-discovery rate cannot be measured with them (it would filter the picks alone)")
    if z is None:
        z = project.table(job, "picks").read()
        z = rule_values(project, job, z, p)
    n_t = len(srch)
    area_t = float(sum(a for a, _ in srch.values() if np.isfinite(a)))
    area_d = float(sum(srch[m][1] for m in dm))
    dz = decoy_values(project, job, p) if decoy_table(project, job).columns else dict(score=np.zeros(0, np.float32))
    if len(dz.get("score", ())) and "movie" in dz:  # (decoys of micrographs whose search was forgotten: out)
        inn = np.isin(np.asarray(dz["movie"], np.int64), np.fromiter(dm, np.int64))
        dz = {k: np.asarray(v)[inn] for k, v in dz.items()}
    te = eligible_mask(job, p, z) if len(z.get("score", ())) else np.zeros(0, bool)
    de = eligible_mask(job, p, dz) if len(dz.get("score", ())) else np.zeros(0, bool)
    ts = np.asarray(z[SCORE], np.float64)[te] if SCORE in z else np.zeros(0)
    ds = np.asarray(dz[SCORE], np.float64)[de] if SCORE in dz else np.zeros(0)
    pi = area_t / area_d if area_d > 0 else n_t / n_d      # (searched pixels; per micrograph without them)
    out = dict(available=True, score=SCORE, micrographs=n_t, decoy_micrographs=n_d, decoy_candidates=int(len(ds)),
               pixels_searched=area_t, decoy_pixels_searched=area_d,
               **fdr_cut(ts, ds, pi, fdr))
    out["levels"] = fdr_levels(ts, ds, pi, levels) if levels else []
    if out["cut"] is None:
        out["note"] = (f"{NO_CUT} {fdr:g}: {len(ts):,} candidates against {len(ds):,} decoys on {n_d} decoy "
                       f"micrograph{'s' if n_d != 1 else ''} (pi {pi:.2f}); nothing is kept - a larger fdr, more "
                       f"micrographs or threshold_by z")
    return out


def summary_block(est: dict) -> dict:
    """The summary's fdr keys of a job_estimate (rounded; the snr cuts exact: the page counts what a cut keeps from
    the stored snr values, and a cut rounded to 4 places kept none of the candidates at it)."""
    if not est.get("available"):
        return dict(fdr_available=False, fdr_note=est.get("note"), fdr_target=est.get("fdr"))
    r = lambda v, n=4: None if v is None else round(float(v), n)     # noqa: E731
    cut = lambda v: None if v is None else float(v)                   # noqa: E731
    out = dict(fdr_available=True, fdr_scope=SCOPE, fdr_target=est["fdr"], fdr_estimate=r(est.get("estimate"), 5),
               fdr_bound=r(est.get("bound"), 5), fdr_snr_cut=cut(est.get("cut")), fdr_score=est.get("score", SCORE),
               decoy_micrographs=est["decoy_micrographs"], decoy_candidates=est["decoy_candidates"],
               decoys_above_cut=est.get("decoys"), fdr_picks=est.get("picks"), fdr_pi=r(est.get("pi")),
               fdr_levels=[dict(fdr=x["fdr"], picks=x["picks"], cut=cut(x["cut"]), decoys=x["decoys"],
                                estimate=r(x.get("estimate"), 5)) for x in est.get("levels") or []])
    if est.get("note"):
        out["fdr_note"] = est["note"]
    return out


def z_estimate(project, job, est: dict | None = None, picks: int | None = None) -> dict:
    """A job keeping its picks by z (threshold_by z) that searched decoys: the decoys its z threshold would keep
    (score >= each decoy micrograph's automatic threshold, or the job's fixed one; the job's other limits) and the
    estimated false-discovery rate of its picks, pi x those decoys / its picks. {z_decoys_kept, z_fdr_estimate}."""
    from .pickthreshold import keep_for
    p = dict(job.params)
    est = est or job_estimate(project, job, levels=())
    if not est.get("available"):
        return {}
    dz = decoy_values(project, job, p)
    n = len(dz.get("score", ()))
    if n:
        auto = np.asarray(dz.get("auto_th", np.full(n, np.nan)), np.float64)
        keep = np.zeros(n, bool)
        mv = np.asarray(dz["movie"])
        for m in np.unique(mv):
            i = np.flatnonzero(mv == m)
            part = {k: np.asarray(v)[i] for k, v in dz.items() if k != "movie"}
            a = float(auto[i[0]]) if np.isfinite(auto[i[0]]) else None
            keep[i] = keep_for(job, dict(p, threshold_by="z"), part, a)[0]
        nd = int(keep.sum())
    else:
        nd = 0
    if picks is None:
        picks = int(project.pick_table(job)["n_kept"].sum())
    pi = float(est["pi"])
    return dict(z_decoys_kept=nd, z_fdr_estimate=round(pi * nd / picks, 5) if picks else None)
