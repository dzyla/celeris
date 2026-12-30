# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sieve ("Particle sieve"): the particles of a finished refinement ranked by how much
high-resolution signal of the map each one carries, the worst share removed round by round, every round's map measured
in one fixed mask, and the round whose map is best (or the smallest set as good as all) kept.

The idea is CryoSieve's (Zhu et al. 2023, Nat Commun 14:7822): at a particle's pose, score = ||H x||^2 - ||H x - A v||^2
with H a high-pass whose cut-off rises over the rounds; remove the lowest share (they used 20 %), reconstruct, repeat.
Here, in our own terms:

    - the score is the noise-whitened, CTF-weighted log-likelihood gain of the particle's spectrum x at its pose and
      shift over the high-pass band [1 / highpass, align band of the current resolution]:
          s = sum_k w(k) (2 Re(x* a c P) - a^2 c^2 |P|^2) / sigma2(k)
      (refine_particles' likelihood terms: c the CTF, P the reference's projection, w the half-plane weight, sigma2
      the residual noise per shell, a the reference's scale to the images fitted where the FSC > 0.8);
    - each half set is split once into two random quarters (by uid; filament segments by filament, quarter_units; a
      half whose random split leaves a quarter empty or under a quarter of its rows - few units - is dealt again
      inside that half, quarter_split, and a half of one unit refused); a
      particle is scored against the map of the OTHER quarter of its OWN half set: never a map that holds it (a
      particle always agrees with its own noise), and
      never the other half's (then half 1's kept set would follow half 2's noise and the half maps' FSC would read
      too fine: on tests/test_sieve.py's simulated set, scoring against the other half raised the band's half-map
      FSC 0.23 -> 0.40 over five rounds while the map's FSC to the truth fell 0.701 -> 0.683 and 30 % of the good
      particles went). Each half's selection thus uses that half's images only, the two half maps stay independent and
      every round's FSC is a gold-standard one, which is what the stop rule and the choice read. The reference is
      solvent-masked with the fixed mask and Wiener-filtered by the two quarters' FSC (an unfiltered map would add its
      noise power to |P|^2, most in sparse views);
    - each quarter is ranked and sieved alone (both half sets keep the same share, CryoSieve's way), optionally each
      view bin alone too (keep_views: removing particles can thin rare views and worsen the anisotropy - the
      directional FSC / cFAR of every round is reported);
    - every round reconstructs both halves at the fixed poses (Reconstruct's back-projection, the removed particles
      subtracted from running accumulators) and measures the corrected masked FSC in ONE mask (the refinement's, or one
      made once from the full set): a mask that followed the map would move the numbers by itself;
    - the high-pass rises linearly in frequency from highpass_start_a to highpass_end_a (auto: 10 x the full set's and
      1.25 x the current resolution) over max_rounds; a round's band never reaches past refine_particles' alignment band;
    - stop after `patience` rounds without a better map, below min_particles or at max_rounds; the kept round:
      "best" = compared in order with the kept round so far: a round replaces it when its mean corrected FSC in the top
      band (1.25 - 1 x the full set's resolution) is higher by more than GAIN and its interpolated 0.143 crossing is
      at most RES_TOL (0.5 %) coarser than the kept round's and the full set's, measured by the full set's FSC
      (better(), same_measure()); "smallest" = the smallest set as good as all.

What the FSC can claim: the halves stay independent, but the rounds and the kept round are chosen by that same FSC
(the best of several looks: a small optimism, the size of the round-to-round FSC noise); and a refinement from the kept
set starts from poses found with every particle. Judge a sieved set by a map-model FSC against an independent model
when there is one. tests/test_sieve.py measures the half-map FSC against the FSC to the truth on a simulated set.

Measured (scripts/sieve_eval.py on the cluster: each set refined by the same Refine3D from the input's poses and half maps;
map-model FSC against the deposited model, mean over the top band): beta-gal 30,000 (2.82 A): all 2.775 A / 0.739, kept
18,424 2.745 A / 0.749, random 18,424 2.842 A / 0.680, MapScore's 24,550 2.789 A / 0.732; choose smallest 11,314 2.810 A
/ 0.728 (random 11,314 2.954 A / 0.616). CB1 90,983 (4.23 A, cFAR 0.45 as the unweighted area to Nyquist): all 4.171 A / 0.375, kept 40,370 4.175 A /
0.372, keep_views 29,362 4.165 A / 0.381, random 40,370 4.338 A / 0.292, MapScore's 76,629 4.256 A / 0.337. The kept
maps' CC_mask was lower (0.938 vs 0.951, 0.806 vs 0.857) though their map-model FSC was not.

Output: what Reconstruct writes for the kept round (map.mrc, half maps, mask.mrc, the FSC set, directional FSC, views,
sharpened map) and its particle table: the kept particles' poses with their half sets, so a Refine3D / CtfRefine /
ParticleSets / ExportParticles takes the job like a refinement; table "rejected" (the removed uids) and "sieve" (every
particle: the round it left, 0 = kept to the end, and its last score); sieve.png (resolution, band FSC and cFAR per
round).

    j = sieve_job(project, refine=18, s=SieveSettings())
    run_sieve(project, j)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu
from .jobspec import params_of, settings_of
from .maputil import fsc_crossing, shared_band_job
from .plotstyle import STATUS, T, grid_y, plt, themed, title, warnings_text
from .project import Job, Project, has_classes, logged

GOLD_TEXT = ("Each half set was sieved with its own images only (each particle scored against the map of the other "
             "quarter of its half), so the half maps stay independent; the kept round is the one this FSC rated best.")
RES_TOL = 0.005                     # a round as good as the full set: interpolated crossing within 0.5 % of its ...
BAND_TOL = 0.003                    # ... and the band's mean FSC within this of it
GAIN = 0.001                        # a better round: band mean FSC up by more than this


@dataclass
class SieveSettings:
    cls: int = 0                    # the refinement has classes (HeteroRefine, Class3D): this class's particles and maps
                                    # (1-based; a "job:class" input sets it)
    remove_share: float = 0.15      # share of each half set's remaining particles removed per round (CryoSieve: 0.2)
    max_rounds: int = 8             # rounds at most (0.85^8: 27 % of the particles left)
    patience: int = 2               # stop after this many rounds in a row without a better map (choose "smallest": without
                                    # a map as good as the full set's)
    choose: str = "best"            # the round kept: "best" (each round against the best so far: band FSC up by more
                                    # than GAIN, crossing within RES_TOL of the best round's and the full set's, the
                                    # full set's FSC: better()),
                                    # "smallest" (the smallest set whose map is as good as the full set's: CryoSieve's
                                    # "finest subset")
    highpass_start_a: float = 0.0   # high-pass of the first round's score (A); 0: 10 x the full set's resolution, >= 20 A
                                    # (CryoSieve: 40 A for 2-3 A maps; on a simulated set a 15 A start removed 46 %
                                    # junk in round 2, 30 A 57 %, 60 A 77 %, where 11 % of the rest was junk)
    highpass_end_a: float = 0.0     # high-pass of the last round's score (A); 0: 1.25 x the current round's resolution
    keep_views: bool = False        # remove the same share from every view bin (each half set), so rare views are not
                                    # thinned more than common ones
    view_bin_deg: float = 15.0      # ... the bins' spacing (deg)
    mask: str = "refine"            # the ONE mask of every round's FSC: "refine" (the refinement's mask.mrc; automatic when
                                    # it has none), "auto" (made once from the full set's map), "none" (the soft sphere),
                                    # a MaskCreate job or .mrc path
    min_particles: int = 1000       # stop before a round would leave fewer particles
    sym: str = ""                   # point group of every round's map; empty: the refinement's (never applied unless the user states it)
    max_res_a: float = 0.0          # images and maps to Nyquist here; 0: 0.75 x the refinement's resolution (not finer
                                    # than the particles' Nyquist)
    directional: bool = True        # the directional FSC (cFAR, sphericity) of every round, to watch the anisotropy
    pad: int = 0                    # padding of the 3D spectra: 0 automatic (2 if it fits the GPU, else 1), 1 or 2
    diameter_a: float = 0.0         # particle diameter for the sphere / mask (0: from the extraction)
    sharpen: bool = True            # sharpen the kept round's half maps with the job's mask (sharpened.mrc)
    local_res: bool = False         # ... and the local resolution
    mtf: str = ""                   # ... detector MTF (RELION .star, "auto", "ideal"); empty: none
    mtf_apix: float = 0.0           # ... the pixel size the MTF refers to (0: the map's)
    seed: int = 0                   # the half split when the poses carry none; the noise sample
    gpus: str = "auto"              # GPU to use: "auto" or an index
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto, on, off


# ------------------------------------------------------------------------------------------------------ the job
def sieve_job(project: Project, refine, s: SieveSettings, label: str = "") -> Job:
    """refine: the refinement whose particles and poses are sieved (Refine3D, LocalRefine, Reconstruct, InitialModel, a
    Sieve job; a class of a HeteroRefine / Class3D: s.cls), or a CtfRefine / Polish / Select of such particles: those
    images at the poses of the refinement behind them (jobinputs.refinement_behind)."""
    from .jobspec import refuse
    if s.highpass_start_a and s.highpass_end_a and s.highpass_end_a > s.highpass_start_a:   # (silently clamped)
        refuse(f"highpass_end_a {s.highpass_end_a:g} A is coarser than highpass_start_a "
               f"{s.highpass_start_a:g} A: the high-pass moves to finer resolution over the rounds")
    from dataclasses import replace
    from .jobinputs import refinement_behind
    from .jobs import REFINEMENT_JOBS, mask_jobs, refinement_input
    from .particlecurve import resolve_sym
    if refine in (None, "", 0):
        raise ValueError("Sieve: no refinement chosen (input refine)")
    rj, given = project.job(refine), None
    if rj.type not in REFINEMENT_JOBS:
        behind = refinement_behind(project, rj)
        if behind is None:
            raise ValueError(f"{rj.name}: no refinement behind these particles to give their poses; refine them in 3D first")
        given, (rj, k) = rj, behind
        s = replace(s, cls=s.cls or k)
    pj = given or refinement_input(project, rj, s.cls, "the particle sieve")
    if str(s.choose).lower() not in ("best", "smallest"):
        raise ValueError(f"choose {s.choose!r}: best or smallest")
    if not 0.01 <= float(s.remove_share) <= 0.5:
        raise ValueError(f"remove_share {s.remove_share}: a share of 0.01 - 0.5 per round")
    if int(s.max_rounds) < 1:
        raise ValueError("max_rounds: at least 1")
    sym = resolve_sym(project, s, rj)
    ins = [rj] + ([pj] if pj.id != rj.id else []) + mask_jobs(project, s.mask)
    ins = [j for i, j in enumerate(ins) if j.id not in [x.id for x in ins[:i]]]
    # refine: the input as chosen (jobspec.input_refs: Run again, Copy, workflows make the job from it again)
    return project.new_job("Sieve", dict(params_of(s), sym=sym, particles=pj.id, poses=rj.id, refine=(given or rj).id),
                           ins, label or f"of{(given or rj).id:03d}" + (f"c{s.cls}" if s.cls else ""))


def _round_rows(table: list) -> list:
    out = []
    for r in table:
        out.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return out


def band_mean(curve, box_a: float, lo_a: float, hi_a: float) -> float:
    """Mean of an FSC curve over the shells from lo_a to hi_a (A)."""
    c = np.asarray(curve, np.float64)
    k = np.arange(len(c))
    sel = (k >= box_a / lo_a) & (k <= box_a / hi_a)
    return float(np.nanmean(c[sel])) if sel.any() else float("nan")


def as_good(row: dict, r0: dict) -> bool:
    """A round as good as the full set (round 0): its interpolated 0.143 crossing not coarser (RES_TOL) and its band's
    mean FSC not lower (BAND_TOL)."""
    return row["d"] <= r0["d"] * (1 + RES_TOL) and row["band"] >= r0["band"] - BAND_TOL


def same_measure(row: dict, r0: dict) -> bool:
    """Whether a round was measured by the same FSC as the full set (round 0): its fsc_source ("masked": the corrected
    masked FSC; "unmasked": FSC bridge rule 2's fallback for a mask too tight for the mask correction,
    abinitio.corrected_masked_fsc) equal to round 0's. The fallback depends on the map's noise, so it can set in or
    stop between rounds; an unmasked crossing against a masked one says nothing about the particles removed. Rows
    without the key (older tables, unit tests) count as the same."""
    return row.get("fsc_source", "masked") == r0.get("fsc_source", "masked")


def better(row: dict, best: dict, r0: dict, how: str = "best") -> bool:
    """Whether a round becomes the kept one. best: its band's mean FSC above the kept round's by GAIN, its crossing not
    coarser than the kept round's or the full set's; smallest: as good as the full set (the latest such round is the
    smallest set). Never a round measured by another FSC than the full set's (same_measure)."""
    if not same_measure(row, r0):
        return False
    if str(how).lower() == "smallest":
        return as_good(row, r0)
    return (row["band"] > best["band"] + GAIN and row["d"] <= best["d"] * (1 + RES_TOL)
            and row["d"] <= r0["d"] * (1 + RES_TOL))


HALVES = ((0, 1), (2, 3))           # the running sums of half set 1 / 2 (quarters 2 h + sub-half)


def quarters(uid: np.ndarray, seed: int = 0) -> np.ndarray:
    """Each particle's sub-half (0 / 1) inside its half set, by uid (a particle's rows go together), random."""
    uu, inv = np.unique(np.asarray(uid, np.int64), return_inverse=True)
    return (np.random.default_rng([int(seed), 29]).permutation(len(uu)) % 2)[inv].astype(np.int64)


MIN_QUARTER_SHARE = 0.25            # a half set whose smaller quarter holds less than this share of its rows is split again


def quarter_split(units: np.ndarray, half: np.ndarray, seed: int = 0, log=None) -> np.ndarray:
    """Each row's quarter, 2 x half + sub-half: quarters(units) as it is, except in a half set where that leaves one
    quarter empty or nearly so (below MIN_QUARTER_SHARE of the half's rows: few units - filaments, a small set), whose
    units are dealt again to its two quarters, largest first, each to the quarter with fewer rows (ties in a seeded
    random order). An empty quarter has no map to score the other quarter against (its map came out NaN, the scores
    with it). The units stay whole and every row stays in its own half set, so each half is still sieved with its own
    images only: the gold standard holds. Merging the empty quarter's half with the other half's map would not (half
    1's selection would follow half 2's noise). A half set of one unit cannot be split: ValueError."""
    units = np.asarray(units, np.int64)
    half = np.asarray(half, np.int64)
    q = half * 2 + quarters(units, seed)
    for h in (0, 1):
        rows = np.flatnonzero(half == h)
        n0 = int((q[rows] == 2 * h).sum())
        if min(n0, len(rows) - n0) >= MIN_QUARTER_SHARE * len(rows):
            continue
        uu, inv, cnt = np.unique(units[rows], return_inverse=True, return_counts=True)
        if len(uu) < 2:
            raise ValueError(f"half set {h + 1} holds {len(rows):,} particle rows of one "
                             f"{'filament' if len(rows) > 1 else 'particle'}: it cannot be split into the two quarters "
                             "the sieve scores against each other (each half is sieved with its own images only)")
        order = np.random.default_rng([int(seed), 31, h]).permutation(len(uu))
        order = order[np.argsort(-cnt[order], kind="stable")]        # largest first, ties in random order
        side, size = np.zeros(len(uu), np.int64), [0, 0]
        for u in order:
            s = int(size[1] < size[0])
            side[u] = s
            size[s] += int(cnt[u])
        q[rows] = 2 * h + side[inv]
        if log:
            log(f"[sieve] half set {h + 1}: quarters of {n0:,} / {len(rows) - n0:,} rows dealt again as {size[0]:,} / "
                f"{size[1]:,} ({len(uu):,} units)")
    return q


def quarter_units(parts, img: np.ndarray, uid_rows: np.ndarray) -> np.ndarray:
    """What a quarter keeps together, per row: the particle (uid), or for filament segments (rlnHelicalTubeID) the
    filament - with the filaments that touch it (filament.touching_filaments, as jobs.filament_halves) - since
    neighbouring segments of a filament are overlapping cuts of the same pixels: split over the two quarters of a half,
    a segment would be scored against a map holding its own noise through its neighbours."""
    if "rlnHelicalTubeID" not in parts:
        return np.asarray(uid_rows, np.int64)
    from .filament import touching_filaments
    img = np.asarray(img, np.int64)
    key = np.stack([parts["celMovie"].to_numpy(np.int64)[img], parts["rlnHelicalTubeID"].to_numpy(np.int64)[img]], 1)
    if "rlnCoordinateX" in parts:
        grp, _ = touching_filaments(key, np.stack([parts["rlnCoordinateX"].to_numpy(np.float64)[img],
                                                   parts["rlnCoordinateY"].to_numpy(np.float64)[img]], 1))
        key = np.stack([key[:, 0], np.asarray(grp, np.int64)], 1)
    return np.unique(key, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)


def view_bins(A: torch.Tensor, sym: str, step_deg: float) -> np.ndarray:
    """Each pose's viewing-direction bin (about step_deg apart on the sphere), the same for every symmetry copy of a
    direction: the bin nearest any of its copies."""
    from . import abinitio as ab
    ops = ab.symmetry_ops(sym).float()
    rot, tilt = ab.sphere_directions(float(step_deg))
    th, ph = torch.deg2rad(tilt).float(), torch.deg2rad(rot).float()
    bins = torch.stack([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()], -1)
    d = A[:, 2, :].float().cpu()
    out = []
    for i in range(0, len(d), 32768):
        best = torch.stack([(d[i:i + 32768] @ S) @ bins.T for S in ops]).amax(0)
        out.append(best.argmax(1))
    return torch.cat(out).numpy() if out else np.zeros(0, np.int64)


def removal(score: np.ndarray, current: np.ndarray, groups: np.ndarray, share: float) -> np.ndarray:
    """The rows to remove this round: in every group (a half set, or a half set's view bin) the round(share x n) lowest
    scores of its current rows."""
    out = []
    for g in np.unique(groups[current]):
        rows = np.flatnonzero(current & (groups == g))
        k = int(round(share * len(rows)))
        if k:
            out.append(rows[np.argsort(score[rows], kind="stable")[:k]])
    return np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)


def fit_shell(f: np.ndarray, bs: int) -> float:
    """The last shell the reference's scale to the images is fitted on: the first shell from 1 on where the two
    quarter maps' FSC (per shell, clipped to 0..1) is below 0.8, at least 2, at most bs / 2 - 1 (also when it never
    falls). Shell 0 is not looked at: it is the correlation of the two maps' means (-1, here 0, when their signs
    differ) and read as "below 0.8 at once", so the scale - which weighs each particle's |c P|^2 against its
    cross-term, and with it the ranking - came from shell 2 alone."""
    f = np.asarray(f, np.float64)
    below = np.flatnonzero(f[1:] < 0.8)
    k = float(below[0] + 1) if len(below) else bs / 2 - 1
    return min(max(2.0, k), bs / 2 - 1)


class _Scorer:
    """The score of particle rows at their poses against one reference map (the other quarter's of their own half set), on a box that holds the
    score's band: noise per shell and the map's scale from a sample first (fit), then score(rows)."""

    def __init__(self, clf, idx, A, t, ctf_rows, ref: torch.Tensor, fsc: torch.Tensor, mask: torch.Tensor, k_lo: float,
                 k_hi: float, pad: int):
        from . import abinitio as ab
        from .engine import freqs, has_bfactor
        from .maputil import kgrid3
        self.clf, self.idx, self.A, self.t, self.ctf_rows = clf, idx, A, t, ctf_rows
        dev, b = clf.dev, clf.bmax
        self.dev, self.box_a = dev, clf.box_a
        self.bs = bs = int(min(b, 2 * math.ceil(k_hi) + 8))
        bs += bs % 2
        self.bs = bs = min(bs, b)
        # the reference: masked, Wiener-filtered by the half maps' FSC (FSC per shell: the best linear estimate of the
        # signal from one half map), Fourier-cropped to the band's box
        f = torch.as_tensor(fsc, dtype=torch.float32, device=dev).nan_to_num(0).clamp(0, 1)
        sh = torch.round(kgrid3(b, dev)).long().clamp(max=len(f) - 1)
        F = torch.fft.rfftn(ref * mask) * f[sh]
        del sh
        m = torch.fft.irfftn(F, s=ref.shape)
        del F
        self.vol = ab.Volume(bs, dev, pad=pad, grid_correct=pad == 1)
        self.vol.set_real(ab._to_box(m, bs, dev))
        del m
        fy, fx = freqs(bs, dev)
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        self.fy, self.fx = fy, fx
        self.all = (kr >= 1) & (kr <= bs / 2 - 1)               # the sample's shells (noise, scale)
        self.band = (kr >= k_lo) & (kr <= min(k_hi, bs / 2 - 1))
        self.k_fit = fit_shell(f.cpu().numpy(), bs)
        self.kr = kr
        self.bfac = has_bfactor(clf.ctf_p if ctf_rows is None else ctf_rows)
        self.sigma2, self.alpha = None, 1.0

    def _terms(self, rows: np.ndarray, band: torch.Tensor):
        """(x, a c P) on the band's frequencies for these rows, a = 1."""
        from .engine import TWO_PI, ctf_2d
        r = torch.as_tensor(rows)
        j = self.idx[r]
        x = self.clf._fetch_align(j, self.dev, self.bs)[:, band]
        cp = self.clf.ctf_p[j] if self.ctf_rows is None else self.ctf_rows[r]
        c = ctf_2d(cp.to(self.dev), self.clf.optics, self.fy, self.fx, self.box_a, bfactor=self.bfac)[:, band]
        fyb = self.fy[:, None].expand_as(self.kr)[band]
        fxb = self.fx[None, :].expand_as(self.kr)[band]
        tt = self.t[r].to(self.dev).float()
        P = self.vol.project(self.A[r].to(self.dev), band) * c
        P = P * torch.exp(-1j * TWO_PI / self.box_a * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
        return x, P

    def fit(self, rows: np.ndarray, batch: int = 512):
        """The map's scale a to the images (least squares where the FSC > 0.8) and the residual noise per shell
        (mean |x - a c P|^2 per Fourier pixel) from these rows."""
        sh = torch.round(self.kr[self.all]).long()
        ns = int(sh.max()) + 1
        xx = torch.zeros(ns, device=self.dev, dtype=gpu.wide(self.dev))
        xp, pp = torch.zeros_like(xx), torch.zeros_like(xx)
        for i in range(0, len(rows), batch):
            x, P = self._terms(rows[i:i + batch], self.all)
            xx.index_add_(0, sh, (x.abs() ** 2).sum(0).to(xx.dtype))
            xp.index_add_(0, sh, (x.conj() * P).real.sum(0).to(xx.dtype))
            pp.index_add_(0, sh, (P.abs() ** 2).sum(0).to(xx.dtype))
        cnt = torch.bincount(sh, minlength=ns).to(xx.dtype) * len(rows)
        low = (torch.arange(ns, device=self.dev) >= 2) & (torch.arange(ns, device=self.dev) <= self.k_fit)
        a = float(xp[low].sum() / pp[low].sum().clamp_min(1e-30))
        self.alpha = a if math.isfinite(a) and a > 0 else 1.0
        res = (xx - 2 * self.alpha * xp + self.alpha ** 2 * pp) / cnt.clamp_min(1)
        res = torch.where(res > 0, res, xx / cnt.clamp_min(1))
        good = res[1:][res[1:] > 0]
        floor = float(good.median()) * 1e-3 if len(good) else 1e-12
        self.sigma2 = res.clamp_min(floor).float()
        return self.alpha

    def score(self, rows: np.ndarray, batch: int = 512) -> np.ndarray:
        from .abinitio import half_plane_weight
        sh = torch.round(self.kr[self.band]).long()
        w = half_plane_weight(self.fx, self.band) / self.sigma2[sh.clamp(max=len(self.sigma2) - 1)]
        a = self.alpha
        out = []
        for i in range(0, len(rows), batch):
            x, P = self._terms(rows[i:i + batch], self.band)
            s = (w * (2 * a * (x.conj() * P).real - a * a * P.abs() ** 2)).sum(1)
            out.append(s.cpu().double())
        return torch.cat(out).numpy() if out else np.zeros(0)


def _directional(h1, h2, apix, mask, dev, log):
    """cFAR and sphericity of two half maps in the mask (diagnostics.directional_fsc_3d; on the CPU when the GPU is
    short of room)."""
    from . import abinitio as ab
    from . import diagnostics as dg
    b = h1.shape[0]
    on = dev if ab._free(torch.device(dev)) > 140 * b ** 3 else "cpu"
    try:
        d = dg.directional_fsc_3d(h1.cpu(), h2.cpu(), apix, mask.cpu(), n_cones=200, device=on)   # (arrays: moved there)
        t0 = min(d["sphericity"])
        if d["cfar"] is None:                    # (diagnostics: the mask is too small for the cones to be measured)
            return dict(directional="not measured")
        return dict(cfar=round(float(d["cfar"]), 3), sphericity=round(float(d["sphericity"][t0]), 3),
                    worst_a=round(float(d["max_res_a"]), 2), best_a=round(float(d["min_res_a"]), 2))
    except Exception as e:                       # noqa: BLE001 - a diagnostic: the round stands without it
        log(f"[sieve] directional FSC not measured ({e})")
        return {}


FIXED_POSE_JOBS = ("Reconstruct", "Sieve")      # jobs that pass their poses job's poses on unchanged


def template_poses(project: Project, qj) -> Job | None:
    """The TemplateMatch job whose poses a Sieve works at: qj itself, or the one behind a chain of fixed-pose jobs
    (Reconstruct, Sieve) that took its poses unchanged; None for poses found any other way (a refinement's)."""
    seen = set()
    j = project.job(qj)
    while j.id not in seen:
        seen.add(j.id)
        if j.type == "TemplateMatch":
            return j
        if j.type not in FIXED_POSE_JOBS or j.params.get("poses") in (None, "", 0):
            return None
        try:
            j = project.job(j.params["poses"])
        except KeyError:
            return None
    return None


def template_poses_warning(tm_name: str) -> str:
    """Sieve at TemplateMatch poses (summary warning): its criterion, the band FSC of the half maps, carries the
    template's bias there, so the round it chooses cannot separate the data's signal from the template's."""
    return (f"Poses from template matching ({tm_name}): the sieve's criterion, the half maps' band FSC, carries the "
            f"template's bias at these poses, so the round it chooses cannot separate the data's signal from the "
            f"template's. In a small-protein study the band FSC fell with every round and the sieve kept round 0, on "
            f"phase-randomised micrographs as on real ones. Judge a selection of template-matching picks by an omitted "
            f"region or after a refinement from an independent start.")


@logged
@shared_band_job
def run_sieve(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from .engine import release_cache
    from .jobs import (_posed_particles, _sharpen_job_maps, _write_results, load_mask, map_job, refinement_report,
                       report_mask, session_3d, solvent_mask_arg, sphere_fsc, write_model_maps)
    from .jobinputs import map_paths, resolution
    from .maputil import resolution_from_fsc, resolution_info
    from .particlecurve import _Curve, _pose_ctf, particle_units
    from .validation import align_shell
    job = project.job(job)
    s = settings_of(job, SieveSettings)
    t_start = time.perf_counter()
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    classes = (int(s.cls),) if s.cls and has_classes(qj) else ()
    src, poses, t0, half, n_dup, dist, img = _posed_particles(project, job, pj, qj, classes, log, with_img=True)
    vh = _posed_particles.half_history
    uid_rows = src.parts["celUid"].to_numpy(np.int64)[img]
    warnings = []
    tm = template_poses(project, qj)
    if tm is not None:
        log(f"[sieve] warning: poses from template matching ({tm.name}): the band FSC carries the template's bias")
    half_from = "poses"
    if half is None:
        half_from = "random"
        uu, inv = np.unique(uid_rows, return_inverse=True)
        half = (np.random.default_rng(int(s.seed) + 1).permutation(len(uu)) % 2)[inv]
        warnings.append(f"{qj.name} carries no half sets: a new random split, whose halves share the poses' history")
        log(f"[sieve] half sets: a random split (seed {s.seed}); {qj.name} has none")
    half = np.asarray(half, np.int64)
    particle_units(uid_rows, half)                    # (refuses a particle with rows in both halves)
    n = len(img)
    if min((half == 0).sum(), (half == 1).sum()) < 50:
        raise ValueError(f"{n} particles, {int((half == 0).sum())} / {int((half == 1).sum())} in the two half sets: too few")
    quarter = quarter_split(quarter_units(src.parts, img, uid_rows), half, int(s.seed), log=log)   # (before loading)
    sf = project.summary_of(map_job(project, qj)) if qj.status == "finished" else {}
    poses_res = resolution(sf, int(s.cls or 0)) if sf else None
    max_res = float(s.max_res_a) or (0.75 * float(poses_res) if poses_res else 0.0)
    max_res = max(max_res, 2.0 * src.apix)
    ses, clf, _ = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log,
                             footprint=dict(local_reg=False, share=ab.SIEVE_SHARE))   # (its own peak, as its pad)
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    from . import refinecore as rc
    band_sh = rc.set_shared_band(rc.poses_band(project, qj), box_a)      # (its poses' band: Reconstruct's rule)
    capped = getattr(clf, "box_capped", None)
    apix = box_a / b
    diam = clf.p.diameter_a
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                           torch.as_tensor(poses["psi"])).float()
    t = torch.as_tensor(t0).float()
    from .subtract import frame_note, images_frame
    rf = images_frame(project, pj, qj, apix, b)     # a re-centring Subtract's images: the region's frame
    if rf is not None:
        t = rf.shifts(A, t)
        log(f"[sieve] {frame_note(rf, qj)}")
    ctf_rows = _pose_ctf(clf, img, poses, True, log)
    pad = int(s.pad) if s.pad else ab.refine_pad(b, 1, dev, share=ab.SIEVE_SHARE)   # (four running accumulators)
    sym = str(job.params.get("sym") or s.sym or "C1").upper()
    curve = _Curve(clf, img, A, t, torch.as_tensor(quarter), ctf_rows, sym, pad, log=log)
    log(f"[sieve] {n:,} particles of {pj.name} at the poses of {qj.name} ({int((half == 0).sum()):,} / "
        f"{int((half == 1).sum()):,} in the half sets), {sym}, box {b} at {apix:.4f} A/px (Nyquist {2 * apix:.2f} A), pad {pad}")

    # round 0: every particle; its maps give the fixed mask
    running = curve.running(4)
    curve.insert(running, np.arange(n))
    h1, h2 = curve.half_maps(running, HALVES)
    sph = ab.sphere_mask(b, diam / 2 / apix, 3.0, dev)
    res_sph = resolution_from_fsc(ab.fsc_maps(h1 * sph, h2 * sph), box_a)
    mode = str(s.mask or "refine").strip()
    mask_source = mode
    mask_rec = {}                   # an automatic mask's check (jobs.report_mask): summary solvent_mask
    mask = None
    if mode.lower() == "refine":
        mp = map_paths(map_job(project, qj), int(s.cls or 0), project).get("mask")
        if mp:
            mask = (torch.as_tensor(load_mask(project, mp, b, apix)) if rf is None else rf.mask(project, mp)).to(dev).float()
            mask_source = f"{qj.name}'s mask"
        else:
            mode = "auto"
            log(f"[sieve] {qj.name} has no mask.mrc: a mask made once from the full set's map")
    if mask is None:
        sm = solvent_mask_arg(project, mode if mode.lower() != "refine" else "auto", b, apix, [0.5 * (h1 + h2) * sph],
                              res_sph, diam, log=log, like=qj, rf=rf)   # (a MaskCreate job / .mrc: about the region)
        if isinstance(sm, str):
            try:
                mask = report_mask(0.5 * (h1 + h2) * sph, apix, res_sph, h1, h2, diam, record=mask_rec,
                                   log=log).float()
                mask_source = "auto (from the full set's map)" + (
                    f": {mask_rec['kind']}" if mask_rec.get("kind") != "auto" else "")
            except Exception as e:                   # noqa: BLE001 - too noisy for a mask: the sphere
                log(f"[sieve] no solvent mask ({e}): the particle sphere")
                mask, mask_source = sph, "sphere"
        elif sm is None:
            mask, mask_source = sph, "sphere"
        else:
            mask, mask_source = torch.as_tensor(sm).to(dev).float(), mode
    mask = mask.clamp(0, 1)

    def measure(h1, h2):
        f = ab.corrected_masked_fsc(h1, h2, mask)
        # (which FSC came back: rule 2's unmasked fallback is another measurement than the masked one - same_measure)
        measure.source = "unmasked" if (ab.fsc_info_of(f) or {}).get("source") == "unmasked" else "masked"
        f = f.nan_to_num(0)
        k = fsc_crossing(f.cpu().numpy(), 0.143)
        return f, box_a / max(k, 1e-6)

    fsc0, d0 = measure(h1, h2)
    band = (1.25 * d0, d0)
    hp0 = float(s.highpass_start_a) or max(20.0, 10.0 * d0)
    rows = []
    removed_round = np.zeros(n, np.int16)            # the round a row left (0: never)
    last_score = np.full(n, np.nan, np.float32)
    current = np.ones(n, bool)
    groups = quarter.copy()
    if s.keep_views:
        vb = view_bins(A, sym, s.view_bin_deg)
        groups = quarter * (int(vb.max()) + 1) + vb
        log(f"[sieve] keep_views: {len(np.unique(vb))} view bins ({s.view_bin_deg:g} deg), each sieved alone")
    best = dict(round=0, h=(h1.cpu(), h2.cpu()), fsc=fsc0.cpu())

    def record(r, h1, h2, f, d, hp, hi, nrem):
        row = dict(round=r, particles=int(current.sum()), half_counts=[int((current & (half == 0)).sum()),
                                                                        int((current & (half == 1)).sum())],
                   removed=int(nrem), highpass_a=hp, band_hi_a=hi, d=float(d), resolution_a=round(float(d), 3),
                   resolution_shell_a=round(float(resolution_from_fsc(f, box_a)), 3),
                   band=float(band_mean(f.cpu().numpy(), box_a, *band)), fsc_source=measure.source,
                   seconds=round(time.perf_counter() - t_start, 1))
        if s.directional:
            row.update(_directional(h1, h2, apix, mask, dev, log))
        rows.append(row)
        log(f"[sieve] round {r}: {row['particles']:,} particles, {d:.3f} A (interpolated; {row['resolution_shell_a']:.2f} A "
            f"by the shell rule), mean FSC {band[0]:.2f}-{band[1]:.2f} A {row['band']:.4f}"
            + (f", cFAR {row['cfar']:.2f}" if "cfar" in row else "")
            + (f"; high-pass {hp:.1f} A" if hp else "") + f" ({row['seconds']:.0f} s)")
        return row

    record(0, h1, h2, fsc0, d0, None, None, 0)
    how = str(s.choose).lower()
    stall, cur_f, cur_d = 0, fsc0, d0
    n_rounds = int(s.max_rounds)
    for r in range(1, n_rounds + 1):
        nxt = sum(int(round((1 - s.remove_share) * int((current & (groups == g)).sum())))
                  for g in np.unique(groups[current]))
        if nxt < max(int(s.min_particles), 100):
            log(f"[sieve] stop: round {r} would leave {nxt:,} particles (min_particles {s.min_particles:,})")
            break
        # the high-pass: linear in frequency from the start to the end over the rounds; the band's top: the alignment
        # band of the current resolution
        hp1 = float(s.highpass_end_a) or 1.25 * cur_d
        fr = (r - 1) / max(n_rounds - 1, 1)
        hp = 1.0 / ((1 - fr) / hp0 + fr / min(hp1, hp0))
        k_hi = min(align_shell(box_a, cur_d, b), b / 2 - 1)
        k_lo = min(box_a / hp, k_hi - 3)
        hi_a = box_a / k_hi
        score = np.full(n, np.nan)
        rng = np.random.default_rng([int(s.seed) + 17, r])
        del h1, h2
        release_cache()
        qm = curve.half_maps(running)                    # the four quarter maps
        for h in (0, 1):
            fq = ab.fsc_maps(qm[2 * h] * mask, qm[2 * h + 1] * mask).nan_to_num(0)   # (one quarter map's Wiener filter)
            for q in (2 * h, 2 * h + 1):
                # the particles of quarter q against the map of the other quarter of their own half: never a map that
                # holds them, never the other half's
                sc = _Scorer(clf, curve.idx, A, t, ctf_rows, qm[q ^ 1], fq, mask, k_lo, k_hi, pad)
                mine = np.flatnonzero(current & (quarter == q))
                alpha = sc.fit(np.sort(rng.choice(mine, min(len(mine), 3000), replace=False)))
                score[mine] = sc.score(mine)
                if r == 1:
                    log(f"[sieve] half {h + 1}, quarter {q % 2 + 1}: the other quarter's map scaled by {alpha:.3f} to "
                        f"the images (fit below {box_a / sc.k_fit:.1f} A), scoring box {sc.bs}")
                sc.vol = None
                del sc
                release_cache()
        del qm
        last_score[current] = score[current].astype(np.float32)
        gone = removal(score, current, groups, float(s.remove_share))
        current[gone] = False
        removed_round[gone] = r
        curve.insert(running, gone, weight=-torch.ones(len(gone)))
        h1, h2 = curve.half_maps(running, HALVES)
        f, d = measure(h1, h2)
        row = record(r, h1, h2, f, d, round(hp, 2), round(hi_a, 2), len(gone))
        cur_f, cur_d = f, d
        good = better(row, next(x for x in rows if x["round"] == best["round"]), rows[0], how)
        if good:
            best = dict(round=r, h=(h1.cpu(), h2.cpu()), fsc=f.cpu())
            stall = 0
        else:
            stall += 1
        if stall >= int(s.patience):
            log(f"[sieve] stop: {stall} round{'s' if stall > 1 else ''} without a "
                + ("map as good as the full set's" if how == "smallest" else "better map"))
            break
    for v in running:
        v.free_acc()
    del running
    ses.clf = clf = None
    curve.clf = None
    release_cache()

    k_best = best["round"]
    kept = (removed_round == 0) | (removed_round > k_best)
    nk = int(kept.sum())
    h1, h2 = (x.to(dev) for x in best["h"])
    fsc_c = ab.corrected_masked_fsc(h1, h2, mask)
    res = resolution_from_fsc(fsc_c, box_a)
    fsc_unm = ab.fsc_maps(h1, h2)
    fsc_msk = ab.fsc_maps(h1 * mask, h2 * mask)
    from .maputil import kgrid3
    w = torch.sqrt((2 * fsc_c / (1 + fsc_c)).clamp(0, 1).nan_to_num(0))     # FSC-weighted, as Reconstruct's map
    shl = torch.round(kgrid3(b, dev)).long().clamp(max=len(w) - 1)
    map_ = (torch.fft.irfftn(torch.fft.rfftn(0.5 * (h1 + h2)) * w[shl], s=h1.shape) * sph).nan_to_num(0)
    del shl
    write_model_maps(job, map_, mask, h1, h2, apix)
    curves = dict(corrected=fsc_c, unmasked=fsc_unm, masked=fsc_msk, sphere_masked=sphere_fsc(h1, h2, diam, apix))
    from .jobs import sphere_resolution
    res_sph = sphere_resolution(curves["sphere_masked"], box_a)     # the kept set's (res_sph above: the full set's
                                                                    # uncorrected control, the mask's input)
    rot, tilt, psi = ab.matrix_to_euler(A[torch.as_tensor(kept)])
    fit = np.asarray(poses["fit"] if "fit" in poses else poses["maxprob"] if "maxprob" in poses else np.ones(n), np.float32)
    cols = dict(rot=rot.numpy().astype(np.float32), tilt=tilt.numpy().astype(np.float32), psi=psi.numpy().astype(np.float32),
                shift_x_a=t[kept, 0].numpy().astype(np.float32), shift_y_a=t[kept, 1].numpy().astype(np.float32),
                fit=fit[kept], half=half[kept].astype(np.uint8), used=np.ones(nk, bool),
                sieve_score=last_score[kept])
    if "cls" in poses and classes:
        cols["cls"] = np.asarray(poses["cls"])[kept].astype(np.int16)
    if ctf_rows is not None:
        cr = ctf_rows[torch.as_tensor(kept)]
        cols.update(defocus_u=cr[:, 0].numpy(), defocus_v=cr[:, 1].numpy(), defocus_angle=cr[:, 2].numpy())
        from .ctflocal import extra_columns
        cols.update(extra_columns(cr.numpy()))      # phase shift, CTF B-factor / scale with the defocus
    _write_results(project, job, src, img[kept], cols)
    parts = src.parts.iloc[img]
    mov = parts["celMovie"].to_numpy(np.int64)
    project.table(job, "rejected").write(dict(uid=uid_rows[~kept]), mov[~kept])
    project.table(job, "sieve").write(dict(uid=uid_rows, removed_round=removed_round, score=last_score,
                                           kept=kept, half=half.astype(np.uint8)), mov)
    tag = f"{job.name} · {nk:,} of {n:,} particles · {sym} · poses of {qj.name}"
    report = refinement_report(job, tag, sym, box_a, apix, None, A[torch.as_tensor(kept)], t[kept], fit[kept],
                               np.ones(nk, bool), [], fit_carried=True, fsc=curves, resolution_a=res,
                               maps=[map_.cpu().numpy() * mask.cpu().numpy()], masks=[mask.cpu().numpy()],
                               nomask=[map_], halves=[(h1, h2)], corrected=fsc_c, diameter_a=diam, device=dev, log=log)
    if rows[0].get("cfar") is not None and rows[k_best].get("cfar") is not None and \
            rows[k_best]["cfar"] < rows[0]["cfar"] - 0.05:
        warnings.append(f"The kept set's cFAR is {rows[k_best]['cfar']:.2f} against {rows[0]['cfar']:.2f} for all particles: "
                        f"the sieve thinned some views more than others" + ("" if s.keep_views else
                                                                             " (keep_views sieves each view bin alone)"))
    other = [x["round"] for x in rows if not same_measure(x, rows[0])]
    if other:
        warnings.append(f"Round{'s' if len(other) > 1 else ''} {', '.join(map(str, other))} "
                        f"{'were' if len(other) > 1 else 'was'} measured by the "
                        f"{'unmasked FSC' if rows[0]['fsc_source'] == 'masked' else 'corrected masked FSC'} and the full "
                        f"set by the {'corrected masked FSC' if rows[0]['fsc_source'] == 'masked' else 'unmasked FSC'} "
                        f"(the mask is too tight for the mask correction at some noise levels: the corrected FSC then "
                        f"falls back to the unmasked one): such a round is not compared with the full set and is never "
                        f"kept. Use a looser mask.")
    if k_best == 0:
        warnings.append("No round's map was better than the full set's: every particle is kept.")
    sieve_figure(job.out("sieve.png"), rows, k_best, band, tag, warnings)
    report["figures"] = sorted(set(report.get("figures", [])) | {"sieve.png"})
    del h1, h2, map_, best
    release_cache()
    sharp = _sharpen_job_maps(project, job, s, log=log)
    r0, rk = rows[0], rows[k_best]
    summ = dict(particles=nk, particles_in=int(n), removed=int(n - nk), kept_share=round(nk / max(n, 1), 4),
                chosen_round=int(k_best), choose=how, rounds=_round_rows([{k: v for k, v in x.items() if k != "d"}
                                                                         for x in rows]),
                band_a=[round(band[0], 3), round(band[1], 3)], mask=mask_source, mask_share=round(float(mask.mean()), 4),
                all_resolution_a=round(r0["d"], 3), all_resolution_shell_a=r0.get("resolution_shell_a"),
                all_band_fsc=round(r0["band"], 4),
                kept_resolution_interp_a=round(rk["d"], 3), kept_band_fsc=round(rk["band"], 4),
                all_cfar=r0.get("cfar"), kept_cfar=rk.get("cfar"), keep_views=bool(s.keep_views), sieve_halves=GOLD_TEXT,
                remove_share=s.remove_share, highpass_start_a=round(hp0, 2), sym=sym, poses=qj.name, poses_type=qj.type,
                particles_job=pj.name, classes=list(classes), halves=half_from, duplicates_removed=n_dup,
                duplicate_distance_a=round(dist, 1), resolution_a=round(float(res), 2),
                resolution_solvent_mask_a=round(float(res), 2), resolution_sphere_a=round(float(res_sph), 2),
                resolution_unmasked_a=round(float(resolution_from_fsc(fsc_unm, box_a)), 2),
                poses_resolution_a=poses_res, apix=round(apix, 4), box=b, pad=pad,
                seconds=round(time.perf_counter() - t_start, 1), **report,
                fsc_solvent=[round(float(x), 4) for x in fsc_c.cpu()], map=project.rel(job.find("map.mrc")),
                **({"sharpened": sharp} if sharp else {}))
    summ.update(resolution_info(fsc_c.cpu().numpy(), box_a))
    if band_sh:
        summ[rc.BAND_KEY] = band_sh
    rc.start_band_note(summ, res, band_sh, what="The kept particles' map", log=log)
    summ["warnings"] = list(summ.get("warnings") or []) + (
        [template_poses_warning(tm.name)] if tm is not None else []) + warnings
    if tm is not None:
        summ["template_poses"] = tm.name
    from .jobs import solvent_mask_summary
    solvent_mask_summary(summ, mask_rec)
    from .refinecore import box_capped_summary
    box_capped_summary(summ, capped, box_a)
    from .frames import frame_of, stamp
    fr_ = rf.record(project) if rf is not None else frame_of(project, qj)
    if fr_:                 # a region's frame (its own, or the poses job's maps'): recorded, the maps' header origin set
        summ["frame"] = fr_
        log(f"[sieve] maps in the region's frame (centre {fr_['centre_a']} A from the consensus box centre): header "
            f"origin set on {stamp(job, fr_)} files, so they open on the consensus map")
    log(f"[sieve] kept round {k_best}: {nk:,} of {n:,} particles ({100 * nk / max(n, 1):.0f} %), {rk['d']:.3f} A vs "
        f"{r0['d']:.3f} A for all (interpolated), band FSC {rk['band']:.4f} vs {r0['band']:.4f}")
    from . import validation as vl
    vl.attach(project, job, summ, log=log, resolution_a=float(res), box_a=box_a, qj=qj, pj=pj, src=src, img=img[kept],
              half=half[kept], history=vh, fixed=True,
              start=vl.start_info(project, kind="no reference"))
    project.set_status(job, "finished", summ)
    release_cache()
    return summ


# ------------------------------------------------------------------------------------------------------ the figure
@themed
def sieve_figure(path: str, rows: list, chosen: int, band, tag: str = "", warnings: list | None = None):
    """Per round: the interpolated FSC 0.143 crossing and the band's mean FSC against the particles left, and the
    cFAR; the kept round marked."""
    has_cfar = any(r.get("cfar") is not None for r in rows)
    fig, axes = plt.subplots(1, 3 if has_cfar else 2, figsize=(12.6 if has_cfar else 8.6, 3.8), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.17, wspace=0.32)
    n = [r["particles"] for r in rows]
    k = next(i for i, r in enumerate(rows) if r["round"] == chosen)
    panels = [("resolution_a", "FSC 0.143, interpolated (Å)"),
              ("band", f"mean FSC {band[0]:.2f}-{band[1]:.2f} Å")] + ([("cfar", "cFAR")] if has_cfar else [])
    for ax, (key_, lab) in zip(axes[0], panels):
        y = [r.get(key_) if r.get(key_) is not None else np.nan for r in rows]
        ax.plot(n, y, "o-", color=T.series[0], lw=1.5, ms=5, label="rounds")
        ax.plot([n[k]], [y[k]], "D", ms=9, color=STATUS["good"], label=f"kept: round {chosen}")
        ax.plot([n[0]], [y[0]], "s", ms=7, color=T.ink2, label="all particles")
        ax.set(xlabel="particles", ylabel=lab)
        grid_y(ax)
    axes[0][0].legend(loc="best", fontsize=8, frameon=False)
    title(fig, f"Particle sieve · kept {n[k]:,} of {n[0]:,}", f"{tag} · fixed poses, one mask, corrected masked FSC")
    warnings_text(fig, list(warnings or []))
    fig.savefig(path)
    plt.close(fig)


def key(s: dict) -> str:
    if not s.get("particles_in"):
        return ""
    # the kept set's resolution and the full set's by ONE rule: the headline is the shell rule's (maputil.FSC_RULE),
    # all_resolution_a the interpolated crossing - side by side they read a kept set as coarser than all particles
    # when it is finer (2.924 A by the shell rule against 2.90 A interpolated on one curve). The full set's shell-rule
    # number where the job wrote it, else both interpolated, said so
    r = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
    a, how = s.get("all_resolution_shell_a"), ""
    if not a and s.get("all_resolution_a") and s.get("kept_resolution_interp_a"):
        r, a, how = s["kept_resolution_interp_a"], s["all_resolution_a"], ", interpolated"
    return (f"{s['particles']:,} of {s['particles_in']:,} kept" + (f" · {r:.2f} Å" if r else "")
            + (f" (all {a:.2f}{how})" if a and r else ""))


def spec():
    """The Sieve entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("Sieve", "particle sieve: rank a refinement's particles by their high-resolution "
                   "agreement with the map of the other quarter of their own half set, remove the worst share in "
                   "rounds, keep the round with the best "
                   "map in one fixed mask (CryoSieve's idea)", SieveSettings,
                   (Input("refine", ("Refine3D", "LocalRefine", "Reconstruct", "InitialModel", "Sieve"), kind="particles",
                          require=("poses", "map"), also=("CtfRefine", "Polish", "Select"), exclude=("ModeMaps",),
                          doc="the refinement (its particles and poses; a class of a HeteroRefine / Class3D), or a "
                              "CtfRefine / Polish / Select of such particles: those images at the refinement's poses"),),
                   sieve_job, run_sieve, key=key, holds=("poses", "map", "halves"),
                   figures=("sieve.png", "map_views.png", "fsc.png", "postprocess.png", "views.png", "particles.png"))
