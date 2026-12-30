# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""SubtomoRefine ("Subtomogram averaging (3D)"): refinement of 3D subtomograms (a TomoCropSubvolumes job)
in rounds of iterations, with a gold standard. The alignment and the average are sta3d.py's (Castano-Diez et al.
2012: a missing-wedge-constrained, locally normalised correlation - Roseman 2003 - and the wedge-weighted average).

Rounds. Each round (sta3d.Round, Dynamo's names: cone_range / cone_sampling, inplane_range / inplane_sampling,
refine levels and refine_factor, lowpass_a / highpass_a, shift_limit_px with shift_modus 0 no limit / 1 from the box
centre / 2 from the previous position, separation_px, iterations) runs its iterations: align every particle against
the reference of its half set, average each half set at the new poses, measure their FSC. The default is Dynamo's
two-round starter: a global search (360 / 15 deg, two finer levels) then a local one (30 / 5 deg), three iterations
each; the global round's shift limit is "auto" (Shifts below), the local round's 4 px.

Band-pass. lowpass_a 0 (the default) is automatic, as Dynamo's adaptive bandpass (Castano-Diez et al. 2017): each
iteration aligns with the low-pass at the resolution where the previous iteration's half-map FSC fell below
fsc_threshold (0.143) minus pushback_a (Å; > 0 reaches finer than the FSC, < 0 stays coarser), never finer than
Nyquist; the first iteration at the starting reference's resolution (its own half-map FSC when the reference is the
average at the input poses, the reference job's resolution, else START_RES_A 40 Å).

Gold standard. Half sets are fixed per particle for the whole run: the picks' own (a refinement's subsets), else the
two x halves of each tomogram (the particles left and right of the tomogram's median x: neighbouring subtomograms
share density where their boxes overlap, so a random split would put the same voxels into both halves - the rule of
TomoExtract). Each half is aligned only against its own half's average; the reference job, when given, is the one
thing both halves start from (low-passed to the starting resolution). gold_standard off: both halves align against
their joint average (Dynamo's default; the FSC is then not independent and the half-set record says so).

Multireference alignment (nref > 1). Each half set keeps nref references; every particle is aligned against all of its
half's (sta3d.align_multi) and, with swap, goes to the best-scoring one (a classification; Dynamo's ref column = cls +
1). Starting classes: the input table's Dynamo class when it holds exactly 1 .. nref, else a seeded random split of each
half set (start_classes); with a reference, each start reference = the reference + its start class's low-passed
deviation from the half's mean (class_starts). After each iteration (classes_step) the class maps of each half set are
registered onto their particle-weighted mean (sta3d.register_classes: +-6 deg, 2 px) and their particles' poses move
with them - unregistered, classes of ONE population drifted apart along the particle's least-constrained rotation
(1-3 deg, mostly about z) and the split followed that drift in both halves alike (a single-state simulation reached
half r 0.87 after 10 iterations; registered: 0.00-0.14) - then half set 2's classes are numbered to match half set 1's
(sta3d.match_halves, Hungarian on the correlation of the class differences); that correlation of the last iteration is
the check_halves reproducibility (Class3D's REPRO_MIN, summary `reproducibility`, warning below 2 reproduced). The
low-pass follows the coarsest crossing among classes with >= MIN_CLASS_SHARE of the particles. Final maps, FSC set
and the half-set record per class (classNN_ files, validation.attach_classes); the main map is the largest class.
nref 1 runs the single-reference path unchanged.

Shifts. t (px, x y z) is the particle's centre offset from the crop's centre voxel (box // 2); it starts at the crop's
residual (SubvolSet.shift0()). sta3d.align keeps shifts inside the wrap bounds (the moved mask stays in the box) and
flags particles at a bound. After each iteration a particle whose t lies beyond RECROP_FRAC of the bound on an axis
(and at least half a voxel) is cut again from its tomogram about its new centre (subvolumes.crop_many at the voxel
nearest to it: dynamo_io.nearest_voxel; t becomes the new residual), so modus 0 / 2 particles can wander beyond the
first crop's bounds. Modus 1 limits shifts about the first crop's centre: no re-crop. Particles whose new box would
leave the tomogram keep their old cube (counted: recrop_edge). shift_limit_px "auto" (the default global round) is the
particle's radius (`auto_shift_px`: the volume-equivalent radius of the job's mask when one is given, else of the
starting map's solvent mask; AUTO_SHIFT_MIN_PX at least, a quarter of the box at most but never below
AUTO_SHIFT_MIN_PX; summary `shift_auto`): a pick is uncertain by about that much, and the global round decides the
orientation in its first iterations - a fixed 4 px there left particles whose centre lay 80 A from the pick turned
~140 deg (AUTO_SHIFT_MIN_PX). Modus 1 takes it as the limit about the first crop's centre, modus 0 ignores it. It is
resolved each time the job runs (a rerun against another start can get another limit).

Neighbours. Wider shifts can move a particle onto a neighbour, and two picks of one particle converge on it. After
every iteration the particles of one half set (and tomogram; and class, nref > 1) closer than SAME_HALF_FRAC x the
particle's diameter (`neighbour_scale`: twice the radius, at most half the box) are counted (`same_half_pairs`; history
close_pairs, summary `same_half_close`, a warning when any pair is averaged twice), and the displacement from the picks
is logged (median / 90 % / max px; history and summary `displacement_px`). An "auto" round with no separation_px
written in it (a written 0 turns it off), none for the job and another round after it separates at
AUTO_SEPARATION_FRAC x the diameter (`auto_separation_rounds`), unless the mask the radius came from reaches the box's
faces (`at_faces`): it then holds a lattice's neighbours or a membrane. Later rounds without a separation average every particle
again; the last round's selection is the job's (the picks' keep).

Separation. separation_px > 0 (the round's, else the job's): after each alignment, of particles in one tomogram whose
refined centres are closer than this (subvolume px) only the one with the higher cc enters the averages (Dynamo's
separation in tomogram); all are aligned again in the next iteration.

Interpolation. The average turns each subtomogram back with one trilinear read (sta3d._rotate_each), which damps the
highest frequencies; oversample 2 reads on a 2x Fourier-padded grid instead (sta3d.average(oversample=)).

Outputs (jobs/NNN_subtomorefine_*/): map.mrc (the halves' average weighted by sqrt(2 FSC / (1 + FSC)) of the reported
FSC curve, masked), map_nomask.mrc, half1.mrc / half2.mrc (each half weighted the same way),
half1_unfil.mrc / half2_unfil.mrc, mask.mrc (the solvent mask: masking.auto_mask), align_mask.mrc, the FSC set and
figures (jobs.refinement_report: fsc.png / fsc.json, views, progress, particles, map views) and rounds.png (per
iteration: resolution and low-pass, mean FSC in a fixed band, poses moved, particles at the bound and cut again,
seconds); dynamo/refined_table_ref_001_ite_NNNN.tbl (Dynamo's name; ite_0000 = the start): the poses as a Dynamo table
(an Import from Dynamo's own rows with tdrot / tilt / narot, dx / dy / dz, cc and averaged updated, its other columns
kept; otherwise new rows in the tomogram's voxels); the poses table (uid, rot, tilt, psi, origins 0, half 0 / 1, fit,
used) and a picks table in the Celeris tomography convention - Ms = I, Mp = M, X the refined centre (Å, the picks'
frame) - that TomoExtract cuts again as tilt stacks (then TomoRefine3D); the picks' tilt series when they have one.
Summary: history (one entry per iteration), resolution_a (the corrected FSC in the solvent mask, or the loose-mask FSC
when mask_leak_guard fires: resolution_curve, fsc_mask_guard), resolution_shell_a / resolution_interp_a of that same
curve (resolution_info_curve), the validation record and, when its crossing lies in or near the band the halves shared,
resolution_not_a_test (validation.resolution_note). The map and halves are weighted by the reported curve, 0 past its
crossing.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from . import pathmap
from .jobspec import params_of, settings_of
from .project import logged, on_job_gpu
from .validation import short as _vl_short
from .plotstyle import T, grid_y, plt, themed, title, top

_ROUND_KEYS = ("cone_range", "cone_sampling", "inplane_range", "inplane_sampling", "cone_flip", "inplane_flip",
               "refine", "refine_factor", "lowpass_a", "highpass_a", "shift_limit_px", "shift_modus", "separation_px",
               "iterations")
DEFAULT_ROUNDS = (
    dict(cone_range=360, cone_sampling=15, inplane_range=360, inplane_sampling=15, refine=2, iterations=3,
         shift_limit_px="auto", shift_modus=2),
    dict(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2, iterations=3,
         shift_limit_px=4, shift_modus=2),
)
START_RES_A = 40.0          # the first low-pass when the reference's resolution is not known
AUTO_SHIFT_MIN_PX = 4.0     # shift_limit_px "auto" (the default global round): the particle's radius in subvolume px
                            # (`auto_shift_px`), at least this (the fixed limit before). A pick is uncertain by about
                            # the particle's radius, and a global round decides the orientation in its first iterations:
                            # with 4 px per iteration, particles whose true centre lay ~9 px (80 A at 8.68 A/px) from the
                            # pick ended ~140 deg off (EMPIAR-10045, 2,974 ribosomes in 7 tomograms at bin 4, 8.68 A/px,
                            # against RELION's orientations: within 10 deg 90.3 % with 4 px, 98.2 % with "auto" (14.6 px;
                            # Dynamo 93.8 %), at +37 % time per global iteration). Local rounds keep their fixed limits.
SAME_HALF_FRAC = 0.3        # particles of one half set closer than this x the particle's diameter: counted and warned
AUTO_SEPARATION_FRAC = 0.3  # an "auto" round without a separation_px (its own or the job's): separation at this x the
                            # particle's diameter. EMPIAR-10045 (default rounds, 14.65 px radius: 8.79 px): 337 of 2,974
                            # left out of the global round's averages, orientations unchanged (98.22 % within 10 deg of
                            # RELION's with and without; McNemar 0 / 0 discordant; median 0.014 deg between the runs).
                            # The local round averages all again: 348 same-half pairs within 76 A at the end either way
BAND = (0.5, 0.8)           # the fixed band of the history's mean half-map FSC: these fractions of Nyquist (the
                            # low band 0.25-0.5 sat at 0.98 on the synthetic test from the first iteration on)
MASK_RADIUS = 0.375         # "auto" alignment mask: a sphere of this x the box in radius ...
MASK_EDGE = 1 / 16          # ... with a raised-cosine edge of this x the box (at least 2 voxels)
RECROP_FRAC = 0.5           # cut again when |t| passes this share of the wrap bound on an axis
REF_FSC_WEIGHT = False      # alignment references weighted by sqrt(2 FSC / (1 + FSC)) of the half-map FSC (see
                            # `references`). Off (Dynamo's plain low-pass): neutral on the synthetic sets of
                            # tests/test_sta3d_job.py - median pose error 1.39 vs 1.38 deg (blob particle), 4.54 vs
                            # 4.65 deg (dynamo_sim.particle), map cc to the truth equal to 4 digits
HOST_CHUNK_BYTES = 2e9      # float32 subtomograms read for one alignment call at most
CROSS_HALF_FRAC = 0.15      # centres of different half sets closer than this x the mask diameter: duplicates
NEAR_DUP_MAX = 0.02         # ... above this share of the particles the half-set record says compromised
SOLVENT_SOFT_VOX = 3        # the final solvent mask's cosine edge: at least this many voxels (solvent_mask_edges)
SOLVENT_EXT_VOX = 2         # ... and its extension
LEAK_GAP = 0.3              # mask_leak_guard: corrected tight minus loose FSC above this ...
LEAK_SHELLS = 3             # ... for this many shells in a row before the crossing: the crossing is not reported
MAX_NREF = 20               # references of a multireference run at most
MIN_CLASS_SHARE = 0.05      # nref > 1: the low-pass follows the coarsest crossing among classes with this share


@dataclass
class SubtomoRefineSettings:
    rounds: tuple = DEFAULT_ROUNDS      # the rounds, in order: each a dict of Dynamo's round parameters (cone_range,
                                        # cone_sampling, inplane_range, inplane_sampling, refine, refine_factor,
                                        # lowpass_a (0: automatic from the FSC), highpass_a, shift_limit_px (px, or
                                        # "auto": the particle's radius from the job's mask, else from the starting
                                        # map - the default global round's), shift_modus, separation_px,
                                        # iterations); a JSON list in a form
    reference_class: int = 0            # the reference job has classes or models: start from this one (1-based;
                                        # 0: its main map)
    reference_map: str = ""             # start from this map (.mrc) instead of a reference job's (low-passed to 40 Å)
    mask: str = "auto"                  # alignment mask: "auto" (a soft sphere of 3 / 8 of the box), or a job holding
                                        # a mask (MaskCreate) / an .mrc path, resampled to the subtomograms' grid
    sym: str = "C1"                     # point-group symmetry, the user's choice (Cn, Dn, T, O, I); C1: none
    gold_standard: bool = True          # each half set aligned only against its own half's average; off: both
                                        # against the joint average (Dynamo's default; the FSC is then not a test)
    join_halves_a: float = 0.0          # gold standard: both half sets' references share their average at resolutions
                                        # coarser than this (Å; RELION's --low_resol_join_halves), so the halves stay
                                        # in one frame. A start without features along a free direction (a filament's
                                        # own-half averages at picks of unknown phase: a cylinder) otherwise lets each
                                        # half settle at its own turn about the axis and slide along it - two good maps
                                        # in two registers, a negative FSC. nref 1 only (join_refusal). 0: never (as
                                        # Dynamo)
    fsc_threshold: float = 0.143        # FSC threshold of the automatic low-pass and of the resolution reported per
                                        # iteration
    pushback_a: float = 0.0             # automatic low-pass at the FSC resolution minus this (Å): > 0 aligns finer
    separation_px: float = 0.0          # of particles closer than this (subvolume px) in a tomogram only the best
                                        # (cc) is averaged (a round's own separation_px wins); 0: all, except an
                                        # "auto" round followed by another (`auto_separation_rounds`)
    oversample: int = 1                 # the average's rotate-back read on a grid this many times finer (Fourier
                                        # padding; 2: less high-frequency damping, 8x the memory per particle copy)
    nref: int = 1                       # references (Dynamo's nref): > 1 is multireference alignment - each half set
                                        # keeps nref references, a particle is aligned against every one of its half's
                                        # and each class is averaged from its particles (classes, class_table)
    swap: bool = True                   # nref > 1: every iteration each particle goes to the reference it scores best
                                        # against (a classification); off: it stays in its starting class
    check_halves: bool = True           # nref > 1: correlate the class differences of the two half sets' own
                                        # classifications (summary reproducibility; a warning below 2 reproduced)
    seed: int = 0                       # nref > 1: the random split of each half set into the starting classes
    ctf_model: str = "off"              # the CTF the tomograms carry: "off" (the missing wedge alone, Dynamo's way);
                                        # "raw" (tomograms of the tilt images as recorded, not CTF-corrected - e.g.
                                        # IMOD / AreTomo weighted back-projection: the signed 3D CTF); "flipped"
                                        # (tomograms of phase-flipped tilt images, e.g. Reconstruct tomograms with
                                        # ctf flip: |CTF|). Chosen by how the tomograms were made, never guessed.
                                        # raw / flipped need the defocus: the picks' tilt series with CTF fits,
                                        # ctf_file or defocus_um. Not modelled: the series' per-tilt B-factors
                                        # (ctf_bfactor) and a phase shift (phase plate)
    defocus_um: str = ""                # ctf_model raw / flipped without a tilt series: the defocus (µm, underfocus >
                                        # 0) - one value for every tomogram, or one per tomogram (in the order of
                                        # their numbers, or as tomogram:value pairs, "5:3.6, 7:4.0")
    ctf_file: str = ""                  # ... or per tilt: a text file of lines "tomogram tilt_deg defocus_um
                                        # [pre_exposure_e]" (pre-exposure: the dose before that tilt, e/Å²); a
                                        # tilt theta is Ry(theta), beam (-sin theta, 0, cos theta) in the tomogram
                                        # frame - Dynamo's ytilt sign (a range mirrored against the table's wedge
                                        # is warned about)
    tilt_step_deg: float = 3.0          # with defocus_um: the tilts are the table's wedge range (ytilt min .. max) in
                                        # this step (a linked tilt series: its own tilts)
    dose_per_tilt_e: float = 0.0        # with defocus_um: the dose of each tilt (e/Å²), accumulated in |tilt|
                                        # ascending order, + first (an approximation of a dose-symmetric scheme;
                                        # exact pre-exposures: ctf_file's 4th column); 0: no dose weighting
    kv: float = 300.0                   # with defocus_um / ctf_file: the acceleration voltage (kV)
    cs_mm: float = 2.7                  # ... the spherical aberration (mm)
    amp_contrast: float = 0.1           # ... the amplitude contrast
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one

    @staticmethod
    def renamed(values: dict) -> dict:
        """rounds given as JSON text (a form field) -> the list (coerce would split it at commas)."""
        v = values.get("rounds")
        if isinstance(v, str) and v.strip().startswith(("[", "{")):
            try:
                r = json.loads(v)
            except ValueError:               # Python's repr of the default (dicts joined by commas), as an agent sends it
                import ast
                r = ast.literal_eval(v.strip() if v.strip().startswith("[") else "[" + v + "]")
            values["rounds"] = [r] if isinstance(r, dict) else r
        return values


def _is_auto(x) -> bool:
    return isinstance(x, str) and x.strip().lower() == "auto"


def rounds_of(v, auto_px: float | None = None) -> list:
    """The rounds setting as checked sta3d.Round objects (unknown keys, iterations < 1 and bad ranges refused).
    shift_limit_px "auto" becomes auto_px (the job's `auto_shift_px`; None, before it is known: AUTO_SHIFT_MIN_PX)."""
    from .sta3d import Round
    if isinstance(v, str):
        v = json.loads(v) if v.strip() else []
    if isinstance(v, dict):
        v = [v]
    out = []
    for i, d in enumerate(v or ()):
        if not isinstance(d, dict):
            raise ValueError(f"rounds: round {i + 1} is {d!r}, not a set of round parameters")
        bad = set(d) - set(_ROUND_KEYS)
        if bad:
            raise ValueError(f"rounds: round {i + 1} has unknown parameters {sorted(bad)} (known: {list(_ROUND_KEYS)})")
        try:
            r = Round(**{k: (int(x) if k in ("refine", "shift_modus", "iterations") else
                             bool(x) if k in ("cone_flip", "inplane_flip") else
                             float(AUTO_SHIFT_MIN_PX if auto_px is None else auto_px)
                             if k == "shift_limit_px" and _is_auto(x) else float(x)) for k, x in d.items()})
            r.check()
        except ValueError as e:
            raise ValueError(f"rounds: round {i + 1}: {e}") from None
        if r.iterations < 1:
            raise ValueError(f"rounds: round {i + 1}: iterations {r.iterations}; at least 1")
        out.append(r)
    if not out:
        raise ValueError("rounds: at least one round")
    return out


def _round_dicts(v) -> list:
    if isinstance(v, str):
        v = json.loads(v) if v.strip() else []
    if isinstance(v, dict):
        v = [v]
    return [d if isinstance(d, dict) else {} for d in (v or ())]


def auto_rounds(v) -> list:
    """Indexes (0-based) of the rounds whose shift_limit_px is "auto"."""
    return [i for i, d in enumerate(_round_dicts(v)) if _is_auto(d.get("shift_limit_px"))]


def auto_separation_rounds(v, job_separation_px: float = 0.0) -> list:
    """Indexes (0-based) of the "auto" rounds that get the automatic separation: no separation_px written in the round
    (a written 0 turns it off), none for the job, and another round after it (the last round's separation would decide
    the final selection: the picks' keep, the averaged flag of the exported table)."""
    if float(job_separation_px or 0) > 0:
        return []
    d = _round_dicts(v)
    return [i for i in auto_rounds(v) if "separation_px" not in d[i] and i < len(d) - 1]


def at_faces(m: torch.Tensor, width: int = 2) -> bool:
    """True when the mask (> 0.5) reaches within width voxels of a face of its box: it holds more than one particle
    (a lattice's neighbours, a membrane: auto_mask keeps every piece of the average above 5 % of the core). A single
    particle in a box of 1.5 - 2.5x its diameter does not (8 and 2 A/px), however wide the mask's edge makes it."""
    k = m.float() > 0.5
    w = int(width)
    return bool(k[:w].any() or k[-w:].any() or k[:, :w].any() or k[:, -w:].any() or k[:, :, :w].any()
                or k[:, :, -w:].any())


def neighbour_scale(radius_px: float, box: int, mask_r_px: float, crowded: bool = False,
                    source: str = "the starting map's solvent mask") -> dict:
    """The particle's diameter for the neighbour checks and the automatic separation (px): twice the radius, at most
    twice the shift limit's cap (a quarter of the box: a single particle's mask in a 2x box is a few px wider than
    b / 4, its edge). crowded (the mask reaches the box's faces, `at_faces`): the mask holds more than one particle, so
    no automatic separation (a lattice's real neighbours would be left out). No radius: the alignment mask's diameter,
    no automatic separation. Returns dict(diameter_px, separation_px, note)."""
    cap = max(AUTO_SHIFT_MIN_PX, box / 4)
    if radius_px <= 0:
        return dict(diameter_px=2 * float(mask_r_px), separation_px=0.0, note="no particle radius")
    d = 2 * min(float(radius_px), cap)
    if crowded:
        return dict(diameter_px=d, separation_px=0.0,
                    note=f"{source} reaches the box's faces: neighbours or a membrane in it, no automatic separation")
    return dict(diameter_px=d, separation_px=AUTO_SEPARATION_FRAC * d, note="")


def auto_shift_px(vmap: torch.Tensor, apix: float, res_a: float, mask: torch.Tensor | None = None) -> dict:
    """shift_limit_px "auto": the particle's radius in px, as the radius of the sphere of the volume of the job's mask
    (`mask`: a MaskCreate job or file given as the job's mask; voxels > 0.5) or else of the starting map's solvent
    mask (masking.auto_mask low-passed at the map's resolution) - the particle's size, not its farthest arm: for an
    elongated particle it lies between the cross-section's radius and half the length. The limit is that radius, at
    least AUTO_SHIFT_MIN_PX and at most a quarter of the box, but never below AUTO_SHIFT_MIN_PX (boxes under 16).
    4V88 at 40 A on a 64^3 grid at 8.68 A/px: 14.6 px. The wrap bound (sta3d.wrap_bounds) still limits each
    iteration; the re-crop lets a particle go on in the next. Returns dict(limit_px, radius_px, source, note, crowded):
    note says why the radius is 0 (no particle found, or the mask's error), "" otherwise; crowded: the mask reaches
    the box's faces (`at_faces`: more than one particle in it)."""
    b = int(vmap.shape[-1])
    note = ""
    mk = None
    if mask is not None:
        source = "the job's mask"
        mk = mask
    else:
        from .masking import auto_mask
        source = "the starting map's solvent mask"
        try:
            mk = auto_mask(vmap.float(), apix, lowpass_a=max(float(res_a), 2 * apix))
        except (ValueError, IndexError, RuntimeError) as e:     # (a GPU out-of-memory error is a RuntimeError)
            note = f"no solvent mask ({type(e).__name__}: {e})"
    r = 0.0 if mk is None else (3 * float((mk.float() > 0.5).sum()) / (4 * math.pi)) ** (1 / 3)
    crowded = bool(r > 0 and at_faces(mk))
    if r <= 0 and not note:
        note = f"no particle in {source}"
    lim = min(max(r, AUTO_SHIFT_MIN_PX), max(AUTO_SHIFT_MIN_PX, b / 4))
    return dict(limit_px=float(lim), radius_px=float(r), source=source, note=note, crowded=crowded)


def same_half_pairs(X: np.ndarray, tomo: np.ndarray, halves: np.ndarray, dist_a: float,
                    used: np.ndarray | None = None, cls: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    """(pairs, particles in a pair) of particles of one tomogram and half set (and class, cls given: nref > 1) whose
    centres X (Å) are closer than dist_a; used: only these particles (the averaged ones) count."""
    from scipy.spatial import cKDTree
    n = len(X)
    inp = np.zeros(n, bool)
    if dist_a <= 0 or n < 2:
        return 0, inp
    ok = np.ones(n, bool) if used is None else np.asarray(used, bool)
    grp = np.asarray(tomo, np.int64) * 4 + np.asarray(halves, np.int64)
    if cls is not None:
        grp = grp * (int(np.max(cls)) + 1) + np.asarray(cls, np.int64)
    pairs = 0
    for k in np.unique(grp[ok]):
        i = np.flatnonzero((grp == k) & ok)
        if len(i) < 2:
            continue
        pp = cKDTree(np.asarray(X, np.float64)[i]).query_pairs(float(dist_a), output_type="ndarray")
        pairs += len(pp)
        inp[i[pp.ravel()]] = True
    return int(pairs), inp


def wrap_warning(ri: int, r, lo, hi) -> str | None:
    """The warning when the alignment mask's wrap bounds (sta3d.wrap_bounds: lo, hi px per axis) leave less than one
    pixel of shift on an axis while round ri (0-based) asks for shifts: any shift_limit_px with shift_modus 0 (no
    limit), a limit > 0 with modus 1 or 2. None otherwise."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    wants = int(r.shift_modus) == 0 or float(r.shift_limit_px) > 0
    if not wants or not ((hi - lo) < 2).any():
        return None
    # (the mask must stay inside the box for any turn, so a mask whose far corners lie near the box's half-width - a
    #  long tube - leaves no shift; seen on a 3,794-segment filament set, 720 A box)
    ax = ", ".join(f"{a} {int(l_)} .. {int(h_)}" for a, l_, h_ in zip("xyz", lo, hi))
    return (f"round {ri + 1}: shifts searched only within {ax} px, less than the round asks ({_limit_text(r)}), "
            "because the turned alignment mask reaches the box's faces; a shorter or smaller mask, or a larger box, "
            "lets the particles move")


def _limit_text(r) -> str:
    """The round's shift limit in words, by its shift mode."""
    m = int(r.shift_modus)
    if m == 0:
        return "no shift limit"
    return (f"limit {float(r.shift_limit_px):.1f} px per iteration" if m == 2 else
            f"limit {float(r.shift_limit_px):.1f} px about the first crop's centre")


def finest_step(r) -> float:
    """The finest angular step a round searches (deg; 0 for no angular search)."""
    last = r.level(int(r.refine))
    s = [x for x, rng in ((last.cone_sampling, last.cone_range), (last.inplane_sampling, last.inplane_range)) if rng > 0]
    return float(min(s)) if s else 0.0


def join_refusal(s: SubtomoRefineSettings):
    """join_halves_a with several references is refused: each class's references would share the two half sets'
    average coarser than it, so the half sets would classify against the same low-resolution class maps and
    check_halves (scored over a band that holds the joined shells) would report classes as found by each half set
    alone when they need not be."""
    if float(s.join_halves_a or 0) > 0 and int(s.nref or 1) > 1:
        raise ValueError(f"join_halves_a {float(s.join_halves_a):g} with nref {int(s.nref)}: joining the halves "
                         "works with one reference only; set nref to 1 or join_halves_a to 0")


def subtomo_refine_job(project, subvolumes, reference, s: SubtomoRefineSettings, label: str = ""):
    """reference: a job holding a map (its map, or class s.reference_class) that both half sets start from; None with
    s.reference_map empty: each half set's own average at the input poses."""
    from .abinitio import symmetry_ops
    from .tomojobs import ensure_types
    ensure_types()
    sj = project.job(subvolumes)
    if sj.type != "TomoCropSubvolumes":
        raise ValueError(f"subvolumes: {sj.name} is a {sj.type} job; the subtomograms come from a Crop subtomograms "
                         "(TomoCropSubvolumes) job")
    rounds_of(s.rounds)
    symmetry_ops(s.sym)
    if not 0 < float(s.fsc_threshold) < 1:
        raise ValueError(f"fsc_threshold {s.fsc_threshold}: between 0 and 1 (0.143: the gold-standard threshold)")
    if int(s.oversample) not in (1, 2, 3, 4):
        raise ValueError(f"oversample {s.oversample}: 1 (none) to 4")
    if not float(s.join_halves_a or 0) >= 0:
        raise ValueError(f"join_halves_a {s.join_halves_a}: a resolution in Å (0: never join the halves)")
    if not 1 <= int(s.nref) <= MAX_NREF:
        raise ValueError(f"nref {s.nref}: 1 (one reference) to {MAX_NREF}")
    join_refusal(s)
    ctf_check(project, sj, s)
    ins = [sj]
    rj = project.job(reference) if reference not in (None, "", 0, "0", "none") else None
    if rj is not None and s.reference_map:
        raise ValueError("give a reference job or reference_map, not both")
    if rj is not None:
        ins.append(rj)
    if s.reference_map and not os.path.isfile(project.abs(s.reference_map)
                                              if not os.path.isabs(s.reference_map) else s.reference_map):
        raise ValueError(f"reference_map: {s.reference_map} not found")
    return project.new_job("SubtomoRefine", dict(params_of(s), subvolumes=sj.id,
                                                 reference=None if rj is None else rj.id), ins,
                           label or f"{s.sym}_on{sj.id:03d}")


# ------------------------------------------------------------------------------------------------ the CTF
CTF_MODELS = ("off", "raw", "flipped")
CTF_HAND = -1.0             # defocus = U_t + hand x depth for defocus_um / ctf_file (RELION's and Celeris's default)


def _ctf_mode(s) -> str:
    m = str(s.ctf_model or "off").strip().lower()
    if m not in CTF_MODELS:
        raise ValueError(f"ctf_model {s.ctf_model!r}: off (the missing wedge alone), raw (tomograms not CTF-corrected) "
                         "or flipped (tomograms of phase-flipped tilts)")
    return m


def defocus_values(text, tomos) -> dict:
    """defocus_um -> {tomogram number: defocus (Å)}: "" none; one value for every tomogram; one per tomogram in
    ascending number; or tomogram:value pairs."""
    import re
    t = str(text or "").strip()
    if not t:
        return {}
    parts = [p for p in re.split(r"[,;\s]+", t) if p]
    tomos = sorted(int(k) for k in tomos)
    try:
        if all(":" in p for p in parts):
            out = {int(a): float(v) for a, v in (p.split(":", 1) for p in parts)}
        elif any(":" in p for p in parts):
            raise ValueError("mixed")
        else:
            v = [float(p) for p in parts]
            if len(v) == 1:
                out = {k: v[0] for k in tomos}
            elif len(v) == len(tomos):
                out = dict(zip(tomos, v))
            else:
                raise ValueError(f"{len(v)} values for {len(tomos)} tomograms")
    except ValueError as e:
        raise ValueError(f"defocus_um {text!r}: one value (µm), one per tomogram in the order of their numbers "
                         f"({', '.join(map(str, tomos))}), or tomogram:value pairs ({e})") from None
    for k, v in out.items():
        if not (math.isfinite(v) and 0 < v < 100):
            raise ValueError(f"defocus_um: tomogram {k}: {v} µm (underfocus, > 0)")
    return {k: v * 1e4 for k, v in out.items()}


def read_ctf_file(path: str) -> dict:
    """ctf_file -> {tomogram: (tilt_deg (T,), defocus Å (T,), pre-exposure e/Å² (T,))}, tilts in ascending order."""
    rows: dict = {}
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            v = line.replace(",", " ").split()
            try:
                x = [float(a) for a in v]
            except ValueError:
                raise ValueError(f"ctf_file {path} line {ln}: {line!r} - numbers: tomogram tilt_deg defocus_um "
                                 "[pre_exposure_e]") from None
            if len(x) not in (3, 4) or not x[2] > 0 or abs(x[1]) > 90:
                raise ValueError(f"ctf_file {path} line {ln}: {line!r} - tomogram tilt_deg (-90 .. 90) defocus_um "
                                 "(> 0) [pre_exposure_e]")
            rows.setdefault(int(x[0]), []).append((x[1], x[2] * 1e4, x[3] if len(x) == 4 else 0.0))
    if not rows:
        raise ValueError(f"ctf_file {path}: no values")
    out = {}
    for k, r in rows.items():
        a = np.array(sorted(r))
        out[k] = (a[:, 0], a[:, 1], a[:, 2])
    return out


def _ctf_path(project, p: str) -> str:
    p = str(p or "").strip()
    return p if not p or os.path.isabs(p) else project.abs(p)


def _tilt_series(project, S, reader=None, log=None):
    """(the picks' tilt-series set or None, {tomogram number: series index}, tomo_io.image_frame_angles' result): the
    crop job's own (picks on a Celeris series), else a Dynamo import's linked Reconstruct tomograms job
    (TomoImportDynamo series); its astigmatism angles in the image frame for a reader made with ctf_angle_read 2 (a
    crop made before CTF_ANGLE_MODEL 2 copied an older TomoMotionCtf's strip-frame angles)."""
    from .subvol_job import picks_root
    from .tomo_io import TiltSeriesSet, image_frame_angles
    idx = {int(k): int(v["series"]) for k, v in S.tomograms.items() if v.get("series") is not None}
    if not idx:
        return None, {}, None
    ts = None
    try:
        if S.job.find("tilt_series.json"):
            ts = TiltSeriesSet.load(project, S.job)
        else:
            root = picks_root(project, project.job(int(S.job.params["picks"])))
            if root.type == "TomoImportDynamo" and root.params.get("series"):
                ts = TiltSeriesSet.load(project, int(root.params["series"]))
    except ValueError:
        pass
    if ts is None:
        return None, {}, None
    angles = image_frame_angles(project, ts, reader=reader, log=log) if reader is not None else None
    return ts, idx, angles


def ctf_check(project, sj, s):
    """At make: ctf_model known; raw / flipped need a source of the defocus (a tilt series is checked when the job runs:
    whether it has CTF fits)."""
    m = _ctf_mode(s)
    if m == "off":
        return
    p = _ctf_path(project, s.ctf_file)
    if p and not os.path.isfile(p):
        raise ValueError(f"ctf_file: {s.ctf_file} not found")
    from .subvol_job import SubvolSet
    try:
        tomos = SubvolSet(project, sj).tomograms
    except ValueError:                                  # the crop job has not run yet: checked when this one runs
        tomos = None
    if str(s.defocus_um or "").strip() and tomos is not None:
        defocus_values(s.defocus_um, tomos.keys())
    if not p and not str(s.defocus_um or "").strip():
        linked = tomos is None or any(v.get("series") is not None for v in tomos.values())
        if not linked:
            raise ValueError(f"ctf_model {m} needs the tomograms' defocus: give defocus_um (µm, one value or one per "
                             f"tomogram) or a ctf_file of per-tilt values - {sj.name}'s tomograms have no tilt series "
                             "with CTF fits")


def series_tilt_ctf(ts, i: int):
    """sta3d.TiltCTF of tilt series i of the set ts (its enabled tilts' geometry, CTF fits, pre-exposure, scale, hand,
    optics; a tilt without CTF values is refused, as TomoReconstruct and TomoExtract refuse it). ctf3d reads a tilt's
    defocus as the tomogram origin's (defocus of X = U_t + hand x [A X]_z), so a strip fit recorded as the image
    centre's (tomo_io.CTF_AT_MODEL, `ctf_at`) is carried there (ctf_origin_offset), as TomoExtract and TomoCtfRefine
    read it; a series without the record is read as it is."""
    from .sta3d import TiltCTF
    from .tomo_extract import ctf_scale
    from .tomo_io import ctf_origin_offset
    from .tomo_reconstruct import no_ctf_why, tilts_without_ctf
    ser = ts.series[i]
    rows, A, sh = ts.geometry(i)
    bad = tilts_without_ctf(ts, rows)           # (one NaN defocus made the whole 3D CTF of every particle NaN)
    if bad.any():
        raise ValueError(f"{ser.get('name')}: {int(bad.sum())} tilts have no CTF values (tilt angles "
                         f"{', '.join(f'{a:g}' for a in np.asarray(ts.tilts['tilt_deg'])[rows][bad][:6])})"
                         f"{no_ctf_why(ts, rows, bad)}: leave "
                         f"them out (TomoAlign exclude), give their defocus, or set ctf_model off")
    df = np.stack([ts.column("defocus_u")[rows], ts.column("defocus_v")[rows],
                   ts.column("defocus_angle")[rows]], 1).astype(np.float64)
    df[:, :2] += ctf_origin_offset(ser, A, sh)[:, None]
    pre = np.nan_to_num(np.asarray(ts.tilts["pre_exposure"], np.float64)[rows])
    return TiltCTF(np.asarray(A, np.float64), df, pre, ctf_scale(ts, rows), float(ser.get("hand", -1)),
                   float(ser.get("kv", 300.0)), float(ser.get("cs_mm", 2.7)), float(ser.get("amp_contrast", 0.1)))


def ctf_setup(project, S, s, log, reader=None) -> tuple[list, np.ndarray, dict] | None:
    """The 3D CTF's tilts (sta3d.TiltCTF list), each particle's index into them, and a description for the summary;
    None for ctf_model off. Per tomogram, in this order: its tilt series' CTF fits (geometry, defocus, astigmatism,
    pre-exposure, scale, hand, optics), ctf_file's tilts (about y), defocus_um with the series' geometry and
    pre-exposure when linked, else the particle's wedge range (ytilt min .. max) in tilt_step_deg with dose_per_tilt_e
    in a dose-symmetric order. A tomogram without any of them is refused."""
    from .sta3d import TiltCTF, ry_tilts
    from .tomo_extract import ctf_scale
    mode = _ctf_mode(s)
    if mode == "off":
        return None
    n = S.n
    tomo = np.asarray(S.tomo, np.int64)
    wix = np.asarray(S.cols["wedge"], np.int64)
    ts, sidx, angles = _tilt_series(project, S, reader, log=lambda m: log(f"[ctf] {m}"))
    user = defocus_values(s.defocus_um, S.tomograms.keys())
    fp = _ctf_path(project, s.ctf_file)
    fvals = read_ctf_file(fp) if fp else {}
    kv, cs, amp = float(s.kv), float(s.cs_mm), float(s.amp_contrast)
    if not (kv > 0 and cs >= 0 and 0 <= amp < 1):
        raise ValueError(f"kv {kv}, cs_mm {cs}, amp_contrast {amp}: kv > 0, cs_mm >= 0, 0 <= amp_contrast < 1")
    tilts, key, about, missing, warnings = [], np.full(n, -1, np.int64), {}, [], []
    for k in sorted(set(tomo.tolist())):
        sel = np.flatnonzero(tomo == k)
        ser = ts.series[sidx[k]] if ts is not None and k in sidx else None
        if ser is not None and ser.get("ctf"):
            tc = series_tilt_ctf(ts, sidx[k])
            src = f"tilt series {ser.get('name')} (its CTF fits)"
            if k in user or k in fvals:
                log(f"[ctf] tomogram {k}: the tilt series' CTF fits are used; the defocus given for it is not")
            key[sel] = len(tilts)
            tilts.append(tc)
        elif k in fvals:
            th, df, pre = fvals[k]
            tc = TiltCTF(ry_tilts(th), np.stack([df, df, np.zeros_like(df)], 1), pre, None, CTF_HAND, kv, cs, amp)
            src = f"ctf_file ({len(th)} tilts {th.min():g} .. {th.max():g} deg)"
            for w in np.unique(wix[sel]):
                wd = S.wedges[int(w)]
                if wd.normals is None and int(wd.ftype) == 1 and mirrored_tilts(th, wd.ymin, wd.ymax):
                    warnings.append(f"ctf_file: tomogram {k}'s tilts ({th.min():g} .. {th.max():g} deg) are the mirror "
                                    f"of its table wedge ({wd.ymin:g} .. {wd.ymax:g} deg): the file's tilt sign looks "
                                    "opposite to the table's (a tilt theta is Ry(theta), Dynamo's ytilt) - the CTF's "
                                    "defocus gradient and support are then mirrored; negate the file's tilts if so")
                    break
            key[sel] = len(tilts)
            tilts.append(tc)
        elif k in user:
            if ser is not None:                       # the series' tilts and doses, the given defocus
                rows, A, _ = ts.geometry(sidx[k])
                pre = np.nan_to_num(np.asarray(ts.tilts["pre_exposure"], np.float64)[rows])
                T = len(rows)
                tc = TiltCTF(np.asarray(A, np.float64), np.tile([user[k], user[k], 0.0], (T, 1)), pre, None,
                             float(ser.get("hand", -1)), kv, cs, amp)
                src = f"defocus_um {user[k] / 1e4:g} µm on tilt series {ser.get('name')}'s {T} tilts"
                key[sel] = len(tilts)
                tilts.append(tc)
            else:                                     # the wedge's range, per distinct wedge of the tomogram
                for w in np.unique(wix[sel]):
                    ws = sel[wix[sel] == w]
                    wd = S.wedges[int(w)]
                    if wd.normals is not None or int(wd.ftype) != 1 or not wd.ymax > wd.ymin:
                        raise ValueError(f"ctf_model {mode}: tomogram {k}'s wedge (ftype {wd.ftype}, ytilt "
                                         f"{wd.ymin:g} .. {wd.ymax:g}) is not a single tilt range about y: give its "
                                         "tilts in a ctf_file")
                    step = float(s.tilt_step_deg)
                    if not step > 0:
                        raise ValueError(f"tilt_step_deg {s.tilt_step_deg}: > 0")
                    th = np.arange(float(wd.ymin), float(wd.ymax) + 1e-6, step)
                    order = np.lexsort((-np.sign(th), np.abs(th)))      # dose-symmetric: |tilt| ascending, + first
                    pre = np.zeros(len(th))
                    pre[order] = np.arange(len(th)) * max(0.0, float(s.dose_per_tilt_e))
                    tc = TiltCTF(ry_tilts(th), np.tile([user[k], user[k], 0.0], (len(th), 1)), pre, None, CTF_HAND,
                                 kv, cs, amp)
                    key[ws] = len(tilts)
                    tilts.append(tc)
                src = (f"defocus_um {user[k] / 1e4:g} µm, tilts of the wedge in {float(s.tilt_step_deg):g} deg steps"
                       + (f", {float(s.dose_per_tilt_e):g} e/Å² per tilt (dose-symmetric order)"
                          if float(s.dose_per_tilt_e) > 0 else ", no dose weighting"))
        else:
            missing.append(k)
            continue
        about[str(k)] = src
    if missing:
        raise ValueError(f"ctf_model {mode}: no defocus for tomogram{'s' * (len(missing) > 1)} "
                         f"{', '.join(map(str, missing))} - give defocus_um or a ctf_file, or link the tomograms to "
                         "a tilt series with CTF fits")
    alldf = np.concatenate([t_.defocus[:, :2].ravel() for t_ in tilts]) / 1e4
    info = dict(model=mode, sources=about, defocus_um=[round(float(alldf.min()), 3), round(float(alldf.max()), 3)],
                tilts=sorted({len(t_.A) for t_ in tilts}),
                warnings=warnings + list((angles or {}).get("warnings") or []))
    if angles:
        info["ctf_angles_turned"] = angles
    return tilts, key, info


# ------------------------------------------------------------------------------------------------ the particles
class _Spill:
    """The cubes cut again during a run (index -> float16 cube) on disk, not in host RAM: one memory-mapped .npy of
    (n, b, b, b) float16 in `folder`, made at the first cut (a sparse file: only cut cubes take space; 50k cubes of 64
    voxels would be ~26 GB of RAM as a dict). Without a folder (tests, tools) a dict as before."""

    def __init__(self, shape, folder: str | None = None):
        self.shape, self.folder = shape, folder
        self.path = None if folder is None else os.path.join(folder, "recrop_cubes.npy")
        self.mm = None
        self.has = np.zeros(shape[0], bool)
        self.mem: dict = {}

    def __bool__(self) -> bool:
        return bool(self.has.any())

    def __len__(self) -> int:
        return int(self.has.sum())

    def __setitem__(self, i: int, cube) -> None:
        if self.path is None:
            self.mem[int(i)] = np.asarray(cube, np.float16)
        else:
            if self.mm is None:
                os.makedirs(self.folder, exist_ok=True)
                self.mm = np.lib.format.open_memmap(self.path, mode="w+", dtype=np.float16, shape=self.shape)
            self.mm[int(i)] = np.asarray(cube, np.float16)
        self.has[int(i)] = True

    def get(self, i: int):
        if not self.has[int(i)]:
            return None
        return self.mem[int(i)] if self.mm is None else np.asarray(self.mm[int(i)])

    def close(self) -> None:
        """Removes the file (the cubes are the run's working copies; the poses hold the new centres)."""
        self.mm, self.mem = None, {}
        self.has[:] = False
        if self.path and os.path.exists(self.path):
            try:
                os.remove(self.path)
            except OSError:
                pass


class Particles:
    """The subtomograms of a SubvolSet as sta3d.align / average read them (shape; [slice | indices] -> float32 CPU
    tensor), with the cubes cut again during the run (`over`: index -> float16 cube, kept in a memory-mapped file in
    `spill`, the job's data folder) in place of the crop job's."""

    def __init__(self, S, spill: str | None = None):
        self.S = S
        self.shape = (S.n, S.box, S.box, S.box)
        self.over = _Spill(self.shape, spill)

    def close(self) -> None:
        self.over.close()

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, k) -> torch.Tensor:
        if isinstance(k, slice):
            idx = np.arange(self.shape[0])[k]
        elif torch.is_tensor(k):
            idx = k.detach().cpu().numpy()
        else:
            idx = np.asarray(k)
        one = idx.ndim == 0
        idx = np.atleast_1d(idx).astype(np.int64)
        v = self.S.get(idx) if len(idx) else torch.zeros((0,) + self.shape[1:])
        if self.over:
            for j in np.flatnonzero(self.over.has[idx]).tolist():
                v[j] = torch.from_numpy(self.over.get(int(idx[j])).astype(np.float32))
        return v[0] if one else v


def half_sets(S) -> tuple[np.ndarray, str]:
    """(half set 1 / 2 per particle, rule): the picks' own subsets when every particle has one ("kept"), else the two
    x halves of each tomogram ("x_halves": left and right of its median x - overlapping boxes of neighbours stay in
    one half; a tomogram with one particle: by its uid, jobs.uid_half)."""
    from .jobs import uid_half
    sub = np.asarray(S.subset, np.int64)
    if len(sub) and np.isin(sub, (1, 2)).all():
        return sub.astype(np.int8), "kept"
    x = np.asarray(S.cols["x_a"], np.float64)
    tomo = np.asarray(S.tomo)
    h = np.zeros(len(x), np.int8)
    for k in np.unique(tomo):
        i = np.flatnonzero(tomo == k)
        if len(i) == 1:
            h[i] = 1 + uid_half(S.uid[i])
            continue
        o = i[np.argsort(x[i], kind="stable")]
        h[o[: len(o) // 2]] = 1
        h[o[len(o) // 2:]] = 2
    return h, "x_halves"


def start_classes(S, halves: np.ndarray, K: int, seed: int) -> tuple[np.ndarray, str]:
    """(starting class per particle, 0-based; rule) of a multireference run: the picks' Dynamo class (column 22,
    dyn_class) when its values are exactly 1 .. K ("dynamo_class": a table classified before), else each half set split
    into K random subsets of equal size (+-1) by `seed` ("random": the halves drawn independently, so no class is the
    same particles in both)."""
    n = len(halves)
    dc = np.asarray(S.cols.get("dyn_class", np.full(n, -1)), np.int64)
    if K > 1 and len(dc) == n and set(np.unique(dc).tolist()) == set(range(1, K + 1)):
        return dc - 1, "dynamo_class"
    rng = np.random.default_rng(int(seed))
    cls = np.zeros(n, np.int64)
    for h in (1, 2):
        i = np.flatnonzero(np.asarray(halves) == h)
        cls[i] = rng.permutation(len(i)) % K
    return cls, "random"


def _read_map(path: str):
    from .maputil import read_mrc
    v, ap = read_mrc(path)
    if not ap or ap <= 0:
        raise ValueError(f"{path}: no pixel size in the header")
    return v, float(ap)


def _resolve(project, ref, kind: str, cls: int = 0):
    """(volume, pixel size, name, job or None) of a setting naming a job (its map or mask; class cls) or an .mrc
    file."""
    from .jobinputs import map_paths, parse_ref
    r = str(ref).strip()
    if r.lower().endswith((".mrc", ".map", ".mrcs")) or os.path.sep in r:
        p = r if os.path.isabs(r) else project.abs(r)
        v, ap = _read_map(p)
        return v, ap, p, None
    jr, c = parse_ref(r)
    cls = c or cls
    j = project.job(jr)
    if kind == "mask":
        p = map_paths(j, cls)["mask"]
        if not p:
            raise ValueError(f"mask: {j.name} holds no mask (a MaskCreate job, or a refinement that wrote mask.mrc)")
        v, ap = _read_map(p)
        return v, ap, p, j
    from .jobs import _reference_map
    v, ap, p = _reference_map(j, cls)
    return v, float(ap), p, j


def alignment_mask(project, spec: str, b: int, apix: float, dev) -> tuple[torch.Tensor, str, float]:
    """(mask on the subtomograms' grid, description, its radius in px for the sphere / the radius holding 99 % of
    its weight otherwise)."""
    from .abinitio import sphere_mask
    from .jobs import map_to_box
    m = str(spec or "auto").strip()
    if m.lower() in ("", "auto", "none", "sphere"):
        r = MASK_RADIUS * b
        e = max(2.0, MASK_EDGE * b)
        return sphere_mask(b, r, e, dev).float(), f"soft sphere, radius {r:g} + {e:g} px", r + e / 2
    v, ap, name, _ = _resolve(project, m, "mask")
    mk = map_to_box(v, ap, b, apix).to(dev).float().clamp_(0, 1)
    if float(mk.sum()) <= 0:
        raise ValueError(f"mask {name}: empty on the subtomograms' grid ({b}^3 at {apix:g} Å)")
    rr = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    R = torch.sqrt(rr[:, None, None] ** 2 + rr[None, :, None] ** 2 + rr[None, None, :] ** 2)
    o = torch.argsort(R.reshape(-1))
    cw = torch.cumsum(mk.reshape(-1)[o], 0)
    k = int(torch.searchsorted(cw, 0.99 * cw[-1]))
    return mk, f"{name} (resampled to {b}^3 at {apix:g} Å)", float(R.reshape(-1)[o][min(k, len(o) - 1)])


def _map_resolution(project, j) -> float | None:
    if j is None:
        return None
    from .tomo_refine import working_resolution   # (a TomoRefine3D: its last iteration's mask's, as before its
    return working_resolution(project.summary_of(j) or {}) or None     # headline moved to the whole map's mask)


def _lowpass(v: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    from .sta3d import band
    b = v.shape[-1]
    w = band(b, apix, float(res_a), 0.0, v.device)
    w[0, 0, 0] = 1.0                                        # (band removes the mean: keep it here)
    return torch.fft.irfftn(torch.fft.rfftn(v.float()) * w, s=v.shape)


def fsc_stats(h1, h2, mask, box_a: float, thr: float) -> tuple[torch.Tensor, float, float]:
    """(corrected masked FSC, its resolution at thr (Å), mean FSC over the fixed BAND of Nyquist)."""
    from . import abinitio as ab
    f = ab.corrected_masked_fsc(h1, h2, mask)
    res = float(ab.resolution_from_fsc(f, box_a, thr=thr))
    b = h1.shape[-1]
    lo, hi = int(round(BAND[0] * b / 2)), int(round(BAND[1] * b / 2))
    fv = torch.as_tensor(f).float().cpu().numpy()[lo:hi + 1]
    return f, res, float(np.nanmean(fv)) if np.isfinite(fv).any() else float("nan")


def weighted(v: torch.Tensor, fsc) -> torch.Tensor:
    """v filtered by sqrt(2 FSC / (1 + FSC)) per shell (the gold-standard map's weighting)."""
    from .covmodes import shell_filter
    f = torch.as_tensor(fsc).float().to(v.device).nan_to_num(0).clamp(0, 1)
    return shell_filter(v[None].float(), torch.sqrt(2 * f / (1 + f)))[0]


def solvent_mask_edges(res_a: float, apix: float, box_a: float | None = None) -> tuple[float, float, float]:
    """(extension, soft edge, low-pass) in Å of the final solvent mask (masking.auto_mask) at resolution res_a.
    auto_mask's defaults (3 Å of ones, a 6 Å cosine edge, the map low-passed to 1.5 x res at least 8 Å, at most a quarter of the box but never below 15 Å) are
    single-particle numbers: 3-6 voxels at ~1 Å/px, but at 5.28 Å/px one voxel of edge, whose spectrum reaches every
    shell, around a shape that follows the average to 15 Å while its FSC crossed at 26 Å. The mask multiplies both
    halves and is made from their sum, so its sharp edge and its detail past the resolution correlate the halves by
    themselves (EMPIAR-11344: corrected 16 Å, tight 10.6 Å, the curve rising to 0.5 at Nyquist). Here:
    soft edge = max(6 Å, SOLVENT_SOFT_VOX voxels, res_a) - a cosine edge at least as wide as the finest detail the
    halves agree on, so its own spectrum falls off by the resolution; extension = max(3 Å, SOLVENT_EXT_VOX voxels,
    res_a / 2); low-pass = max(auto_mask's own rule, res_a) - the shape no finer than the halves agree (box_a: auto_mask's rule at the map's resolution,
    masking.lowpass_for; without it the old 15 Å cap). At 1 Å/px and 3 Å these are auto_mask's defaults (3 / 6 Å, 8 Å)."""
    soft = max(6.0, SOLVENT_SOFT_VOX * apix, res_a)
    ext = max(3.0, SOLVENT_EXT_VOX * apix, 0.5 * res_a)
    from .masking import lowpass_for
    lp = max(lowpass_for(res_a, box_a) if box_a else min(15.0, max(8.0, 1.5 * res_a)), res_a)
    return float(ext), float(soft), float(lp)


def mask_leak_guard(corrected, loose, thr: float = 0.143) -> dict | None:
    """None, or the band where the corrected tight-mask FSC lies more than LEAK_GAP above the loose-mask FSC for at
    least LEAK_SHELLS shells in a row before the corrected curve's first crossing below thr: {shells: [first, last],
    max_gap, crossing_shell}. A tight mask removes solvent noise and raises the curve a little; a gap that wide over
    a band is correlation the mask makes (its edge across density, its shape from both halves' sum). It can also fire
    on genuine data: with noise power proportional to the mask's volume, F = x / (x + V) per shell, a loose mask V times
    the tight one's volume gives an ideal gap of up to (sqrt(V) - 1) / (sqrt(V) + 1) - 0.38 at V = 5, which the fixed
    19 + 15 Å loose shell reaches about a small particle (test_fsc_guards pins it). Then the loose crossing is reported:
    conservative, not wrong; a mask of the user's own (MaskCreate) avoids it."""
    c = np.nan_to_num(np.asarray(torch.as_tensor(corrected).float().cpu(), float), nan=0.0)
    lo = np.nan_to_num(np.asarray(torch.as_tensor(loose).float().cpu(), float), nan=0.0)
    below = np.flatnonzero(c[1:] < thr)
    kc = int(below[0]) + 1 if len(below) else len(c)
    best, run = None, []
    for k in range(1, kc):
        if c[k] - lo[k] > LEAK_GAP:
            run.append(k)
            if len(run) >= LEAK_SHELLS and (best is None or len(run) > best[1] - best[0] + 1):
                best = (run[0], run[-1])
        else:
            run = []
    if best is None:
        return None
    gap = float((c[best[0]:best[1] + 1] - lo[best[0]:best[1] + 1]).max())
    return dict(shells=[int(best[0]), int(best[1])], max_gap=round(gap, 3), crossing_shell=int(kc),
                gap_threshold=LEAK_GAP)


PRE_SPLIT_CLASSES = ("The starting classes are the input table's Dynamo classes, assigned before the half-set split "
                     "against references made from both half sets: each half set's first class maps share those "
                     "references' noise, and a hard classification tends to keep that first partition, so the half "
                     "sets' class maps can agree without the particles differing. Neither the per-class FSC nor the "
                     "class reproducibility tests independence (a random start - a table without classes 1 to nref - "
                     "does).")


CTF_ZERO_NOTE = ("In tomograms that are not CTF-corrected (this job applies no CTF) the half-map FSC also falls to "
                 "zero at the first CTF zero and rises again past it, so the rise may come from the CTF and not the "
                 "mask.")


CTF_STANDING_NOTE = ("ctf_model {model}: the half maps share the stated CTF model and defocus, so the half-map FSC "
                     "past the first CTF zero does not test them (a wrong model, defocus or tilt sign gives both halves "
                     "the same error and can still raise the FSC); only an independent map or model checks the "
                     "resolution there.")
MIRROR_TOL_DEG = 2.0        # ctf_file: a tilt range within this of the table wedge's mirror (and not of the wedge itself)


def mirrored_tilts(th, ymin: float, ymax: float, tol: float = MIRROR_TOL_DEG) -> bool:
    """A ctf_file's tilts th (deg) span the mirror of an asymmetric table wedge (ymin .. ymax) rather than the wedge:
    the file's tilt sign is the opposite of the table's (Dynamo's ytilt, Ry(theta))."""
    lo, hi = float(np.min(th)), float(np.max(th))
    if abs(ymin + ymax) <= 2 * tol:                    # a symmetric wedge cannot tell the sign
        return False
    same = max(abs(lo - ymin), abs(hi - ymax))
    mirror = max(abs(lo + ymax), abs(hi + ymin))
    return mirror <= tol < same


CTF_MODEL_NOTE = ("This job modelled the CTF (ctf_model raw / flipped): a rise past the crossing can also come from a "
                  "defocus, tilt geometry or hand that does not match the tomograms, or from the wrong one of raw and "
                  "flipped.")


def ctf_zero_note(warnings: list, ctf: bool = False) -> list:
    """The FSC set's warnings with CTF_ZERO_NOTE (ctf False: no CTF modelled) or CTF_MODEL_NOTE added to each one about
    a curve that rises again past its crossing (fscset.set_warnings: its causes are single-particle ones - a mask edge,
    content given to both halves)."""
    note = CTF_MODEL_NOTE if ctf else CTF_ZERO_NOTE
    return [f"{w} {note}" if "rises again past its" in str(w) and note not in str(w) else w for w in warnings]


def cut_after(fsc, box_a: float, res_a: float) -> torch.Tensor:
    """fsc (per shell) with every shell finer than res_a (Å) set to 0: the map's weighting stops at the reported
    crossing, whatever the curve does past it (a curve that rises again would sharpen noise)."""
    f = torch.as_tensor(fsc).float().cpu().nan_to_num(0).clone()
    if res_a and math.isfinite(res_a) and res_a > 0:
        k = torch.arange(len(f), dtype=torch.float32)
        f[k > box_a / res_a + 1e-3] = 0
    return f


def join_low(h1: torch.Tensor, h2: torch.Tensor, k_join: float) -> list:
    """[h1, h2] with every Fourier shell below k_join (shells of the box: box_a / join_halves_a) replaced by the two
    maps' average there (RELION's --low_resol_join_halves): above it each keeps its own."""
    b = h1.shape[-1]
    dev = h1.device
    kz = torch.fft.fftfreq(b, device=dev)[:, None, None] * b
    ky = torch.fft.fftfreq(b, device=dev)[None, :, None] * b
    kx = torch.fft.rfftfreq(b, device=dev)[None, None, :] * b
    lo = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2) < float(k_join)
    F1, F2 = torch.fft.rfftn(h1.float()), torch.fft.rfftn(h2.float().to(dev))
    m = 0.5 * (F1 + F2)
    F1, F2 = torch.where(lo, m, F1), torch.where(lo, m, F2)
    return [torch.fft.irfftn(F, s=h1.shape).float() for F in (F1, F2)]


def references(h1, h2, fsc, gold: bool, k_join: float = 0.0) -> list:
    """The two alignment references from the half averages: each half's own (gold standard) or their mean, weighted
    per shell by sqrt(2 FSC / (1 + FSC)) of the half-map FSC when REF_FSC_WEIGHT (the low-pass comes on top). k_join
    > 0 (gold standard): the shells below it are the halves' average in both (`join_low`)."""
    rs = [h1, h2] if gold else [0.5 * (h1 + h2)] * 2
    if REF_FSC_WEIGHT and fsc is not None:
        rs = [weighted(r, fsc) for r in rs] if gold else [weighted(rs[0], fsc)] * 2
    if gold and k_join > 0:
        rs = join_low(rs[0], rs[1], k_join)
    return rs


def class_starts(base: torch.Tensor, maps: list, cnt, mask: torch.Tensor, apix: float, res_a: float) -> list:
    """The K starting references of one half set when a starting map is given: base plus each start class's deviation
    from the particle-weighted mean of the class averages `maps` (counts cnt), low-passed to res_a and scaled by
    |base| / |mean| in the mask (the map and the averages need not share a scale). Distinct references, all base's
    shape; an empty class gets base alone."""
    cnt = np.asarray(cnt, np.float64)
    if cnt.sum() <= 0:
        return [base] * len(maps)
    mean = sum(float(c) * m for c, m in zip(cnt, maps)) / float(cnt.sum())
    ml = _lowpass(mean, apix, res_a)
    sc = float((base * mask).norm()) / max(float((ml * mask).norm()), 1e-30)
    return [base if cnt[k] <= 0 else base + sc * _lowpass(m - mean, apix, res_a) for k, m in enumerate(maps)]


def separation_keep(Xr: np.ndarray, tomo: np.ndarray, cc: np.ndarray, dist_a: float,
                    halves: np.ndarray | None = None) -> np.ndarray:
    """Particles kept by a separation of dist_a Å in each tomogram and half set: greedy by cc, a particle closer than
    dist_a to a kept one of its own half is left out. Within a half only: each half's scores come from its own
    reference, so comparing them across halves would let one half's alignment decide what the other averages (and
    pairs across the split are the cross-half check's, `cross_half_close`)."""
    keep = np.ones(len(Xr), bool)
    if dist_a <= 0 or not len(Xr):
        return keep
    from scipy.spatial import cKDTree
    grp = np.asarray(tomo, np.int64) * 4 + (0 if halves is None else np.asarray(halves, np.int64))
    for k in np.unique(grp):
        i = np.flatnonzero(grp == k)
        tree = cKDTree(Xr[i])
        out = np.zeros(len(i), bool)
        for j in np.argsort(-np.nan_to_num(cc[i], nan=-np.inf), kind="stable"):
            if out[j]:
                continue
            nb = tree.query_ball_point(Xr[i[j]], dist_a)
            for m in nb:
                if m != j:
                    out[m] = True
        keep[i[out]] = False
    return keep


def cross_half_close(X: np.ndarray, tomo: np.ndarray, half: np.ndarray, dist: float) -> np.ndarray:
    """Particles with a particle of the other half set within dist (Å) in the same tomogram."""
    from .tomo_refine import cross_half_close as chc
    return chc(X, tomo, half, dist)


# ------------------------------------------------------------------------------------------------ cutting again
class Recrop:
    """Cuts particles again from their tomograms about a new centre (subvol_job's rules: integer crop at the voxel
    nearest to the centre, Fourier-binned, normalised as the crop job did). The first crop's centre voxel c0 and each
    tomogram's voxel size come from the crop job's picks (subvol_job._groups), read when first needed."""

    def __init__(self, project, S, dev, log=print):
        self.project, self.S, self.dev, self.log = project, S, dev, log
        self.c0 = None
        self.a = None
        self.paths: dict = {}
        self.failed = None

    def _setup(self):
        from . import subvol_job as svj
        from .dynamo_io import nearest_voxel
        warns: list = []
        groups, _, _ = svj._groups(self.project, self.project.job(int(self.S.job.params["picks"])), warns.append)
        n = self.S.n
        c0 = np.zeros((n, 3), np.int64)
        a = np.zeros((n, 3), np.float64)
        found = np.zeros(n, bool)
        pos = {(int(k), int(u)): i for i, (k, u) in enumerate(zip(self.S.tomo, self.S.uid))}
        for g in groups:
            self.paths[int(g["key"])] = g["path"]
            v = np.asarray(g["centres"], np.float64)
            for j, u in enumerate(np.asarray(g["cols"]["uid"], np.int64)):
                i = pos.get((int(g["key"]), int(u)))
                if i is not None:
                    c0[i] = nearest_voxel(v[j:j + 1])[0]
                    a[i] = np.asarray(g["apix"], np.float64)[::-1]           # x y z
                    found[i] = True
        if not found.all():
            raise ValueError(f"{int((~found).sum())} particles not found among the crop job's picks")
        self.c0, self.a = c0, a

    def ready(self) -> bool:
        if self.c0 is None and self.failed is None:
            try:
                self._setup()
            except Exception as e:                                   # noqa: BLE001 - re-cropping is optional
                self.failed = f"{type(e).__name__}: {e}"
                self.log(f"[subtomo] warning: particles cannot be cut again from their tomograms ({self.failed}): "
                         "shifts stay within the first crops' bounds")
        return self.c0 is not None

    def cut(self, idx: np.ndarray, centres: np.ndarray, store: Particles) -> np.ndarray:
        """Cut particles idx at centres (tomogram voxels x y z) into store.over; returns the indices cut (the others
        would leave the tomogram)."""
        from . import subvol_job as svj
        from .jobspec import settings_of as _so
        from .subvolumes import crop_many
        cs = _so(self.S.job, svj.SubvolSettings)
        done = []
        tomo = np.asarray(self.S.tomo)[idx]
        for k in np.unique(tomo):
            sel = idx[tomo == k]
            cen = centres[tomo == k]
            vol, fh = svj.open_tomogram(self.paths[int(k)])
            try:
                cubes, kept = crop_many(vol, cen, self.S.box, self.S.bin, self.dev, normalise=bool(cs.normalise),
                                        invert=bool(cs.invert), batch=32)
            finally:
                del vol
                if fh is not None:
                    fh.close()
            for j, q in enumerate(kept):
                store.over[int(sel[q])] = np.asarray(cubes[j], np.float16)
            done.append(sel[kept])
        return np.concatenate(done) if done else np.zeros(0, np.int64)


# ------------------------------------------------------------------------------------------------ Dynamo tables
class DynamoTables:
    """refined_table_ref_001_ite_NNNN.tbl in the job's dynamo/ folder: an Import from Dynamo's own rows (joined on
    tomogram and tag) with the refined angles, shifts, cc and averaged flag, every other column as imported; new rows
    (positions in the tomogram's voxels, shifts 0) for particles of other picks. New rows number the tomograms as
    Dynamo does, from 1 (column 20 = the series' index + 1), and tomograms.doc beside the tables lists them (index,
    file) - the same numbers and list as TomoExportDynamo's of this job. Tables written before that carry the series'
    0-based index and have no tomograms.doc beside them: the missing list is what tells them apart (`index_base`)."""

    DOC = "tomograms.doc"

    @staticmethod
    def index_base(folder: str) -> int:
        """What a refined table's column 20 adds to a series' index, for tables of picks that are not a Dynamo import:
        1 when the folder holds the tomogram list written with them (Dynamo's numbering), 0 for older tables (none)."""
        return 1 if os.path.isfile(os.path.join(folder, DynamoTables.DOC)) else 0

    @staticmethod
    def table_rows(t, tomo, tag) -> tuple:
        """(the table row of every particle by (tomogram, tag), "") - or (None, why) when the table cannot be the
        base: a particle without a row (picks of another table: silent, new rows are written), or a (tomogram, tag)
        that is not unique in the table or among the particles - joined on such a key a particle took another row's
        position (52 voxels off in the reproduction)."""
        tk_ = [(int(a), int(b)) for a, b in zip(np.asarray(t["tomo"]), np.asarray(t["tag"]))]
        pk_ = [(int(k), int(g)) for k, g in zip(tomo, tag)]
        key = {k: i for i, k in enumerate(tk_)}
        rows = [key.get(k) for k in pk_]
        if any(r is None for r in rows):
            return None, ""
        ps = set(pk_)
        hits = [k for k in tk_ if k in ps]                       # (the table's rows these particles join)
        if len(ps) != len(pk_) or len(set(hits)) != len(hits):
            return None, ("the imported Dynamo table's (tomogram, tag) pairs are not unique: the refined tables hold "
                          "new rows (positions in the tomograms' voxels, shifts 0) instead of the imported ones")
        return rows, ""

    @staticmethod
    def row_apix(base, per_tomogram, given: float) -> np.ndarray:
        """Å per table unit of every row, the scale of its dx / dy / dz: the import's given pixel size (its apix
        setting overrides the table), else the row's own column 36 where it has one, else its tomogram's (the
        import's median). The import reads column 36 row by row; with the tomogram's median alone a row at another
        pixel size got its refined shift in the wrong units (10.8 Å written as 21.6 Å)."""
        a = np.asarray(per_tomogram, np.float64)
        if given > 0 or "apix" not in base:
            return a
        col = np.asarray(base["apix"], np.float64)
        return np.where(col > 0, col, a)

    def __init__(self, project, job, S):
        from . import dynamo_io as dio
        from .tomo_pick import Tomogram
        self.note = ""
        self.dir = os.path.join(job.path, "dynamo")
        os.makedirs(self.dir, exist_ok=True)
        self.S = S
        n = S.n
        from .subvol_job import picks_root
        pj = project.job(int(S.job.params["picks"]))
        root = picks_root(project, pj)
        base = None
        self.a_t = np.ones(n)
        from .dynamo_import import TOMOGRAM_PICK_JOBS
        if root.type in TOMOGRAM_PICK_JOBS:
            # the table the picks' positions came with: the import's copy of the user's table, or the last table of
            # the SubtomoRefine whose refined picks these are (its dx / dy / dz agree with its picks' positions)
            p = None
            if pj.type == "SubtomoRefine":
                d = os.path.join(pj.path, "dynamo")
                tb = sorted(f for f in os.listdir(d) if f.startswith("refined_table_ref_001_ite_")) \
                    if os.path.isdir(d) else []
                p = os.path.join(d, tb[-1]) if tb else None
            else:
                d = os.path.join(pj.path, "dynamo")
                name = os.path.basename(str(pj.params.get("table") or ""))
                p = os.path.join(d, name) if name and os.path.isfile(os.path.join(d, name)) else None
                if p is None and os.path.isdir(d):
                    p = next((os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".tbl")), None)
            if p:
                t = dio.read_tbl(p)
                rows, self.note = self.table_rows(t, S.tomo, S.tag)
                if rows is not None:
                    base = t.iloc[rows].reset_index(drop=True).copy()
                    per = {int(x["tomo"]): float(x.get("table_apix") or 0)
                           for x in (project.summary_of(root).get("per_tomogram") or [])}
                    self.a_t = self.row_apix(base, [per.get(int(k)) or S.tomograms[int(k)]["apix"] for k in S.tomo],
                                             float(root.params.get("apix") or 0.0))
        self.imported = base is not None
        if base is None:                         # new rows: positions in each tomogram's voxels
            import pandas as pd
            cols = np.zeros((n, 41))
            tg = np.asarray(S.tag, np.int64)
            # (the picks' own tags when they are tags - positive and unique -, else 1 .. n: a mix of the two could
            # give one tag to two rows)
            cols[:, 0] = tg if n and (tg > 0).all() and len(np.unique(tg)) == n else np.arange(1, n + 1)
            cols[:, 1] = cols[:, 2] = 1
            for i in range(n):
                w = S.wedge(i)
                cols[i, 12] = w.ftype if w.normals is None else 1
                cols[i, 13:17] = (w.ymin, w.ymax, w.xmin, w.xmax)
            # Dynamo's tomogram numbers start at 1: a series' index + 1 (an import whose table could not be the base
            # keeps its own numbers, already Dynamo's)
            off = 0 if root.type in TOMOGRAM_PICK_JOBS else 1
            cols[:, 19] = np.asarray(S.tomo, np.int64) + off
            dio.write_doc(os.path.join(self.dir, self.DOC),
                          {int(k) + off: os.path.abspath(project.abs(str(v.get("path") or v.get("name") or k)))
                           for k, v in S.tomograms.items()})
            cols[:, 21] = 1
            self.frames = {int(k): Tomogram(torch.empty(tuple(int(x) for x in v["shape_zyx"]), device="meta"),
                                            (float(v["apix"]),) * 3, float(v.get("z_offset_a") or 0.0))
                           for k, v in S.tomograms.items()}
            cols[:, 35] = [S.tomograms[int(k)]["apix"] for k in S.tomo]
            base = pd.DataFrame(cols, columns=dio._names(cols.shape[1]))
        self.base = base
        self.d0 = base[["dx", "dy", "dz"]].to_numpy(np.float64).copy()

    def write(self, ite: int, M: np.ndarray, X: np.ndarray, disp_a: np.ndarray, cc: np.ndarray, used: np.ndarray,
              half: np.ndarray, cls: np.ndarray | None = None) -> str:
        """The table of iteration ite: poses M (n, 3, 3), refined centres X (Å) moved by disp_a (Å, x y z) from the
        picks' centres, cc, the averaged flag (used); cls (a multireference run's 0-based classes): Dynamo's ref column
        (34) = cls + 1, the reference each particle was averaged into."""
        from . import dynamo_io as dio
        t = self.base.copy()
        td, tl, nr = dio.dynamo_angles(np.asarray(M, np.float64))
        t["tdrot"], t["tilt"], t["narot"] = td, tl, nr
        t["cc"] = np.asarray(cc, np.float64)
        t["averaged"] = np.asarray(used, bool).astype(np.int64)
        t["aligned"] = 1
        if self.imported:
            dd = self.d0 + np.asarray(disp_a, np.float64) / self.a_t[:, None]
        else:
            v = np.zeros((len(X), 3))
            for k, fr in self.frames.items():
                i = np.flatnonzero(np.asarray(self.S.tomo) == k)
                if len(i):
                    # (Tomogram.to_voxel gives z y x; the table's columns are x y z - unreversed, every table
                    # of picks that were not a Dynamo import had x and z exchanged)
                    v[i] = fr.to_voxel(np.asarray(X, np.float64)[i])[:, ::-1]
            c = np.floor(v + 0.5)
            t["x"], t["y"], t["z"] = c[:, 0] + 0.5, c[:, 1] + 0.5, c[:, 2] + 0.5
            dd = v - c
        t["dx"], t["dy"], t["dz"] = dd[:, 0], dd[:, 1], dd[:, 2]
        if "annotation" in t and not self.imported:
            t["annotation"] = np.asarray(half, np.int64)
        if cls is not None and "ref" in t:
            t["ref"] = np.asarray(cls, np.int64) + 1
        p = os.path.join(self.dir, f"refined_table_ref_001_ite_{int(ite):04d}.tbl")
        dio.write_tbl(t, p + ".tmp")
        pathmap.replace(p + ".tmp", p)
        return p


# ------------------------------------------------------------------------------------------------ the figure
@themed
def rounds_figure(path: str, history: list, title_: str = ""):
    """Per iteration: resolution (FSC) and the low-pass aligned to; the mean half-map FSC in the fixed band; the share
    of particles whose pose moved more than the round's finest step; particles at the shift bound and cut again;
    seconds."""
    it = np.array([h["it"] for h in history])
    fig, axs = plt.subplots(1, 4, figsize=(15.0, 3.5))
    fig.subplots_adjust(left=0.05, right=0.98, top=top(fig, 0.8), bottom=0.16, wspace=0.32)
    a = axs[0]
    a.plot(it, [h["res"] for h in history], "o-", ms=3.5, color=T.series[0], label="FSC resolution")
    a.plot(it, [h["align_res"] for h in history], "o--", ms=3, lw=1.4, color=T.ink3, label="low-pass aligned to")
    a.set(title="Resolution (finer ↓)", xlabel="iteration", ylabel="Å")
    a.legend(loc="upper right")
    grid_y(a)
    a = axs[1]
    a.plot(it, [h["fsc_band_mean"] for h in history], "o-", ms=3.5, color=T.series[0])
    lo_a, hi_a = history[0].get("band_a", (None, None))
    a.set(title=f"Mean FSC {lo_a:.0f}-{hi_a:.0f} Å" if lo_a else "Mean FSC in the band", xlabel="iteration",
          ylabel="FSC")
    grid_y(a)
    a = axs[2]
    a.plot(it, [100 * h["moved"] for h in history], "o-", ms=3.5, color=T.series[0], label="pose moved > step")
    a.plot(it, [100 * h["at_bound"] / max(1, h["particles"]) for h in history], "o-", ms=3.5, color=T.series[1],
           label="at the shift bound")
    a.plot(it, [100 * h["recropped"] / max(1, h["particles"]) for h in history], "o-", ms=3.5, color=T.series[2],
           label="cut again")
    a.set(title="Particles per iteration", xlabel="iteration", ylabel="% of particles")
    a.set_ylim(bottom=0)
    a.legend(loc="upper right")
    grid_y(a)
    a = axs[3]
    a.bar(it, [h["seconds"] for h in history], color=T.series[0], width=0.6)
    a.set(title="Time per iteration", xlabel="iteration", ylabel="s")
    grid_y(a)
    for ax in axs:
        ax.set_xticks(it)
    title(fig, title_ or "Subtomogram averaging by round", "rounds: " + ", ".join(
        f"{r}" for r in dict.fromkeys(h["round"] for h in history)))
    fig.savefig(path)


# ------------------------------------------------------------------------------------------------ the run
@logged
@on_job_gpu
def run_subtomo_refine(project, job, log=print) -> dict:
    from dataclasses import asdict

    from . import abinitio as ab
    from . import diagnostics as dg
    from . import gpu, progress
    from . import sta3d
    from . import subvol_job as svj
    from . import validation as vl
    from .engine import cap_memory
    from .jobs import refinement_report
    from .masking import auto_mask
    from .tomo_pick import PICK_COLUMNS, euler
    from .tomo_refine import _mask_usable
    t_all = time.time()
    job = project.job(job)
    s = settings_of(job, SubtomoRefineSettings)
    tag = f"[{job.name}]"
    warns: list = []

    def warn(m):
        warns.append(m)
        log(f"{tag} warning: {m}")
    rounds = rounds_of(s.rounds)
    S = svj.load(project, int(job.params["subvolumes"]))
    n, b, apix = S.n, S.box, float(S.apix)
    if n < 2:
        raise ValueError(f"{S.job.name}: {n} subtomograms; two half sets need at least 2")
    box_a = b * apix
    nyq = 2 * apix
    join_refusal(s)
    k_join = box_a / float(s.join_halves_a) if s.gold_standard and float(s.join_halves_a or 0) > 0 else 0.0
    dev = torch.device(gpu.one_device(s.gpus))
    cap_memory(dev)
    sym = s.sym or "C1"
    ab.symmetry_ops(sym)
    store = Particles(S, spill=os.path.join(job.data_path, "subtomo"))
    wedges = [S.wedge(i) for i in range(n)]
    M0, X0 = S.poses()
    sh0 = S.shift0()                                             # Å: centre - crop centre voxel
    M = M0.astype(np.float64).copy()
    t = sh0 / apix                                               # px
    dc = np.zeros((n, 3), np.int64)                              # voxels the crop centre moved (cut again)
    halves, rule = half_sets(S)
    cc = np.zeros(n, np.float32)
    used = np.ones(n, bool)
    mask, mask_text, mask_r = alignment_mask(project, s.mask, b, apix, dev)
    over = max(1, int(s.oversample))
    K = int(s.nref or 1)
    cls = np.zeros(n, np.int64)                                  # class per particle (0-based; nref > 1)
    cls_rule = None
    if K > 1:
        cls, cls_rule = start_classes(S, halves, K, int(s.seed))
    log(f"{tag} {n:,} subtomograms of {S.job.name} (box {b}, {apix:g} Å/px), {len(rounds)} round"
        f"{'s' * (len(rounds) != 1)}, {sum(r.iterations for r in rounds)} iterations; half sets {rule} "
        f"({int((halves == 1).sum()):,} / {int((halves == 2).sum()):,}); alignment mask {mask_text}; symmetry {sym}; "
        f"{'gold standard' if s.gold_standard else 'one joint reference (gold standard off)'}"
        + (f"; {K} references per half set ({'swap: each particle to its best' if s.swap else 'no swap'}), starting "
           f"classes {cls_rule} (seed {int(s.seed)})" if K > 1 else "") + f"; on {dev}")
    ab._save_mrc(job.out("align_mask.mrc"), mask, apix)
    ctf_def = ctf_setup(project, S, s, log, reader=job)          # None: ctf_model off (the wedge alone)
    ctf_sec = [0.0]
    if ctf_def is not None:
        for w_ in ctf_def[2]["warnings"]:
            warn(w_)
        warn(CTF_STANDING_NOTE.format(model=ctf_def[2]["model"]))
        log(f"{tag} CTF: {ctf_def[2]['model']} (the 3D CTF of each particle's tilts at its own depth: alignment "
            f"template x CTF, Wiener average); defocus {ctf_def[2]['defocus_um'][0]:g} - "
            f"{ctf_def[2]['defocus_um'][1]:g} µm; " + "; ".join(f"tomogram {k_}: {v_}"
                                                                for k_, v_ in ctf_def[2]["sources"].items()))

    def ctf_at(X):
        """The particles' 3D CTFs (sta3d.CTF3D) at centres X (Å), None with ctf_model off."""
        if ctf_def is None:
            return None
        c = sta3d.CTF3D(ctf_def[0], ctf_def[1], X, apix, ctf_def[2]["model"])
        c.seconds = ctf_sec
        return c

    def avg_halves(ctf=None):
        lab = np.where(used, halves, 0)
        return sta3d.average(store, wedges, M, t, lab, sym, dev, oversample=over, ctf=ctf)

    def avg_classes(ctf=None):
        lab = np.where(used, halves, 0)
        return sta3d.average_classes(store, wedges, M, t, lab, cls, K, sym, dev, oversample=over, ctf=ctf)

    def counts():
        return [[int(((cls == k) & (halves == h) & used).sum()) for k in range(K)] for h in (1, 2)]

    def classes_step(lp_a, move):
        """A multireference iteration's classes: each half set's class averages, registered on their particle-weighted
        mean (sta3d.register_classes, in the band to lp_a), half set 2's classes renumbered to match half set 1's
        (sta3d.match_halves on the registered maps: cls of its particles, its averages, its references). move: the
        poses of each class's particles moved with its registration (when another iteration follows: the classes of a
        half set keep one frame - unregistered, classes of one population drift apart along the particle's
        least-constrained rotation, a split both half sets repeat). Returns (the averages as measured, the maps the
        references come from, r per matched class, the largest registration turn (deg) and shift (px) per half)."""
        cav = avg_classes(ctf_at(X0 + disp()))
        n_h = counts()
        regs = [list(sta3d.register_classes([c[h] for c in cav], n_h[h], mask, dev, apix=apix, lowpass_a=lp_a))
                for h in (0, 1)]
        perm, C = sta3d.match_halves(regs[0][2], regs[1][2], n_h[0], n_h[1], mask, sta3d.band(b, apix, lp_a, 0.0, dev))
        inv = np.argsort(perm)                                   # inv[j]: half 1's class matched with half 2's j
        i2 = halves == 2
        cls[i2] = inv[cls[i2]]
        relabel[:] = inv
        cav = [(cav[k][0], cav[perm[k]][1]) for k in range(K)]
        regs[1] = [regs[1][0][perm], regs[1][1][perm], [regs[1][2][j] for j in perm]]
        refs[1] = [refs[1][j] for j in perm]
        r_k = [round(float(C[k, perm[k]]), 3) if n_h[0][k] > 0 and n_h[1][perm[k]] > 0 else None for k in range(K)]
        moved = []
        for h in (0, 1):
            Mk, tk, _ = regs[h]
            if move:
                for k in range(K):
                    sel = (halves == h + 1) & (cls == k)
                    t[sel] = t[sel] + np.einsum("nij,j->ni", M[sel], tk[k])
                    M[sel] = M[sel] @ Mk[k]
            ang = np.degrees(np.arccos(np.clip((np.trace(Mk, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            moved.append([round(float(ang.max()), 3), round(float(np.linalg.norm(tk, axis=1).max()), 3)])
        base = [(regs[0][2][k], regs[1][2][k]) for k in range(K)] if move else cav
        return cav, base, r_k, moved

    def class_refs(cav, fscs, prev):
        """Per half set its K references (an empty class keeps the previous one)."""
        out = [[], []]
        for k, (c1, c2) in enumerate(cav):
            rk = references(c1, c2, fscs[k], s.gold_standard)       # (never joined: join_refusal)
            n1, n2 = counts()
            for h in (0, 1):
                empty = (n1 if h == 0 else n2)[k] == 0 or (not s.gold_standard and (n1[k] + n2[k]) == 0)
                out[h].append(prev[h][k] if (empty and prev is not None) else rk[h])
        return out

    # ---- the start
    rj = None
    refs = None                         # per half set its K references (refs[0]: half set 1's)
    shared, own_start = [], False
    ref_given = job.params.get("reference") or s.reference_map
    if ref_given:
        v, ap, name, rj = _resolve(project, ref_given, "map", int(s.reference_class or 0))
        from .jobs import map_to_box
        r0 = _map_resolution(project, rj) or START_RES_A
        r0 = max(r0, nyq)
        ref0 = _lowpass(map_to_box(v, ap, b, apix).to(dev).float(), apix, r0)
        refs = [[ref0], [ref0]]
        if K > 1:                       # the reference plus each start class's own deviation from its half's mean
            cav = avg_classes(ctf_at(X0))
            refs = [class_starts(ref0, [c[h] for c in cav], counts()[h], mask, apix, r0) for h in (0, 1)]
            del cav
        cur_res = r0
        shared.append((r0, f"the starting reference {name}"))
        start = dict(kind="reference", job=None if rj is None else rj.name, file=name, lowpass_a=round(r0, 2))
        log(f"{tag} start: {name} low-passed to {r0:.1f} Å (both half sets)")
        h1 = h2 = None
    else:
        h1, h2 = avg_halves(ctf_at(X0))
        f0, r0, _ = fsc_stats(h1, h2, mask, box_a, s.fsc_threshold)
        cur_res = max(r0 if math.isfinite(r0) else START_RES_A, nyq)
        refs = [[r] for r in references(h1, h2, f0, s.gold_standard, k_join)]
        if K > 1:                       # each start class's average (of its half set's random subset)
            refs = class_refs(avg_classes(ctf_at(X0)), [f0] * K, None)
        own_start = bool(s.gold_standard)
        start = dict(kind="own_half_averages" if s.gold_standard else "joint_average", resolution_a=round(r0, 2))
        log(f"{tag} start: each half set's average at the input poses, FSC {s.fsc_threshold:g} at {r0:.1f} Å")
        # the input poses were aligned against ONE reference before this split (an import, a template match, a job
        # without a half-set record): the two start averages share that reference's band, whatever the first round
        # searches (validation.decide reads the band: the split alone - made here, "no_halves" - says the
        # history is not known but not how far the halves share it)
        pk = vl.parent_of(project, int(S.job.params["picks"]))[0]
        if pk in ("import", "template", "no_record"):
            lim = vl.align_limit_a(box_a, cur_res, b)
            shared.append((lim, "half averages at the input poses (aligned against one reference before this split)"))
            log(f"{tag} the input poses ({pk}) were aligned against one reference: the halves share their band to "
                f"{lim:.1f} Å (half-set record)")
    if not s.gold_standard:
        shared.append((nyq, "one joint reference for both half sets (gold_standard off)"))
    elif k_join > 0:
        shared.append((float(s.join_halves_a), f"both half sets' references joined coarser than "
                                                f"{float(s.join_halves_a):g} Å (join_halves_a)"))
        log(f"{tag} the half sets' references share their average coarser than {float(s.join_halves_a):g} Å "
            "(join_halves_a)")
    shift_auto = None
    auto_ix = auto_rounds(s.rounds)
    user_mask = str(s.mask or "auto").strip().lower() not in ("", "auto", "none", "sphere")
    smap = ref0 if ref_given else 0.5 * (h1 + h2)
    pr = auto_shift_px(smap, apix, cur_res, mask=mask if user_mask else None)
    rad_px = pr["radius_px"]
    nb = neighbour_scale(rad_px, b, mask_r, crowded=pr["crowded"], source=pr["source"])
    diam_px = nb["diameter_px"]                             # the particle's diameter (capped; else the mask's)
    d_same = SAME_HALF_FRAC * diam_px * apix                # Å: same-half pairs closer than this are counted
    if auto_ix:                         # shift_limit_px "auto": the particle's radius
        lim_px = pr["limit_px"]
        rounds = rounds_of(s.rounds, auto_px=lim_px)
        sep_ix = auto_separation_rounds(s.rounds, s.separation_px) if nb["separation_px"] > 0 else []
        for i in sep_ix:
            rounds[i] = replace(rounds[i], separation_px=nb["separation_px"])
        shift_auto = dict(rounds=[i + 1 for i in auto_ix], shift_limit_px=round(lim_px, 2),
                          shift_limit_a=round(lim_px * apix, 1), particle_radius_px=round(rad_px, 2),
                          radius_from=pr["source"],
                          separation_px=round(nb["separation_px"], 2) if sep_ix else 0.0,
                          separation_rounds=[i + 1 for i in sep_ix])
        cap = ("; at most a quarter of the box" if lim_px < rad_px else
               f"; at least {AUTO_SHIFT_MIN_PX:g} px" if lim_px > rad_px > 0 else "")
        log(f"{tag} shift limit of round{'s' * (len(auto_ix) > 1)} {', '.join(str(i + 1) for i in auto_ix)} (auto): "
            f"{lim_px:.1f} px ({lim_px * apix:.0f} Å); the particle's radius {rad_px:.1f} px ({rad_px * apix:.0f} Å) "
            f"from {pr['source']}{cap}"
            + (f"; separation {nb['separation_px']:.1f} px in round{'s' * (len(sep_ix) > 1)} "
               f"{', '.join(str(i + 1) for i in sep_ix)}" if sep_ix else ""))
        if rad_px > 0 and nb["note"]:
            shift_auto["note"] = nb["note"]
            log(f"{tag} {nb['note']}; the neighbour checks use {diam_px:.1f} px as the diameter")
        if rad_px <= 0:
            shift_auto["note"] = pr["note"]
            warn(f"shift_limit_px \"auto\": {pr['note']}, so the limit is {AUTO_SHIFT_MIN_PX:g} px; picks further than "
                 f"that from their particle's centre are not reached - give the round a number")
    tables = DynamoTables(project, job, S)
    if tables.note:
        warn(tables.note)
    recrop = Recrop(project, S, dev, log=log)

    def disp():
        a_xyz = recrop.a if recrop.a is not None else np.full((n, 3), apix / max(1, S.bin))
        return dc * a_xyz + t * apix - sh0                       # Å: refined centre - picks' centre

    def disp_stats() -> dict:
        """{median, p90, max} of each particle's move from its pick (px)."""
        dp = np.linalg.norm(disp(), axis=1) / apix
        return dict(median=round(float(np.median(dp)), 2), p90=round(float(np.percentile(dp, 90)), 2),
                    max=round(float(dp.max()), 2))

    tables.write(0, M, X0, disp(), cc, used, halves, cls=cls if K > 1 else None)
    history: list = []
    n_total = sum(r.iterations for r in rounds)
    chunk = int(max(1, HOST_CHUNK_BYTES // (4 * b ** 3)))
    steps = progress.Steps(n_total * n, "subtomograms aligned", log=log, tag=tag, what="", last=True)
    ite = 0
    fsc = None
    wrap_warned: set = set()
    for ri, r in enumerate(rounds):
        sep_px = float(r.separation_px or s.separation_px or 0.0)
        step = finest_step(r)
        for k in range(int(r.iterations)):
            t1 = time.time()
            lp = float(r.lowpass_a) if r.lowpass_a > 0 else max(cur_res - float(s.pushback_a), nyq)
            rr = replace(r, lowpass_a=lp)
            M_old, t_old, disp_old, cls_old = M.copy(), t.copy(), disp(), cls.copy()
            relabel = np.arange(K)                               # classes_step's renumbering of half set 2
            at_mask = np.zeros(n, bool)
            lo = hi = None
            cc_new = np.zeros(n, np.float32)
            done_n = 0                                           # particles aligned in this iteration
            ctf_it = ctf_at(X0 + disp())                         # this iteration's 3D CTFs (None: off)
            for hk in (1, 2):
                idx = np.flatnonzero(halves == hk)
                for c0 in range(0, len(idx), chunk):
                    ii = idx[c0:c0 + chunk]
                    st: dict = {}
                    Mi, ti, ci, ki = sta3d.align_multi(store[ii], [wedges[i] for i in ii], refs[hk - 1], mask, M[ii],
                                                       t[ii], rr, dev, cls0=cls[ii], swap=bool(s.swap), apix=apix,
                                                       stats=st, ctf=None if ctf_it is None else ctf_it.take(ii))
                    M[ii], t[ii], cc_new[ii], cls[ii] = Mi, ti, ci, ki
                    at_mask[ii] = st["at_bound_mask"]
                    lo, hi = np.asarray(st["wrap_lo_px"]), np.asarray(st["wrap_hi_px"])
                    done_n += len(ii)
                    steps(ite * n + done_n)
            cc = cc_new
            w_ = wrap_warning(ri, r, lo, hi) if lo is not None and ri not in wrap_warned else None
            if w_:
                wrap_warned.add(ri)
                warn(w_)
            moved_deg = dg.orientation_change(torch.as_tensor(M_old), torch.as_tensor(M), sym)
            shift_a = np.linalg.norm(disp() - disp_old, axis=1)
            # cut again particles that wandered towards the wrap bound (modus 0 / 2)
            n_re = n_edge = 0
            if int(r.shift_modus) in (0, 2) and lo is not None:
                thr_lo = np.minimum(RECROP_FRAC * lo, -0.5)
                thr_hi = np.maximum(RECROP_FRAC * hi, 0.5)
                need = np.flatnonzero(((t < thr_lo[None]) | (t > thr_hi[None])).any(1))
                if len(need) and recrop.ready():
                    from .dynamo_io import nearest_voxel
                    cur = recrop.c0[need] + dc[need] + t[need] * apix / recrop.a[need]     # tomogram voxels
                    done = recrop.cut(need, cur, store)
                    if len(done):
                        pos = {int(i): j for j, i in enumerate(need)}
                        jj = np.array([pos[int(i)] for i in done])
                        cn = nearest_voxel(cur[jj])
                        dc[done] = cn - recrop.c0[done]
                        t[done] = (cur[jj] - cn) * recrop.a[done] / apix
                    n_re, n_edge = int(len(done)), int(len(need) - len(done))
            # separation in each tomogram (by cc), then the averages
            Xr = X0 + disp()
            used = (separation_keep(Xr, np.asarray(S.tomo), cc, sep_px * apix, halves) if sep_px > 0
                    else np.ones(n, bool))
            n_pairs, _ = same_half_pairs(Xr, np.asarray(S.tomo), halves, d_same, used, cls if K > 1 else None)
            dst = disp_stats()
            if K == 1:
                h1, h2 = avg_halves(ctf_at(X0 + disp()))
                fsc, res, band_mean = fsc_stats(h1, h2, mask, box_a, s.fsc_threshold)
                cur_res = max(res if math.isfinite(res) else cur_res, nyq)
                refs = [[r_] for r_ in references(h1, h2, fsc, s.gold_standard, k_join)]
            else:
                cav, base, repro_it, reg = classes_step(lp, ite + 1 < n_total)
                n_h = counts()
                pops = [a + b_ for a, b_ in zip(*n_h)]
                cst = [fsc_stats(c1, c2, mask, box_a, s.fsc_threshold) if min(n_h[0][k], n_h[1][k]) > 0
                       else (None, float("nan"), float("nan")) for k, (c1, c2) in enumerate(cav)]
                c_res = [x[1] for x in cst]
                big = [c_res[k] for k in range(K) if pops[k] >= MIN_CLASS_SHARE * max(1, sum(pops))
                       and math.isfinite(c_res[k])]
                res = max(big) if big else cur_res              # the coarsest class: one band for every reference
                cur_res = max(res if math.isfinite(res) else cur_res, nyq)
                band_mean = float(np.nansum([pops[k] * cst[k][2] for k in range(K)]) / max(1, sum(pops)))
                fsc = None
                refs = class_refs(base, [x[0] for x in cst], refs)
            ite += 1
            dt = time.time() - t1
            h = dict(it=ite, round=ri + 1, iteration=k + 1, res=round(res, 2), align_res=round(lp, 2),
                     highpass_a=round(float(r.highpass_a), 2), fsc_band_mean=round(band_mean, 4),
                     band_a=[round(2 * apix / BAND[0], 1), round(2 * apix / BAND[1], 1)],
                     moved=round(float((moved_deg > max(step, 1e-6)).mean()), 4), step=round(step, 3),
                     change_deg=round(float(np.median(moved_deg)), 3),
                     change_p90_deg=round(float(np.percentile(moved_deg, 90)), 3),
                     shift_change_a=round(float(np.median(shift_a)), 3),
                     shift_change_p90_a=round(float(np.percentile(shift_a, 90)), 3),
                     cc_mean=round(float(np.mean(cc)), 4), at_bound=int(at_mask.sum()), recropped=n_re,
                     recrop_edge=n_edge, excluded=int((~used).sum()), close_pairs=n_pairs, displacement_px=dst,
                     shift_limit_px=round(float(r.shift_limit_px), 2), particles=n, seconds=round(dt, 1))
            if K > 1:
                h.update(pops=pops, class_res=[None if not math.isfinite(x) else round(x, 2) for x in c_res],
                         switched=round(float((cls != np.where(halves == 2, relabel[cls_old], cls_old)).mean()), 4),
                         reproducibility_r=repro_it,
                         registered=reg)
            history.append(h)
            log(f"{tag} round {ri + 1} iteration {k + 1} ({ite}/{n_total}): FSC {s.fsc_threshold:g} at {res:.2f} Å "
                f"{'(the coarsest class) ' if K > 1 else ''}"
                f"(aligned to {lp:.1f} Å), mean FSC {h['band_a'][0]:g}-{h['band_a'][1]:g} Å {band_mean:.3f}, "
                f"{100 * h['moved']:.0f} % moved > {step:g}° (median {h['change_deg']:.2f}°, shift "
                f"{h['shift_change_a']:.2f} Å), cc {h['cc_mean']:.3f}, {h['at_bound']} at the shift bound, "
                f"{n_re} cut again{f' ({n_edge} at a tomogram edge)' if n_edge else ''}"
                + (f", {h['excluded']} left out by separation" if sep_px > 0 else "") +
                f"; moved from the picks {dst['median']:.1f} / {dst['p90']:.1f} / {dst['max']:.1f} px (median / 90 % / "
                f"max; {_limit_text(r)}), {n_pairs} pair{'s' * (n_pairs != 1)} of one half "
                f"set{' and class' if K > 1 else ''} within {d_same:.0f} Å" +
                (f"; classes {' / '.join(str(x) for x in pops)} ({100 * h['switched']:.0f} % changed class), "
                 f"half sets' class differences r {', '.join('-' if x is None else f'{x:.2f}' for x in repro_it)}"
                 if K > 1 else "") +
                f" in {dt:.1f} s")
            if ite == 1 and float(np.mean(cc)) < 0:
                warn("the mean alignment score of the first iteration is negative: the reference and the "
                     "subtomograms may have opposite contrast (Crop subtomograms' invert)")
            if K > 1:
                Xr = X0 + disp()                                 # (moved by the registration)
            tables.write(ite, M, Xr, disp(), cc, used, halves, cls=cls if K > 1 else None)
            if K == 1:
                ab._live("subtomo", ite, n_total, [0.5 * (h1 + h2)], [res], apix, fsc=[fsc], box_a=box_a)
            else:
                ab._live("subtomo", ite, n_total, [0.5 * (c1 + c2) for c1, c2 in cav], c_res, apix, counts=pops,
                         fsc=[x[0] for x in cst], box_a=box_a)
    steps(n_total * n)
    # ---- final maps, FSC set, figures
    from . import fscset
    diam_a = 2 * mask_r * apix

    def final_maps(h1, h2, res_hint, pre="", say=""):
        """One model's final maps (<pre>map.mrc ... half2_unfil.mrc) and its FSC set; say: the warnings' prefix."""
        avg = 0.5 * (h1 + h2)
        smask = None
        res_m = max(res_hint, 2.2 * apix)
        m_ext, m_soft, m_lp = solvent_mask_edges(res_m, apix, box_a=avg.shape[-1] * apix)
        smask_text = (f"automatic (extension {m_ext:.1f} Å, soft edge {m_soft:.1f} Å = {m_soft / apix:.1f} voxels, "
                      f"from the average low-passed to {m_lp:.1f} Å)")
        try:
            smask = auto_mask(avg, apix, res_a=res_m, lowpass_a=m_lp, k_sigma=5.0, extend_a=m_ext, soft_a=m_soft,
                              halves=(h1, h2), diameter_a=diam_a)
            if not _mask_usable(smask, mask):
                log(f"{tag} {say}the automatic solvent mask is nearly empty: the alignment mask")
                smask = None
        except Exception as e:                                       # noqa: BLE001
            log(f"{tag} {say}no automatic solvent mask ({e}): the alignment mask")
        if smask is None:
            smask, smask_text = mask, "the alignment mask"
        log(f"{tag} {say}solvent mask: {smask_text}")
        fsc_sol = ab.corrected_masked_fsc(h1, h2, smask)
        fsc_unm = ab.fsc_maps(h1, h2)
        lmask = fscset.loose_mask(smask, apix)
        fsc_loose = ab.fsc_maps(h1 * lmask, h2 * lmask)
        del lmask
        d_part = float(fscset.mask_diameter(smask, apix))        # the spherical curve's particle size (not the box's)
        fsc_sph = ab.corrected_masked_fsc(h1, h2, fscset.spherical_mask(b, apix, d_part, dev))
        res_corr = float(ab.resolution_from_fsc(fsc_sol, box_a))
        res_loose = float(ab.resolution_from_fsc(fsc_loose, box_a))
        leak = mask_leak_guard(fsc_sol, fsc_loose)
        if leak:
            res_sol, f_rep, rep_curve = res_loose, fsc_loose, "loose"
            warn(f"{say}the corrected tight-mask FSC lies {leak['max_gap']:.2f} above the loose-mask FSC over shells "
                 f"{leak['shells'][0]}-{leak['shells'][1]} ({box_a / leak['shells'][0]:.1f}-"
                 f"{box_a / leak['shells'][1]:.1f} Å) before its 0.143 crossing ({res_corr:.2f} Å): correlation the "
                 f"tight mask makes, not the data - the resolution is the loose-mask crossing, {res_loose:.2f} Å (a "
                 f"looser mask of your own, MaskCreate, may give a better number)")
        else:
            res_sol, f_rep, rep_curve = res_corr, fsc_sol, "corrected"
        w_rep = cut_after(f_rep, box_a, res_sol)                 # weights 0 past the reported crossing
        mp = weighted(avg, w_rep)
        for name, vol in (("map.mrc", mp * smask), ("map_nomask.mrc", mp), ("mask.mrc", smask),
                          ("half1.mrc", weighted(h1, w_rep)), ("half2.mrc", weighted(h2, w_rep)),
                          ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2)):
            ab._save_mrc(job.out(pre + name), vol, apix)
        return dict(smask=smask, smask_text=smask_text, fsc_sol=fsc_sol, fsc_unm=fsc_unm, fsc_loose=fsc_loose,
                    fsc_sph=fsc_sph, d_part=d_part, res_corr=res_corr, res_loose=res_loose, leak=leak, res_sol=res_sol,
                    rep_curve=rep_curve, mp=mp)
    A0 = torch.as_tensor(M0, dtype=torch.float32)
    A = torch.as_tensor(M, dtype=torch.float32)
    d_a = np.linalg.norm(disp(), axis=1)
    repro = repro_skipped = None
    if K == 1:
        fm = final_maps(h1, h2, cur_res)
        smask, smask_text, fsc_sol, fsc_unm, fsc_loose, fsc_sph, d_part, res_corr, res_loose, leak, res_sol, \
            rep_curve, mp = (fm[k_] for k_ in ("smask", "smask_text", "fsc_sol", "fsc_unm", "fsc_loose", "fsc_sph",
                                               "d_part", "res_corr", "res_loose", "leak", "res_sol", "rep_curve", "mp"))
        report = refinement_report(job, tag, sym, box_a, apix, A0, A, np.c_[d_a, 0 * d_a], cc, used, history,
                                   fsc=dict(corrected=fsc_sol, unmasked=fsc_unm, sphere_masked=fsc_sph),
                                   resolution_a=res_sol, maps=[mp.cpu().numpy()], masks=[smask.cpu().numpy()],
                                   halves=[(h1, h2)], corrected=fsc_sol, diameter_a=d_part, device=dev, log=log)
    else:
        n1, n2 = counts()
        fms = [final_maps(c1, c2, c_res[k] if math.isfinite(c_res[k]) else cur_res, f"class{k + 1:02d}_",
                          f"class {k + 1}: ") if min(n1[k], n2[k]) > 0 else None for k, (c1, c2) in enumerate(cav)]
        main = int(np.argmax([a + b_ if fm_ is not None else -1 for a, b_, fm_ in zip(n1, n2, fms)]))
        if fms[main] is None:
            raise ValueError("no class holds particles of both half sets: no class map")
        fm = fms[main]                  # the largest class: the job's main map (jobinputs.map_class's default)
        smask, smask_text, fsc_sol, fsc_unm, fsc_loose, fsc_sph, d_part, res_corr, res_loose, leak, res_sol, \
            rep_curve, mp = (fm[k_] for k_ in ("smask", "smask_text", "fsc_sol", "fsc_unm", "fsc_loose", "fsc_sph",
                                               "d_part", "res_corr", "res_loose", "leak", "res_sol", "rep_curve", "mp"))
        h1, h2 = cav[main]
        labels = [f"class {k + 1}" for k in range(K)]
        hist_cls = [dict(h_, res=h_["class_res"]) for h_ in history]     # (refine_history_figure's class layout)
        report = refinement_report(job, tag, sym, box_a, apix, A0, A, np.c_[d_a, 0 * d_a], cc, used, hist_cls,
                                   fsc={f"class{k + 1}": fms[k]["fsc_sol"] for k in range(K) if fms[k] is not None},
                                   resolution_a=res_sol,
                                   maps=[(fms[k]["mp"] if fms[k] is not None else torch.zeros((b,) * 3)).cpu().numpy()
                                         for k in range(K)],
                                   masks=[(fms[k]["smask"] if fms[k] is not None else mask).cpu().numpy()
                                          for k in range(K)],
                                   cls=cls, class_labels=labels,
                                   class_res=[fms[k]["res_sol"] if fms[k] is not None else float("nan")
                                              for k in range(K)],
                                   halves=[cav[k] if fms[k] is not None else None for k in range(K)],
                                   corrected=[fms[k]["fsc_sol"] if fms[k] is not None else None for k in range(K)],
                                   diameter_a=d_part, device=dev, log=log)
        if not s.gold_standard:
            repro_skipped = ("gold_standard is off: both half sets were classified against the same references, so "
                             "whether the classes come back from each half set alone was not tested")
        elif not s.check_halves:
            repro_skipped = "check_halves is off: whether the classes come back from each half set alone was not tested"
        else:                           # the last iteration's registered, matched class maps (classes_step)
            from .class3d import REPRO_MIN
            tot1, tot2 = max(1, sum(n1)), max(1, sum(n2))
            pairs = sorted((dict(cls=k + 1, r=repro_it[k], share_half1=round(n1[k] / tot1, 4),
                                 share_half2=round(n2[k] / tot2, 4)) for k in range(K) if repro_it[k] is not None),
                           key=lambda d_: -(d_["share_half1"] + d_["share_half2"]))
            repro = dict(pairs=pairs, reproduced=sum(d_["r"] >= REPRO_MIN for d_ in pairs), min_r=REPRO_MIN,
                         band_a=round(float(history[-1]["align_res"]), 2),
                         classes_half1=int(sum(x > 0 for x in n1)), classes_half2=int(sum(x > 0 for x in n2)))
            if cls_rule == "dynamo_class":      # classes chosen on the joint set: agreement by construction
                repro["not_a_test"] = PRE_SPLIT_CLASSES
            log(f"{tag} class differences between the half sets' own classifications (class maps registered on their "
                f"half's mean, to {repro['band_a']:.1f} Å): " + ", ".join(f"class {d_['cls']} r {d_['r']:.2f}"
                                                                          for d_ in pairs) +
                f" - {repro['reproduced']} of {len(pairs)} reproduced (r >= {REPRO_MIN:g})"
                + ("; not a test: the starting classes came from the input table" if repro.get("not_a_test") else ""))
    rounds_figure(job.out("rounds.png"), history, f"{job.name} · {n:,} subtomograms")
    # ---- poses and picks for later jobs
    Xr = X0 + disp()
    ang = euler(M)
    order = np.lexsort((np.arange(n), np.asarray(S.tomo)))
    key = np.asarray(S.tomo, np.int32)[order]
    for name in ("poses", "picks"):
        p = os.path.join(job.path, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
    z = np.zeros(n, np.float32)
    project.table(job, "poses").write({k: np.asarray(v)[order] for k, v in dict(
        uid=S.uid.astype(np.int64), rot=ang[:, 0], tilt=ang[:, 1], psi=ang[:, 2], origin_x_a=z, origin_y_a=z,
        origin_z_a=z, half=(halves - 1).astype(np.uint8), fit=cc.astype(np.float32), used=used,
        **(dict(cls=cls.astype(np.int16)) if K > 1 else {})).items()}, key)
    try:
        cp = project.table(S.job, "picks").read()
        cu = {int(u): i for i, u in enumerate(np.asarray(cp["uid"], np.int64))}
        ci = np.array([cu.get(int(u), -1) for u in S.uid])
    except Exception:                                            # noqa: BLE001
        cp, ci = {}, np.full(n, -1)

    def from_picks(c, default, dt):
        if c in cp and (ci >= 0).all():
            return np.asarray(cp[c])[ci].astype(dt)
        return np.full(n, default, dt)
    # tilt / psi priors: the input's are angles of Mp in the OLD subtomogram frame Ms; here Ms = I and Mp = M, and a
    # prior on (tilt, psi) of Ms_old R(rot, tilt_p, psi_p) depends on rot, so it has no exact counterpart in the new
    # frame. They are set to the refined pose's own tilt and psi (Ms = I): a TomoRefine3D given sigma_tilt / sigma_psi
    # stays near this refinement's orientation (tomo_refine.tilt_log_prior / psi_log_prior read 0 at the pose)
    if np.any(from_picks("tilt_prior", 0.0, np.float32) != 0) or np.any(from_picks("psi_prior", 0.0, np.float32) != 0):
        log(f"{tag} the input's tilt / psi priors referred to its subtomogram frames (sub_rot / sub_tilt / sub_psi); "
            "the picks written here have Ms = I, so their priors are this refinement's own tilt and psi")
    wd = np.array([(w.ftype if w.normals is None else 1, w.ymin, w.ymax, w.xmin, w.xmax) for w in wedges], np.float64)
    pick = dict(uid=S.uid.astype(np.int64), x_a=Xr[:, 0], y_a=Xr[:, 1], z_a=Xr[:, 2], score=cc, keep=used,
                sub_rot=z, sub_tilt=z, sub_psi=z, rot=ang[:, 0], tilt=ang[:, 1], psi=ang[:, 2],
                tilt_prior=ang[:, 1].astype(np.float32), psi_prior=ang[:, 2].astype(np.float32),
                sphere=from_picks("sphere", -1, np.int32), subset=halves.astype(np.int8),
                tomo=np.asarray(S.tomo, np.int32),
                # (the tags of this job's own tables: an imported table's, or the ones given to new rows - so the
                # picks join the last table, and an export's rows are that table's)
                tag=np.asarray(tables.base["tag"], np.int64),
                dyn_class=np.asarray(S.cols.get("dyn_class", np.full(n, -1)), np.int32), cc=cc,
                ftype=wd[:, 0].astype(np.int32), ymin=wd[:, 1], ymax=wd[:, 2], xmin=wd[:, 3], xmax=wd[:, 4],
                **(dict(cls=cls) if K > 1 else {}))
    if not set(PICK_COLUMNS) <= set(pick):            # the picks table every reader expects
        raise ValueError(f"picks table without the columns {sorted(set(PICK_COLUMNS) - set(pick))}")
    dt_ = dict(uid=np.int64, keep=bool, sphere=np.int32, subset=np.int8, tomo=np.int32, tag=np.int64,
               dyn_class=np.int32, ftype=np.int32, cls=np.int16)
    project.table(job, "picks").write({k: np.asarray(v)[order].astype(dt_.get(k, np.float32)) for k, v in pick.items()},
                                      key)
    if S.job.find("tilt_series.json"):
        from .tomo_io import TiltSeriesSet
        TiltSeriesSet.load(project, S.job).save(job)
    with open(job.out("tomograms.json") + ".tmp", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in S.tomograms.items()}, f, indent=1)
    pathmap.replace(job.out("tomograms.json") + ".tmp", job.out("tomograms.json"))
    # ---- summary and the half-set record
    d_close = CROSS_HALF_FRAC * diam_a
    close = cross_half_close(Xr, np.asarray(S.tomo), halves, d_close)
    n_pairs, in_pair = same_half_pairs(Xr, np.asarray(S.tomo), halves, d_same, used, cls if K > 1 else None)
    if n_pairs:
        warn(f"{n_pairs} pair{'s' * (n_pairs != 1)} of particles of one half set ({int(in_pair.sum())} particles) "
             f"ended within {d_same:.0f} Å of each other ({SAME_HALF_FRAC:g} x the particle's diameter) and both are "
             "averaged: two picks of one particle, or a particle moved onto its neighbour, count twice in that half's "
             "average (separation_px leaves the one with the lower score out)")
    extra = []
    if close.mean() > NEAR_DUP_MAX:
        w = (f"{close.mean():.0%} of the particles have a particle of the other half set within {d_close:.0f} Å "
             "(duplicates: the same density in both half maps inflates the FSC)")
        extra.append(vl._reason("near_duplicates_in_both_halves", "compromised", w))
        warn(w)
    if K > 1 and cls_rule == "dynamo_class":                     # every class record: at most unknown
        extra.append(vl._reason("classes_assigned_before_split", "unknown", PRE_SPLIT_CLASSES))
    summ = dict(project.summary_of(job))
    summ.update(dict(
        particles=n, used=int(used.sum()), excluded=int((~used).sum()), box=b, apix=round(apix, 4), sym=sym,
        resolution_a=round(res_sol, 2), resolution_solvent_mask_a=round(res_sol, 2),
        resolution_corrected_a=round(res_corr, 2), resolution_loose_a=round(res_loose, 2),
        resolution_curve=rep_curve, fsc_mask_guard=leak, solvent_mask=smask_text,
        particle_diameter_a=round(d_part, 1),
        resolution_unmasked_a=round(float(ab.resolution_from_fsc(fsc_unm, box_a)), 2),
        resolution_sphere_a=round(float(ab.resolution_from_fsc(fsc_sph, box_a)), 2),
        resolution_iteration_a=history[-1]["res"] if history else None, fsc_threshold=s.fsc_threshold,
        iterations=ite, rounds=[{k: v for k, v in asdict(r).items()} for r in rounds], half_sets=rule,
        halves=[int((halves == 1).sum()), int((halves == 2).sum())], gold_standard=bool(s.gold_standard),
        alignment_mask=mask_text, oversample=over, start=start, shift_auto=shift_auto,
        recropped=int(sum(h_["recropped"] for h_ in history)), at_bound=history[-1]["at_bound"] if history else 0,
        cross_half_close=dict(distance_a=round(d_close, 1), particles=int(close.sum())),
        same_half_close=dict(distance_a=round(d_same, 1), pairs=n_pairs, particles=int(in_pair.sum())),
        displacement_px=disp_stats(),
        fsc_solvent=[round(float(x), 4) for x in torch.as_tensor(fsc_sol).float().cpu()],
        fsc_loose=[round(float(x), 4) for x in torch.as_tensor(fsc_loose).float().cpu()],
        map=project.rel(job.find(("map.mrc" if K == 1 else f"class{main + 1:02d}_map.mrc"))),
        dynamo_tables=project.rel(tables.dir), seconds=round(time.time() - t_all, 1),
        ctf=(dict(ctf_def[2], depth_bin_a=sta3d.CTF_DEPTH_BIN_A, seconds=round(ctf_sec[0], 1))
             if ctf_def is not None else dict(model="off"))))
    summ.update({k: v for k, v in report.items() if k != "warnings"})
    if K > 1:                           # the classes (Class3D's keys): class_table, classes, class_history
        from .class3d import REPRO_MIN
        from .jobs import class_outputs, class_summary
        n1, n2 = counts()
        table = []
        for k in range(K):
            fk = fms[k]
            nk = int((cls == k).sum())
            table.append(dict(
                cls=k + 1, particles=nk, share=round(nk / n, 4), used=int(((cls == k) & used).sum()),
                halves=[n1[k], n2[k]], cc_mean=round(float(np.mean(cc[cls == k])), 4) if nk else None,
                resolution_a=round(fk["res_sol"], 2) if fk else None,
                resolution_solvent_mask_a=round(fk["res_sol"], 2) if fk else None,
                resolution_corrected_a=round(fk["res_corr"], 2) if fk else None,
                resolution_loose_a=round(fk["res_loose"], 2) if fk else None,
                resolution_curve=fk["rep_curve"] if fk else None, fsc_mask_guard=fk["leak"] if fk else None,
                reproducibility_r=repro_it[k] if repro is not None else None))
        hist_c = class_outputs(job, [dict(it=h_["it"], pops=h_["pops"], res=h_["class_res"]) for h_ in history],
                               table, f"{job.name} · {n:,} subtomograms · {K} references")
        summ.update(class_summary(project, job, table, hist_c), nref=K, swap=bool(s.swap), start_classes=cls_rule,
                    seed=int(s.seed), main_class=main + 1)
        if repro is not None:
            summ["reproducibility"] = repro
            big_ = [x for x in table if x["particles"] >= MIN_CLASS_SHARE * n]
            if repro.get("not_a_test"):
                warn("the class reproducibility is not a test of these classes: " + PRE_SPLIT_CLASSES[0].lower()
                     + PRE_SPLIT_CLASSES[1:])
            elif repro["reproduced"] < 2 and len(big_) >= 2:
                rs = ", ".join(f"{d_['r']:.2f}" for d_ in repro["pairs"])
                warn(f"the classes are not reproduced by the half sets on their own: each half set was classified "
                     f"against its own references, and their class maps' differences (registered, to "
                     f"{repro['band_a']:.1f} Å) correlate r = {rs} between the halves (a real difference between "
                     f"particles: r well above {REPRO_MIN:g}; a split of one population by noise: ~0). Classes of "
                     f"similar size that look alike are noise: try fewer references or a mask on the part that varies")
        else:
            summ["reproducibility_not_run"] = repro_skipped
    if leak:            # the rule's shell and interpolated crossing of the REPORTED curve (refinement_report: corrected)
        from .maputil import resolution_info
        summ.update(resolution_info(torch.as_tensor(fsc_loose).float().cpu().numpy(), box_a),
                    resolution_info_curve="loose")
    else:
        summ["resolution_info_curve"] = "corrected"
    summ["history"] = history
    summ["warnings"] = list(dict.fromkeys(ctf_zero_note(list(report.get("warnings") or []), ctf_def is not None)
                                          + warns))
    # poses found again only when a global first round searched against a starting map (a file or a job: its band is
    # in `shared`, as Refine3D's global search). Each half's own average at the input poses is NOT fresh, whatever the
    # first round searches: the starts carry the input poses' history, so the parent's record (its reasons, its
    # shared band) is inherited - a global round from them must not hide a gold-standard-off or imported parent
    fresh = rounds[0].cone_range >= 360 and rounds[0].inplane_range >= 360 and start.get("kind") == "reference"
    split = rule if rule == "kept" else ("new" if fresh else "no_halves")

    class _Src:                                                   # the particles as validation.split_leaks reads them
        import pandas as _pd
        parts = _pd.DataFrame(dict(celUid=S.uid.astype(np.int64), celMovie=np.asarray(S.tomo, np.int64)))
    ev = dict(log=log, box_a=box_a, qj=int(S.job.params["picks"]), pj=None, src=_Src, img=np.arange(n),
              half=(halves - 1).astype(np.int64), fresh=fresh, fixed=False, own_half_start=own_start, start=start,
              shared=shared, split=split, extra=extra,
              split_how=("split at the median x of each tomogram (overlapping neighbours in one half)"
                         if rule == "x_halves" else None))
    if K == 1:
        vl.attach(project, job, summ, resolution_a=res_sol, **ev)
    else:                               # one record per class, each from its own crossing (HeteroRefine's way)
        vl.attach_classes(project, job, summ, summ["class_table"], **ev)
        for row in summ["class_table"]:
            nt_ = vl.resolution_note(row.get("validation"))
            if nt_:
                row["resolution_not_a_test"] = nt_
    note = vl.resolution_note(summ.get("validation"))
    if note:            # the crossing lies in or near the band the halves shared: kept, but not a test (as InitialModel)
        summ["resolution_not_a_test"] = note
    if K > 1:
        log(f"{tag} " + ", ".join(f"class {x['cls']}: {x['particles']:,} ({x['resolution_solvent_mask_a']} Å)"
                                  for x in summ["class_table"]))
    log(f"{tag} {res_sol:.2f} Å ({'loose-mask' if leak else 'corrected'} FSC 0.143"
        f"{f', class {main + 1}, the largest' if K > 1 else ''}"
        f"{'; ' + note if note else ''}; half-set record {_vl_short(summ['validation']['status'])}) from {int(used.sum()):,} of {n:,} "
        f"subtomograms after {ite} iterations in {time.time() - t_all:.1f} s")
    store.close()
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    try:
        r = f"{float(s.get('resolution_solvent_mask_a') or s.get('resolution_a')):.2f} Å"
    except (TypeError, ValueError):
        r = ""
    try:
        n = f" · {int(s.get('particles')):,} subtomograms"
    except (TypeError, ValueError):
        n = ""
    nt = " (not a test)" if s.get("resolution_not_a_test") else ""      # validation.resolution_note
    from .jobspec import warn_mark
    k = f"{int(s['classes'])} classes, largest " if int(s.get("nref") or 1) > 1 and s.get("classes") else ""
    return f"{k}{r}{nt} {s.get('sym', '')}".strip() + n + warn_mark(s)


def spec():
    """The SubtomoRefine entry of tomojobs.tomo_registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("SubtomoRefine", "subtomogram averaging in 3D (Castaño-Díez et al. 2012): rounds of missing-wedge-constrained "
                   "alignment of 3D subtomograms (cone and in-plane search with finer levels, locally normalised "
                   "correlation, shift limits) and wedge-weighted averaging, each half set against its own average, "
                   "the low-pass following the FSC; Dynamo tables per iteration and poses for tilt-stack extraction",
                   SubtomoRefineSettings,
                   (Input("subvolumes", ("TomoCropSubvolumes",),
                          doc="the subtomograms (a Crop subtomograms job: cubes, wedges and starting poses)"),
                    Input("reference", (), optional=True, kind="map", classes=True,
                          doc="the starting map (default: each half set's own average at the input poses)")),
                   subtomo_refine_job, run_subtomo_refine, key=key,
                   figures=("fsc.png", "rounds.png", "progress.png", "map_views.png"),
                   holds=("map", "halves", "picks"))
# (no "poses": every single-particle poses input takes a job holding poses, and these are poses of 3D subtomograms -
# as TomoRefine3D's of tilt stacks, which holds none either; the poses go on as picks, Ms = I and Mp = M, to
# TomoExtract and TomoCropSubvolumes; jobinputs.SUBTOMO_PORT says so when one is given as particles or poses anyway)
