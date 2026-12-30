# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The settings of the movie jobs (MotionSettings, PickSettings, ExtractSettings) and the small readers of a job's
parameters (CTF / junk-mask modes, optics, its micrograph job, stain, no CTF).
Moved from pipeline.py; celeris.pipeline re-exports every name.
"""
from __future__ import annotations

from dataclasses import InitVar, dataclass
from typing import ClassVar

from . import picking as pk
from .engine import Optics
from .project import Job, Project


@dataclass
class MotionSettings:
    apix: float                         # movie pixel size (A), super-resolution if bin >= 2
    dose_total: float = 0.0             # e/A^2 over all frames; 0: not known - only for single images (micrographs are not
                                        # dose-weighted), movies need it (motion_job refuses 0 for them)
    bin: float = 1.0                    # Fourier binning of the frames (2: super-resolution -> physical pixels)
    gain: str = ""                      # gain reference file (.mrc / .tif / .gain); empty: movies already gain-corrected;
                                        # "estimate": estimated from the movies themselves (gainest.py: an even sample over
                                        # the session, one gain per frame shape and per segment between change points,
                                        # written to the job's maps/ as MRC). Every run also checks the movies' fixed
                                        # pattern with the gain it uses (gainest.PatternCheck: summary fixed_pattern).
                                        # "none" (gainest.OFF, exactly): no gain at all, a quick run - none applied (also not a
                                        # file beside the movies), no orientation search, no fixed-pattern check, no gain
                                        # defect report; Polish reads the movies without a gain too; summary gain_off.
                                        # The orientation search is what it saves: 165 s on one 40-frame 4096 x 4096
                                        # movie on 4 CPU threads (its motion correction 43 s; check 0.04 s per movie,
                                        # ~10 s per evaluation with a gain, 8 per 200 movies)
    gain_movies: int = 200              # gain estimate: movies read (spread evenly over the session; all if fewer). A
                                        # number of movies at any dose: measurements at gainest.GAIN_MOVIES
    gain_base: str = ""                 # gain estimate: a gain reference the movies are multiplied by first - the estimate
                                        # is then a correction of it (a stale gain's residual pattern; the result, base x
                                        # correction, is the gain written and used)
    kv: float = 300.0                   # acceleration voltage (kV)
    cs_mm: float = 2.7                  # spherical aberration (mm)
    amp_contrast: float = 0.1           # amplitude contrast (fraction) in the CTF model
    patches: int = 5                    # local motion grid (0: whole-frame only)
    align_bfactor_final: float = 1.0    # < 1: the frame alignments' B-factors (whole frame 1500, patches 500 A^2) step
                                        # down to this fraction of them over the first iterations (1: fixed). Beta-gal
                                        # (24 movies, re-extracted, reconstructed at fixed refined poses): 1 / 0.5 / 0.3
                                        # 3.010 / 3.012 / 3.014 A interpolated, mean FSC 4-2.95 A 0.4085 / 0.4099 /
                                        # 0.4089: no measurable difference, so 1 is the default
    patch_ctf: str = "auto"             # local defocus from grid x grid regions, a plane per micrograph (ice tilt):
                                        # "auto" measures it and gives particles their local defocus only for a
                                        # significant tilt >= 5 deg (tilted collection; on flat ice the plane is at
                                        # the regions' noise: beta-gal 1 deg, +-28 A, CtfRefine measures it better);
                                        # "apply" always, "measure" records it only, "off". Against a plane through
                                        # CtfRefine's refined defocus of each micrograph (HCN1, 300 micrographs, that
                                        # plane's noise ~50 A): significant and >= 5 deg 180 -> 71 A rms from the
                                        # central value (80 micrographs); significant under 5 deg 60-66 -> 74-93 A
                                        # (worse); not significant: worse at any tilt; the 3 x 3 regions interpolated
                                        # instead of the plane: worse everywhere. INX-6 / beta-gal (flat, < 5 deg):
                                        # every plane worse (43 -> 52 A, 32 -> 34 A), so nothing is applied there
    patch_ctf_grid: int = 3             # regions per side
    steep_planes: str = "tilted"        # local-defocus planes steeper than preprocess.MAX_TILT_DEG (30 deg): "tilted" -
                                        # given to the particles when the collection itself is tilted (most of the job's
                                        # micrographs agree on a steep tilt and its direction, each plane measured on
                                        # >= 7 regions at z >= 12: preprocess.tilted_collection) and the micrograph's
                                        # plane agrees with them; "off" - never (jobs made before this setting: off).
                                        # EMPIAR-10097 (40 deg tilted grids), this rule's 86 of 100 planes at a Refine3D's
                                        # poses (Reconstruct, 6WXB, better hand): 4.72 -> 4.59 A, map-model FSC
                                        # 0.5 8.53 -> 7.66 A (8 - 5 A band 0.007 -> 0.375); a Refine3D from them 3.65 A,
                                        # map-model 4.15 A (a Live run with a per-micrograph z > 12 rule: 3.49 / 5.69 A);
                                        # one of our untilted data sets: its one false 38 deg plane at z 12.4 is
                                        # not applied (preprocess.py, STEEP_Z)
    ice_mfp_a: float = 1770.0           # ice thickness from the electrons each micrograph lost (preprocess.relative_thickness):
                                        # t - t_thinnest = ice_mfp_a ln(I_brightest / I). 1770 A: 300 kV with an energy
                                        # filter (15 eV slit) and a 100 um objective aperture, the zero-loss (395 nm) and
                                        # aperture (322 nm) mean free paths of Rice et al. 2018 combined - the combination
                                        # is this program's assumption (preprocess.py, ice thickness); without an energy
                                        # filter Rice et al. measured 3,329 nm, so the numbers are ~19x too small. 0: not shown
    flip_y: bool = False                # mirror the frames in y after reading. RELION reads TIFF movies y-flipped
                                        # relative to the file's row order: on the RELION 5 tutorial movies its
                                        # micrographs are the y-mirror of those made with flip_y off (cc 0.32 vs -0.01), with the gain
                                        # applied as is. True gives RELION's micrographs, pick coordinates,
                                        # astigmatism angles and map hand; any gain is then oriented to the flipped frames
    mode: str = "default"               # "default" (standard Fourier binning), "laptop" (fast real-space binning, local motion), "screen" (whole-frame motion only, for screening)
    dtype: str = "float16"              # micrographs on disk: float16 (half the space) or float32

    # (micrograph_format int8: the copy is about 2.6x smaller than the float16 MRC on our micrographs, micstore.py)
    micrograph_format: str = "project"  # "project" = the project's setting (micstore.py), "mrc": the MRC micrographs
                                        # only, "int8": beside each MRC an internal int8 + zstd copy (<name>.mrc.m8z,
                                        # several times smaller than the float16 MRC) that Celeris reads instead of the
                                        # MRC while it is valid; the MRC stays the file other programs read
    figures: str | int = "sample"       # control figures: sample (drawn while the run goes: micrographs 1, 2, 5, 10, 20,
                                        # 50, then every 100th; + the outliers at the end) | all | outliers (+ the first
                                        # micrograph, at the end) | none | N (the first N, live, + the outliers)
    gpus: str = "auto"                  # GPUs (nvidia-smi numbers) the queue runs it on: "auto" one free GPU, "any:2",
                                        # "all" or a list "0,2": one worker thread per GPU, the movies shared among them
                                        # (pipeline._run; same results as one GPU). A movie chain (MotionCtf -> Pick ->
                                        # Extract) runs on its first job's
    eer_grouping: int = 40              # EER movies (Falcon 4 / 4i): hardware frames summed into one fraction
                                        # (~1000 frames per movie -> ~25 fractions); the frames after the
                                        # last whole group are spread over the fractions, not dropped (preprocess.read_eer)
    eer_upsampling: int = 1             # EER: 1 physical pixels (4096^2), 2 the sub-pixel grid (8192^2: give the pixel size
                                        # of that grid and bin 2). EER frames are in file row order, as RELION renders them
    movie_read: str = "auto"            # how the movies are read (movieio.py; the same frames either way): sequential =
                                        # one file at a time, whole, by one reader thread per disk, the decoding processes
                                        # working on the bytes; parallel = each decoding process reads its own file; auto =
                                        # sequential on a spinning disk (sysfs rotational, through partitions / LVM / md),
                                        # parallel on SSD / NVMe and network file systems. Every reader of the job's movies
                                        # (Polish, gain estimate, Denoise) follows it; CELERIS_MOVIE_READ overrides it.
    first_frame: int = 0                # frames kept (EER: fractions), numbered from 0: first_frame .. last_frame
    last_frame: int = 0                 # inclusive; last_frame 0 = through the last frame (first 2, last 39 = the third
                                        # to the 40th frame). dose_total stays the dose of all the
                                        # movie's frames: the kept ones are weighted at their accumulated dose, after the
                                        # pre-exposure of the dropped first frames (preprocess.frame_window); every reader
                                        # of the job's movies (Polish) uses the same frames
    ctf: str = "fit"                    # fit: the CTF of every micrograph is fitted and corrected downstream (cryo-EM);
                                        # flip: fitted, but the particle jobs only phase-flip (the sign of the CTF: no
                                        # amplitude weighting, no Wiener terms from |CTF| - negative stain, low
                                        # resolution, a fit you trust for its zeros only); none: no CTF at all - not
                                        # fitted, CTF = 1 in every particle job (stain or other data without usable Thon
                                        # rings). Picking phase-flips the micrograph with the fit (fit, flip) or not (none)
    ctf_res_lo_a: float = 30.0          # CTF fit band, low-resolution end (A)
    ctf_res_hi_a: float = 4.2           # CTF fit band, high-resolution end (A): 4.2 A stops short of the 3.7 A ice ring
                                        # (preprocess.estimate_ctf; beyond Nyquist the band ends at Nyquist). Stain: the
                                        # rings fade by ~10-15 A, so a band ending there fits the first zeros only
    sample_tilt: bool = False           # also each micrograph's sample tilt (angle and axis of the defocus plane) and an
                                        # upper bound on the sample's thickness from where its Thon rings fade
                                        # (ctfthick.py, CTFFIND5's model, on the tilt-corrected spectrum): lamellae.
                                        # Off: not measured (seconds per micrograph)
    defocus_min_a: float = 1000.0       # CTF fit: defocus search range (A), nearest to focus
    defocus_max_a: float = 50000.0      # CTF fit: defocus search range (A), furthest from focus
    phase_shift: str = "auto"           # auto fits a phase shift with defocus and astigmatism when acquisition
                                        # metadata indicate a phase plate. Without that evidence auto is off.
                                        # fit searches every micrograph, off keeps the phase shift at zero.
    phase_min_deg: float = 0.0          # phase plate fit: the phase shift searched from (deg) ...
    phase_max_deg: float = 180.0        # ... to (deg) within the positive half-cycle. A shift + 180 deg has the
                                        # same power but opposite sign.
    stain: bool = False                 # negative-stain sample: the jobs after this one start from stain defaults
                                        # (stain.py: particles brighter than the background, no CTF-fit limit in Curate,
                                        # no automatic class choice, the live session's 2D rule) - the forms show them
    junk_mask: str = "auto"             # region map of each micrograph (regions.py, ~17 A/px): "map" makes it once here
                                        # and keeps it in data/NNN/Regions (~90 kB a micrograph; ice_share per micrograph)
                                        # for Pick's region filter and Extract's junk columns; "on" also leaves junk
                                        # (thick / edge / contamination: regions.JUNK_CLASSES) out of the CTF fit's
                                        # spectrum, the local-defocus tiles, ice_ring and exposure; "off" neither. auto:
                                        # "map" on cryo-EM, "off" on stain. "on" is not the default: on a 1,731-micrograph
                                        # test set (defocus vs CtfRefine's per-micrograph median) masking gave no better
                                        # defocus and a worse CTF fit resolution on micrographs with much non-ice area
                                        # (fewer tiles: noisier spectrum; carbon beside the hole has Thon rings
                                        # at nearly the particles' defocus)
    keep_halves: int = 64               # the dose-weighted sums of the even and of the odd frames of the first this many
                                        # micrographs kept (data/NNN/Halves/<stem>.mrcs, 2 sections, float16, Fourier-
                                        # binned to HALVES_APIX_A 2 A: ~10-16 MB a micrograph, about a third of the
                                        # micrograph's own file): what a Denoise job trains on (Noise2Noise). -1: every
                                        # micrograph; 0: none (a Denoise job then reads its training movies again)

    VERSION = 2
    phase_plate: InitVar[str | None] = None    # old Python callers, absent from the form and stored settings

    def __post_init__(self, phase_plate):
        if phase_plate is not None:
            self.phase_shift = phase_plate

    @classmethod
    def renamed(cls, values: dict) -> dict:
        if "phase_plate" in values:
            values.setdefault("phase_shift", values.pop("phase_plate"))
        return values

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        # Presets and workflow steps are partial. Only rename fields they supplied.
        return cls.renamed(dict(params))

    @classmethod
    def migrate_job(cls, job, params: dict, from_version: int) -> dict:
        # A stored job with no setting used zero phase. A Boolean is an import marker.
        return dict(cls.migrate(params, from_version), phase_shift=phase_mode(params))


CTF_MODES = ("fit", "flip", "none")
PHASE_PLATE_MODES = ("auto", "fit", "off")


def legacy_phase(params: dict, settings=None) -> bool:
    """A saved pre-guard search keeps its convention until the user changes its phase settings."""
    if params.get("phase_plate") != "fit" or "phase_shift" in params:
        return False
    if settings is None:
        return True
    return (getattr(settings, "phase_shift", settings.phase_plate) == "fit" and
            all(getattr(settings, k) == params.get(k, getattr(MotionSettings, k))
                for k in ("phase_min_deg", "phase_max_deg")))


def given_phase(params: dict) -> bool:
    """Imported nonzero phases, independent of the editable MotionCtf mode.
    Earlier imports used a Boolean in the field now reserved for the mode."""
    return params.get("given_phase", params.get("phase_shift") is True)


def phase_mode(params: dict) -> str:
    """Stored MotionCtf mode. A Boolean phase_shift marks imported values, never a fit request.
    Jobs without the setting keep the original zero phase or their explicit phase_plate search."""
    value = params.get("phase_shift")
    if not isinstance(value, str):
        value = params.get("phase_plate") or "off"
    m = value.lower()
    if m not in PHASE_PLATE_MODES:
        raise ValueError(f"phase_shift (phase_plate) {m!r}: one of {', '.join(PHASE_PLATE_MODES)}")
    return m


def phase_range(params: dict) -> tuple[float, float] | None:
    """Phase search range (degrees) for fit or auto, None when no phase can be fitted."""
    if phase_mode(params) == "off" or ctf_mode(params) == "none":
        return None
    lo = params.get("phase_min_deg")
    hi = params.get("phase_max_deg")
    return (float(MotionSettings.phase_min_deg if lo is None else lo),
            float(MotionSettings.phase_max_deg if hi is None else hi))
JUNK_MODES = ("auto", "on", "off", "map")


def junk_mode(params: dict) -> str:
    """What a MotionCtf job does with its region map (setting junk_mask): "on" the map is made, kept and the CTF fit /
    ice measures leave junk out (regions.JUNK_CLASSES); "map" made and kept only; "off" neither. auto: AUTO_JUNK on cryo-EM, "off" on
    stain (the network has seen cryo-EM only). Jobs from before the setting: "off" (as they ran)."""
    m = str(params.get("junk_mask") or "off").lower()
    if m not in JUNK_MODES:
        raise ValueError(f"junk_mask {m!r}: one of {', '.join(JUNK_MODES)}")
    if m == "auto":
        return "off" if params.get("stain") else AUTO_JUNK
    return m


AUTO_JUNK = "map"          # masking the CTF fit was neutral to worse on our D2 set (MotionSettings.junk_mask)


def ctf_mode(params: dict) -> str:
    """A MotionCtf job's CTF mode (its `ctf` setting; older and imported jobs: "fit")."""
    m = str(params.get("ctf") or "fit").lower()
    if m not in CTF_MODES:
        raise ValueError(f"ctf {m!r}: one of {', '.join(CTF_MODES)}")
    return m


@dataclass
class PickSettings:
    diameter_a: float = 0.0             # blob (the particle's short dimension); 0: not known yet - the job waits for
                                        # it (set it once the micrographs are there: scheduler.change_settings)
    dark: bool = True                   # particles darker than the background (cryo); False for negative stain
    min_dist_frac: float = 0.5           # x diameter: T20S recall 90.8% (0.4: 97.2% at 1.6x the picks; 0.6: 76%)
    threshold: float | None = None      # None: automatic per micrograph (blob: where its peaks stand above the same
                                        # micrograph with random phases; generous, 2D cleans up)
    blob_shape: str = "auto"            # blob score: auto - the shape (disk or ring, of several sizes) these micrographs
                                        # stand out with most, chosen on the first ones (picking.blob_auto_candidates);
                                        # a picking.BLOB_SHAPES name ("disk 0.6", "ring 0.75", ...) - that shape for
                                        # every micrograph, no vote (what a job that voted holds afterwards);
                                        # disk - the plain normalised disk (negative stain; older jobs); log -
                                        # Laplacian of Gaussian over diameters diameter_a to diameter_max_a
                                        # (picking.log_candidates; score in robust sd of the response)
    diameter_max_a: float = 0.0         # log: the largest particle diameter (A) searched (0: 1.25 x diameter_a)
    upper_threshold: float | None = None    # picks scoring above this are dropped (very
                                        # strong blobs - ice, carbon, aggregates); None: no upper limit
    max_std: float = 2.0                # contamination filters (picking.select)
    max_mean: float = 3.0               # contamination filter: largest |local mean| of a pick, in standard deviations
    figures: str | int = "sample"       # sample (live: micrographs 1, 2, 5, 10, 20, 50, every 100th; + outliers) | all |
                                        # outliers (+ the first micrograph) | none | N (first N live + outliers)
    templates: int = 0                  # template picking instead of the blob: a Class2D / Select job (its class
                                        # averages) or a Refine3D / InitialModel / HeteroRefine / Sharpen job (projections
                                        # of its map); diameter_a still sets the binning, window and spacing
    template_classes: tuple = ()        # 2D templates: only these 1-based classes (a Select: of its classification, among
                                        # its own); HeteroRefine / Class3D: the class whose map (1)
    template_file: str = ""             # templates from outside the project instead: an .mrcs of class averages (white
                                        # protein, e.g. another collection's 2D; template_classes picks from it) or an .mrc map
    template_ctf: bool = True           # templates multiplied by each micrograph's |CTF| (the micrograph is phase-flipped,
                                        # so they carry the particles' CTF amplitudes), applied after the in-plane
                                        # rotations: template-pick AP +.10 - +.34 on six benchmark sets, the gap to
                                        # cryoSPARC's Template Picker after 2D .18 -> -.03 (mean of three Class2D seeds),
                                        # no time cost (records/benchmarks/picking-vs-cryosparc.md)
    n_projections: int = 40             # map templates: directions over the sphere
    angle_step: float = 0.0             # in-plane step (deg); 0: one working pixel at the particle's edge (~6 deg)
    curate: int = 0                     # a Curate job: only the micrographs it accepts are picked (and extracted)
    region_min: float = 0.05            # the region filter's limit: lowest P(ice) of a kept pick (regions.MIN_ICE); the
                                        # Pick page's overlay and slider change it without picking again
    pick_on_carbon: bool = False        # keep picks on the carbon film beyond a hole edge (a sample that adsorbs to it);
                                        # off: the region filter leaves them out (junkpicks.py)
    region_filter: bool = True          # regions.py: drop candidates in film / thick ice / edges / contamination (the
                                        # region map of every micrograph is kept in data/NNN/Regions/<stem>.npz; the
                                        # candidate's region value is the pick column "region"). On by default: at 0.05
                                        # held-out data lost 0 / 0 / 0 / 1.0 % of their true particles (regions.py). Off on
                                        # stain (stain.defaults). Filaments: no P(ice) column (a filament crosses film);
                                        # traces are cut where they lie on contamination (filament.cut_at_junk: not
                                        # edges or a margin - on a pilus set those held real filaments), pieces
                                        # shorter than the tracer's minimum dropped
    membrane: str = "off"               # membranes (vesicles, enveloped particles) traced in each micrograph
                                        # (membranes2d.py: a two-line bilayer filter, stick voting, curves; region-map
                                        # film / edge left out) and the picks placed relative to them: off; trace (the
                                        # columns membrane_dist_a - signed distance of the pick from the membrane's
                                        # middle, + outside -, membrane_normal_deg, membrane_curve; nothing dropped);
                                        # avoid (picks centred on a membrane go: |distance| < half the bilayer + a
                                        # quarter diameter); outside / inside (only picks at a distance from
                                        # membrane_min_a to membrane_max_a on that side: proteins standing on a
                                        # membrane, side views); along (no blob: candidates every membrane_step_a along
                                        # each membrane, membrane_offset_a off its middle - side views of what stands on
                                        # or under a membrane, scored by their density, all kept: 2D sorts them). Not
                                        # with filaments or templates
    membrane_bilayer_a: float = 37.0    # distance between the bilayer's head-group lines (A; 35-40 for lipid bilayers,
                                        # 37 measured on the vesicle profiles of a membrane-vesicle data set)

    # (membrane_offset_a 75: where 119 hand-marked proteins of a vesicle data set stand, median 76 A out; 92 % of them
    # within 75 A of a candidate)
    membrane_offset_a: float = 75.0     # along: each pick centre moved this far (A) along the membrane's outward normal
                                        # (+ away from the vesicle's / curve's centre, - inwards; 0: on the bilayer's
                                        # middle; the default: where proteins standing on a vesicle are found), so the
                                        # box centres on a protein standing on (or under) it; the pick's
                                        # membrane_normal_deg points from the membrane to it (outside up in its frame)
    membrane_undecided: str = "drop"    # along with an offset: membranes whose outward side the curvature does not
                                        # decide (straight pieces; membrane_decided 0): drop; both (picks on both sides,
                                        # each normal from the membrane to the pick); keep (the less dense side out)
    membrane_min_a: float = 0.0         # outside / inside: nearest pick centre to the membrane's middle (A);
                                        # 0: half the bilayer + half the diameter (a particle touching the membrane)
    membrane_max_a: float = 0.0         # outside / inside: farthest (A); 0: half the bilayer + the diameter
    membrane_step_a: float = 0.0        # along: distance between candidates along a membrane (A); 0: min_dist_frac x
                                        # the diameter
    membrane_threshold: float = 1.0     # membranes kept: a traced curve whose highest saliency reaches this x the
                                        # micrograph's automatic membrane threshold (the bilayer filter's phase-randomised
                                        # null; 0.5 - the trace's lower level - shows every curve traced, higher fewer)
    membrane_min_length_a: float = 300.0   # membranes kept: at least this long (A; down to 100 without tracing again).
                                        # These two, the offset, step, distance band, undecided side and the mode (not to
                                        # or from along) change on the job itself from its page (membranepick.py): every
                                        # curve is kept in data/NNN/Membranes, the picks are made again from it
    filament_width_a: float = 0.0       # > 0: filaments of this diameter (A) are traced (filament.py) instead of blob /
                                        # template picking, segments placed along them with the pick columns
                                        # psi_prior_deg, filament_id (per micrograph), track_len_a, bend_deg; diameter_a
                                        # defaults to it (binning, Extract's box). threshold: the filament score, the
                                        # median robust z of its bar score (None: filament.KEEP_Z; every traced filament
                                        # is a candidate, so the Pick page's threshold keeps more or fewer whole
                                        # filaments); max_std is not applied (a filament raises its own local
                                        # standard deviation: 2.5 - 4.8 x the median on simulated filaments)
    filament_step_a: float = 0.0        # filaments: distance between segment centres along a filament (A;
                                        # usually a whole number of rises); 0: half the width
    noise_floor: float = pk.BLOB_NOISE_FLOOR    # automatic blob: a candidate is kept only when its plain correlation
                                        # with the shape reaches this quantile of the peaks of the micrograph's
                                        # phase-randomised copies (column noise_ok): the score's local normalisation lifts
                                        # peaks of empty ice to particle scores; 0: off (picking.BLOB_NOISE_FLOOR)
    min_score: float = pk.BLOB_MIN_SCORE    # automatic blob: the automatic threshold is at least this score (z); where
                                        # the noise copy holds few peaks the automatic rule kept every candidate; 0: off
    pick_on: str = "raw"                # raw: the motion-corrected micrographs; denoised: the copies of the newest
                                        # finished Denoise job of these micrographs (fixed when the job is made: params
                                        # denoise_job; refused when it lacks a copy of a micrograph - no fallback to
                                        # raw), back on the raw grid (pickon.on_raw_grid), so positions are in the raw
                                        # micrographs' frame and Extract cuts the particles from the raw micrographs.
                                        # Blob and template picking (not filaments, membranes).
    gpus: str = "auto"                  # GPUs: "auto" one free GPU; "any:2", "all", "0,2": the micrographs shared
                                        # among them, one worker each (alone; in a chain the first job's setting)
    learned_confirm: bool = False       # automatic blob: a candidate below the automatic threshold is also kept where
                                        # DeepPick's general network picks the same place and it scores at least
                                        # min_score (column learned_ok; picknet.confirm_positions, picking.confirmed);
                                        # with the automatic threshold only; off: the threshold alone. Opt-in (preset
                                        # "Crowded micrographs (learned confirmation)"): after 2D it helped crowded
                                        # high-contrast sets and lost on a low-contrast sparse one
                                        # (records/benchmarks/picking-crowded-threshold.md, follow-up)

    VERSION: ClassVar[int] = 5          # stored with the job only: no migration - a setting an older job lacks is at
                                        # its current default (template_ctf, noise_floor, min_score, blob_shape, pick_on,
                                        # learned_confirm)


DEDUP_PICK_HALF = -2.0     # ExtractSettings.dedup_a of re-centring jobs made before version 3: half the pick diameter


@dataclass
class ExtractSettings:
    VERSION: ClassVar[int] = 6          # 2: the box in pixels only (raw_box, box_px); version 1 had box_a (A) and
                                        # particle_apix (A/px): extract_settings converts them. 3: re-centring's
                                        # dedup_a -1 = jobs.duplicate_distance (was half the pick diameter: migrate).
                                        # 4: micrograph_limits "panel" flags astigmatism over 2,000 A instead of
                                        # leaving it out where the panel has no saved limit (curate.FLAGS). 5: also
                                        # defocus under 3,000 A, and CTF fits 8 - 10 A with the limit at 10 A. An older
                                        # job keeps the defaults it was made with (miclimits._defaults_version), also
                                        # after Change settings, which writes the current version with param
                                        # gate_defaults (gate_legacy True before: version 1). 6: refocus of particles
                                        # of a particle job (recenter / select) multiplies by their own CTF (CtfRefine,
                                        # Polish: ctf_source) and writes it into the table; older jobs the MotionCtf's
    particle_a: float = 0.0             # longest particle dimension (A; the automatic box and the 2D mask); 0: 1.3 x
                                        # the Pick job's diameter (box fixed when the Pick job has one: extract_box)
    raw_box: int = 0                    # extraction box in micrograph pixels, moved to the nearest FFT-friendly even
                                        # size (2^a 3^b 5^c); 0: automatic, the particle + its CTF-spread signal at
                                        # the measured defocus (measured_box_defocus; at most 2 um) up to box_res_a
                                        # (picking.box_for; T20S, 160 A: 250 px at 1.315 A and 2 um)
    box_px: int = 0                     # box saved after Fourier cropping (px, FFT-friendly, at most raw_box): the
                                        # particles' pixel size is the micrograph's x raw_box / box_px. 0: raw_box
                                        # (no binning)
    box_res_a: float = 5.0              # automatic raw box: it holds the CTF-spread signal up to this resolution (A)
    dtype: str = "float16"              # particle stacks on disk: float16 (half the space) or float32
    particle_format: str = "project"  # particle stacks written as: "project" = the project's setting (Compute &
                                    # storage), "mrcs" (MRC), "int8" (.npy, 2x smaller than float16), "int8-zstd" (.i8z,
                                    # ~2.6x); stored resolved when the job is made (particlestore.py)
    dark: str | bool = "pick"           # particles darker than the background: "pick" (default) as the Pick job found them
                                        # (its own dark setting: on for cryo-EM, off for negative stain); True: dark - the
                                        # contrast is inverted so the protein is white (cryo-EM); False: kept as they
                                        # are (negative stain). The job stores the value it used (True / False)
    select: int = 0                     # a Select job: extract only its particles (by uid)
    refocus: int = 0                    # EXPERIMENTAL CTF refocusing: 0 off; 2 / 3: each particle is
                                        # cut in a window of 2 / 3 x the box, multiplied by its CTF there and only the
                                        # box kept, so a compact box holds the signal the CTF spread half a box (one box)
                                        # beyond it; the loader windows and whitens such images (engine refocus_images,
                                        # Optics.refocus). The CTF: from the particles of a refinement / CtfRefine /
                                        # Polish (Extract from them: re-centred) their own per-particle defocus,
                                        # astigmatism and phase shift, written into the table too; from picks the
                                        # MotionCtf job's. Refused when those particles' images get optics corrections
                                        # (CtfRefine beam tilt, trefoil, magnification, even aberrations): the window
                                        # is cut from the uncorrected micrograph. Order: extract with refocus 0, refine /
                                        # CtfRefine / Polish, extract again with refocus from those particles. Class2D,
                                        # InitialModel, Refine3D, Reconstruct, HeteroRefine and Class3D take them; jobs
                                        # with an image model of their own refuse (jobs.REFOCUS_REFUSED: CtfRefine
                                        # among them). Not filament segments, not ctf flip / none
    junk_mask: str = "auto"             # "columns": per-particle junk_box (share of the box on junk: thick / edge /
                                        # contamination of the MotionCtf job's region map) and junk_dist_a (A to the
                                        # nearest junk, at most 2000) for filters (ParticleSets rules, the Live gate);
                                        # "on" also normalises each particle on the ice of its background ring only;
                                        # "off" neither. auto: "columns" on cryo-EM (filament segments too), "off" on stain.
                                        # On a 69,071-particle test set at fixed poses the particles with junk_box >= 0.2
                                        # (10 %) reconstructed worse than a random set of their size (weaker particles),
                                        # but leaving them out gave the same map as all - a column to look at, not a rule. "on" changes nothing in Celeris's own jobs (the loader normalises
                                        # every image again on its own background: same FSC to 4 digits), only exported
                                        # stacks
    membrane_subtract: bool = False     # membranes (vesicles, enveloped particles) subtracted from the micrograph before
                                        # the particles are cut (membranes2d.membrane_model): the picks job's traced
                                        # membranes (Pick membrane), else traced here; per ~400 A of membrane its own
                                        # mean profile across it (CTF fringes included, proteins on it left out by a
                                        # 2.5 sd clip) out to 50 A from its middle. For proteins on a membrane: the
                                        # bilayer, much denser than them, no longer drives their alignment
    micrograph_limits: str = "panel"    # "panel": micrographs outside the limits of the MotionCtf page's micrograph panel
                                        # (saved there, else the defaults it shows) and those left out there by hand are
                                        # not extracted - the panel's selection goes forward (miclimits.Gate; a Curate job
                                        # on the picks wins); micrographs only flagged (by default astigmatism over
                                        # 2,000 A, defocus under 3,000 A, CTF fit 8 - 10 A: curate.FLAGS) are extracted
                                        # and counted in its summary; "none": every
                                        # picked micrograph
    recenter: int = 0                   # a 2D / 3D alignment of these picks (recenter_sources): extract its particles,
                                        # each centred at its aligned centre (centre in that job's extraction + its shift)
    dedup_a: float = -1.0               # duplicates: of particles whose centres (picked or, re-centred, aligned) are
                                        # closer than this (A) only the best-scoring is kept. -1: the duplicate distance
                                        # every 3D job uses (jobs.duplicate_distance: half the pick diameter; filament
                                        # segments half a step; TemplateMatch picks: none - its close picks are at other
                                        # depths, a value > 0 applies to them); 0: keep all; -2: half the
                                        # pick diameter for re-centred particles (Extract jobs made before version 3)
    export: tuple = ()                  # ("relion", "cryosparc"): write particles.star / particles.cs at the end
    gpus: str = "auto"                  # GPUs: "auto" one free GPU; "any:2", "all", "0,2": the micrographs shared
                                        # among them, one worker each (alone; in a chain the first job's setting)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        # version 1's box_a / particle_apix need the micrograph pixel size: extract_settings converts them (with the
        # project); without it a version-1 job keeps a fixed box as its saved box at the same binning.
        # Before version 3 a re-centring Extract's automatic dedup_a was half the pick diameter, aligned centres only
        # (DEDUP_PICK_HALF keeps that rule; TemplateMatch picks: 2.5 x the 3D jobs' distance)
        p = dict(params)
        if from_version < 3 and p.get("recenter") and float(p.get("dedup_a", -1.0)) < 0:
            p["dedup_a"] = DEDUP_PICK_HALF
        return p


def optics_of(project: Project, job: Job) -> Optics:
    """Optics of the MotionCtf job a job descends from, with its CTF mode (no_ctf: ctf "none", phase_flip: "flip")."""
    j = job if getattr(job, "type", None) == "MotionCtf" else project.ancestor(job, "MotionCtf")
    if j is None:
        raise ValueError(f"{job.name} has no MotionCtf ancestor")
    m = ctf_mode(j.params)
    return Optics(j.params["kv"], j.params["cs_mm"], j.params["amp_contrast"], no_ctf=m == "none",
                  phase_flip=m == "flip")


def mic_job_of(project: Project, job):
    """The MotionCtf job a job descends from (itself if it is one), or None."""
    try:
        j = project.job(job)
        return j if j.type == "MotionCtf" else project.ancestor(j, "MotionCtf")
    except (KeyError, ValueError):
        return None


def is_stain(project: Project, job) -> bool:
    """Whether a job descends from a MotionCtf job marked as negative stain (its `stain` setting)."""
    mc = mic_job_of(project, job)
    return bool(mc is not None and mc.params.get("stain"))


def no_ctf(project: Project, job) -> bool:
    """Whether a job's micrographs / particles have no CTF (MotionCtf ctf "none")."""
    mc = mic_job_of(project, job)
    return mc is not None and ctf_mode(mc.params) == "none"
