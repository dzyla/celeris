# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Settings presets of the job types (docs/presets.md): named, partial settings a job form, the Python API and MCP
new_job start from.

A preset = job type + name + description + the settings it sets (only those; never an input, never a setting that
names a job of one project) + the settings version it was written for. Three places, merged per job type:

    builtin   BUILTIN below, shipped with the package; every value is justified next to it by a measurement or a
              field comment in the code (tests/test_presets.py coerces each against its job type's settings, so a
              renamed setting fails the test, not a user)
    user      ~/.config/celeris/presets.yaml (CELERIS_PRESETS names another file): every project of this user; also
              holds the last preset used per job type ("last_used")
    project   project.json "presets": this project only

Applying a preset: the job type's defaults, then the preset's values, then what the caller sets explicitly. A preset
read back from a file is checked, never trusted: an older settings version is upgraded (the class's migrate), and a
setting that no longer exists, a value that does not convert or a setting that names a job is left out and reported
in `problems` - settings change over time, a preset saved a year ago must not stop a job from being made.

Besides `values` a preset may have `ask` (settings it wants the user to look at: highlighted in the form, e.g. the
symmetry) and `special` ({input: [values]}: non-job values of a many input, e.g. HeteroRefine's "decoy" references,
added to the maps the user chose). Extract boxes are in pixels: a preset's box_px (saved box) without raw_box is
completed by `resolve` from the job's picks with the automatic raw box at the saved box's own Nyquist (so 64 px is a
64 px box around the particle, not 64 micrograph pixels); a preset's saved_apix (A/px, a preset key, not a setting)
becomes raw_box (automatic at that Nyquist) + box_px. Version-1 Extract presets (box_a / particle_apix in A) are read
as raw_box_a / saved_apix and resolved the same way.
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import json
import os
import re
from . import pathmap

# ------------------------------------------------------------------------------------------------- built-in presets
# Field names are the settings dataclasses' (jobs.py, pipeline.py, class3d.py, ...). Each value's comment says where it
# comes from: a field's help comment ("field comment"), a benchmark in docs/ or records/, or the user's processing
# recipe (movies -> MotionCtf -> micrographs with CTF better than 6 A -> picks -> 64 px extraction -> 2D until no junk
# -> ab initio -> 3D classification -> re-extraction at Nyquist ~4-5 A, then ~2 A -> Refine3D, CtfRefine, Polish,
# local regularisation). No preset sets only defaults: "Default" (no preset) is the job's defaults, the measured choice.
BUILTIN: list[dict] = [
    # ---------------------------------------------------------------- MotionCtf
    dict(type="MotionCtf", version=2, name="Super-resolution movies (bin 2)",
         when='Super-resolution movies: Fourier-binned 2x to the physical pixel.',
         description="Movies recorded in super-resolution: Fourier-bins the frames 2x to the physical pixel. Give the "
                     "super-resolution pixel size as the pixel size.",
         values=dict(bin=2.0),                      # field comment: "2: super-resolution -> physical pixels"
         ask=["apix"]),
    dict(type="MotionCtf", version=2, name="Match RELION (TIFF, flip y)",
         when='TIFF movies whose picks or astigmatism must match a RELION project.',
         description="TIFF movies whose picks, astigmatism angles or map hand must match a RELION project of the same "
                     "movies: mirrors the frames in y as RELION reads them.",
         values=dict(flip_y=True)),                 # benchmark-bgal-movies.md: pick recall vs RELION 12 % -> 64 %,
                                                    # astigmatism angle difference 30 -> 2 deg with flip_y
    dict(type="MotionCtf", version=2, name="No usable gain reference (estimate from the movies)",
         when="No gain file, or one that matches no orientation of the movies.",
         description="The gain reference is estimated from the movies themselves (an even sample of 200 over the "
                     "session, one gain per frame shape and segment). For movies recorded without gain correction "
                     "when the session's gain file is missing or does not describe the movies; the run's fixed-pattern "
                     "check says whether a gain file you have matches.",
         values=dict(gain="estimate")),
         # records/benchmarks/gain-estimate.md part 2 (12 sets: K2, K3, Falcon 4 EER, 200 movies each, rule fixed
         # before the runs): the estimate as good as the reference arm on 11 of 12 (the exception: no arm matched);
         # no gain correction cost beta-gal (200 kV K2) 2.97 vs 2.75 A; the session's gain file did not describe its
         # movies on 4 sets (match 0.02-0.25), where the estimate was the only correction. gain_movies 200 = the
         # measured input size.
    # Taken out (RETIRED below): "Laptop / low-power", "Screening / ultra-fast", "Tilted collection".
    # ---------------------------------------------------------------- Curate
    dict(type="Curate", name="CTF better than 6 Å",
         when='First cut after motion correction: CTF fit 6 Å or better, decided automatically.',
         description="Keeps the micrographs whose CTF fit reaches 6 Å or better, decided automatically (no review). "
                     "The usual first cut after motion correction.",
         values=dict(max_ctf_fit_a=6.0, mode="auto"), version=3),   # the processing recipe, not a measured limit
                                                         # (no record compares 6 with 10 A); motion_outliers stays
                                                         # off (field comment, our D2 set: motion that costs
                                                         # resolution shows in the CTF fit). v2: astigmatism flagged
    dict(type="Curate", name="CTF better than 6 Å, review",
         when='The same 6 Å limit; you confirm the micrographs.',
         description="The same 6 Å CTF-fit limit, but the job waits for you to go through the micrographs and confirm "
                     "(your verdicts override the limit).",
         values=dict(max_ctf_fit_a=6.0, mode="review"), version=3),
    # ---------------------------------------------------------------- Pick
    dict(type="Pick", name="More picks (closer spacing)",
         when='More of the real particles (1.6x the picks); 2D removes the extra junk.',
         description="Picks closer together (0.4 x the diameter): more of the real particles at about 1.6x the picks; "
                     "2D classification removes the extra junk.",
         values=dict(min_dist_frac=0.4), version=5),   # field comment: T20S recall 97.2 % at 1.6x the picks (0.5: 90.8 %)
    dict(type="Pick", name="Negative stain",
         when='Stain micrographs in a chain not marked as stain (marked: these are its defaults).',
         description="Negative-stain micrographs: particles brighter than the background, picked with the plain disk.",
         values=dict(dark=False, blob_shape="disk", region_filter=False, template_ctf=False, noise_floor=0.0,
                     min_score=0.0), version=5),   # field comment: "False for negative stain"; a stain micrograph's
                                    # CTF fit is often unreliable, so templates are not filtered by it; the rest as
                                    # stain.DEFAULTS (the automatic blob, its floors and the region map: cryo-EM only)
    dict(type="Pick", name="Filaments (traced)",
         when='Filaments: segments traced along each filament; set width and step.',
         description="Filaments or helical assemblies: traces each filament and places segments along it, each with "
                     "its direction (psi prior) and filament number. Set the filament width and the distance between "
                     "segments (a whole number of rises, 10–30 % of the box).",
         values={},                                 # filament_width_a > 0 turns tracing on (field comment); TMV: width
         ask=["filament_width_a", "filament_step_a"], version=5),   # 180 A, step 28.16 A = 20 rises
    dict(type="Pick", name="Cleaner picks (on denoised micrographs)",
         when="Fewer junk picks for 2D, from a finished Denoise job; a few real particles fewer.",
         description="Picks on the copies of the newest finished Denoise job of these micrographs (positions on the "
                     "raw micrographs, particles cut from the raw ones). On five held-out sets the precision at the "
                     "automatic threshold rose on every set (e.g. 0.65 -> 0.95, 0.31 -> 0.54) and the share of good "
                     "2D classes on four of five, with the recall of kept particles down on two (0.99 -> 0.96, "
                     "0.93 -> 0.82). Needs a Denoise job of these micrographs.",
         values=dict(pick_on="denoised"), version=5),
         # Blob with raw-micrograph features: AP worse on none of 5 sets, better on 2 (10216, 10671); precision at the automatic threshold
         # 10028 .765 -> .821, 10216 .647 -> .948, 10345 .312 -> .535, 10444 .099 -> .135, 10671 .124 -> .129;
         # 2D good share .875 -> .907, .648 -> .984, .432 -> .782, .241 -> .357, .431 -> .406; kept recall
         # 10028 .994 -> .955, 10345 .934 -> .817. Not the default: better on 2 sets where the rule needs 3.
    dict(type="Pick", name="Crowded micrographs (learned confirmation)",
         when="Crowded, high-contrast micrographs where the blob keeps too few of the touching particles.",
         description="With the automatic threshold of the automatic blob, a candidate below the threshold is also kept "
                     "where DeepPick's general network picks the same place. On crowded micrographs of high contrast "
                     "this kept more real particles after 2D classification; on sparse micrographs of low contrast "
                     "the extra picks were mostly junk and 2D classification did worse.",
         values=dict(learned_confirm=True), version=5),
         # records/benchmarks/picking-crowded-threshold.md, follow-up (opt-in, off by default): the rule taken through
         # 2D classification (door5_4), without the micrograph agreement check (picking.CONFIRM_AGREE 0).
         # Measured after 2D: rule door5_4 (general network, 4 scales, p >= .5, within .25 d, score >= min_score); the
         # shipped rule adds the agreement gate (>= .4 of the kept picks, >= 5 kept: door5_4g4), offline picks identical
         # on pk_d1, fewer elsewhere (pk_d2 4382 -> 4319, pk_h4 12243 -> 12115, pk_h3c 25170 -> 24842; not run
         # through 2D). Picks kept recall / precision, then recall after 2D at precision .6 / .7 / .8 (3 Class2D
         # seeds), as now -> door5_4:
         #   pk_d1 (crowded) .763/.642 -> .787/.646; .763 .739 .688 -> .787 .763 .711
         #   pk_h4 .756/.456 -> .786/.431; .378 .294 .176 -> .496 .308 .246
         #   pk_d2 .654/.418 -> .705/.414; .447 .412 .396 -> .521 .465 .402 (oracle recall .443 -> .436)
         #   pk_h2 unchanged within seeds; pk_d3 (sparse, low contrast) .176 .147 .147 -> .108 .108 .108;
         #   pk_h3c oracle recall .528 -> .490 (6 seeds). Not a default: worse on pk_d3 and pk_h3c.
         # The general network was trained on micrographs of pk_d1, pk_d2 and pk_d3 (training/picknet manifests):
         # their numbers are optimistic; pk_h2, pk_h3c and pk_h4 are in no manifest.
    # ---------------------------------------------------------------- TemplateMatch
    # The default (no preset): the cascade with stage_cuts auto (gates scaled for small particles and, above 100 A, on
    # micrographs whose expected sieve score is below 0.75 of the reference: tm2d EXPECT_SCALED_SHARE) and near_misses
    # off (case K1, D2 at 3.5 A, one TITAN RTX: 197 s per micrograph with the share at 1.0 and near_misses on, 7.9 s
    # with near_misses off, 3.4 s with the share at 0.75; recall 0.9817 / 0.9813 / 0.9771). Fast search keeps
    # near_misses=False explicit so it stays the quick choice whatever the default. The "careful" numbers below are the
    # cascade with the share at 1.0 and near_misses on (apoferritin without near misses: 0.73 at 4.2 s against 0.80 at
    # 7.9 s, Blackwell). Measured on the RTX 4500 Ada unless named; recall of the exhaustive detections on the same micrographs /
    # of the deposited particles, one-to-one within a quarter diameter; false picks on phase-randomised copies):
    #   held-out apoferritin (O, 144 A, 16 mics, exhaustive on 4: 738): careful 0.80 / 0.41, 1 false on 16, 9.9 s;
    #     Fast search 0.38 / 0.19, 0 on 16, 0.66 s; exhaustive 1.00 / 0.41 on 4, 4 false on 4, 263 s (RTX A5000)
    #   60S on lamellae and 50S in cells (8 windows each): careful = Fast search (gates fixed by both rules):
    #     0.93 / 0.95, 1 false on 8, 21 s; 0.96, 0 on 8, 11 s; exhaustive 4,666 s (Ada) and 4,471 s (Blackwell)
    #   panel, own template / symmetry / diameter, 3 mics each, exhaustive on 1 (RTX PRO 4500 Blackwell), no false
    #   pick on 3 copies anywhere: apoferritin (O, 130 A) Fast 0.44 / 0.37 at 1.3 s, careful 0.83 / 0.71 at 8.8 s,
    #   exhaustive 0.91 of the deposited at 56 s; D7 proteasome (160 A, sieve share 0.88 - 0.90) Fast 0.79 / 0.82 at
    #   2.6 s, scaled gates (stage_cuts scaled, the careful cascade) 0.91 / 0.90 at 9.4 s
    #   (Blackwell), exhaustive 0.94 at 1,606 s; C8 channel (110 A) Fast 0.09 / 0.01, careful 0.69 / 0.11,
    #   exhaustive 0.09 of the deposited (1,410 s); 80S 0.99 of the deposited both, 26 s
    dict(type="TemplateMatch", name="Fast search",
         when="Quicker cascade: fixed stage scores above 100 Å; finds fewer featureless particles.",
         description="A quicker fast-mode search: the stage scores are lowered only for particles up to about 100 Å "
                     "across, on every micrograph, and candidates just below the threshold are not searched again. "
                     "Large particles with much detail (ribosomes) are found as with the default; featureless ones "
                     "larger than about 100 Å (apoferritin, small channels) less completely.",
         values=dict(stage_cuts="size", near_misses=False), version=8),
    dict(type="TemplateMatch", name="Full search (exhaustive)",
         when="Every orientation and defocus at every pixel: the reference search, minutes to hours per micrograph.",
         description="The exhaustive search: every orientation and defocus value at every pixel of the micrograph, "
                     "the reference the fast mode is measured against. It takes minutes per micrograph for small "
                     "symmetric particles and hours for asymmetric ones or large images.",
         values=dict(mode="exhaustive"), version=8),
    # ---------------------------------------------------------------- Extract
    dict(type="Extract", name="64 px for 2D cleanup",
         when='First 2D rounds (cryo-EM or negative stain): a 64 px box around the particle.',
         description="Small, fast particles for the first 2D rounds: the automatic raw box around the particle, "
                     "Fourier-cropped to a 64 px saved box. Needs the particle size (from the Pick job or Particle size).",
         values=dict(box_px=64), version=6),        # the user's recipe; raw_box is filled in by resolve() (box_for at
                                                    # the 64 px box's own Nyquist, >= 1.5 x the particle)
    dict(type="Extract", name="Nyquist ~4–5 Å",
         when='Re-extraction for fast 3D cleaning: 2.25 Å pixels.',
         description="Re-extraction for fast cleaning in 3D (classifications, refinements to ~5 Å): 2.25 Å pixels, "
                     "Nyquist 4.5 Å (the saved box in pixels follows from the raw box). Choose the job to re-centre "
                     "on (a 2D or 3D alignment of these picks).",
         values={}, saved_apix=2.25, version=6,     # the user's recipe: Nyquist 4-5 A; 2 x 2.25 = 4.5 A (resolve():
         ask=["recenter"]),                         # the automatic raw box, saved box = raw x micrograph A/px / 2.25)
    dict(type="Extract", name="Nyquist ~2 Å (full)",
         when='Re-extraction for the final refinements: 1.0 Å pixels.',
         description="Re-extraction for the final refinements: 1.0 Å pixels (never finer than the micrograph's), "
                     "Nyquist 2 Å, with the automatic raw box for the CTF-spread signal. Choose the job to re-centre "
                     "on.",
         values={}, saved_apix=1.0, version=6,      # the user's recipe: Nyquist ~2 A. The automatic box (box_res_a 5 A)
                                                    # is large enough: beta-gal's gain flattened above a ~283 A box
                                                    # (212 / 283 / 340 A: 3.03 / 2.95 / 2.96 A; untraced-044 record)
         ask=["recenter"]),
    dict(type="Extract", name="Filament segments (Nyquist ~3.7 Å)",
         when='Filament segments for 2D, ab initio and the first refinements; not re-centred.',
         description="Segments of a filament Pick job for 2D, ab initio and the first C1 and helical refinements: "
                     "1.83 Å pixels around the automatic box (the filament width + its CTF-spread signal). Not "
                     "re-centred: segments stay on their filament. Extract again without binning for the final "
                     "refinements.",
         values={}, saved_apix=1.83, version=6),    # TMV EMPIAR-13339: 0.91 A micrographs saved at 1.83 A,
                                                    # 329 A box (particle 234 A = 1.3 x the 180 A width), 19,105
                                                    # segments: C1 refinement 4.01 A, helical 3.70 A (3.654 A
                                                    # interpolated = Nyquist; tierc-r74-helical-starts record)
    dict(type="Extract", name="Amyloid segments in long boxes",
         when='Amyloid segments for the initial model from 2D classes: 1,300 Å boxes at 4 Å pixels.',
         description="Segments of a filament Pick job in boxes 1,300 Å long (one and a half crossovers of up to 870 Å) "
                     "saved at 4 Å pixels, for 2D classes whose rows are projections of the cross-section along the "
                     "crossover. Not re-centred.",
         values={}, raw_box_a=1300.0, saved_apix=4.0, version=6),
    dict(type="Extract", name="Amyloid segments to refine (Nyquist ~3.6 Å)",
         when='Amyloid segments for helical refinement: boxes 360 Å long at 1.8 Å pixels.',
         description="Segments of a filament Pick job for helical refinement from an amyloid initial model: 360 Å "
                     "boxes (three times a 120 Å filament, the central third carrying the screw symmetry) saved at "
                     "1.8 Å pixels. Not re-centred.",
         values={}, raw_box_a=360.0, saved_apix=1.8, version=6),
    # ---------------------------------------------------------------- Class2D
    dict(type="Class2D", name="Clean classes (more classes, 3 repeats)",
         when='A thorough cleaning round: 100 classes (from 25,000 particles), P(good) per particle.',
         description="A thorough cleaning round: 100 classes so junk gets classes of its own (at least 250 particles "
                     "a class: 100 classes from 25,000 particles), and three independent runs so every particle gets a "
                     "probability of being in a kept class. About 3x the time.",
         values=dict(n_classes=100, seeds=3)),      # K100 as RELION's tutorial run (benchmark-bgal-movies.md), INX-6
                                                    # was K80; seeds > 1: per-particle P(good) after selection (field
                                                    # comment). Iterations: Class2D n_iter 0 = CLASS2D_ITERATIONS (25) at
                                                    # any particle count (not the engine's automatic 25 / 40 by size)
    dict(type="Class2D", name="Large dataset (≥1M)",
         when='A million particles or more: every free GPU.',
         description="A million particles or more: the default 50 classes on every free GPU. The engine switches to "
                     "hard poses and a uniform class prior by itself on large sets.",
         values=dict(gpus="all")),   # README: 1.23M K50 6 min 26 s (4 GPUs), 3.17M K50
                                     # 3 min 49 s (3 GPUs); engine Params hard_pose
                                     # auto from 20k, class_prior off from 100k
    dict(type="Class2D", name="Filament segments (turned one way)",
         when='Filament segments: 30 classes turned one way, filaments along x.',
         description="2D classes of filament segments: 30 classes, written turned one way (each class rotated to "
                     "match the largest, filaments along x), so the gallery compares like with like; the particles' "
                     "in-plane angles turn with them.",
         values=dict(n_classes=30, one_way=True)),  # TMV EMPIAR-13339: K30 on 14,078 segments in 59 s, then
                                                    # ab initio 7.15 A from 29 of the 30 classes; one_way field comment
    dict(type="Class2D", name="Amyloid segments (long boxes, tube from the filament width)",
         when='2D classes of amyloid segments in long boxes, input of the amyloid initial model.',
         description="2D classes of amyloid segments in boxes spanning a crossover: 30 classes, written turned one way, "
                     "masked to a band 1.3 times the filament width the segments were picked with (centred only "
                     "across it).",
         values=dict(n_classes=30, one_way=True, helical_tube_a=-1.0)),
    dict(type="Class2D", name="Rare view vs look-alikes (wide shifts)",
         when='Sorting a few thousand particles of one view from look-alikes; not first cleanup.',
         description="A sorting round on a few thousand particles already narrowed to one view: 10 classes, and "
                     "every class may find its own best shift for each particle (wide shift ring, 0.12 × the mask "
                     "diameter), so look-alike views centred differently on the same particle (e.g. a three-armed "
                     "and a two-armed star) are told apart. Iterations take about 1.5-2 × as long. Not for first "
                     "cleanup rounds at 50 classes: no gain was measured there.",
         values=dict(n_classes=10, trans_far_a=-1.0)),   # our cryoSPARC-classified test set (4,090 particles,
                                                          # 250 A mask, trans_far 30 A), 6 seeds: K 10 the rare view's
                                                          # classes recall / purity 0.53 / 0.48 -> 0.75 / 0.63; K 50
                                                          # 0.48 / 0.62 -> 0.49 / 0.60 (Class2DSettings.trans_far_a)
    dict(type="Class2D", name="More iterations (40)",
         when='Single particles whose views or in-plane angles still mix after the default 25 iterations.',
         description="40 iterations instead of the default 25: views and in-plane angles sorted more consistently on "
                     "single-particle sets, at 1.4-1.6x the time. Not for filament segments.",
         values=dict(n_iter=40)),                   # class2d-separation held-out cases (jobs_class2d CLASS2D_ITERATIONS
                                                    # comment); filament segments (EMPIAR-10031) lost every class <= 20 A
    dict(type="Class2D", name="Final 2D for figures",
         when='Class averages to show: aligned to 4 Å so secondary structure shows.',
         description="Class averages to show (on full-resolution particles): 50 classes aligned to 4 Å instead of the "
                     "default 6 Å limit, so secondary structure shows.",
         values=dict(max_res_a=4.0)),               # field comment: 0 caps at 6 A; the engine keeps it >= 1.1 x
                                                     # Nyquist (Params.nyquist_margin), so coarser particles are safe
    # ---------------------------------------------------------------- InitialModel
    dict(type="InitialModel", name="Several models",
         when='The 2D classes suggest different structures, or junk that looks like particles.',
         description="Three maps, each from its own share of the 2D classes, particles sorted among them: when the "
                     "2D classes suggest different structures or junk that looks like particles.",
         values=dict(n_models=3), version=5),       # (band auto / sym_route auto take standard / direct with 3 models.)
                                                         # seeds "independent" (the default): 70 % vs consensus 54 % sorted
                                                         # right on two simulated structures (abinitio.seed_rounds)
    # ---------------------------------------------------------------- Refine3D
    # The Refine3D goals: scripts/refine_presets_eval.py, same particles and start in every arm, map-model = mean FSC against
    # the deposited model in the top band, as "standard -> preset". Beta-gal: 5,143 particles, D2, box 450 at 0.885 A, 6CVM,
    # 3.5-2.8 A, pad 1 in every arm. HCN1: 39,352, C4, box 256 at 1.3 A, 5U6O, 4.5-3.6 A, pad 2. Times on a shared RTX 5090.
    dict(type="Refine3D", name="Fast look",
         when='Is the map right, is the symmetry right? About a minute, stops near 6 Å.',
         description="Is the map right, is the symmetry right? Particles loaded only to 6 \u00c5, no rescue searches, no local "
                     "resolution: 41 s on beta-gal, 48 s on 39k HCN1 particles (without the soft final iteration and late rescues: 2 min; with them 1.5 to 2 times that). Stops near 6 \u00c5 by design: "
                     "not a result to compare.",
         values=dict(insertion="best", late_rescue_auto=False, max_res_a=6.0, rescue_frac=0.0, local_res=False), version=12),
         # max_res_a sets the working box (and keeps it within GPU memory): 5.8 A at
         # Nyquist on both; rescue_frac field comment: HCN1 39k refinement 196 -> 319 s with it
    dict(type="Refine3D", name="High resolution",
         when='Final refinements of a well-ordered particle: every option measured to help.',
         description="Every option measured to help, for the final refinements of a well-ordered particle (after 3D "
                     "classification, a large enough box, CTF refinement and polishing): each particle at its 4 best "
                     "poses, then one soft final iteration, density-modified references, a contrast scale per particle, "
                     "noise spectra per micrograph, mask edges that tighten as the map improves, the Ewald correction "
                     "when a CTF refinement measured a gain from it (then without the soft final iteration, which "
                     "cannot yet be combined with it), sharpening with the detector MTF. Against an atomic model "
                     "on five data sets (map-model FSC in a high-resolution band: HCN1 0.637, beta-gal 0.558, T20S 0.656, "
                     "CB1 0.592, INX-6 0.498) it scored 0.03 to 0.11 above the defaults of the time (local regularisation off), at 1.6 to 1.9 times their time. Judge it against a model: the "
                     "half-map FSC gains more than the map does.",
         values=dict(late_rescue_auto=False, marginalize=4, insertion="final", ref_denmod=True, noise_groups="micrograph",
                     mask_tighten="edges", ewald="auto", mtf="auto"), version=12,
         ask=["max_res_a"]),
         # (subpixel, particle_scale, sharpen, local_res: defaults, so not in the preset)
    # A/B (a workstation's RTX PRO 4000, dashboards, scripts/soft_insert_eval.py score: map-model band mean against one
    # fixed fit per data set in one common mask; same particles and start in every arm; seconds per job). v2 = the
    # preset before, v3 = this one; + = one step added:
    #                        HCN1 39k C4   beta-gal 4.4k D2   T20S 10k D7   CB1 91k C1   INX-6 100k C8
    #   band                 4.5-3.6 A     3.5-2.8 A          3.5-3.0 A     4.5-3.6 A    4.0-3.3 A
    #   Standard             0.525 / 78    0.521 / 23         0.614 / 54    0.482 / 103  0.469 / 147
    #   High res. v2         0.610 / 99    0.550 / 32         0.644 / 71    0.581 / 135  0.497 / 384
    #   + soft final 1       0.624 / 129   0.557 / 38         0.655 / 85    0.589 / 188  0.498 / 260
    #   + noise_groups, mask_tighten edges (= v3)
    #                        0.637 / 129   0.558 / 38         0.656 / 85    0.592 / 192  0.498 / 261
    #   v3 + pose_fine 2     0.631 / 311   0.557 / 58         0.653 / 145   0.615 / 532  (cancelled)
    #   Membrane v2          0.700 / 182   0.548 / 44         0.646 / 95    0.627 / 319  0.495 / 261
    #   Membrane v3 (+ soft final 1, mask_tighten edges)
    #                        0.710 / 218   0.555 / 51         0.657 / 111   0.635 / 382  0.498 / 337
    #   Membrane v3 + pose_fine 2
    #                        0.700 / 482   0.555 / 78         0.653 / 204   0.646 / 1013 (cancelled)
    # Every step of v3 gained or tied on all five; pose_fine 2 only on CB1 (micelle, C1), at 2.6-3.3x the time.
    # With Refine3D local_reg on by default and membrane "auto" (Refine3DSettings comments): High resolution
    # HCN1 0.682 / 133 s, CB1 0.613 / 190 (membrane off); with membrane auto 0.699 / 173, 0.618 / 323; Membrane or
    # flexible 0.711 / 217, 0.634 / 377 (it sets the membrane settings, so auto leaves it as it was).
    # version 2 of this preset:
         # map-model mean, one at a time / together: beta-gal marginalize 0.639 -> 0.645, ref_denmod 0.651, particle_scale
         # 0.645, all 0.665 (FSC 0.5 vs 6CVM 2.886 -> 2.850 A); HCN1 0.476 -> 0.491, 0.516, 0.497, all 0.562 (4.03 -> 3.87 A).
         # Records: marginalize flat on INX-6 at 1.4x time; ref_denmod INX-6 0.624 -> 0.635; particle_scale INX-6 0.607 -> 0.622.
         # Beta-gal one step earlier (no CtfRefine, no Polish): 0.540 -> 0.576, 3.02 -> 2.99 A.
         # subpixel (already the default): beta-gal 3.030 -> 3.014 A at no extra time. mtf "auto": none when no curve is found
         # (Sharpen field comment), beta-gal's B -27 vs RELION's -31; no effect on the FSC. nu left out: beta-gal marginalize +
         # ref_denmod 0.659 -> 0.652 with it. drop_frac, nu_weighted, nu_fsc_weight, grid_correct: neutral or worse (field comments).
    dict(type="Refine3D", name="Membrane or flexible",
         when='Micelle, nanodisc or a flexible domain: High resolution plus local regularisation.',
         description="Micelle or nanodisc, a flexible domain: local regularisation of the references (each region "
                     "weighted by its own signal-to-noise ratio, from each half alone), the micelle weighted down in "
                     "the alignment, a wider alignment band, noise spectra per micrograph, mask edges that tighten as "
                     "the map improves, each particle at its 4 best poses and then one soft final iteration, "
                     "density-modified references, a contrast scale per particle. Against an atomic model: HCN1 0.710 "
                     "(High resolution 0.637), CB1 0.635 (High resolution 0.592); on "
                     "rigid particles within 0.003 of High resolution (beta-gal, T20S, INX-6). About 1.3 to 2 times the "
                     "time of High resolution.",
         values=dict(late_rescue_auto=False, local_reg_mask_floor=0.6, align_res_factor=2.0, noise_groups="micrograph",
                     ref_denmod=True, marginalize=4, insertion="final", mask_tighten="edges"), version=12),
         # (local_reg, particle_scale, sharpen, local_res: defaults, so not in the preset)
         # the A/B: above, at High resolution. Version 2:
         # (docs/local-regularisation.md; map-model band mean HCN1 5U6O / CB1 6N4B 4.5-3.6 A, beta-gal 6CVM
         # 4.0-3.0 A; Refine3D from a map; one common mask per data set; RTX PRO 4000, seconds):
         #   with an earlier reference filter (removed)          0.613 / 0.545 / 0.654   112 / 160 / 29 s
         #   + local_reg (defaults)                              0.620 / 0.557 / 0.670   108 / 149 / 31 s
         #   + local_reg_mask_floor 0.3                          0.653 / 0.547 / 0.670   110 / 150 / 31 s
         #   + mask_floor 0.3, align_res_factor 1.5              0.657 / 0.555 / 0.671   166 / 266 / 37 s
         #   + mask_floor 0.3, align 1.5, noise_groups           0.659 / 0.561 / 0.671   184 / 680* / 40 s
         #   align 2.0, noise_groups, no mask_floor              0.643 / 0.588 / 0.670   205 / 379* / 42 s
         #   align 2.0, noise_groups, mask_floor 0.3             0.669 / 0.568 / 0.671   208 / 380* / 42 s
         #   align 2.0, noise_groups, mask_floor 0.6 (this)      0.658 / 0.588 / -       206 / 379* / -
         #   this preset, final code                             HCN1 183 s (3.71 A), CB1 324 s (3.79 A), beta-gal 38 s (2.97 A)
         # (* noise_groups' per-group sums before they were made per particle first: CB1 2.5x slower; the final row is the
         # code as shipped.) Floor 0.3 suits a micelle-heavy small particle (HCN1 +0.011 over 0.6) and costs CB1 0.020; 0.6 keeps
         # CB1 at the no-floor score and has the best mean. The band is most of the cost: ~1.7-1.9x on HCN1 / CB1 for +0.03-0.05; on beta-gal neutral.
         # Before (nu):
         # HCN1 map-model mean, pad 2: nu 0.518, nu + ref_denmod 0.565, + particle_scale 0.585, + marginalize 0.595 (0.595 twice:
         # two runs); FSC 0.5 vs 5U6O 4.03 -> 3.85 A. Beta-gal: nu alone 0.639 -> 0.643, nu + ref_denmod + particle_scale 0.650, with marginalize 0.658 (High resolution 0.665).
         # CB1-Gi-scFv16 (EMPIAR-10288, 298 movies, 90,957 particles, Polish box 330 A, max_res_a 2.8, same start; map-model
         # FSC vs 6N4B, mean 4-3.6 / 3.6-3.2 A): High resolution 0.611 / 0.395 (twice: 0.611 / 0.395), this preset 0.616 /
         # 0.375; protein-only static mask (6N4B model map, micelle out) 0.621 / 0.417 (twice), + nu 0.622 / 0.403; the
         # auto mask trimmed to local resolution <= 4.5 A (model-free) 0.619 / 0.411. Receptor alone (CB1-only model map
         # in a CB1 mask, 4-3.6 A): High resolution 0.207, nu 0.154, protein mask 0.217, protein mask + nu 0.178.
    dict(type="Refine3D", name="Small / low-SNR particle",
         when="Particles that stop at ~4–6 Å: a coarser finest angular step (1.3°).", level="experimental",
         description="Particles that only reach ~4–6 Å (small or low contrast): the finest angular step held at 1.3°, "
                     "so poses do not drift on a flat likelihood. Measured on one data set (our D2 set, "
                     "38,000 particles, from cryoSPARC's poses): 5.04 -> 4.83 Å. On the same set High resolution "
                     "also reached 4.83 Å (defaults 5.63 Å) in another comparison; the two were not run together.",
         values=dict(insertion="best", late_rescue_auto=False, min_step_deg=1.3), version=12),
         # agent-guide "Fine angular steps drift on a flat likelihood": the default steps drifted a median 0.5 deg;
         # 1.3 kept them. Measured without min_step_deg "auto" (its floor is 0.5, so it does not cover
         # this). docs/benchmark-vs-cryosparc.md version 1: High resolution 4.83 A vs defaults 5.63 A on the same set.
         # local_reg is the default, so not in the preset.
    # (regulariser "sampling", tried as an "Uneven views" preset - beta-gal 4,452 map-model 3.5-2.8 A 0.558 -> 0.423 -
    # is not offered)
    dict(type="Refine3D", name="Thick particle, Ewald correction (experimental)",
         when='Thick particles finer than ~√(2 λ D): the Ewald sign tried both ways.', level='experimental',
         description="Experimental: High resolution with the Ewald sphere correction tried both ways at the end (flat, "
                     "+1, -1; the best kept by the corrected masked FSC). For thick particles at high resolution, finer "
                     "than about sqrt(2 x wavelength x diameter): 2.7 Å for 180 Å at 300 kV. TMV: none / +1 / -1 2.33 / "
                     "2.32 / 2.43 Å; beta-gal 2.874 -> 2.855 Å. A CTF refinement's Ewald check gives the sign without this. No soft final "
                     "iteration: it cannot yet be combined with the Ewald correction.",
         values=dict(insertion="best", late_rescue_auto=False, marginalize=4, ref_denmod=True, noise_groups="micrograph", mask_tighten="edges",
                     ewald="both", mtf="auto"), version=12, ask=["max_res_a"]),
         # ewald field comment (TMV 11,557 segments; -1 worse than none, so "both" picks by FSC); the earlier
         # 2.33 -> 2.24 A was not reproduced: off / +1 / -1 2.333 / 2.318 / 2.428 A
    # helical (docs/guide-helical.md): filament segments from a filament Pick; the inputs are the C1 refinement
    # (particles + poses + its map) - or, for later rounds, the last helical refinement / its CtfRefine
    dict(type="Refine3D", name="Helical refinement from C1 poses",
         when="Filament segments, rise and twist known, from a C1 refinement's poses and map.",
         description="Filament segments refined with the screw symmetry imposed, starting from a C1 refinement's (or "
                     "ab initio's, or an earlier helical refinement's) poses and map: choose that job as Particles "
                     "(its poses and map come along) and set the rise, twist and symmetry about the axis (a Helical "
                     "symmetry search job's \"Use in refinement\" fills them). Rise and twist are refined. Poses of a "
                     "C1 or ab initio job keep their tilt and in-plane angle; their rotation about the axis and shift "
                     "along it are searched within the priors in the first two iterations. An earlier helical "
                     "refinement's poses are kept.",
         values=dict(insertion="best", late_rescue_auto=False, helical_start="map", helical_search=True), version=12,
         # Helical: TMV EMPIAR-13339, 19,105 segments at 1.8272 A/px from the C1 poses: 3.70 A (Nyquist);
         # helical_search: the starts 1.399 / 22.01 and 1.408 / 22.03 (both hands) refined to 1.3995 A / 22.036 deg,
         # FSC vs EMD-55006 0.986 - 0.988 at 4 A (the nominal 1.408 A rise is off by the pixel size); the start
         # 1.42 / 21.6 stopped at its rise bound (1.3775 A / 21.60 deg; 0.27 at 4 A at the same reported resolution)
         # (records/benchmarks/tierc-r74-helical-starts.md). The 0.91 A/px chain from such poses (six Refine3D and four
         # CtfRefine, Ewald correction in the last two) reached 2.02 A on 13,124 segments (helical-rerun record)
         ask=["helical_rise_a", "helical_twist_deg", "helical_sym"]),
    dict(type="Refine3D", name="Helical refinement from a lattice start",
         when='Filament segments with a known helical symmetry and no 3D map yet.',
         description="Filament segments with a known helical symmetry but no 3D map yet: starts from a cylinder "
                     "carrying the helical lattice, every segment searched within its tilt and in-plane priors in "
                     "the first 10 iterations. Needs only the segments (Particles, from a filament Pick: their direction "
                     "priors) and the rise, twist and symmetry about the axis.",
         values=dict(insertion="best", late_rescue_auto=False, helical_start="lattice", helical_search=True, n_iter=22, global_iters=10, global_res_a=12.0), version=12,
         # helical_search on (rise / twist must be refined, not assumed); every
         # iteration as RELION's helical_symmetry_search, joined halves too, within helical_rise_min_a ... _twist_max_deg
         # (0: start +- 3 % / 3 deg; helical.BOUND_*) - an unresolved lattice is a log note, not a skip (the tau ridge)
         # TMV EMPIAR-13339, 19,105 segments at 1.8272 A/px: the lattice start with the lock (8 joined iterations)
         # 3.70 A (Nyquist), FSC vs EMD-55006 at 4 A 0.984 / 0.979 (the two hands), as from the C1 poses (0.986 -
         # 0.988); a featureless cylinder without the lock did not converge (29.9 A)
         # (records/benchmarks/tierc-r74-helical-starts.md)
         ask=["helical_rise_a", "helical_twist_deg", "helical_sym"]),   # helical_outer_a 0: the filament Pick's width
    dict(type="Refine3D", name="Helical refinement from a cylinder (no reference)",
         when='Filament segments, no map: from a featureless cylinder, three random starts.',
         description="Filament segments with a known helical symmetry and no map: starts from a featureless cylinder, so "
                     "no density goes in. Both half sets align to their joint map for the first 8 iterations (12 Å), then "
                     "independently. Needs only the segments and the rise, twist and symmetry about the axis. Three random starts run "
                     "through the joined iterations and the best-fitting one goes on. Check the map "
                     "against a known structure: a wrong map can report the same resolution.",
         values=dict(insertion="best", late_rescue_auto=False, helical_start="cylinder", helical_search=True, n_iter=22, global_iters=10, global_res_a=12.0), version=12,
         # helical_search on (rise / twist must be refined, not assumed); every
         # iteration as RELION's helical_symmetry_search, joined halves too, within helical_rise_min_a ... _twist_max_deg
         # (0: start +- 3 % / 3 deg; helical.BOUND_*) - an unresolved lattice is a log note, not a skip (the tau ridge)
         # MAVS EMPIAR-10031, 100 movies: from the cylinder 3.88 A on 91,845 segments (1,673 s), then CtfRefine and
         # helical refinement 3.25 A on 91,724, map-model FSC 0.5 4.14 A vs 3J6J (records/benchmarks/helical-rerun.md).
         # TMV 19,105 segments: EMD-55006 FSC at 4 A 0.989 / 0.985 (the two hands); without the lock 29.9 A, 0.045
         # (records/benchmarks/tierc-r74-helical-starts.md). Synthetic
         # filament: 5 of 24 single starts a wrong map at the same resolution; 3 starts (helical_start_seeds) 8 of 8 right
         ask=["helical_rise_a", "helical_twist_deg", "helical_sym"]),
    # ---------------------------------------------------------------- HeteroRefine
    dict(type="HeteroRefine", name="Clean with decoys (junk removal)",
         description="Your map plus two decoy classes (its size and power with the structure scrambled): particles that "
                     "fit no structure gather in the decoys. Give one good map as the reference.",
         values=dict(global_search=True, decoy_res_a=30.0, soft=False),
         special=dict(references=["decoy", "decoy"]), version=7),   # 2: search_new (not set: as before)
         # references field comment: our D2 set 153k, (map, decoy, decoy): one class held 76 % of the particles that
         # fit the map at 34 % fit, vs 51 % at 18 % with three copies of the map; "use with global_search"
    # The per-class refinement (class_refine_iters: each class that is not a decoy refined alone through the refinement
    # core after the classification). One run each, map + 2 decoys from the standard refinement's poses,
    # map-model mean 4.5-3.6 A against the model docked once (HCN1 5U6O, 39k; CB1 6N4B, 91k):
    #                                         HCN1 real class        CB1 real class
    #   classification only                   32.2k  6.4 A   0.040   63.7k  4.35 A
    #   + 8 iterations, defaults              31.5k  4.44 A  0.255
    #   + the membrane options (2nd preset)   28.7k  3.70 A  0.696   73.2k  3.70 A  0.638
    #   Refine3D of every particle, Membrane or flexible: HCN1 3.62 A 0.714; CB1 (earlier run) 3.79 A 0.581
    # The presets themselves (the particle scale kept out of the classification with decoys), same data, one run each:
    #   rigid particle                        31.3k  3.92 A  0.447   61.5k  3.81 A  0.589
    #   membrane or flexible                  31.4k  3.70 A  0.682
    # The lines above started from the standard refinement's poses (shifts kept). HeteroRefine uses no input poses
    # (records/benchmarks/hetero-folds.md); measured so, same map + 2 decoys, no poses, one run each, 218 px box (HCN1 1.527, CB1 1.136 A/px), RTX PRO 4000 Blackwell 24 GB, job seconds:
    #                                         HCN1 real class (39.4k)        CB1 real class (91.0k)
    #   classification only                   21.8k  6.28 A  0.118  372 s    51.5k  4.42 A  0.338  363 s
    #   rigid particle                        31.4k  4.32 A  0.359  464 s    50.2k  3.87 A  0.569  566 s
    #   membrane or flexible                  26.8k  3.66 A  0.687  514 s    67.4k  3.75 A  0.621  687 s
    # (decoy classes: 0.03 or less in 4.5 - 3.6 A; the old HCN1 refine runs had a 256 px box at 1.3 A/px)
    dict(type="HeteroRefine", name="Clean with decoys, then refine (rigid particle)",
         description="Your map plus two decoy classes, then the class that keeps your particles is refined alone with "
                     "the options that help a well-ordered particle: density-modified references, a contrast scale "
                     "per particle, sub-pixel shifts, a soft final iteration, noise spectra per micrograph, mask edges "
                     "that tighten. The refined class reached 4.32 \u00c5 on HCN1 and 3.87 \u00c5 on CB1 (0.359 and 0.569 against "
                     "their models); for these membrane proteins the next preset did better (0.687 and 0.621).",
         values=dict(global_search=True, decoy_res_a=30.0, soft=False, class_refine_iters=8, subpixel=True,
                     particle_scale=True, ref_denmod=True, insertion="final", noise_groups="micrograph",
                     mask_tighten="edges"),
         special=dict(references=["decoy", "decoy"]), version=7),
    dict(type="HeteroRefine", name="Clean with decoys, then refine (membrane or flexible)",
         description="Your map plus two decoy classes, then the class that keeps your particles is refined alone with "
                     "every option of Refine3D's Membrane or flexible preset. Against an atomic model the refined "
                     "class reached 0.687 on HCN1 (26.8k of 39k particles) and 0.621 on CB1 (67.4k of 91k); the "
                     "classification alone stops at 6.3 \u00c5 on HCN1.",
         values=dict(global_search=True, decoy_res_a=30.0, soft=False, class_refine_iters=8, subpixel=True,
                     particle_scale=True, ref_denmod=True, insertion="final", noise_groups="micrograph",
                     local_reg=True, local_reg_mask_floor=0.6, align_res_factor=2.0),
         special=dict(references=["decoy", "decoy"]), version=7),
    # ---------------------------------------------------------------- Class3D
    dict(type="Class3D", name="See the diversity (K 5, 8 Å)",
         description="Five classes compared at 8 Å at the consensus poses: what different structures (and junk) the "
                     "particles hold. The usual first 3D classification after ab initio.",
         values=dict(n_classes=5, res_a=8.0, init="variability", soft=False), version=4),
         # init variability and hard assignment: the defaults (field comments); 8 A: the default and cryoSPARC's.
         # version 2: var_res_a 20 (the default, field comment) applies to all three Class3D presets;
         # version 3: halves_own_subtraction (the default, field comment) too; version 4: loo_folds /
         # diff_filter / split_merge (field comments), which act without a focus mask only
    dict(type="Class3D", name="Fine classification (K 3, 6 Å)",
         description="Three classes compared to 6 Å: smaller differences between well-aligned particles. Class3D does "
                     "not re-align; for classes that also refine their poses use Multi-model refinement.",
         values=dict(n_classes=3, res_a=6.0), version=4),   # reg_t field comment: small classes overfit, so few
                                                               # of them
    dict(type="Class3D", name="Focused (with a mask)",
         description="Classes of one region: choose a Create mask job around it as the focus mask; the rest of the "
                     "consensus map is subtracted from every particle before comparing.",
         values=dict(n_classes=4, res_a=8.0, subtract=True), ask=["mask"], version=4),   # mask / subtract field comments
    # ---------------------------------------------------------------- LocalRefine
    dict(type="LocalRefine", name="High resolution",
         when='The last local refinement of a region, judged against a model.',
         description="The last local refinement of a region: each particle at its 4 best poses, density-modified "
                     "references of the region (in the focus mask), a contrast scale per particle. Judge it against a "
                     "model: the half-map FSC of density-modified references gains more than the map does.",
         values=dict(marginalize=4, particle_scale=True, ref_denmod=True, local_reg=False), version=8),
         # version 8: LocalRefine's defaults turned local_reg (its power chosen by held-out particles) on; this preset
         # keeps it off, as measured below ("this + local_reg" cost beta-gal 0.030 at power 1; the held-out power with
         # marginalize 4 and particle_scale is not measured)
         # (the table below was measured with the ref_denmod that combined each half against the other half; with the
         # within-half one, ref_denmod alone on the HCN1 cytoplasmic domain reads 0.4150 -> 0.4218 (refdenmod.py))
         # scripts/localrefine_presets_eval.py: same particles, consensus poses, focus mask, start; map-model
         # FSC mean in the focus mask x the model's mask against a model docked once into the consensus (HCN1 5U6O and CB1
         # 6N4B 4.5-3.6 A, beta-gal 6CVM 4.0-3.2 A); repeats of Standard and of this preset gave the same numbers to 1e-4.
         #                        HCN1 cyto (C4, 39k)   CB1 receptor (91k)   beta-gal half (C1, 4k)
         #   Standard              0.413  3.89 A  70 s   0.434  3.79 A        0.495  3.55 A  74 s
         #   + ref_denmod          0.437  3.65 A  82 s   0.467  3.59 A        0.521  3.47 A
         #   marginalize 4 + particle_scale   0.452     0.451                0.515
         #   this preset           0.476  3.65 A  98 s   0.482  3.60 A        0.543  3.45 A  111 s
         #   this + local_reg      0.486                 0.487                0.513   (left out: beta-gal -0.030)
         #   (consensus Refine3D in the same region: 0.593 / 0.478 / 0.741 - HCN1's and beta-gal's from the whole particle
         #   with C4 / D2 averaging; resolutions = corrected FSC 0.143 in the focus mask, interpolated; CB1's times on a
         #   shared GPU, 140-240 s either way)
    # Every option of the refinement core in a region (LocalRefine has them all). Each runs (HCN1, 2
    # iterations). Measured once, HCN1 39k, C4, the whole particle's mask as the focus mask (not a region), map-model
    # 4.5-3.6 A vs 5U6O: Standard 0.508 (4.37 A, 57 s), High resolution 0.592 (4.03 A, 83 s), this 0.599 (3.83 A,
    # 137 s). On a true region (a domain's mask) it is NOT yet measured.
    dict(type="LocalRefine", name="Membrane or flexible region (experimental)",
         when='A micelle-bound or flexible region; measured only with the whole particle as region.', level='experimental',
         description="High resolution plus the options that helped whole membrane particles in 3D refinement: local "
                     "regularisation of the region's references with the micelle weighted down, a wider alignment "
                     "band, noise spectra per micrograph, a soft final iteration. Each option runs in a local "
                     "refinement; on HCN1 with the whole particle as the region it scored 0.599 against its model (High "
                     "resolution 0.592) at 1.6 times the time - on a domain's mask it is not measured yet.",
         values=dict(particle_scale=True, ref_denmod=True, insertion="final", local_reg=True, local_reg_mask_floor=0.6,
                     align_res_factor=2.0, noise_groups="micrograph", local_reg_choose="fixed"), version=8),
         # version 8: the power fixed (1) with the micelle floor, as measured; the held-out choice is not
    dict(type="LocalRefine", name="Keep every particle",
         when='No particles left out of the reconstructions (the default drops the worst 10 %).',
         description="No particles left out of the reconstructions (the default leaves out the worst-fitting 10 %).",
         values=dict(drop_frac=0.0, local_reg=False), version=8),
         # (version 8: local_reg off, as this preset ran before - the held-out choice leaves a tenth of the particles out
         # of the reconstructions while it chooses)               # Refine3D drop_frac field comment: 0.1 bought nothing (INX-6 3.61 A
                                                    # either way, beta-gal 2.87 A) and 10 % went silently missing
    # ---------------------------------------------------------------- CtfRefine
    dict(type="CtfRefine", name="Defocus only (fast)",
         when='Per-particle defocus only: quick, optics known to be good.',
         description="Per-particle defocus only, no optics fits and no B-factor per micrograph: quick, for data whose "
                     "optics are known to be good.",
         values=dict(fit_tilt=False, fit_trefoil=False, fit_mag=False, bfactor="off"), version=3),
                                                             # beta-gal defocus only: 4 s for 4,317 particles
                                                             # (benchmark-bgal-movies.md); INX-6: no aberrations found
    dict(type="CtfRefine", name="Report even aberrations",
         when='Also the even aberrations (Cs error, 4th-order astigmatism, tetrafoil).',
         description="Also fits the even aberrations (spherical aberration error, 4th-order astigmatism, "
                     "tetrafoil): applied in the CTF of the jobs downstream when they pass the held-out test.",
         values=dict(fit_spherical=True, fit_astig4=True, fit_tetrafoil=True), version=3),
                                                    # fit_spherical field comment (beta-gal 2.917 -> 2.905 A)
    dict(type="CtfRefine", name="Fit every measured term",
         when='Every fit a measurement supports at once; optics and per-micrograph terms applied only if held-out '
              'tests pass.',
         description="Every fit a measurement supports, at once: per-particle defocus, beam tilt, trefoil and "
                     "anisotropic magnification (the defaults), the even aberrations (spherical aberration error, "
                     "4th-order astigmatism, tetrafoil), the astigmatism and the B-factor per micrograph (the "
                     "B-factor is a default) and the Ewald sphere sign. The "
                     "optics and the per-micrograph terms are applied only when they pass their held-out test on the "
                     "half sets; each particle's defocus is pulled toward its micrograph's fitted plane as far as it is "
                     "poorly measured, and the plane is applied as fitted. Not in it: the per-particle "
                     "astigmatism (refused on both measured data sets) and the phase shift (only with a phase plate).",
         values=dict(fit_spherical=True, fit_astig4=True, fit_tetrafoil=True, astigmatism="micrograph",
                     ewald="auto"), version=3),
         # Replaces "Fit everything" (RETIRED; it also set astigmatism "particle" and bfactor "micrograph"):
         # CtfRefineSettings.bfactor / astigmatism comments - astigmatism particle refused on beta-gal (z -11) and HCN1
         # (z -13.9); micrograph astigmatism beta-gal z 3.5 (+0.0015 refined); bfactor micrograph: the default
         # (CtfRefineSettings.bfactor). fit_tilt / trefoil / mag / bfactor left out: the defaults. phase_shift off:
         # beta-gal without a plate passed at z 9.4 and absorbed an amplitude-contrast mismatch; Zernike orders 3 / 4
    dict(type="CtfRefine", name="Wide defocus search (micrograph CTF far off)",
         when='Micrograph CTF fits far off (filaments, thick ice): ±6000 Å per particle.',
         description="Per-particle defocus searched over ±6000 Å from 25 Å: when the micrographs' CTF fits are far "
                     "off (filaments, thick or tilted ice; the first refinement stalls well short of Nyquist). Run it "
                     "again after the next refinement with the default range.",
         values=dict(range_a=6000.0, step_a=50.0, res_lo_a=25.0), version=3),
         # TMV (0.91 A/px): the micrographs' CTF gave 7.3 A; CtfRefine with this range
         # -> helical Refine3D 2.95 A; the per-particle changes' median |ddf| 1022 A, beyond the default +-1500
         # for a large share; the later rounds' |ddf| 135 / 28 A
    # ---------------------------------------------------------------- Polish
    dict(type="Polish", name="Wider box",
         when='Cut the particles again in a larger box (about 1.6x the particle).',
         description="Cuts the particles again in a larger box for the CTF-spread high-resolution signal: set the box "
                     "(Å), about 1.6x the particle. Beta-gal (EMPIAR-10204): 212 -> 283 Å was the whole gain "
                     "(map-model 0.714 -> 0.762, 2.86 -> 2.80 Å); larger boxes gave the same map at up to 2.4x "
                     "the refinement time.",
         values={}, ask=["box_a"], version=2),      # beta-gal box size (7,418 particles):
                                                    # 340 A 0.7620, 398 A 0.7660 at 2.4x the Refine3D time
    dict(type="Polish", name="Less memory",
         when='A machine short of GPU memory: smaller GPU batches.',
         description="For a machine short of GPU memory: GPU batches of 12 particles instead of 24 (frame cuts are "
                     "not kept between the two passes by default).",
         values=dict(batch=12), version=2),         # batch halves the default 24; cache_gb 0 is the default now
    # ---------------------------------------------------------------- Sharpen
    dict(type="Sharpen", name="With detector MTF",
         when="Divide by the detector's MTF before the B-factor fit (RELION's curves).",
         description="Divides by the detector's MTF before the B-factor fit (needs RELION's MTF curves on this "
                     "machine; none otherwise).",
         values=dict(mtf="auto"), version=4),       # detector correction; fit_method selects the amplitude estimator
    # ---------------------------------------------------------------- MaskCreate
    dict(type="MaskCreate", name="Everything else (for subtraction)",
         when='The inverted mask, e.g. for signal subtraction.',
         description="The inverted mask (everything outside the density), e.g. for signal subtraction.",
         values=dict(invert=True)),                 # invert field comment
    # local-resolution masks: CB1 (EMPIAR-10288) Refine3D 3.51 A, 6N4B fitted (cc 0.80)
    dict(type="MaskCreate", name="Most solid part (local resolution)",
         when='The best-resolved half of the mask: focused refinement of the rigid core.',
         description="The best-resolved half of the usual mask, for focused refinement of the rigid core.",
         values=dict(local_res_mask="core")),       # CB1: 50 % of the plain core, 3.35 vs 7.22 A outside it, 94.8 % of
                                                    # 6N4B's atoms in it (plain 97.0 %)
    dict(type="MaskCreate", name="Most variable part (local resolution)",
         when='The worst-resolved 30 %, grown 6 Å: a focus mask for a flexible region.',
         description="The worst-resolved 30 % of the usual mask, grown 6 Å: a focus mask for a flexible or partly "
                     "occupied region (local resolution does not tell which; a detergent micelle is poorly resolved too).",
         values=dict(local_res_mask="variable", extend_a=6.0)),   # CB1: the micelle - 28 % of the plain core, 8.4 vs
                                                    # 4.1 A, 0 of 6N4B's atoms; extend 6: a usable focus region
    dict(type="MaskCreate", name="Whole particle for Modes3D (local resolution)",
         when='Weak, poorly resolved parts kept in the mask (for Modes3D).',
         description="Each region low-passed to its own local resolution before the threshold: weak, poorly resolved "
                     "parts a single threshold drops stay in the mask.",
         values=dict(local_res_mask="whole")),      # CB1: +20 k A^3 (+4 %) of density at 8.4 A mean local resolution
                                                    # (5.3 A in the plain mask), everything the plain mask holds kept
    # ---------------------------------------------------------------- negative stain (docs/guide-negative-stain.md)
    dict(type="MotionCtf", version=2, name="Negative stain (single images or few frames)",
         when='Negative-stain micrographs: marked as stain, whole-frame, CTF phase-flipped.',
         description="Negative-stain micrographs, often single images (an .mrc each) or a few frames: marked as stain "
                     "(the jobs after it start from stain defaults), whole-frame alignment only, the CTF fitted for "
                     "its zeros and only phase-flipped. Give the pixel size and the voltage (120 / 200 kV scopes); "
                     "movies of several frames also need the total dose.",
         values=dict(patches=0, stain=True, ctf="flip"),
         # patches field comment: 0 = whole-frame only (a single frame gets gain / defect correction only); stain:
         # stain.py defaults downstream; ctf flip: NF155 (EMPIAR-11400, 93 single images, docs/guide-negative-stain.md)
         # flip 21 S-shaped 2D classes / 44.0k particles, Refine3D 18.4 A, vs the deposited EMD-16540 masked FSC 0.5 at
         # 35.5 A; none 43.1k / 18.4 A / 41.4 A; fit (amplitudes corrected from a 10 A fit: blurred classes) 16 classes /
         # 37.1k / 24.9 A / 55.2 A
         ask=["apix", "kv"]),
    dict(type="Curate", name="Negative stain (no CTF-fit limit)",
         when='Stain micrographs: no CTF-fit limit, failed fits kept; you confirm.',
         description="Keeps stain micrographs whatever their CTF fit (stain often shows few Thon rings, and a fit "
                     "without rings is reported at 30 Å); you go through them and confirm. The maximum "
                     "defocus limit stays; defocus under 3,000 Å and astigmatism are flagged, not limited.",
         values=dict(max_ctf_fit_a=0.0, mode="review", drop_failed_ctf=False), version=3),
                                                           # = stain.DEFAULTS["Curate"] for a chain not marked stain;
                                                           # max_ctf_fit_a field comment (0: no limit); the CTF fit
                                                           # falls back to 30 A without rings (preprocess._fit_resolution),
                                                           # so the default 10 A limit rejects most stain micrographs
    dict(type="ImportParticles", name="Negative-stain stack (no CTF)",
         when='A stain particle stack from elsewhere, imported without CTF.',
         description="A stain particle stack from elsewhere (.mrcs, or a .star / .cs) imported without CTF: its images "
                     "are used as they are in every job, which start from stain defaults.",
         values=dict(ctf="none", stain=True)),     # ctf field comment: none ignores CTF values (CTF = 1); a plain stack
                                                   # has none anyway (auto gives none); stain: stain.py defaults after it
    # ---------------------------------------------------------------- tomography (docs/guide-sta.md; RELION 5 tutorial)
    dict(type="TomoExtract", name="Bin 6 for a first map",
         when='Bin-6 tilt stacks for the first map from picks (De novo from picks).',
         description="Tilt stacks at 6x binning (RELION 5 tutorial: 8.1 Å pixels, a 1555 Å box cropped to 777 Å) for "
                     "the first map from picks without poses (De novo from picks), one stack file per tilt series.",
         values=dict(bin=6.0, box=192, crop=96, layout="series"), version=3),   # v2: ctf / hand added; v3: include_dropped; defaults kept
         # the defaults (RELION's Extract/job010: 30,596 particles from Picks/job009, images cc 1.000) with "series":
         # one file per tilt series instead of 30,596; the workflow
         # rerun (HIV tutorial): de novo map 16.2 A, bin 2 5.37 A, bin 1 3.72 A
    dict(type="TomoExtract", name="Bin 2 for refinement",
         when='Bin-2 tilt stacks for the first subtomogram refinement.',
         description="Tilt stacks at 2x binning for the first subtomogram refinement (RELION 5 tutorial: 2.7 Å pixels, "
                     "a 346 Å box cropped to 173 Å), one stack file per tilt series.",
         values=dict(bin=2.0, box=256, crop=128, layout="series"), version=3),
         # scripts/tomo_refine_eval.py (bin 2, box 256, crop 128, series): refinement of RELION's Refine3D/job015 start
         # reached Nyquist 5.4 A in 11.6 min on one GPU; "series": far fewer files (both
         # layouts are memory-mapped now)
    dict(type="TomoExtract", name="Bin 1 for high resolution",
         when="Unbinned tilt stacks from a bin-2 refinement's poses.",
         description="Unbinned tilt stacks (box 384, cropped to 192) from a bin-2 refinement's poses, for the "
                     "high-resolution refinements and the tilt CTF / alignment fits. Choose the Tilt CTF refinement or "
                     "Tilt alignment polishing job as Tilts when you have one.",
         values=dict(bin=1.0, box=384, crop=192, layout="series"), version=3),
         # tomo_refine_eval.py extract / finer defaults: bin 1 (box 384, crop 192) at job015's poses
         # 5.40 A, with TomoCtfRefine + TomoPolish tilts 4.47 A, refined 4.32 A
    # TomoRefine3D presets: version 5 (absorb_within_limit) reviewed - none sets max_offset_a, so the new setting does
    # not act in any of them; version 6 (particle_scale / particle_weight, off) reviewed - none sets them
    dict(type="TomoRefine3D", name="De novo from picks (bin 6)",
         when='A first map from picks without poses (spheres, blobs); no reference needed.',
         description="A first map from picks without poses (spheres, blobs): four short starts on one random quarter of "
                     "the particles (at most 5,000), each from its own random in-plane angles, each half set "
                     "keeping the start its own particles fit best above 40 Å; then every particle: a search of every in-plane angle and "
                     "axis directions within 30° of the picks' normal every 7.5°, origins within 40 Å, the half maps' "
                     "references shared below 40 Å, and local refinement. No reference map is needed. Set the "
                     "symmetry and the particle diameter.",
         values=dict(n_iter=14, res_start_a=60.0, sigma_tilt_deg=10.0, global_iters=5, global_step_deg=7.5,
                     global_cone_deg=30.0, global_offset_a=40.0, join_halves_a=40.0, denovo_starts=4,
                     denovo_particles=5000),
         # (measured with the starts chosen by their half maps' FSC; each half's choice by its own particles' fit is not
         # yet measured on this panel)
         # denovo_starts 4 / denovo_particles 5000 (pre-registered): EMPIAR-10164 TS_02/04/05 and TS_06/07/08 (six pick seeds each), bin-2 map-model 8-6 A
         # >= 0.40 in 6/6 + 6/6 seeds vs 2/6 + 5/6 for one start, medians .567 / .586 vs .381 / .502, de novo
         # 1.22 / 1.32 x the time; EMPIAR-10499 template picks within .005 of one start, 1.12-1.19 x
         # RELION's Refine3D/job012 settings (ini_high 60, healpix order 2, sigma_tilt 10, offset range 5 px at 8.1 A,
         # low_resol_join_halves 40); HIV tutorial, RELION's Picks/job009 at bin 6, C6, diameter 500: 16.20 A (Nyquist)
         # in 8 min, map vs RELION's job012 map (16.54 A) cc 0.982, FSC 0.78 at 16.9 A; the workflow's later jobs from
         # it: 3.65 A in RELION's mask (from RELION's refined poses: 3.62 A)
         ask=["sym", "diameter_a"], version=7),
    dict(type="TomoRefine3D", name="Bin 2 from picks",
         when='First refinement of template-matched or sphere picks.',
         description="First refinement of template-matched or sphere picks with gold-standard halves: tilt prior 10° "
                     "about the picks' surface normal, duplicates closer than 30 Å removed at the end. Set the "
                     "symmetry (the tutorial's Gag lattice: C6).",
         values=dict(sigma_tilt_deg=10.0, duplicate_distance_a=30.0),
         # tomo_refine_eval.py refine: C6, sigma_tilt 10, duplicates 30 A (RELION's tutorial removes duplicates at
         # 30 A after its bin-2 refinement): Nyquist 5.4 A in 17 min, 21,336 particles kept vs RELION's 21,659
         ask=["sym"], version=7),
    dict(type="TomoRefine3D", name="Bin 1 from a bin-2 refinement",
         when='Bin-1 stacks refined from a bin-2 refinement, 1° down to 0.25°.',
         description="Refinement of bin-1 stacks from a bin-2 refinement (as Stacks the new extraction, as Reference "
                     "the bin-2 refinement): starts at 8 Å with a 1° step down to 0.25°. Set the symmetry and the "
                     "particle diameter.",
         values=dict(res_start_a=8.0, step_start_deg=1.0, min_step_deg=0.25, sigma_tilt_deg=10.0),
         # tomo_refine_eval.py finer: res_start 8, step_start 1.0, min_step 0.25, sigma_tilt 10, diameter 230 (C6):
         # 4.47 -> 4.32 A refined; 4.20 A after a second round of tilt fits at crop 224
         ask=["sym", "diameter_a"], version=7),
    dict(type="TomoRefine3D", name="Bin 1 with local motion",
         when='The last bin-1 step after the tilt fits: local motion, worst 20 % left out.',
         description="The bin-1 refinement plus local motion (each tilt image's own shift from its neighbours within "
                     "500 Å, from the middle iteration on) and the worst-fitting 20 % of each tilt series left out "
                     "of the reconstructions. Last step after the tilt fits.",
         values=dict(res_start_a=8.0, step_start_deg=1.0, min_step_deg=0.25, sigma_tilt_deg=10.0,
                     local_radius_a=500.0, drop_frac=0.2),
         # Tomography: local motion 4.20 -> 4.14 A, + drop_frac 0.2 4.03 A (unmasked 4.38); the radius of
         # that run is not recorded: 500 A is tomo_refine_eval.py's documented example ("local_radius_a=500")
         ask=["sym", "diameter_a"], version=7),
    # TomoPick presets: version 7 (null_rule, default count = the cut-off before it) reviewed - none sets it
    # version 8 (template pick_apix 0 = 12.8 A, before it the tomogram's voxel) reviewed - none sets pick_apix; the
    # template preset now matches at 12.8 A (its HIV numbers below were measured at the tomograms' 10 A)
    dict(type="TomoPick", name="Spheres: virus-like particles",
         when='Vesicles or virus-like particles: shells 300–650 Å, picks every 60 Å.',
         description="Vesicles or virus-like particles: shells of radius 300–650 Å and 120 Å thickness found, "
                     "particles placed on their surfaces every 60 Å with the surface normal as tilt prior (RELION 5 "
                     "tutorial's HIV-1 Gag VLPs). Adjust the radius range so it brackets your spheres.",
         values=dict(mode="spheres", radius_min_a=300.0, radius_max_a=650.0, shell_width_a=120.0, spacing_a=60.0),
         version=8,                                  # (3: `cutoff` auto on raw tomograms; spheres: not used;
                                                     # 4: `negatives`, off; 5: mode membrane's settings, not used;
                                                     # 6: `filament_arrays`, filament_net only: not used)
         # scripts/tomo_pick_eval.py spheres: 32 / 47 annotated VLPs, 0.5 s per tomogram; shell_width
         # field comment: 120 A for Gag VLPs (lattice and membrane); a best radius at a range limit is dropped
         ask=["radius_min_a", "radius_max_a"]),
    dict(type="TomoPick", name="Template matching (15°)",
         when='Fewer rotations (15° steps): HIV tutorial 2.4x faster than the default, best F1 0.03-0.04 lower.',
         description="Template matching with a reference map (dense = bright) over rotations in 15° steps, the "
                     "missing wedge and CTF applied to the template, automatic threshold. Set the map, its symmetry "
                     "and the particle diameter.",
         values=dict(mode="template", angle_step_deg=15.0), version=8,
         # (6: `filament_arrays`, filament_net only: not used; 3: `cutoff` auto; 15 deg falls back to the exhaustive search, which keeps the candidate-noise threshold)
         # records/benchmarks/tomo-template-matching.md: HIV 5 tomograms best F1 at 15 deg 0.502 / 0.402 / 0.476 /
         # 0.391 / 0.263 in 87-94 s vs the default cascade (7.2 deg) 0.531 / 0.444 / 0.507 / 0.419 / 0.296 in 228 s
         # (both 10 A tomograms). EMPIAR-10988 TS_027 at 20 A voxels: cascade 15 deg 15.1 s, best F1 0.726 vs 10 deg
         # 17.4 s, 0.731 - no speed-up worth a preset there (the 87 s / 0.751 default run was at 13.48 A, not comparable).
         # tomo_pick_eval.py: Reconstruct/job014 C6 15 deg, diameter 200: recall 0.25-0.53 of RELION's refined set,
         # 31 s per tomogram; 10 deg: TS_01 recall 0.64
         ask=["reference", "symmetry", "diameter_a"]),
    dict(type="TomoPick", name="Membrane surface (60 Å spacing)",
         when='Particles on segmented or drawn membranes, the normal as tilt prior.',
         description="Particles on segmented membranes (a Segment membranes job) or on surfaces, spheres and "
                     "ellipsoids drawn by hand (a hand-picking job): one about every 60 Å on the outer face, the "
                     "membrane normal as the tilt prior. Choose the surfaces, the side and the distance from the "
                     "membrane.",
         values=dict(mode="membrane", spacing_a=60.0, membrane_side="out", membrane_offset_a=0.0), version=8,
         # (6: `filament_arrays`, filament_net only: not used)
         # 60 A = the spheres preset's spacing (RELION 5 tutorial); tests/test_tomo_pick_membrane.py: a 40 A shell
         # (r 300 A, 10 A voxels) gives picks at r 370 +- 10 A with offset 50, normals radial (dot > 0.95), count
         # 0.86 x area / spacing^2 (tomogeom.sample_mesh's density)
         ask=["surfaces", "membrane_side", "membrane_offset_a"]),
    dict(type="TomoReconstruct", name="For looking and picking (10 Å, deconvolved)",
         when='Tomograms to look at and pick spheres in: 10 Å voxels, deconvolved.',
         description="Tomograms at 10 Å voxels with the Wiener-like deconvolution: higher contrast to look at and to "
                     "pick spheres in. Template matching was measured on uncorrected tomograms (CTF correction: none), with "
                     "the CTF applied to the template instead.",
         values=dict(apix=10.0, ctf="deconv"), version=2),   # (2: `field`, not set here: reviewed)
         # apix field default (10 Å); ctf field comment: deconv = higher contrast for looking and picking;
         # CTF correction changed TS_01's half-tomogram agreement by < 0.002, so it is for the eye
    dict(type="MembraneSegment", name="Membrane with a protein layer (90 Å)",
         when="A membrane carrying a matrix or capsid layer (e.g. HIV-1 Gag VLPs).",
         description="Membranes with a protein layer on them are about twice as thick as a bilayer: segmented at a "
                     "90 Å thickness. HIV-1 VLPs (RELION 5 tutorial, 47 annotated): 20 of 47 shells found at 90 Å, 0 of "
                     "47 at the default 45 Å.",
         values=dict(thickness_a=90.0)),            # thickness_a field comment (membranes.py); one data set
]

# Every job form shows the same thing (web/presets.js): a row of cards, "Default" first, then the built-in presets, then
# the user's and the project's - each card the preset's name and its one line `when` (else the description's first
# sentence). A job type without any preset shows no cards, only "Save as preset…". `level` "experimental" marks a card.
DEFAULT = "Default"            # the name of "no preset" (the job's defaults) in every front end; never a saved name
DEFAULT_WHEN: dict[str, str] = {    # job type -> the Default card's one line (else DEFAULT_LINE)
    "MotionCtf": "Patch motion and CTF per micrograph, Fourier-cropped; 1-3 s per movie on a workstation GPU.",
    "Curate": "CTF fit limit 10 Å (8-10 Å flagged); you confirm the micrographs.",
    "Pick": "Automatic blob (or template) picking with the measured floors and region filter.",
    "Extract": "The automatic box around the particle at the micrographs' pixel size.",
    "Class2D": "50 classes at the particles' Nyquist (aligned to 6 Å at most): first cleanup rounds.",
    "InitialModel": "One map grown from the particles (three random starts); set the symmetry yourself.",
    "Refine3D": "Gold-standard local refinement, local regularisation, micelles found and weighted down and one "
                "soft final iteration: most runs.",
    "LocalRefine": "Focused local refinement within 20°, 10 Å of the input poses.",
    "CtfRefine": "Per-particle defocus, plus beam tilt and magnification when they pass the held-out test.",
    "Polish": "Per-particle motion tracks and per-frame dose weights with the default priors.",
    "Sharpen": "Automatic mask, Guinier B-factor, low-pass at the corrected FSC 0.143, local resolution.",
    "MaskCreate": "Threshold from the half maps' noise, grown 3 Å with a 6 Å soft edge.",
    "TomoPick": "Template matching at the angular step the low-pass supports, coarse to fine.",
    "Class3D": "Four classes compared at 8 Å at the consensus poses.",
    "TomoExtract": "Bin-6 tilt stacks, box 192 cropped to 96, in RELION's layout.",
    "TomoRefine3D": "Gold-standard subtomogram refinement of the stacks; set the symmetry.",
    "TomoClass3D": "Start from random classes and check whether each class recurs in both half sets.",
    "TomoReconstruct": "10 Å tomograms, SIRT-like weighting (30 iterations), no CTF correction: for looking and picking.",
}
# Refine3D's defaults (local_reg on, membrane "auto"; Refine3DSettings comments): map-model band mean on the
# guard's projects, earlier defaults -> these: HCN1 0.525 -> 0.669, CB1 0.481 -> 0.590, beta-gal 0.521 -> 0.529, T20S 0.614 -> 0.624,
# INX-6 0.470 -> 0.475. TomoPick's default (mode template, angle_step_deg 0, search cascade) was the preset "Template
# matching (fine, cascade)": EMPIAR-10988 TS_027 87 s, best F1 0.751 (exhaustive 1,196 s 0.761).
DEFAULT_LINE = "The job's defaults: the settings measured best for most data sets."

# built-in presets taken out: (type, name) -> (the preset that replaces it, "" = Default; why). A workflow, a script or
# the last-used record that names one still works: get() answers with the replacement and says so in `notes`.
RETIRED: dict[tuple[str, str], tuple[str, str]] = {
    # (docs/presets.md "Taken out"): presets that set nothing, only defaults, or what no record supports
    ("MotionCtf", "Laptop / low-power (fast super-res)"): (
        "Super-resolution movies (bin 2)", "no measurement; real-space binning measured below Fourier binning"),
    ("MotionCtf", "Screening / ultra-fast (whole-frame motion)"): (
        "", "the default takes 1-3 s per movie; whole-frame motion measured worse (3.47 vs 3.27 Å)"),
    ("MotionCtf", "Tilted collection (local defocus)"): (
        "", "the default applies every significant local-defocus plane from 5°; the other planes measured worse"),
    ("Extract", "Negative stain (64 px, white particles)"): ("64 px for 2D cleanup", "the same values"),
    ("Class2D", "Fast cleanup (64 px)"): ("", "every value it set is the default"),
    ("InitialModel", "Standard"): ("", "it set nothing"),
    ("InitialModel", "With symmetry"): ("", "it set nothing; the symmetry is always yours to set"),
    ("InitialModel", "Small or membrane particle"): ("", "the default start does the same for one map"),
    ("Refine3D", "Standard"): ("", "it set nothing"),
    ("Refine3D", "Membrane, finer local search (experimental)"): (
        "Membrane or flexible", "mixed in one run: CB1 +0.011, HCN1 -0.010, at 1.5-2.7x the time"),
    ("LocalRefine", "Standard"): ("", "it set nothing"),
    ("LocalRefine", "Symmetry-expanded copies"): ("", "C1, the value it set, is the default"),
    ("CtfRefine", "Defocus and optics"): ("", "it set nothing"),
    ("CtfRefine", "Fit everything"): (
        "Fit every measured term", "per-particle astigmatism (refused on both measured sets) taken out; the "
        "per-micrograph B-factor is now a default"),
    ("Polish", "Standard"): ("", "it set nothing"),
    ("Sharpen", "Automatic"): ("", "it set nothing"),
    ("MaskCreate", "Automatic"): ("", "it set nothing"),
    ("TomoPick", "Template matching (fine, cascade)"): ("", "every value it set is the default"),
}


def when_of(p: dict) -> str:
    """A preset's one line for its card: `when`, else its description's first sentence."""
    w = str(p.get("when") or "").strip()
    if w:
        return w
    d = str(p.get("description") or "").strip()
    m = re.match(r"(.+?)([.!?:;]\s|[.!?]$|:$)", d)
    s = (m.group(1) if m else d).strip().rstrip(".")
    if len(s) > 120:
        s = s[:118].rsplit(" ", 1)[0] + " …"
    return s + "." if s and s[-1] not in ".…?!" else s


def default_preset(job_type: str) -> dict:
    """The Default card as a preset: it sets nothing (choosing it puts back what another preset changed)."""
    return dict(type=job_type, name=DEFAULT, description=DEFAULT_WHEN.get(job_type, DEFAULT_LINE),
                when=DEFAULT_WHEN.get(job_type, DEFAULT_LINE), values={}, ask=[], special={}, scope="builtin",
                problems=[], notes=[])


# settings never kept in a preset: they name jobs, classes of one job or places of one project
_NEVER = {"references", "locals", "classes", "cls", "reference_class", "template_classes", "segments", "include",
          "exclude", "movies", "root", "reference_map", "template_file"}


# --------------------------------------------------------------------------------------------------- registry
_reg_memo: list = [None, 0.0, None]         # (registry functions, monotonic time, table)


def _registry() -> dict:
    """The job table, kept for a few seconds: checking the workflows (the New job menu) asked for it 76 times, 2.7 ms
    each (114 of 133 ms). Kept by the registry functions themselves (a test that replaces one gets its own)."""
    import time
    from . import jobs, moviejobs
    key = (jobs.registry, moviejobs.movie_registry)
    now = time.monotonic()
    if _reg_memo[0] != key or now - _reg_memo[1] > 5.0:
        _reg_memo[:] = [key, now, {**moviejobs.movie_registry(), **jobs.registry()}]
    return _reg_memo[2]


def _spec(job_type: str):
    reg = _registry()
    if job_type in reg:
        return reg[job_type]
    raise ValueError(f"unknown job type {job_type!r}")


def _job_fields(spec) -> dict:
    """{field: (free, choices)} of the settings that may name a job (uimeta job_types)."""
    from .uimeta import TYPES
    out = {}
    for k, e in TYPES.get(spec.type, {}).get("fields", {}).items():
        if e.get("job_types"):
            out[k] = (bool(e.get("free")), [str(c[0]) for c in e.get("choices", [])])
    return out


def _local_value(v) -> bool:
    """A value that names a job or a file of one project (a number, a path)."""
    s = str(v).strip()
    return bool(s) and (re.fullmatch(r"\d+(:\d+)?", s) is not None or "/" in s or "\\" in s
                        or s.lower().endswith((".mrc", ".mrcs", ".star", ".map")))


def excluded(spec, name: str, value=None) -> str:
    """Why a setting (with this value) cannot be in a preset; "" when it can."""
    if name == "start_file":
        return "choose a start model file for this project"
    if name in _NEVER or any(i.name == name for i in spec.inputs):
        return "it names jobs or classes of a project"
    jf = _job_fields(spec).get(name)
    if jf is not None:
        free, choices = jf
        if not free:
            return "it names a job"
        if value is not None and str(value) not in choices and _local_value(value):
            return "its value names a job or a file"
    return ""


def _plain(v):
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, list):
        return [_plain(x) for x in v]
    return v


# settings whose default changed: a preset or workflow row saved before that version that leaves one unset (or blank)
# ran with the default before that version - a preset is a layer over the defaults of the code running it, so every saved version did -
# and keeps it: {type: {setting: (the version that changed its default, the default before)}}. Jobs are not presets:
# their own migrate keeps how each ran (TemplateMatch stage_cuts: fixed before settings version 6, scaled at 6 - 7).
KEEP_OLD_DEFAULT = {"TemplateMatch": {"stage_cuts": (8, "scaled")},
                    # LocalRefine version 8 turned local_reg (its power chosen by held-out particles) on: a preset saved
                    # before keeps what it ran with
                    "LocalRefine": {"local_reg": (8, False), "local_reg_choose": (8, "fixed"),
                                    "local_reg_power": (8, 1.0)}}


def check(p: dict, spec=None) -> dict:
    """A preset as read from anywhere, made usable for the current settings: version upgraded, values converted by
    jobspec.coerce one by one; settings that no longer exist, values that do not convert and settings that name jobs
    are left out and listed in `problems` (plain sentences). Never raises for the preset's content."""
    from .jobspec import coerce, version_of
    out = dict(type=str(p.get("type", "")), name=str(p.get("name", "")), description=str(p.get("description") or ""),
               values={}, ask=[], special={}, scope=p.get("scope", "builtin"), problems=[])
    out["when"] = when_of(p)
    if p.get("level"):
        out["level"] = str(p["level"])
    for k in _EXTRACT_KEYS:                         # Extract: pixel boxes from a pixel size / box edge (resolve)
        if out["type"] == "Extract" and p.get(k):
            out[k] = float(p[k])
    try:
        spec = spec or _spec(out["type"])
    except ValueError as e:
        out["problems"].append(str(e))
        return out
    cls = spec.settings
    vals = dict(p.get("values") or {})
    v, cur = int(p.get("version") or 1), version_of(cls)
    out["version"] = cur
    if out["type"] == "Extract" and v < 2:         # version 1: the box in A and the pixel size: resolved in pixels
        for old, new in (("particle_apix", "saved_apix"), ("box_a", "raw_box_a")):
            x = vals.pop(old, None)
            if x and new not in out:
                out[new] = float(x)
    rn = vals                                       # (the preset's values under today's names: e.g. LocalRefine's
    if v < cur and hasattr(cls, "renamed"):          # nu is local_reg - a renamed value is the preset's own, kept)
        try:
            rn = cls.renamed(dict(vals))
        except Exception:                            # noqa: BLE001 - as named
            rn = vals
    kept = sorted(k for k, (ver, _) in KEEP_OLD_DEFAULT.get(out["type"], {}).items()
                  if v < ver and vals.get(k) in (None, "") and rn.get(k) in (None, ""))
    for k in kept:                                   # (unset or blank: the default it ran with before the change)
        vals[k] = KEEP_OLD_DEFAULT[out["type"]][k][1]
    if kept:
        out["kept_old_default"] = kept
    if v < cur and hasattr(cls, "migrate"):
        try:
            given = set(vals) | set(rn)
            vals = cls.migrate(dict(vals), v)
            # a preset is partial: what migrate fills in for a setting the preset never named (an old job's "keep the old
            # behaviour" value, e.g. RefineModel cdl / peptide_flips off) is not the preset's - such settings get today's
            # defaults; renamed and converted values (from settings the preset did name) stay
            try:
                filled = set(cls.migrate({}, v))
            except Exception:                       # noqa: BLE001 - a migrate that needs its old keys fills nothing
                filled = set()
            vals = {k: x for k, x in vals.items() if k in given or k not in filled}
        except Exception as e:                      # noqa: BLE001 - reported, the values as they are
            out["problems"].append(f"could not upgrade it from settings version {v}: {e}")
    elif v > cur:
        out["problems"].append(f"it was saved by a newer version (settings version {v}, this one has {cur})")
    names = {f.name for f in dataclasses.fields(cls)}
    for k, val in vals.items():
        if k not in names:
            out["problems"].append(f"{k!r} is no longer a setting of {spec.type} (left out)")
            continue
        why = excluded(spec, k, val)
        if why:
            out["problems"].append(f"{k!r} is left out: {why}")
            continue
        try:
            c = coerce(cls, {k: val})
        except (ValueError, TypeError) as e:
            out["problems"].append(f"{k!r} = {val!r} is not valid ({e}): left out")
            continue
        if k in c:
            out["values"][k] = _plain(c[k])
        elif val is None or (isinstance(val, str) and not val.strip()):
            out["values"][k] = None                 # an emptied field: its default
    for k in p.get("ask") or []:
        if spec.type == "MotionCtf" and v < 2 and k == "phase_plate":
            k = "phase_shift"
        if k in names:
            out["ask"].append(k)
        else:
            out["problems"].append(f"{k!r} is no longer a setting of {spec.type}")
    for name, vs in (p.get("special") or {}).items():
        inp = next((i for i in spec.inputs if i.name == name), None)
        if inp is None or not inp.special:
            out["problems"].append(f"{spec.type} has no input {name!r} with special values")
            continue
        ok = [str(x) for x in vs if str(x) in inp.special]
        if len(ok) != len(vs):
            out["problems"].append(f"input {name!r} takes only {list(inp.special)}")
        if ok:
            out["special"][name] = ok
    return out


# ------------------------------------------------------------------------------------------------- the files
def user_path() -> str:
    """CELERIS_PRESETS, else presets.yaml in the user's Celeris folder (CELERIS_CONFIG_DIR, as the project list)."""
    p = os.environ.get("CELERIS_PRESETS")
    if p:
        return os.path.expanduser(p)
    d = os.environ.get("CELERIS_CONFIG_DIR") or os.path.join("~", ".config", "celeris")
    return os.path.join(os.path.expanduser(d), "presets.yaml")


def _read_user() -> dict:
    p = user_path()
    if not os.path.exists(p):
        return {}
    import yaml
    try:
        with open(p, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return d if isinstance(d, dict) else {}


import threading as _threading                         # noqa: E402

_FILE_GUARD = _threading.Lock()
_FILE_LOCKS: dict = {}                                 # a lock per user file, for this process's threads


@functools.lru_cache(maxsize=1)
def _unique_keys_loader():
    import yaml

    class UniqueKeys(yaml.SafeLoader):
        """safe_load that refuses a mapping naming a key twice: PyYAML keeps the last, and the change written after
        it dropped what the first held (a hand-edited file with two `presets:` lists lost the first list's rows)."""

        def construct_mapping(self, node, deep=False):
            seen = set()
            for k, _ in node.value:
                key = self.construct_object(k, deep=deep)
                try:
                    dup = key in seen
                    seen.add(key)
                except TypeError:                      # (an unhashable key: PyYAML refuses it next)
                    dup = False
                if dup:
                    raise yaml.constructor.ConstructorError(None, None, f"the key {key!r} is given twice", k.start_mark)
            return super().construct_mapping(node, deep=deep)
    return UniqueKeys


def _load_user(p: str) -> dict:
    """The user file for a change: a file that is there and cannot be read or parsed is refused, never taken as empty
    (the write that follows would replace every stored row with the one being changed)."""
    if not os.path.exists(p):
        return {}
    import yaml
    try:
        with open(p, encoding="utf-8") as f:
            d = yaml.load(f, Loader=_unique_keys_loader())     # noqa: S506 - a SafeLoader (a key twice: refused)
    except (OSError, yaml.YAMLError) as e:
        raise ValueError(f"{p} cannot be read ({type(e).__name__}): not changed - correct or remove the file") from e
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError(f"{p} is not a mapping: not changed - correct or remove the file")
    return d


def _change_file(p: str, fn):
    """Read, change (fn(d) in place) and replace a user YAML file: one writer at a time, an unreadable file refused."""
    import threading
    import yaml
    from . import flocks
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with _FILE_GUARD:
        mine = _FILE_LOCKS.setdefault(os.path.realpath(p), threading.RLock())
    with mine:                                         # (this process's threads, also where no file lock is to be had)
        return _change_locked(p, fn, yaml, flocks, threading)


def _change_locked(p: str, fn, yaml, flocks, threading):
    lk = None
    try:
        lk = open(p + ".lock", "a")                    # noqa: SIM115 - held to the end of the change
        flocks.flock(lk, flocks.LOCK_EX)
    except OSError:                                    # (a file system without locks: the thread lock alone)
        if lk is not None:
            lk.close()
            lk = None
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    try:
        d = _load_user(p)
        if fn(d) is False:                             # (nothing to change)
            return d
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)
            pathmap.replace(tmp, p)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        return d
    finally:
        if lk is not None:
            lk.close()                                 # (closing it gives the lock back)


def _change_user(fn):
    return _change_file(user_path(), fn)


def _root(project) -> str | None:
    r = None if project is None else getattr(project, "root", project)
    return str(r) if isinstance(r, (str, os.PathLike)) else None


def _read_project(project) -> dict:
    r = _root(project)
    if not r:
        return {}
    try:
        with open(os.path.join(r, "project.json"), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _change_project(project, fn):
    """fn(project.json's dict) applied and saved as one change (projectfile.change: no other writer's key is lost)."""
    from . import projectfile
    return projectfile.change(_root(project), fn)


def _rows(scope: str, project=None) -> list:
    d = _read_user() if scope == "user" else _read_project(project) if scope == "project" else {}
    rows = d.get("presets") or []
    return [r for r in rows if isinstance(r, dict) and r.get("type") and r.get("name")]


# ------------------------------------------------------------------------------------------------- reading
def load(job_type: str | None = None, project=None) -> list[dict]:
    """Every preset (of one job type): built-in first, then the user's, then the project's; each checked (`check`:
    values usable now, `problems` for what was left out) with its scope. A user / project preset of a type that no
    longer exists is listed with its problem."""
    reg = _registry()
    out = []
    for scope, rows in (("builtin", BUILTIN), ("user", _rows("user")),
                        ("project", _rows("project", project) if project is not None else [])):
        for r in rows:
            if job_type and r.get("type") != job_type:
                continue
            p = check(dict(copy.deepcopy(r), scope=scope), reg.get(r.get("type")))
            p["scope"] = scope
            if scope != "builtin" and _key(p["name"]) == _key(DEFAULT):     # saved before "Default" meant the defaults
                p["name"] = MINE
                p["notes"] = [f"saved as {DEFAULT!r}, which now means the job's defaults: listed as {MINE!r}"]
            out.append(p)
    return out


def _key(s) -> str:
    return re.sub(r"[\s\-–_]+", " ", str(s)).strip().lower()


MINE = "Default (mine)"     # a user's / project's preset saved under the name "Default" before it meant the defaults


def _stored_keys(name) -> set:
    """The stored names a given name stands for ("Default (mine)" is a preset stored as "Default")."""
    k = _key(name)
    return {k, _key(DEFAULT)} if k == _key(MINE) else {k}


def get(job_type: str, name: str, project=None, scope: str | None = None) -> dict:
    """One preset by name (case and dashes ignored): the project's, else the user's, else the built-in one. "Default"
    (or "") is the job's defaults - unless a preset of yours was saved under that name before (listed as "Default
    (mine)": it is what such a name meant then); a retired built-in name (RETIRED) answers with its replacement,
    `notes` saying so. scope ("project" / "user" / "builtin"): that one of presets of the same name (the form's card
    chosen), when there is one of it."""
    if _key(name) == _key(DEFAULT):
        mine = [p for p in load(job_type, project) if p["scope"] != "builtin" and p["name"] == MINE]
        if mine:
            return sorted(mine, key=lambda p: p["scope"] != "project")[0]
    if _key(name) in ("", _key(DEFAULT)):
        return default_preset(job_type)
    hits = [p for p in load(job_type, project) if _key(p["name"]) == _key(name)]
    old = next((v for (t, n), v in RETIRED.items() if t == job_type and _key(n) == _key(name)), None)
    if not hits and old is not None:
        new, why = old
        p = get(job_type, new, project)
        return dict(p, notes=list(p.get("notes") or []) + [f"the preset {name!r} was retired ({why}): "
                                                           f"{('the preset ' + repr(new)) if new else 'the defaults'} "
                                                           "instead"])
    if not hits:
        names = [p["name"] for p in load(job_type, project)]
        raise ValueError(f"no {job_type} preset {name!r} (presets: {', '.join(names) or 'none'})")
    order = {"project": 0, "user": 1, "builtin": 2}
    return sorted(hits, key=lambda p: (p["scope"] != scope, order.get(p["scope"], 3)))[0]


def current(job_type: str, name, project=None):
    """The name to use today for a remembered preset name (the last used one): the preset's own name when it exists,
    a retired name's replacement (RETIRED), MINE for a saved "Default"; None for none / the defaults / unknown."""
    if not name or _key(name) == "":
        return None
    try:
        p = get(job_type, name, project)
    except ValueError:
        return None
    return None if p["name"] == DEFAULT else p["name"]


def last_used(job_type: str | None = None):
    d = _read_user().get("last_used") or {}
    if not isinstance(d, dict):
        d = {}
    return d.get(job_type) if job_type else dict(d)


def set_last_used(job_type: str, name: str | None):
    """Remember (name) or forget (None) the last preset used for a job type (user file)."""
    def put(u):
        d = dict(u.get("last_used") or {}) if isinstance(u.get("last_used"), dict) else {}
        if name:
            d[job_type] = str(name)
        else:
            d.pop(job_type, None)
        if d == (u.get("last_used") or {}):
            return False
        u["last_used"] = d
    try:
        _change_user(put)
    except ValueError:                                 # (a file that cannot be read stays as it is; the job is made)
        pass


# ------------------------------------------------------------------------------------------------- writing
def non_default(job_type: str, settings: dict) -> tuple[dict, list]:
    """The settings (form strings or values) that differ from the job type's defaults and may be in a preset:
    (values, [setting names left out because they name jobs])."""
    from .jobspec import coerce, schema
    spec = _spec(job_type)
    sch = {f["name"]: f for f in schema(spec.settings)}
    vals, dropped = {}, []
    for k, v in (settings or {}).items():
        if k not in sch:
            raise ValueError(f"unknown setting of {job_type}: {k!r}")
        c = coerce(spec.settings, {k: v})
        if k not in c:                              # empty: its default
            continue
        val = _plain(c[k])
        d = sch[k]["default"]
        if val == d or (isinstance(val, (int, float)) and isinstance(d, (int, float)) and not isinstance(val, bool)
                        and float(val) == float(d)):
            continue
        if excluded(spec, k, val):
            dropped.append(k)
            continue
        vals[k] = val
    return vals, dropped


def save(job_type: str, name: str, values: dict, description: str = "", scope: str = "user", project=None,
         old_name: str | None = None, ask=(), special=None) -> dict:
    """Add or replace a preset (scope "user": the user file, "project": project.json). values: the settings it sets
    (checked with jobspec.coerce: an unknown setting is an error here; settings that name jobs are refused). old_name:
    rename that preset. A built-in preset's name cannot be taken (they cannot be changed). Returns the preset."""
    from .jobspec import coerce, version_of
    spec = _spec(job_type)
    name = str(name or "").strip()
    if not name:
        raise ValueError("a preset needs a name")
    if _key(name) == _key(DEFAULT):
        raise ValueError(f"{DEFAULT!r} is the job's defaults: choose another name")
    if any(b["type"] == job_type and b["name"].lower() == name.lower() for b in BUILTIN):
        raise ValueError(f"{name!r} is a built-in {job_type} preset: choose another name")
    bad = [k for k, v in (values or {}).items() if excluded(spec, k, v)]
    if bad:
        raise ValueError(f"a preset cannot hold {bad}: they name jobs, classes or files of one project")
    coerce(spec.settings, dict(values or {}))      # an unknown setting or a bad value: an error, not a broken preset
    row = dict(type=job_type, name=name, description=str(description or ""), version=version_of(spec.settings),
               values={k: _plain(v) for k, v in (values or {}).items()})
    if ask:
        row["ask"] = list(ask)
    if special:
        row["special"] = {k: list(v) for k, v in special.items()}
    chk = check(row, spec)
    if chk["problems"]:
        raise ValueError("; ".join(chk["problems"]))
    drop = {_key(name)} | _stored_keys(old_name or name)
    if scope == "user":
        def put(u):
            u["presets"] = [r for r in (u.get("presets") or [])
                            if not (r.get("type") == job_type and _key(r.get("name", "")) in drop)] + [row]
            if old_name and _key((u.get("last_used") or {}).get(job_type) or "") in _stored_keys(old_name):
                u["last_used"][job_type] = name
        _change_user(put)
    elif scope == "project":
        if project is None:
            raise ValueError("a project preset needs the project")
        _change_project(project, lambda pj: pj.__setitem__("presets", [
            r for r in (pj.get("presets") or [])
            if not (r.get("type") == job_type and _key(r.get("name", "")) in drop)] + [row]))
    else:
        raise ValueError("scope: user or project")
    return dict(chk, scope=scope)


def delete(job_type: str, name: str, scope: str = "user", project=None):
    """Remove one of the user's (or the project's) presets; built-in ones cannot be removed."""
    if scope == "builtin" or (scope not in ("user", "project")):
        raise ValueError("built-in presets cannot be deleted")
    if scope == "project" and project is None:
        raise ValueError("a project preset needs the project")

    def cut(d):
        rows = d.get("presets") or []
        keep = [r for r in rows if not (r.get("type") == job_type and _key(r.get("name", "")) in _stored_keys(name))]
        if len(keep) == len(rows):
            raise ValueError(f"no {scope} preset {name!r} of {job_type}")
        d["presets"] = keep
    if scope == "user":
        def put(d):
            cut(d)
            if _key((d.get("last_used") or {}).get(job_type) or "") in _stored_keys(name):
                d["last_used"].pop(job_type)
        _change_user(put)
    else:
        _change_project(project, cut)


# ------------------------------------------------------------------------------------------------- applying
_EXTRACT_KEYS = ("saved_apix", "raw_box_a")      # preset keys (not settings) that resolve() turns into pixel boxes


def _extract_px(project, inputs: dict, values: dict, settings: dict, notes: list, preset: dict):
    """Extract boxes in pixels from the job's picks: a saved box (box_px) without raw_box gets the automatic raw box
    at the saved box's own Nyquist (fixed point of box_for); saved_apix (A/px) gets the automatic raw box at that
    Nyquist and the saved box that gives that pixel size; raw_box_a (A, version-1 presets) the raw box holding it."""
    from . import picking as pk
    from . import pipeline as pl
    want_apix, want_a = float(preset.get("saved_apix") or 0), float(preset.get("raw_box_a") or 0)
    if not (want_apix or want_a or (values.get("box_px") and not values.get("raw_box"))):
        return
    picks = (inputs or {}).get("picks")
    b, why = None, "needs the picks (for the particle size)"
    if picks not in (None, "", 0) and project is not None:
        try:                                        # (an alignment - Extract's Aligned particles: the picks behind
            pj, _ = pl.extract_input(project, project.job(picks), pl.ExtractSettings())     # it, as the job cuts them)
            b = pl.box_inputs(project, pj)
        except Exception as e:                      # noqa: BLE001 - a Pick job of another kind: no box from it
            why = f"needs the particle size ({e})"
    s = {**(settings or {}), **values}
    try:
        part = float(s.get("particle_a") or 0) or (1.3 * float(b["pick_diameter"] or 0) if b else 0.0)
    except (TypeError, ValueError):
        part = 0.0
    if b is None or not (part > 0 or want_a):
        values.pop("box_px", None)
        how = why if b is None else ("needs the particle size: set Particle size, or measure"
                                     " the diameter on the Pick job, then choose the preset again")
        notes.append(f"the box in pixels {how}: left at the automatic box")
        return
    mic, wl = b["mic_apix"], b["wavelength"]
    res_a = float(s.get("box_res_a") or 5.0)
    first = lambda a: next((x for x in pl.EVEN_BOXES if x * mic >= a - 1e-9),
                           next((x for x in pl.LONG_BOXES if x * mic >= a - 1e-9), pl.EVEN_BOXES[-1]))
    if want_a:
        raw = first(want_a)
        if raw * mic < want_a - 1e-9:               # longer than any box at this pixel size: the longest one (it
            raw = pl.LONG_BOXES[-1]                 # fell back to 1,024 px: 614 of 1,300 A at 0.6 A/px), and said
            notes.append(f"a box of {want_a:.0f} Å is over {raw} px at the micrographs' {mic:.3g} Å/px: the "
                         f"longest box is used, {raw * mic:.0f} Å")
    if want_apix:
        apix = max(want_apix, mic)
        if not want_a:
            raw = first(pk.box_for(part, b.get("box_defocus_a", pl.BOX_DEFOCUS_A), max(res_a, 2 * apix), wl))
        out = min(pl.nice_box(round(raw * mic / apix)), raw)
        values["raw_box"] = raw
        values["box_px"] = out if out != raw else 0
        notes.append(f"raw box {raw} px ({raw * mic:.0f} Å) saved at {out} px: {raw * mic / out:.3g} Å/px")
        return
    if want_a and not values.get("box_px"):
        values["raw_box"] = raw
        notes.append(f"raw box {raw} px ({raw * mic:.0f} Å)")
        return
    n = pl.nice_box(int(values["box_px"]))
    e = 1.5 * part
    for _ in range(20):
        e2 = pk.box_for(part, b.get("box_defocus_a", pl.BOX_DEFOCUS_A), 2 * max(mic, e / n), wl)
        if abs(e2 - e) < 0.05:
            break
        e = e2
    raw = raw if want_a else max(first(e), n)
    values["raw_box"] = raw
    notes.append(f"raw box {raw} px ({raw * mic:.0f} Å: the particle, {part:g} Å, and its CTF-spread signal at the "
                 f"saved box's Nyquist) saved at {n} px")


_RESOLVE = {"Extract": _extract_px}


def resolve(preset: dict, project=None, inputs: dict | None = None, settings: dict | None = None) -> dict:
    """A checked preset made ready for one job: {values, special, ask, notes, problems}; values completed where the
    preset needs the job's inputs (Extract pixel boxes)."""
    values = dict(preset.get("values") or {})
    notes: list = list(preset.get("notes") or [])
    fn = _RESOLVE.get(preset.get("type"))
    if fn is not None:
        fn(project, inputs or {}, values, settings or {}, notes, preset)
    return dict(type=preset.get("type"), name=preset.get("name"), values=values,
                special=dict(preset.get("special") or {}), ask=list(preset.get("ask") or []), notes=notes,
                problems=list(preset.get("problems") or []))


# settings that only mean something together: one of them given explicitly keeps the preset's values of all of them
# out (an Extract box given as raw_box alone must not get a preset's saved box made for another raw box)
_TOGETHER = {"Extract": (("raw_box", "box_px"),)}


def apply(project, job_type: str, name, inputs: dict | None, settings: dict | None) -> tuple[dict, dict, dict]:
    """(inputs, settings, resolved preset) for making a job with a preset: the preset's values under the explicit
    settings, its special input values added to the inputs (e.g. HeteroRefine decoys after the chosen maps).

    The preset sets only the settings it names: every setting given here wins over it (even one given at its
    default value, or None = its default), and the inputs are the caller's (a special value is only added). The
    dashboard's form applies the same rule in the browser (web/presetmerge.js) and sends the result, so
    /api/project/new never applies a preset again: its `preset` only records the last one used."""
    p = name if isinstance(name, dict) else get(job_type, name, project)
    inputs, settings = dict(inputs or {}), dict(settings or {})
    r = resolve(p, project, inputs, settings)
    merged = {k: v for k, v in r["values"].items() if v is not None}
    for group in _TOGETHER.get(job_type, ()):
        if any(k in settings for k in group):
            for k in group:
                merged.pop(k, None)
    merged.update(settings)
    for k, extra in r["special"].items():
        cur = settings.get(k, inputs.get(k))
        # (one value - a job number, a job - is a list of one: references=12 failed "'int' object is not iterable")
        cur = ([] if cur is None or (isinstance(cur, str) and not cur.strip()) else
               [x.strip() for x in cur.split(",") if x.strip()] if isinstance(cur, str) else
               list(cur) if isinstance(cur, (list, tuple)) else [cur])
        cur = [x for x in cur if str(x) not in extra] + list(extra)
        spec = _spec(job_type)
        inp = next(i for i in spec.inputs if i.name == k)
        if inp.setting and k in settings:
            merged[k] = cur
        else:
            inputs[k] = cur
    return inputs, merged, r
