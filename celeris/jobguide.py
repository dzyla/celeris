# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""When to run each job type, and when not to: structured guidance for agents and new users, in one place.

`WHEN[type]` = dict(use_when, skip_when, before, after, pitfalls), each a short plain-text string:

    use_when   the situation the job is for
    skip_when  when not to run it (or when another job is the better choice)
    before     its typical inputs and what must exist first
    after      what to look at in its result (summary keys in `code`, figures, warnings) and the usual next step
    pitfalls   what goes wrong, and the decisions that stay the user's

The numbers come from measured runs; the record is named in a comment beside each one (the user guides docs/guide-*.md,
README.md / docs/results.md, records/). Nothing here changes a job: `uimeta.annotate` adds it as `when` to the job
types (the New job form, `/api/project/types`, MCP `job_types` / `job_help`), `api._doc` puts it in the generated
methods' docstrings, and `markdown()` writes the per-job section of docs/agent-guide.md (between the GENERATED markers;
`python -m celeris.jobguide --write` refreshes it). tests/test_jobguide.py checks that every registered job type has
non-empty use_when and skip_when, that every `setting` named is one of the type's settings or inputs (or a summary key
the code writes), and that the agent guide holds the current text.

Project rules every entry respects: the symmetry is the user's statement (jobs use only a symmetry the user states; SymmetryHint and the helical searches only suggest one); which 2D / 3D
classes are good is the user's choice (automatic selection only proposes); runs are compared on the same particles,
mask, box and padding.
"""
from __future__ import annotations

import re
import textwrap

KEYS = ("use_when", "skip_when", "before", "after", "pitfalls")
LABELS = {"use_when": "Use when", "skip_when": "Skip when", "before": "Before", "after": "After", "pitfalls": "Pitfalls"}


def W(use_when, skip_when, before="", after="", pitfalls=""):
    return dict(use_when=use_when, skip_when=skip_when, before=before, after=after, pitfalls=pitfalls)


SYM_USER = ("The symmetry (`sym`) is the user's statement; without one, C1. Jobs use only a symmetry the user "
            "states; SymmetryHint and the helical searches only suggest one.")
EXPERIMENTAL = "Experimental: check its result against an independent route before relying on it."

WHEN: dict[str, dict] = {
    # ------------------------------------------------------------------------------------- movies & micrographs
    "DownloadEMPIAR": W(
        "The data are a public EMPIAR entry: a test on a few movies, or a reprocessing of a deposited set.",
        "The movies are already on this machine (Import them in place), or the disk at the destination cannot hold the "
        "selection.",
        "An entry number and free disk space; nothing else. Look the entry up first and choose folders.",
        "Read `download` in the summary (files, bytes, failures) and the entry's metadata (pixel size, dose, kV, "
        "Cs); then **Import movies** on the downloaded folder.",
        "`first_n` 3 fetches a test subset with the gain reference before the whole entry (guide-shared "
        "\"Download from EMPIAR\"). The deposited symmetry and particle size are not settings of the next jobs: the "
        "user states them."),
    "Import": W(
        "The first job of a project on raw movies (or single-image micrographs) on this machine.",
        "Only motion-corrected micrographs exist (**Import micrographs**), or the particles were made elsewhere "
        "(**Import particles (RELION / cryoSPARC)**).",
        "A folder or pattern of .tif / .tiff / .mrc / .mrcs / .eer files. Ask the user for the pixel size, total dose, "
        "gain reference and whether the movies are super-resolution: the movies do not say.",
        "The number of movies and the beam-tilt groups (`beam_tilt_groups`; the Import page's card); then "
        "**Motion correction & CTF**.",
        "Files are not copied: the project depends on them staying where they are."),
    "MotionCtf": W(
        "Movies were imported: align their frames, dose-weight and fit the CTF of every micrograph.",
        "The movies were already motion-corrected elsewhere (**Import micrographs**), or only the CTF needs another "
        "fit (**Refit CTF (keep motion correction)**: no movie is read again).",
        "An Import movies job, and the user's pixel size (`apix`, the super-resolution pixel for super-resolution "
        "movies with preset **Super-resolution movies (bin 2)**), total dose (`dose_total`) and gain (`gain`).",
        "Read `micrographs`, `ctf_fit_res_a`, `defocus_a`, `drift_a`, `ice_a`, `ctf_failed_micrographs` and every "
        "warning (gain defects, fits at a search bound); then **Curate micrographs** or **Pick particles "
        "(automatic)**.",
        "A failed CTF fit (no Thon rings agree, or defocus at a bound of `defocus_min_a` / `defocus_max_a`) needs "
        "another band or range, not more processing. Negative stain: preset **Negative stain (single images or few "
        "frames)**."),
    "RefitCtf": W(
        "The CTF fits of a Motion correction & CTF job look wrong (fits at a search bound, a band too wide for the "
        "data, a wrong Cs) and the motion correction is fine; or the sample tilt of lamellae (and a bound on their "
        "thickness) should be measured afterwards (`sample_tilt`).",
        "The motion correction itself is wrong (gain, frames, dose): run **Motion correction & CTF** again. A source "
        "with phase shifts read from cryoSPARC or RELION can be refitted only with `phase_plate` fit.",
        "A finished (or running) Motion correction & CTF job; a purged one must be rebuilt first.",
        "Compare its CTF numbers with the source's (`ctf_fit_res_a`, `defocus_a`); later jobs take it as they take "
        "the source.",
        # guide-spa "Refit the CTF only": 20 EMPIAR-10288 micrographs, defocus within 18 A (median) of the source
        "With the source's settings it reproduced the source's defocus within 18 Å (median) on 20 EMPIAR-10288 "
        "micrographs: a large change means the settings, not noise. Compare ice values within one job only."),
    "ImportMicrographs": W(
        "The movies are gone or were processed elsewhere and only motion-corrected micrographs remain.",
        "The movies are available: **Import movies** + **Motion correction & CTF** keep polishing possible.",
        "A folder or pattern of micrographs; for a CTF from elsewhere, a cryoSPARC exposures .cs / .csg or a RELION "
        "micrographs_ctf.star as `ctf_file`.",
        "The matched and left-out files on its page, the CTF numbers of the Motion correction & CTF job it makes; "
        "then picking.",
        "**Particle polishing** and RefineChain's polishing refuse these micrographs. `ctf` none "
        "only for negative stain."),
    "Curate": W(
        "Micrographs with a bad CTF fit, wrong defocus, thick ice or contamination should not be picked.",
        "Every micrograph is usable (look at the CTF-fit histogram first), or the decisions should come from the "
        "user's eye alone (use the review mode and let the user decide).",
        "A Motion correction & CTF job.",
        "`accepted`, `rejected`, `rejected_by`; give the job to the picker as its `curate` input.",
        # guide-spa "Curate micrographs": motion limits off by default
        "The motion limits are off by default: motion that costs resolution already shows in the CTF fit. A review "
        "(preset **CTF better than 6 Å, review**) waits for the user: never confirm it for the user. If most "
        "micrographs fail a limit, look at the histogram before loosening it."),
    "Starred": W(
        "The user starred micrographs (for a figure, for training a picker by hand) and wants them as a set.",
        "Nobody starred micrographs, or a limit on CTF / ice should choose them (**Curate micrographs**).",
        "Stars on the micrograph pages (☆ or S).",
        "Its gallery; as `micrographs` of a picking job it restricts picking to the starred micrographs.",
        "A snapshot: stars added later need *Update* on its page."),
    "MicrographSubset": W(
        "Micrographs should be chosen by combining sets (curated and starred, all but the starred), by a statistic "
        "the user names, by the picks of a job on them, or at random (a quick test of settings on a few micrographs).",
        "One Curate job's limits and review already choose them (give that job to the picker), or the micrographs "
        "should follow a live gate that judges new micrographs as they come (a subset is a snapshot).",
        "One or more micrograph sets of one Motion correction & CTF job (`sets`; the Motion correction & CTF job "
        "itself stands for all of its micrographs); a picking, Extract or Select job as `picks` for the picks limits.",
        "`set_micrographs` and `steps` (the count after each step); give the job to a picker as its `micrographs`, "
        "and an Extract of those picks extracts only these micrographs.",
        "The steps run in a fixed order: sets, statistics limits, picks, random draw. A micrograph without a "
        "statistic's value or without a row in the picks job fails that limit. Micrographs made after the run are "
        "not in the set."),
    "Denoise": W(
        "Micrographs or tomograms are hard to see by eye: for looking, picking by eye and segmentation; positions "
        "only for pickers (`tomogram` denoised in **Pick in tomograms**, `pick_on` denoised in **Pick particles "
        "(automatic)**; the learned picker's `pick_on` denoised is API / MCP only), the particles then cut from the "
        "raw images.",
        "As an input to particles or reconstructions: no particle, reconstruction or refinement reads denoised "
        "images, and none should.",
        "A Motion correction & CTF job (or a Curate / Starred job of it), or a Reconstruct tomograms job with half "
        "tomograms.",
        "The held-out figure and the error against the truth in the summary (as a share of a raw half's noise); the "
        "pages then get a Raw / Denoised switch.",
        # default (settings version 4): 48 micrographs from scratch, 300 s, warm timing -
        # particle contrast 0.80 -> 0.96 / 0.22 -> 0.32 on EMPIAR-10216 / 10671 vs the fine-tuned general network,
        # 189 s vs 15 s of training (RTX PRO 4500, median of 3); not better on 10444 (contrast) / 10345 (blob AP)
        "It trains from scratch on 50 micrographs for up to 300 s; beside a running Motion correction the queue "
        "starts it once they exist - set train_items lower or start general (60 s fine-tuning, fainter particles on "
        "some data sets) for a quicker first look. The micrograph panel's Denoised switch makes both: a quick pass "
        "labelled quick (denoises the micrographs as they come until 50 exist) and the full job, which the queue "
        "starts at 50 micrographs (or the end of the input)."),
    # ----------------------------------------------------------------------------------------------- particles
    "Pick": W(
        "The first picking of a data set: a blob of the particle's short dimension, or templates from good 2D "
        "classes or a map's projections.",
        "Good particles exist already: **Learned picking** trained on them usually picks better. Do not pick again "
        "only to change the threshold: Apply to all on the Pick page re-thresholds the same job.",
        "A Motion correction & CTF job (a Curate or Starred job as `curate` / `micrographs`), and the particle's "
        "short dimension as `diameter_a` (empty: the job waits for the user to measure one).",
        "`picks`, `picks_per_micrograph`, `candidates`, the warning on micrographs whose picks are not above noise; "
        "look at a few micrographs with picks drawn; then **Extract particles**.",
        # agent-guide (one of our K3 sets): first 2D kept 22 % of blob picks; four refinements of poor classes 6.6 A
        # picking on denoised micrographs: blob AP raw -> denoised .895/.887 .891/.947 .674/.675 .285/.292
        # .152/.184 (10028 10216 10345 10444 10671), kept recall 10028 .994 -> .955, 10345 .934 -> .817
        # learned_confirm (records/benchmarks/picking-crowded-threshold.md, follow-up): recall after 2D at precision .7
        # pk_d1 .739 -> .763, pk_d2 .412 -> .465, pk_h4 .294 -> .308; pk_d3 .147 -> .108, pk_h3c oracle .528 -> .490
        "Poor 2D classes almost always mean poor picks: fix picking before 3D. Picks on carbon or ice edges: "
        "`region_filter` / `region_min`, or **Review picks**. The automatic threshold is strict on crowded "
        "micrographs: `learned_confirm` (preset **Crowded micrographs (learned confirmation)**) also keeps the "
        "candidates below it that the general learned picker picks too; it is an opt-in, worse on sparse, "
        "low-contrast micrographs. `pick_on` denoised (after a finished **Denoise micrographs / tomograms** job) is an opt-in: "
        "fewer false picks where it gains, but lower recall on two of five test sets; it is not the default."),
    "ManualPick": W(
        "A blob pick fails (odd shapes, crowded or dirty ice), template picking should start without a 2D "
        "classification, or the user wants to pick every particle by hand. One job is both pickers: `picks_from` "
        "manual returns exactly the hand picks, `picks_from` both adds the picks of the picker trained on them.",
        "A blob pick gives recognisable 2D classes: train **Learned picking** on them instead of clicking.",
        "A Motion correction & CTF job; the user clicks particles on its page (30-50 of different views to train).",
        "Either the hand picks alone, or the suggested picks the user checks and then the picks on every "
        "micrograph; then **Extract particles**.",
        "The picks are the user's: an agent does not click them for the user. With `repick_mine` on (the default) "
        "the trained picker also adds particles on the micrographs the user picked; the user's picks there are "
        "never moved or dropped, removed suggestions stay out, and what is added must score like the user's own "
        "picks on that micrograph (at most twice their number otherwise)."),
    "DeepPick": W(
        "Good particles exist on some micrographs (a Select of good 2D classes, a refinement, hand picks): a "
        "network trained on them in a few minutes picks the rest.",
        "No trusted particles yet and the particle is small (< 120 Å): the general model is weaker there; start "
        "with **Pick particles (automatic)**.",
        "Micrographs and, best, `positives` (a job holding good particles on some of them); a Select's rejected "
        "classes become negatives.",
        "The threshold and picks on its page; then **Extract particles** and 2D classification to compare with the "
        "first round.",
        # docs/picking-benchmark.md: held-out good-class recall beta-gal .89 vs Topaz trained on the same .73
        # picking on denoised micrographs: general model AP raw -> denoised lower on 4 of 5 sets (10345 .583 ->
        # .272); retrained on denoised from the same Select better on 1, worse on 2. The 0.4.4 general model
        # (records/data/denoise-pick-044b.json, docs/wiki/deeppick.md "On denoised micrographs"): lower on 4 of 5,
        # 10345 .605 -> .041, 10216 level; the job warns (deeppick.GENERAL_DENOISED_WARNING)
        "The selection it trains on is the user's choice of classes. A network trained once picks other micrographs "
        "untrained (`network`). Keep `pick_on` raw: the general model (no `positives`) picked far worse on denoised "
        "micrographs on four of five test sets, and the job warns when it runs it on them; pick raw, or give "
        "`positives` so that a network is trained on the images it picks."),
    "ReviewPicks": W(
        "The picker kept carbon edges, ice or aggregates, and the user wants to go through the micrographs.",
        "The problem is the whole threshold (move it on the Pick page) or whole micrographs by a CTF / ice limit "
        "(**Curate micrographs**).",
        "A picking job (blob / template, learned or manual).",
        "Its picks table; then **Extract particles** from this job.",
        "It waits for the user to confirm: an agent does not confirm a review for the user."),
    "MergePicks": W(
        "Two pickers each find particles the other misses (a blob pick and a learned network, two template sets), and "
        "the particles of both are wanted as one set before extraction.",
        "One picker finds the particles (one job is simpler to judge); filament picks or template-matching picks "
        "(not accepted).",
        "Two or more picking jobs on the micrographs of one **Motion correction & CTF** job, each with its threshold set.",
        "Its picks table (columns `source`, `n_sources`); then **Extract particles** from this job.",
        "Scores of different pickers are on different scales: the default `rule` rank compares each pick's percentile "
        "within its own job on that micrograph. `min_sources` 2 keeps only particles every picker found (fewer false "
        "picks, fewer particles). A micrograph not yet picked by every input is left out."),
    "FilamentPick": W(
        "Filaments to pick by hand: a few to train **Learned filament picking**, or a data set with few filaments.",
        "Automatic tracing already follows the filaments (a Pick job with `filament_width_a`).",
        "Motion-corrected micrographs; optionally `traces` to keep, delete or redraw.",
        "The filaments on its page after the user confirms; then **Extract particles**.",
        EXPERIMENTAL + " The clicks are the user's."),
    "FilamentNet": W(
        "Automatic filament tracing misses filaments or follows edges, and some trusted filaments exist.",
        "Tracing (a Pick job with `filament_width_a`) already finds the filaments; there are no trusted filaments "
        "to train on.",
        "Micrographs and `positives` (a FilamentPick job, a reviewed Pick job, or segments kept by a Select).",
        # guide-helical "By hand or learned": TMV 0.94 of the filaments checked by eye
        "The probability map and traces on its page (threshold `threshold`, default 0.3); then **Extract "
        "particles**.",
        EXPERIMENTAL),
    "TemplateMatch": W(
        "A 3D map of the particle exists and picks with poses (and a statistical score) are wanted, e.g. in situ on "
        "lamellae, or poses that start a refinement directly.",
        "No reliable map of this particle exists (a wrong template finds what it is given), or a blob / learned "
        "pick with 2D cleaning already works.",
        "CTF-fitted micrographs and a 3D map (`template`: a refinement or an imported map) at the micrographs' hand.",
        "Picks with z-scores, depth and poses on its page; **Reconstruct from poses** checks the poses; **Extract "
        "particles** next.",
        # TemplateMatch: omitted 20 A sphere back at 0.73 of the full map's density
        # near_misses: apoferritin (O, 144 A, 4 micrographs) 0.73 -> 0.80 of the exhaustive detections, 4.2 -> 7.9 s per
        # micrograph; case K1 (D2, search at 3.5 A, 30 micrographs, TITAN RTX) 7.9 -> 197 s for recall 0.9813 -> 0.9817
        "Template bias: leave a region out of the template (`omit_sphere`) and see whether its density comes back. "
        "The template's hand must match the micrographs'. Small or featureless particles missed by the default: "
        "`near_misses` finds more (apoferritin 0.73 -> 0.80 of the exhaustive search's detections), but where the stage "
        "scores are lowered for a symmetric particle searched at fine resolution it can multiply the search time "
        "25-fold for almost nothing."),
    "ImportPicks": W(
        "Particles were picked or selected in another program and should be re-extracted from this project's "
        "micrographs.",
        "The other program's particle images and CTF should be used as they are (**Import particles (RELION / "
        "cryoSPARC)**).",
        "The project's micrographs of the same session and the coordinate files.",
        "The matched names, scale and orientation check in the summary; then **Extract particles**.",
        "Run it with `preview` first when the micrographs may differ in orientation or pixel size; a mirrored "
        "mapping stops the job and names the setting to change."),
    "Extract": W(
        "After picking (binned, for 2D cleanup), and again later re-centred on a 2D / 3D alignment or at a finer "
        "pixel for high resolution.",
        "Do not re-extract at a fine pixel for a map that stays at 6-7 Å: fine stacks only pay when the binned map "
        "is limited by its box (FSC still high at Nyquist, or a map near 5 Å).",
        "A picking job; for re-extraction `recenter` (an alignment of these picks) and `select`.",
        "`particles`, `apix`, `box`, `box_a`, `recenter_shift_median_a`; the box warning; then 2D classification "
        "(binned) or refinement (fine).",
        # box size: beta-gal EMPIAR-10204, 5,131 particles at 0.885 A/px, Refine3D at the defaults from one start:
        # 212 / 283 / 340 A box 3.03 / 2.95 / 2.96 A (records/benchmarks/untraced-044.md); INX-6 296 -> 394 A neutral
        # to worse
        "A box under 1.5 x the particle warns: at ~3 Å a larger box helped beta-gal (EMPIAR-10204: 3.03 Å in a 212 Å "
        "box, 2.95 Å in a 283 Å box) but on the crowded micrographs of INX-6 (EMPIAR-10291) it was neutral to worse."),
    "ImportParticles": W(
        "Particles made in RELION or cryoSPARC (or a plain stack) should continue here.",
        "The movies are here and the particles can be re-extracted from them: **Import particle locations** then "
        "**Extract particles** keeps polishing and re-extraction possible.",
        "A RELION particles .star, a cryoSPARC .cs / .csg, or an .mrcs stack (without CTF values: imported as no "
        "CTF).",
        "Particles, box, pixel size and whether poses came with them; with poses, it is a `poses` input of 3D jobs "
        "(a refinement from it needs a reference map).",
        "RELION's fitted optics are applied as RELION does (`relion_optics` apply, the default), and a cryoSPARC "
        ".cs's (beam tilt, trefoil, tetrafoil, anisotropic magnification per exposure group) in the same way. "
        "`invert` auto "
        "decides the contrast from the CTF-restored average (white protein steps down at the particle's outer edge; 44 "
        "of 44 decisions right on 11 public sets, stored and negated); when the edge is not clear the import stops and "
        "asks for `invert` yes / no (simulated: an empty thin-walled capsid whose lowest frequencies are missing)."),
    "SimulateParticles": W(
        "A data set whose answer is known is wanted: to check that a refinement, classification or another program "
        "recovers the true orientations, or to see how a setting behaves at a given SNR.",
        "Real particles are at hand and the question is about them: a simulated set has no conformational spread, "
        "beam-induced motion or real ice.",
        "A map (a refinement, an imported map, or a **Map from model** job for an atomic model); its symmetry is not used.",
        "The ImportParticles job it makes (`import_job`; its Extract job is `particles_job`) holds the particles with "
        "their true poses; truth.csv lists every particle's pose, shift, defocus and scale.",
        "The set's SNR is measured inside the particle circle (`particle_a`; from the map's extent at 0), so the same `snr` "
        "is a weaker signal per pixel in a larger box. With `bfactor` 0 the signal does not fall off with resolution."),
    "ParticleSets": W(
        "Particle sets should be joined, filtered by their values, sub-sampled (a test on a random 20k) or split "
        "(halves of a collection, by micrograph, by time).",
        "A filter by a junk value is expected to improve the map: removing particles near junk did not (guide-spa "
        "\"Extract binned for 2D\"); test it, do not assume it.",
        "One or more particle jobs with the same box and pixel size.",
        "Counts per rule and per subset on its page; the subsets are particle inputs (job:k).",
        # ParticleSets: near_duplicates warning when joined inputs overlap
        "`remove_duplicates` (on by default) removes particles picked twice, also across the joined inputs "
        "(`duplicates_removed`); with it off, overlapping picks are warned about (`near_duplicates`): duplicates in "
        "different half sets inflate the FSC."),
    # ---------------------------------------------------------------------------------------------------------- 2D
    "Class2D": W(
        "After extraction, to see the views and separate good particles from junk; repeated on the kept particles "
        "until no junk class is left.",
        "Only sharper averages of an existing classification are needed (**Class averages from 2D alignments**). "
        "Another round with other settings does not rescue poor picks: pick again.",
        "An extraction (binned, preset **64 px for 2D cleanup**), a selection, or subtomogram particles.",
        "The class table (particles, res_a per class, each class's predicted quality 0-1 with its reason), "
        "`inverted`, `mask_a` and the gallery, which can be sorted by that quality or by the measured class facts "
        "(signal, neighbouring picks, straight edge); then a **Select classes** with "
        "the user's choice.",
        # guide-spa "2D classification until clean": 57 s for 8,731 beta-gal particles
        # predicted quality (median 2 edits from the sorted gallery's
        # best cut vs 4 from the automatic Select, 66 runs we labelled)
        "The choice of classes is the user's: show the gallery and a proposed list labelled as yours. The predicted "
        "quality ranks classes, it does not choose them: a real view the user does not want scores high. On "
        "negative stain the automatic Select does not work. Particles picked along a membrane already share their "
        "angle and their centre: `align` rotation (no shifts) or shift_membrane (angle fixed to the membrane normal) "
        "keeps the classes on that geometry; the choice is the user's."),
    "Select": W(
        "Keep the particles of the classes the user chose in a 2D or 3D classification.",
        "No one has chosen the classes: mode auto only proposes (it is not trusted to pick good classes), and it "
        "does not work on negative stain. `auto_rule` evidence lists the terms behind each class's proposal.",
        "A 2D or 3D classification (it may still be queued; the Select waits).",
        "Kept and rejected counts, `particle_size_a` (a warning when the particles are larger than the 2D mask); "
        "the rejected set is written too, for a rescue classification.",
        "If the user delegates the choice, every report says the selection was the agent's."),
    "MapScore": W(
        "A first map exists and junk remains inside good-looking 2D classes, or two particle sets should be "
        "compared by how many particles the map supports.",
        "To separate conformations (use **3D classification**), or expecting a better map from the removal: on "
        "2D-cleaned particles the removed ones are mostly weak particles.",
        "Particles (an extraction, a selection or a 2D classification) and a 3D map of the same particle.",
        "The histogram of particles against controls and the threshold (default: 5 % of controls pass); keep makes "
        "a Select.",
        # guide-spa "Score particles against a map": INX-6 15k removed 4.25 A vs random 15k 3.97 A; README
        "On INX-6 (EMPIAR-10291) the removed 15k refined to 4.25 Å against 3.97 Å for a random 15k, but a kept subset did not beat "
        "all particles: look at the removed ones before deciding. The threshold is the user's."),
    "ClassAverages": W(
        "Sharper class averages from other images of the same picks (unbinned, CTF-refined, polished) for a figure "
        "or for template picking; or 2D classes from 3D poses.",
        "A new classification is wanted (other classes, other particles): run **2D classification**.",
        "A 2D classification (or a Select of it) or particles with 3D poses; optionally other images of the same "
        "picks.",
        "The class gallery; it is a `templates` input of Pick.",
        "From 3D poses the classes are view bins; `sym` is the user's."),
    # ---------------------------------------------------------------------------------------------------------- 3D
    "InitialModel": W(
        "The first 3D map from scratch: after a 2D selection, or straight from extracted particles.",
        "A reliable map of this particle exists (start the refinement from it, low-passed), or the 2D classes "
        "still show junk (clean or pick again first).",
        "A Select (or a Class2D with its classes) or any particles. " + SYM_USER,
        "`resolution_a` (with several models: `class_table` - share, resolution, `cfar` per model - and "
        "`best_resolution_a`), the map views and warnings; then "
        "**3D refinement** with this job as poses.",
        # guide-spa "Ab initio 3D": particle start correct in 9 of 14 panel runs + 17 of 17; Several models 70 vs 54 %
        "The hand is arbitrary (checked later by **Fit model into map**). A resolution at Nyquist of the binned "
        "pixel says only that the box limits it. `start` classes is safer at very low signal-to-noise."),
    "AmyloidInitialModel": W(
        "Amyloid filaments (rise ~4.75 Å, twist ~-1°): neither C1 ab initio nor a lattice start can work.",
        "Other filaments with a clear helical lattice (the C1 route, then **Helical symmetry**), or a mixture "
        "of polymorphs in one selection.",
        "A 2D classification of long-box segments (the workflows Amyloid movies to 2D classes and Amyloid 2D "
        "classes to a helical map run the chain); `hand` and `protofilaments` (stated); `rise_a`, `crossover_a` (or "
        "the search range) and the `particles` of the refinement with `then_refine`.",
        "Each class beside the model's crossover image and the score; then helical **3D refinement** from it "
        "(queued by `then_refine`).",
        EXPERIMENTAL + " Polymorphs side by side blur the cross-section. A box shorter than about 1.5 crossovers or "
        "a filament width stated too large (too few segments) leave the score flat: the job then says that the "
        "classes do not show the filament turning, with both scores, and still queues the refinement."),
    "Refine3D": W(
        "Particles with a start (ab initio, an earlier refinement, a reference map) should be refined to the "
        "gold-standard map.",
        "Poses are known and should not change (**Reconstruct from poses**), or only one region matters (**Local "
        "refinement**). Do not repeat refinements on poor classes: fix the particles first.",
        "Particles and `poses` (and / or a `reference`); each half starts from its own half map when the poses made "
        "them. " + SYM_USER,
        "`resolution_a`, `resolution_interp_a`, `fsc_set`, `orientation_change_over_10deg`, `scf`, "
        "`directional_fsc` (cFAR), `validation` and every warning; then **CTF refinement (per-particle defocus)**.",
        # guide-spa "Which preset": pad 1 vs 2 cost HCN1 0.004-0.013 on the model; 3D resolution
        # measurement: one phase-randomisation draw moved the crossing 0.05-0.09 A; now 4 draws are averaged
        "A difference of a few hundredths of an Å is unconfirmed until the map-model FSC or a second seed agrees (the "
        "corrected FSC averages 4 phase-randomisation draws; with one, the crossing moved 0.05-0.09 Å with the seed). "
        "Fix `pad` when comparing runs (pad 0 falls to 1 on a busy GPU). "
        "Low cFAR is preferred orientation: more particles of the same views do not fix it. "
        "`ref_denmod` modifies each half from its own data; the other half enters only through per-shell FSC curves. "
        # record refine3d-micelle-mask-route (EMPIAR-10309, band-1 map-model 5.14-4.11 A vs 6GDG): defaults 0.237 /
        # 0.251 / 0.276; membrane off + a fixed mask from the first map (15 A, 0.34 x max, 3 A + 8 A) 0.325 / 0.309;
        # RELION 5 with a mask 0.326 / 0.325 / 0.315; the same mask with membrane auto 0.224. HCN1 with such a mask:
        # auto 0.696, off 0.662 - so not a default
        "A small protein in a micelle or nanodisc can lose map quality to the micelle weighting that `membrane` auto "
        "turns on: refine once, make a mask of that map with **Create mask** (15 Å low-pass, threshold about 0.34 times the "
        "low-passed map's maximum, 3 Å extension, 8 Å soft edge), refine again from the same start with `membrane` "
        "off and that `mask`, and compare the two maps against an independent reference; on other membrane proteins "
        "the weighting helps."),
    "HeteroRefine": W(
        # record hetero-folds: 50,000 simulated particles, true starting maps at 30 A, no poses - 50S / TRPV1
        # 50/50, 80/20, 95/5 ARI 0.988 / 0.990 / 0.969; 50S / spike / TRPV1 60/30/10 0.975 (worst class F1 0.943);
        # the same 60/30/10 set started at consensus poses 0.679 (amendment 1). Decoy presets (jobpresets record, no
        # poses, one run each, 218 px): HCN1 map's class 21.8k of 39.4k at 6.28 A; then refined, map-model 4.5 - 3.6 A
        # rigid 0.359 / membrane 0.687 (CB1 0.569 / 0.621)
        "Particles hold different structures - different folds or complexes, or contaminants - and K different "
        "starting maps exist (an **InitialModel** with K classes, or maps of the user's own); junk with one map: preset "
        "**Clean with decoys (junk removal)**.",
        # same record: two states of one fold at 90/10 0.973 / 0.952 / 0.821 / 0.578, 97/3 0.921 / 0.066, 95/5 0.319
        # (Class3D's case)
        # (simulated minority states read ARI 0.07 - 0.97 here)
        "The structures share one fold and differ in a domain or a state (**3D classification** sorts those at the "
        "consensus poses), or the particles are one state "
        "(more classes split noise).",
        "Particles (an extraction, a selection of 2D classes or a 3D job's particles) and K different maps, one per "
        "class (decoys added by the preset); one map given K times is refused - make an **InitialModel** with K "
        "classes first. Input poses are not used (helical classes excepted): every particle searches all "
        "orientations and shifts against every map (`global_search`), then each class's poses are refined. " + SYM_USER,
        "The class table (particles, share, resolution, the *Half sets* column per class); then a Select of the "
        "user's classes and **3D refinement**.",
        # record hetero-folds: InitialModel K maps on the same sets - 95/5 50S / TRPV1, all 3 seeds: two 50S maps
        # (aligned FSC 0.99 with 50S 20 - 8 A, 0.97 with each other); HeteroRefine from them ARI 0.93 / 0.00 / 0.94
        "An InitialModel can return two maps of one structure: the classes may then split that structure and lose "
        "the other - both jobs warn when two starting maps look alike; then run InitialModel with one more class "
        "and give the K most different maps. Each class has its own half-set label; the job's label is its "
        "weakest class's. Which class is good is the user's choice. A region within one fold is classified by "
        "**3D classification** with a focus mask, not here."),
    "Class3D": W(
        "A consensus map is blurred by states: sort particles at fixed poses (preset **See the diversity (K 5, "
        "8 Å)**), or focus on one region with a mask.",
        # a simulated 10 % state read r 0.24 (record heterogeneity); consensus poses of different folds: median error
        # 123 - 131 deg on simulated mixtures (record hetero-folds)
        "The halves do not reproduce the classes (`reproducibility` like the null): the split may be noise; a weak "
        "real state reads weak (above the job's random splits) rather than reproduced. A smaller class "
        "is not a better class by itself. Particles of different folds or complexes: their consensus poses misplace "
        "the smaller structures - "
        "**Multi-model refinement** from K maps sorts those.",
        "Particles with consensus poses from a refinement; a Create mask job for focused work.",
        "`reproducibility` (from `check_halves`), the class table and maps; then a Select and a refinement of the "
        "chosen class from another reference or without poses before reporting its resolution.",
        "Equal sizes and confident posteriors do not show a real split: the halves' `reproducibility` is the "
        "evidence, and a low value is not proof of noise. With `relax_sym` the half-set check is not run (classes can "
        "sit in different symmetry frames): the job says reproducibility is not assessed. A "
        "difference confined to one region may not separate over the whole particle: classify that region with a "
        "focus mask. Class FSCs are selection-biased (`validation` unknown)."),
    "LocalRefine": W(
        "After a consensus refinement, one region (a flexible domain) should be refined on its own with a focus "
        "mask.",
        "The whole particle is rigid and well resolved: a global refinement does it. It needs a mask of the region.",
        "Particles with poses from a refinement and a focus `mask` (Create mask), `fulcrum` at the region's centre.",
        "The region's resolution in its mask and the map; combine regions with **Map tools** (composite).",
        "Preset **High resolution** adds pose marginalisation, a contrast scale per particle and density-modified "
        "references in the focus mask. Compare regions in the same mask."),
    "Reconstruct": W(
        "Poses exist and must not change: checking template-matching or imported poses, a class at the consensus "
        "poses, another symmetry / box / resolution limit.",
        "The poses should improve (**3D refinement**).",
        "Particles with 3D poses (a refinement, a class, ab initio, TemplateMatch extractions, imported poses), or a "
        "selection of 2D classes of such particles: the poses upstream are matched to the selected particles.",
        "`resolution_a`, the FSC set and `validation`; `compare` gives an FSC against another map on this grid.",
        "Changing `sym` here imposes the user's group on existing poses; it does not test whether that group is "
        "right."),
    "SubParticles": W(
        "A part of a symmetric particle (a vertex, a capsomer, a bound protein) breaks the symmetry or differs in "
        "height: cut each copy out as a particle of its own.",
        "The particle is not symmetric or the part follows the symmetry: a focused **Local refinement** or "
        "**Particle subtraction** suffices.",
        "A symmetric refinement of the whole particle and the part's centre (`vectors`, picked on the map).",
        "Sub-particle counts and the small-box reconstruction; then **3D classification** in C1 or refinement of "
        "the sub-particles.",
        "The point group (`group`) is the refinement's, stated by the user."),
    "ParticleCurve": W(
        "Before deciding to collect more data: B-factor of the data and whether more particles still help.",
        "The refinement has not converged, or the map is at Nyquist of its pixel (the curve then measures the box).",
        "A refinement (or any job with 3D poses), best with its half sets.",
        "The 1/d² against ln N line, its straightness and the predicted N for a target; a flattening curve points to "
        "flexibility, junk or states, not to too few particles.",
        # guide-spa "Particles vs resolution": fixed poses optimistic at small counts
        "Fixed poses are optimistic at small counts: an extrapolation is an estimate."),
    "BestMicrographs": W(
        "A large data set after the first good refinement: which micrographs gave the good particles, which "
        "collection conditions go with them, which micrographs give nothing.",
        "A small data set, or particles that did not come from movies processed here.",
        "A refinement (or one class, or a Select of one) whose particles came from this project's micrographs.",
        "The concentration curve and key numbers (micrographs holding 50 / 80 / 90 % of good particles); *Make "
        "micrograph set* for the best n.",
        "The purge is a dry run; deleting micrographs is the user's decision."),
    "RebalanceViews": W(
        "Experimental: a strongly preferred view whose other views are present but sparse, as a test against the "
        "full set.",
        "Expecting a better map: on a simulated preferred-view set the full set's map stayed closer to the truth "
        "than the rebalanced one. A missing view cannot be filled by thinning.",
        "Particles with 3D poses; `sym` as the user stated it.",
        "A Select of the kept particles; compare with **Reconstruct from poses** of the full set and of a random "
        "subset of the same size.",
        # guide-spa "Balance viewing directions": simulated set of 6,000 particles at fixed poses, cc 0.958 vs 0.938
        "A higher cFAR after rebalancing is no evidence of a better map (simulated set of 6,000 particles at fixed "
        "poses, guide-spa: correlation to the truth 0.958 for all against 0.938 rebalanced)."),
    "Sieve": W(
        "A refinement has converged: fewer particles may give the same or a better map.",
        "The refinement has not converged, or no independent check (an atomic model) is available to judge the "
        "result and the decision rests on the half-map FSC alone.",
        "A finished refinement with half sets (or CTF-refined / polished particles of one).",
        "The rounds' FSC in one fixed mask, `kept_share`, cFAR per round; then **3D refinement** of the kept "
        "particles, judged against a model.",
        # guide-spa "Particle sieve": beta-gal 30k all 2.78 A, kept 18.4k 2.75 A, random 18.4k 2.84 A
        "If cFAR falls, run again with `keep_views`. Each half set is sieved with its own images only, but the kept "
        "round is chosen by the same half-map FSC that reports it: judge the final map by map-model FSC."),
    # -------------------------------------------------------------------------------------- particle corrections
    "CtfRefine": W(
        # MAVS EMPIAR-10031: a CtfRefine of a 4.38 A refinement, then 4.14 A (the 4 A suggestion rule dropped)
        "After a refinement at any resolution: per-particle defocus, the optics (beam tilt, magnification) and a "
        "B-factor and scale per micrograph. The optics and the per-micrograph terms are applied only when a held-out "
        "test supports them; each particle's defocus is pulled toward its "
        "micrograph's fitted plane as far as it is poorly measured, and the plane is applied as fitted. The "
        "high-resolution route: the **Fit every measured term** preset, then **3D refinement** with **High "
        "resolution**.",
        "Negative stain, micrographs without a CTF (`ctf` none: it refuses), or a second round moved defocus by a few "
        "Å only (converged).",
        "A finished refinement with half sets (or one class).",
        # ctflandscape.verdict: r < 0.05 "noise", 0.05-0.2 "weakly measured";
        # synthetic sets without per-particle spread |r| < 0.08, a real 120 A spread r > 0.3
        "`delta_abs_median_a`, `optics_fit_gain_pct`, `optics_corrected`, the *Defocus landscapes* split-band r (the "
        "verdict calls r < 0.05 noise; simulated sets without per-particle defocus read |r| below 0.1, so below ~0.1 "
        "only the micrograph planes count); then **3D refinement** on its particles.",
        # beta-gal EMPIAR-10204, 5,131 particles in a 340 A box: Refine3D 2.952 A, after CtfRefine 2.848 A
        # (records/benchmarks/untraced-044.md); INX-6 with a good patch CTF 3.61 -> 3.65 A (no gain; guide-spa, no
        # record)
        "It does not always help: a data set whose patch CTF is already good may gain little from the first round. "
        "Keep it only when the next refinement improves in the same mask."),
    "Polish": W(
        # guide-spa (Particle polishing): EMPIAR-10204 3.0 A +0.027 map-model FSC on shells the fit did not use;
        # records/benchmarks/polish-coarse-maps.md: no gain at 6.8 - 8.9 A, 4 - 4.5 A gains scored in the fitted band
        "Late, after refinement and CTF refinement, with the movies on disk (EMPIAR-10204 at 3.0 Å: +0.027 map-model FSC "
        "on shells the track fit did not use).",
        "A refinement coarser than about 4.5 Å: polishing gave no map-model FSC gain on 6.8 - 8.9 Å maps, and the gains at "
        "4 - 4.5 Å are not established (scored in the band the tracks were fitted on: records/benchmarks/polish-coarse-maps.md). "
        "Polish does not refuse such maps by default (`min_resolution_a` 0); compare the next refinement in the same "
        "mask. Also micrographs imported without movies.",
        "A finished refinement of whole particles whose movies were processed here (best at 4.5 Å or finer; a coarser "
        "one gets a warning).",
        "`track_rms_a_median`, `snr_gain_by_res_a`; then **3D refinement** on the polished particles.",
        # beta-gal EMPIAR-10204 at a 340 A box: after CtfRefine 2.848 A, after Polish 2.829 A (interpolated crossings;
        # records/benchmarks/untraced-044.md)
        "Compare by the interpolated FSC or a mean FSC band, not the shell-quantised number."),
    "RefineChain": W(
        "Last, in place of queueing CTF refinement, polishing and refinement by hand, with movies behind the "
        "particles.",
        "No movies (polishing is refused), or no atomic model to judge rounds by and more than one round planned.",
        "A finished high-resolution refinement.",
        "The rounds and their mean FSC in the starting mask; each stage is an ordinary job.",
        "The half-map FSC can rise from round to round while the map moves away from an atomic model: judge the "
        "rounds by the map-model FSC."),
    "AttributeGains": W(
        "After CTF refinement, polishing and refinement: which step improved the map, and whether one only added "
        "noise.",
        "No correction chain exists behind the refinement.",
        "The last refinement of the chain, with half sets; optionally a model.",
        "One row per step with its gain and noise, and one sentence; drop a step whose gain is within its noise.",
        "Gains are at fixed poses in one mask; they add to the refinements' own gain only within the noise."),
    # --------------------------------------------------------------------------------------------------- variability
    "Modes3D": W(
        "After a consensus refinement, to see continuous flexibility at fixed poses.",
        "The poses are poor or the particles still hold junk (the modes then describe that), discrete states are "
        "expected and **3D classification** answers the question.",
        "Particles and a consensus refinement (optionally a mask).",
        "Each mode's half-set |cc| (below 0.5: noise) and the volume explorer; then **Variability maps & clusters**.",
        "Only reproducible modes mean anything; a mode can follow defocus or views (the artefact check on the page)."),
    "ModeMaps": W(
        "Maps along a reproducible mode (series, bins) or clusters as 3D classes.",
        "The mode does not reproduce between the half sets.",
        "A Modes3D job.",
        "The movie / bin maps; clusters can be selected (the user's choice) and refined.",
        "Class FSCs of clusters are selection-dependent (`validation` unknown)."),
    "StatePathway": W(
        "A Modes3D job whose first mode reproduces: populations, barriers and the order of states along it.",
        "No mode reproduces (|cc| below 0.5), or the free energies would be reported without the equilibrium-quench "
        "assumption stated.",
        "A Modes3D job; optionally an atomic model and a 3D classification.",
        "State populations with errors, barriers, the route (states joined by their distances in the latent space, or "
        "`route_order`) with G read along it; the direction only from `anchor_state` / `anchor_chain`.",
        EXPERIMENTAL + " Populations, free energies and barriers are not yet calibrated (on two or three coordinates the "
        "noise is deconvolved axis by axis; no false-state rate or error-bar coverage is measured): read them as leads "
        "and check states with Class3D at fixed poses. Free energies assume the particles were in equilibrium before "
        "plunging; the job does not test it."),
    "ModelMorph": W(
        "An atomic model should be read along a reproducible motion (a path, series or bins).",
        "The motion does not reproduce, or no model fits the consensus map.",
        "A Variability maps & clusters job (or Modes3D) and a model placed in the consensus map (**Fit model into "
        "map** / **Refine model in map**).",
        "Per-frame CC_mask, displacement per residue, rigid bodies and hinges; morph.cxc for ChimeraX.",
        # 40,000 simulated particles of a 6CVM chain A hinge (domain 5 turned 0-15 deg), Modes3D at 8 A: the series
        # along mode 1 spanned 6.2 of 12.3 deg, the path through five bins of the true angle 7.1 of 12 deg
        # (records/data/modelmorph-path-044.json)
        "A series along a mode can underestimate the span of a motion (its frames cross-fade between the states; "
        "6.2 of 12.3 degrees on a simulated hinge; a path through bins read 7.1 of 12 degrees)."),
    "MultiBody": W(
        "Experimental: a consensus map with one sharp and one blurred domain that moves as a rigid body.",
        "The motion is not rigid-body, or one focused **Local refinement** of the blurred part answers the question.",
        "Particles, a consensus refinement and a Create mask job per body (two or more).",
        "Per-body resolution and the motion maps; compare each body with the consensus in the same mask.",
        # uimeta.EXPERIMENTAL_WHY multibody: EMPIAR-10180 most mobile body below the consensus at 8-20 A
        "On EMPIAR-10180 the most mobile body stayed below the consensus map between 8 and 20 Å."),
    # ------------------------------------------------------------------------------------------------------- maps
    "ImportMap": W(
        "A map from a file or the EMDB should be used as a reference, template, mask source or comparison.",
        "The map was made in this project (every map job is already an input).",
        "A file or an EMDB / PDB entry; half maps and mask when they exist.",
        "Box, pixel size and resolution in the summary; it is a map input everywhere.",
        "Set `flip_hand` / `invert` only when known; a deposited map may be masked (compare masked with masked)."),
    "MaskCreate": W(
        "A custom mask for focused classification, local refinement, subtraction or sharpening.",
        "To raise a reported resolution: a tighter mask raises the masked FSC without a better map. Refinements "
        "already make their own automatic mask.",
        "A job with a map (refinement, class, sharpened, density-modified or imported).",
        "The mask over the map on its page; give the same mask to every run that is compared.",
        "Warnings that the tight-mask FSC is far finer than the corrected one mean the mask correlates the halves."),
    "Sharpen": W(
        "Another mask, a fixed B-factor, a local-resolution window or a detector MTF than the refinement used; or a "
        "locally sharpened map to look at (`local` model_free, or model with `local_model`) when the Guinier plot is "
        "curved (a flexible domain beside an ordered core).",
        "The refinement already sharpened its map (`sharpen`, `local_res` on by default): a second sharpening adds "
        "nothing.",
        "Two half maps (a refinement, a class, or an imported map with halves).",
        "`resolution_a`, the B-factor, the local-resolution map and its warnings.",
        # Sharpening: B agrees with relion_postprocess within ~10 A^2
        "The global B agrees with relion_postprocess within ~10 Å². `local` writes sharpened_local.mrc beside the "
        "global map, for interpretation only; `local` model leans the map towards that model, so it never validates "
        "it."),
    "DensityModify": W(
        "After refinement, for model building: a map often a few tenths of an Å better by map-model FSC.",
        "To report a better half-map resolution: the modified halves' own FSC is optimistic. More than one cycle "
        "(worse).",
        "Two half maps (a refinement, a class, a Sharpen job or an imported map with halves).",
        "`resolution_a` (cross-validated), `resolution_input_a`, `fsc_gap_modified_vs_cv`; judge by map-model FSC "
        "with **Map vs model validation**.",
        # guide-shared "Density modification": beta-gal 6CVM FSC 0.5 3.03 -> 2.83 A; halves' own FSC 2.53 A
        "On beta-gal (EMPIAR-10204) the modified halves read 2.53 Å against the cross-validated 2.83 Å."),
    "HelicalSymmetry": W(
        "Only when the user asks for candidate helical symmetries: of filament segments (layer lines of their power "
        "spectra, a scan of the 2D class averages), of a C1 filament map (layer lines, cylindrical autocorrelation), "
        "or of both.",
        "The user already stated the helical symmetry, or the particles are not filaments. A map search when the map's "
        "resolution is coarser than the rise (a rise finer than the map cannot be found).",
        "Filament segments (a 2D classification, a Select or the extraction) and / or a map of the filament (or an "
        ".mrc file); optionally an earlier Helical symmetry job whose candidates join the map search.",
        "The merged candidate list on its page (layer lines, scan, map families): the user chooses one before "
        "*Use in refinement*; a helical refinement takes it through its helix input.",
        EXPERIMENTAL + " Candidates are proposals; projections do not show the hand, and the sign of a map's twist "
        "follows the map's hand. The point group about the axis is the user's (`point_group`, C1 unless stated): "
        "it is not searched. Covers HelicalIndex, HelicalScan and HelicalSearch (hidden; their jobs still "
        "load)."),
    "HelicalIndex": W(
        "Only when the user asks for candidate helical symmetries from layer lines of filament segments or a map.",
        "The user already stated the helical symmetry, or the particles are not filaments.",
        "Filament segments (a 2D classification, a Select or the extraction) and / or a map of the filament.",
        "The candidate list on its page: the user chooses one; a helical refinement takes it.",
        EXPERIMENTAL + " Candidates are proposals; a power spectrum does not show the hand. The point group about the "
        "axis is the user's (`point_group`, C1 unless stated): it is not searched. Hidden from the New job "
        "list: merged into **Helical symmetry** (its existing jobs load and feed the helix input)."),
    "HelicalScan": W(
        "Only when the user asks to scan helical symmetries against the filament's 2D class averages over a range "
        "they give.",
        "The user already stated the symmetry, or there are few side-view classes.",
        "A 2D classification of filament segments (or a Select) with several side-view classes.",
        "The ranked candidates with errors and ambiguities; the user chooses.",
        EXPERIMENTAL + " Lattices of one pitch, the hand and multiples of a screw are listed, not decided. The point "
        "group about the axis is the user's (`point_group`, C1 unless stated): it is not searched. Hidden from "
        "the New job list: merged into **Helical symmetry** (its existing jobs load and feed the helix input)."),
    "HelicalSearch": W(
        "Only when the user asks for the helical symmetry of a C1 filament map (or to check a deposited map's).",
        "The user stated the symmetry, or the map's resolution is coarser than the rise (a rise finer than the map "
        "cannot be found).",
        "A map of the filament (C1 refinement, ab initio, a class, an EMDB map).",
        "The candidate families, score landscape and symmetrised maps; the user chooses before "
        "*Use in refinement*.",
        EXPERIMENTAL + " The sign of the twist follows the C1 map's hand. The point group about the axis is the "
        "user's (`point_group`, C1 unless stated): it is not searched. Hidden from the New job list: merged into "
        "**Helical symmetry** (its existing jobs load and feed the helix input)."),
    # local_scale / amplify / attenuate (held-out sets of the
    # localreg C6 test): amplified maps against global / local sharpening - the single-contour score of weak atoms
    # gained on 1 of 4 sets and lost on 2, no gain in per-residue CC / Q with the model; amplified alignment
    # references cost 0.005 - 0.036 whole-map band-1 map-model FSC on the development sets and never helped the weak
    # region (the inverse filter fails tests/test_refine_honesty.py); model refinement into an amplified half map:
    # weak-region fit to the other half within the start spread, free FSC 0.003 - 0.006 lower; FitModel docking of
    # weak-region chains: no gain. Amplifying a sharpened map put model-correlated content past the data's resolution
    # on one phase-randomised control.
    "VolumeTools": W(
        "One map operation: re-centre, crop / pad, flip the hand, resample, filter, symmetrise with the user's "
        "group, arithmetic, align, composite of focused refinements, fetch from EMDB; the local scale of a map, or "
        "a copy with weak regions amplified or attenuated, for viewing.",
        "To symmetrise with a group the user did not state, or to compare maps on different grids without "
        "resampling them first.",
        "A map job (or file); a reference for align / arithmetic; Local refinement jobs for composite.",
        "The new map (and the moved poses with `move_poses`).",
        "A hand flip of an ab initio map is decided by a model fit, not by eye. A local_scale, amplify or attenuate "
        "map is for viewing only: it adds no information and has no half maps; refine, sharpen, measure the FSC "
        "and validate on the input map, never on it."),
    "SymmetryHint": W(
        "A C1 map is at hand and the user wants evidence for the point group before refining with one.",
        "The symmetry is known from the sample (state it in the refinement), or the map was made with a symmetry "
        "imposed: that symmetry holds in it whether or not the particles have it.",
        "A map refined without symmetry (C1); a resolution of roughly 10 Å or better.",
        "The ranked table (symmetry_candidates.csv, symmetry.png) and the suggested group. The user decides and types "
        "it into `sym`; no job reads the suggestion.",
        "Subgroups of a symmetry hold too (C4 and C2 of a C8 map): the suggestion is the largest group that holds. A "
        "helix matches itself at every turn with a shift along its axis and is reported as helical, with no point "
        "group. " + SYM_USER),
    "Projections": W(
        "Templates for picking, views of a map or of one region (mask inside / outside), or projections with their "
        "angles for other programs.",
        "Class averages of real particles are wanted (**Class averages from 2D alignments**).",
        "A map; a mask for inside / outside.",
        "The gallery and projections.mrcs / .star.",
        "Templates for picking must be made without `ctf`."),
    # ------------------------------------------------------------------------------------------------ atomic models
    "FitModel": W(
        "A published or predicted model should be placed in a new map, or the map's hand checked.",
        "The model is already in the map's frame (go to **Refine model in map** or **Map vs model validation**).",
        "A map and a model (PDB id or file).",
        "`cc`, `cc_other_hand`, `hand_flipped`, `confidence`, the placements table; then **Refine model in map**.",
        # records/data/model-benchmark-044.json (fit): whole model right in 35 of 38 runs, hand 38 of 38; probe
        # copies 75 of 98; 2 probe jobs (both on 9RHE: chain A 56 A off, an extra copy of chain C) placed a wrong copy
        # with no warning
        EXPERIMENTAL + " On 19 EMDB entries at 2.0 - 4.5 Å (both hands each), whole models were placed right in 35 "
        "of 38 runs, and 2 jobs placing single chains put a wrong copy without a warning: look at the fit, not only "
        "the confidence."),
    "ModelFromSequence": W(
        "A starting model of a complex at 3-6 Å from its sequences, where predicted domains are good but their "
        "arrangement is unknown.",
        "A model of the complex exists (**Fit model into map**), or the map is coarser than ~6 Å.",
        "A map and the sequences (the sample's components or a FASTA text).",
        "Placed domains, unplaced fragments to inspect, then the model report.",
        EXPERIMENTAL + " Structure searches are network calls made only on request."),
    "Structor": W(
        "A first atomic model of a map at about 4 Å or better where no predicted or deposited structure fits, a "
        "traced model to compare with a docked one, or a docked or built model to complete (the `start` input: Model "
        "from sequence, Fit model into map or a model saved from the editor; Structor keeps it where the map supports "
        "it and adds what it lacks).",
        "A model of the complex exists (**Fit model into map**), predicted domains place well (**Model from sequence**), "
        "or the map is coarser than ~4.5 Å (chains break up).",
        "A map (with half maps for the side chains) and, to name residues, the sample's protein sequences.",
        "The C-alpha trace, the built and the refined model as separate files, the per-residue evidence "
        "(detector score, residue-type probability, threaded or guessed) and the model report.",
        EXPERIMENTAL + " Sequence-free residue names are the network's guesses; threaded registers can be wrong where "
        "the density is weak. Check the model residue by residue (Q, the density, the sequence) before using it. "
        "`finalize` (off by default) completes every residue and names it by its atoms; with no sequence the types it "
        "calls from the map are not reliable (see RefineModel)."),
    "RefineModel": W(
        "A model approximately in the map (fitted, predicted, rough) should be refined against it, as a first pass "
        "before Phenix or in its place where the guide's comparison allows.",
        "The model is far from the density (fit it first, or use `morph`), or the claim needs Phenix-level "
        "validation without running phenix.molprobity / map_model_cc.",
        "A map and a model in its frame (a Fit model into map job, a PDB id or a file).",
        "The report: `q_mean`, `cc_mask`, `cc_box`, `cc_peaks`, map-model FSC, geometry; `improvement` against its "
        "input.",
        "Atoms move ~1-2 Å; judge by phenix.molprobity / map_model_cc (its own clash and Rama counts are "
        "uncalibrated). Use `use_half` for a work / free test. `prior` (a prediction's PAE / pLDDT as restraints, "
        "off by default): 14 EMDB maps not used in development, at 4.0 - 7.9 Å from AlphaFold DB starts, C-alpha RMSD to the deposited "
        "model median -0.03 Å (95 % interval -0.22 to +0.06), map-model FSC worse by more than a shell on 4 maps at "
        "4.0 - 4.8 Å; a second draw of 14 maps at 5.5 - 8.0 Å, fixed before the runs: RMSD median -0.51 Å (95 % interval -2.28 to "
        "-0.002) but FSC worse by more than a shell on 6 of 14, so off at every resolution - compare FSC / CC_mask "
        "with a run without it (guide-shared \"Atomic models: refine in a map\"). "
        # ncs / symmetry: 9 amyloid maps and a D2 enzyme at 1.9 - 4.0 A from perturbed deposited starts, 24 paired runs:
        # ncs auto copies 0.2 A closer, free-half FSC +0.0065 (12 of 16 runs better); symmetry (stated rise, twist, group)
        # copies identical, C-alpha rms to the deposited model 1.66 to 0.44 A on one fibril, but CC_mask -0.10 on one where
        # the stated screw does not reproduce the far copies. symmetry_fit, same 18 starts: against symmetry with the stated
        # values C-alpha rms -0.025 A, CC_mask +0.005 (12 of 18 higher), against no restraints CC_mask +0.015 (14 of 18);
        # where the stated values did not fit, 6SSX CC_mask 0.71 to 0.79 and 5OQV C-alpha rms 2.6 to 0.7 A; refused for 4
        # of 6 starts perturbed by 3 A rms (docs/model-refine-ncs.md)
        "`ncs` / `symmetry` (off by default; copies of a chain, fibril layers, symmetric subunits): on amyloid and symmetric "
        "enzyme maps `ncs` brought the copies a little closer and the free-half FSC a little higher; `symmetry` (state "
        "rise, twist and group from the map's own refinement) makes the copies identical but can lower CC_mask where the "
        "stated screw does not reproduce the far copies - read the summary's `ncs` notes (docs/model-refine-ncs.md). "
        "`symmetry_fit` (off; fits rise, twist and axis from the model's own copies before refining, the stated values are "
        "the start) helps where the stated values do not fit the copies; it is refused when the copies follow no one "
        "symmetry. "
        "`finalize` (off by default; use it when a sequence is given or a complete, consistently named model is needed: "
        "every residue is named by the atoms it has and every side chain is built; without a sequence the residue types "
        "called from the map are not reliable on real maps, so only the consistency is gained; hydrogens are dropped). "
        # finalize, poly-Ala start of a deposited model: case A (3.2 A, chain A):
        # sequence given 100 % of names right, none given 8 % of 957 map calls (margins < 1 nat for 90 %); case B (4.1 A):
        # 12 %; synthetic noise-free 3 A map 60 - 70 %
        "`global_fit` (off by default; a model of another state: domains moved by optimal transport onto the map, then "
        "the better of two refinements, about 3x the time): 10 public EMDB maps at 3.3 - 6.5 Å from the other "
        "state's deposited model, C-alpha RMSD median -0.05 Å (95 % interval -0.86 to +0.01), three maps 0.7 - 2.9 Å "
        "better, none worse by more than 0.03 Å, map-model FSC worse by more than a shell on 1 map."),
    "ModelValidate": W(
        "Compare a model with a map before deposition, or see what a round of refinement changed (`compare`).",
        "No model in the map's frame.",
        "A map job (half maps for work / free) and a model in its frame.",
        "Map-model FSC, CC_mask / CC_volume / CC_peaks, Q-scores, geometry; FSC_work / free only when refined against "
        "one half (`work_half`).",
        "Only an independent model (not built into this map) is a fair judge of the map."),
    "LigandReport": W(
        "Before using or depositing a ligand pose: does the map support the ligand, in this pose?",
        "The model has no ligand, or no half maps exist for the omit test.",
        "A model with ligands in the map's frame and the map job with half maps.",
        "Per-ligand verdict (supported, ambiguous, not supported) with reasons.",
        EXPERIMENTAL),
    "LigandRestraints": W(
        "A complex holds a compound the restraint library lacks and you have its SMILES (or a file): make the "
        "dictionary, read what the structure leaves open, check the model's ligand, then refine with it.",
        "The ligand is a standard residue or a library cofactor; or it is covalently bound and you need the link "
        "to the polymer restrained as a chemical bond type (the link is held by distance only).",
        "A SMILES (one per line, alone or after the code the model names the ligand by); a model with the ligand (a fit or a "
        "refinement) is optional, for atom names and the check.",
        "**Refine model in map** with this job as its Ligand restraints input; Exemplar offers the dictionaries.",
        "A SMILES alone is named LG1, LG2, ... (the job says so); give the code to name it as the model does. The charge is the one written in the SMILES: the job lists protonation states and tautomers, it never chooses "
        "one. The restraints come from a force-field conformer (MMFF94, UFF with a metal): a bound ligand's torsions can "
        "differ, so read the torsion differences of the check or switch torsion restraints off. Double bonds whose "
        "cis or trans the SMILES states, and secondary amides, are held by a dihedral (`cis_trans`); one the SMILES does "
        "not state is only kept planar. A list of more than 200 embeddings (compounds x conformers) runs as an ordinary "
        "CPU job. " + EXPERIMENTAL),
    "UnexplainedDensity": W(
        "After refining a model: density the model leaves out (a ligand, a subunit, an unbuilt loop) and whether "
        "both half maps hold it.",
        "No refined model in the map's frame.",
        "A model job (or a PDB id / file with a map job); half maps and a local-resolution map help.",
        "The blob list with volume, z, class and the half-map test.",
        EXPERIMENTAL + " Blobs at the mask's edge or in the solvent are flagged, not explained."),
    "Interfaces": W(
        "Which chains hold a complex together, and through which residues (no map needed).",
        "The model is a single chain without ligands.",
        "An atomic model (PDB / AlphaFold id, file, or a model job).",
        "Interface areas, ΔG, P-value, CSS and bonds per pair.",
        EXPERIMENTAL),
    "ModelMap": W(
        "A map from a model: a starting reference (low-passed to 20-30 Å), a template, a mask basis.",
        "Validation of a model against a map (**Map vs model validation** makes its own model map).",
        "An atomic model; optionally another map's or the particles' grid.",
        "The map with its origin in the header.",
        "A start from a known structure biases the result toward it: say so in the report."),
    # --------------------------------------------------------------------------------------------------- tomography
    "TomoImport": W(
        "The first job of a tomography project: SerialEM .mdoc files with tilt movies, tilt stacks, or a RELION 5 "
        "tilt_series.star; or tilt series aligned by AreTomo, IMOD or Warp (`alignments`, also onto an earlier "
        "import as `tilts`).",
        "Single-particle movies (**Import movies**).",
        "The .mdoc files (and movies), stacks with .rawtlt / .tlt, or a RELION star; pixel size, dose per tilt and "
        "defocus handedness from the user; alignment files named like the series.",
        "Series, tilts and the pixel size it found; then **Tilt motion correction & CTF** (an imported alignment: "
        "**Reconstruct tomograms**).",
        # tomo_external.py; scripts/tomo_external_eval.py:
        # EMPIAR-10164 TS_01 / TS_03 round trip through .aln / .xf, tomograms NCC 0.99997, FSC >= 0.9998 every shell,
        # through Warp .xml 1.00000; EMPIAR-10988 TS_026 deposited .xf vs IMOD's own tilt NCC(40 A) 0.72, vs the
        # deposited tomogram 0.67; AreTomo2 .aln vs AreTomo2's own volume 0.86; our TomoAlign vs deposited 0.51
        # hand: a TomoAlign bench of 13 annotated portal series: the defocus gradient (hand -1)
        # gave the wrong hand on 5 (two data sets, 4 + 1 series), right on 8; template + mirror check: see TomoPick
        EXPERIMENTAL + " An imported alignment must describe these tilt images in the same orientation (an IMOD or "
        "AreTomo run on transposed or flipped images does not fit them); a Warp tomogram is the z mirror of the one "
        "made here. `hand` (−1) depends on the data set, and a tilt stack stored mirrored needs +1: the defocus "
        "gradient cannot tell, so the tomograms come out mirrored. Template picking checks the hand (`hand_check`); "
        "when it warns, import again with the other `hand`."),
    "TomoMotionCtf": W(
        "Tilt movies were imported: motion correction, dose weighting and CTF per tilt.",
        "The import holds tilt images with their CTF (a RELION star): `use_movies` off, or go to alignment.",
        "An Import tilt series job.",
        "Per-tilt CTF and the tilt-axis check; then **Align tilt series**.",
        EXPERIMENTAL + " Mirrored images still align: the job warns when the axis is a mirror of the .mdoc's; check "
        "the hand with a template and its mirror."),
    "TomoAlign": W(
        "Find the tilt axis and per-tilt shifts (fiducials, else patches and progressive projection matching).",
        "The import already holds an alignment (a RELION AlignTiltSeries star).",
        "Tilt images (Tilt motion correction & CTF, or a RELION star).",
        "The residual (Å), the chosen engine and the alignment figure per series; a warning under 8 landmarks.",
        # held-out correlation at 20 A misleads (TS_01 / TS_03 held-out).
        # Without gold, auto also runs progressive (auto_progressive, settings v4): EMPIAR-10988 TS_027 617 ribosomes
        # bin 2 band FSC 60-20 A 0.501 with progressive against 0.202 without; EMPIAR-11983 split test 47 series
        # 28 higher / 3 lower, none lower beyond 2 SE (records/benchmarks/tilt-alignment-progressive-vs-imod.md).
        # The chain of record (964 particles on TS_027, 971 on TS_026, bin 2 at 6.74 A/px): TS_027 23.11 A for every
        # alignment, band FSC 0.493 (TomoAlign defaults: progressive) against IMOD's 0.551 (per-view magnification) /
        # 0.529 (rigid); TS_026 TomoAlign 21.57 A / 0.451 against IMOD's 25.88 A / 0.298 - 0.309
        # (records/data/tilt-alignment-progressive-vs-imod-044.json)
        EXPERIMENTAL + " Do not judge alignments by held-out correlation at 20 Å (projection matching drifts "
        "self-consistently). On a thick lamella the first alignment can stay short of IMOD's (EMPIAR-10988 TS_027 at "
        "bin 2: 23.11 Å for both, band FSC 60-20 Å 0.493 against 0.551): pick, then align again with `picks`."),
    "TomoReconstruct": W(
        "Tomograms for looking and picking from aligned tilt series.",
        "Particles for tilt-image refinement: they are cut from the tilt images (**Extract tilt stacks**).",
        "Align tilt series (or an imported alignment).",
        "The tomograms, `half_cc_20_60` from the half tomograms.",
        EXPERIMENTAL + " For template matching reconstruct with `ctf` none (the measured combination). `weighting` "
        "sirt_like (30 iterations) is the default: on 12 public series ribosome picking was as good or "
        "better than on ramp tomograms; compare `half_cc_20_60` only between tomograms of one weighting."),
    # mode pretrained (tomonet_multi): held-out in-cell ribosomes, generic class,
    # no references, IoU > 0.6, best threshold: F1 0.553 / 0.600 / 0.256 (TomoTwin's own workflow 0.581 on the first);
    # RuBisCO 0.155 (TomoTwin 0.053); untrained smaller proteins (FAS, ATP synthase, V-ATPase) <= 0.03; over-pick
    # recall of ribosomes at 5x the labels 0.97-0.98 (within the radius); CZII private test 0.732 vs 1st 0.789;
    # automatic threshold (validation threshold, generic over-pick floor), within one radius: ribosome class recall
    # 0.89 / 0.80 / 0.92 (F1 0.73 / 0.76 / 0.72), generic 0.87 / 0.78 / 0.91; fine-tuning did not help (0.51 vs 0.54)
    "TomoPick": W(
        "Particles in 3D: template matching, blobs, spheres (VLPs), filaments, a network learned from the user's "
        "picks, a pretrained network (`mode` pretrained: large abundant particles such as ribosomes, no picks "
        "needed), or RELION picks.",
        "No tomograms yet, or the particles are few and better picked by hand (**Pick by hand in tomograms**).",
        "Reconstruct tomograms; a reference map for template matching (its hand checked).",
        "Picks and scores per tomogram; then **Extract tilt stacks**.",
        EXPERIMENTAL + " A sphere range must bracket the spheres (spheres at a range limit are dropped). Template "
        "mode calls each tomogram's hand from the reference and its mirror (`hand_check`); the call needs a chiral "
        "reference and a hundred or more particles. `mode` pretrained is an option, not a default: it found "
        "ribosomes in cellular tomograms outside its training data (F1 at the best threshold, boxes overlapping with "
        "IoU above 0.6: 0.55-0.60 on two of three sets, 0.26 on the third), but few or none of smaller proteins or "
        "proteins it was not trained on, and its centres can be a quarter of the diameter off; use template matching "
        "or learned picking for those. Its automatic threshold over-picks on purpose (sort the picks by "
        "classification), and fine-tuning on a few dozen picks did not help in tests."),
    "TomoHandPick": W(
        "Pick a few tomograms by hand, place particles on membranes / filaments, or clean automatic 3D picks.",
        "An automatic pick already finds the particles.",
        "A Reconstruct tomograms job; optionally candidates of a pick.",
        "The picks after the user confirms; then **Extract tilt stacks**.",
        EXPERIMENTAL + " The clicks are the user's."),
    "TomoExtract": W(
        "Cut every particle from every tilt image as 2D stacks (Burt et al. 2024), at bin 6 / 2 / 1 as the refinement "
        "proceeds.",
        "Subtomograms cut from the tomograms as 3D volumes are wanted (**Crop subtomograms**).",
        "Picks (a pick job or a refinement) and their tilt series; `tilts` = a corrected series after tilt fits.",
        "Particle and image counts; then **Reconstruct subtomograms** or **Subtomogram refinement**.",
        EXPERIMENTAL + " The box must hold the CTF delocalisation at the tilts' defocus."),
    "TomoReconstructParticle": W(
        "A first reference from tilt-stack particles at their poses, or a refinement's poses at another binning.",
        "The poses should improve (**Subtomogram refinement**).",
        "Extract tilt stacks (or a Subtomogram refinement). " + SYM_USER,
        "Half maps and their FSC.",
        EXPERIMENTAL),
    "TomoRefine3D": W(
        "Refine every particle's 3D pose against a map from all its tilt images, with gold-standard halves.",
        "The particles have neither a first map nor poses and no global search is wanted (otherwise `global_iters` "
        "starts de novo from the picks).",
        "Extract tilt stacks and a reference (Reconstruct subtomograms, a refinement or `reference_map`). " + SYM_USER,
        "Resolution and FSC (compare with the same mask, box and frame); then re-extract finer and refine again.",
        EXPERIMENTAL + " A half set can drift as a whole on small sets: compare poses per half. Duplicates default "
        "to 0.15 × `diameter_a`, or half the picks' spacing on a sphere or surface when that is less; for lattice "
        "particles without such objects set `duplicate_distance_a` below the lattice spacing."),
        # (EMPIAR-10164 TS_01 + TS_03 sphere picks, 500 A de novo diameter: 75 A removed 5,704 of 7,981 particles,
        # bin 2 then 8.04 A; at 30 A 6.40 A - tomo_refine.tomo_duplicate_distance)
    "TomoCtfRefine": W(
        "After a subtomogram refinement: per-tilt defocus offset and scale from all particles in each tilt.",
        "The refinement is coarse (little high-resolution signal per tilt).",
        "A Subtomogram refinement.",
        "The corrected tilt series; then Extract tilt stacks with it and refine again.",
        EXPERIMENTAL + " `astigmatism` is off by default; turn it on only when a test on your data shows a gain. "
        "Dose B-factors per tilt (`dose_bfactor`) are refused: their fit would use the other half map."),
    "TomoPolish": W(
        "After a subtomogram refinement (and tilt CTF refinement): per-tilt shift corrections, per-particle motion (on by "
        "default) and an optional warp.",
        "The refinement is coarse.",
        "A Subtomogram refinement and optionally the CTF-refined `tilts`.",
        "The corrected tilt series; then Extract tilt stacks and refine again.",
        EXPERIMENTAL + " A warp is kept only where held-out particles improve."),
    "TomoClass3D": W(
        "Sort refined subtomograms into states or junk at their refined poses.",
        "The classes do not come back in both halves (`check_halves`): the split is noise.",
        "A Subtomogram refinement (or Reconstruct subtomograms) with poses. " + SYM_USER,
        "Class maps and the half-set check; then Subtomogram refinement of the user's chosen classes.",
        EXPERIMENTAL + " A classification always produces different-looking classes, even of one population."),
    "MembraneSegment": W(
        "Membranes in tomograms, to look at them or to find where membrane proteins sit.",
        "Tomograms with no membranes.",
        "Reconstruct tomograms, or a Denoise or Fill the missing wedge job of them.",
        "Label maps, meshes and areas per tomogram.",
        EXPERIMENTAL + " `thickness_a` must match the membrane (a bilayer with a protein layer is thicker)."),
    "TomoDewedge": W(
        "Fill the missing wedge and denoise tomograms for looking, picking and segmentation.",
        "As data for averaging: the filled wedge is a prediction, never data.",
        "Reconstruct tomograms with half tomograms.",
        "Held-out scores and the Dewedged view.",
        EXPERIMENTAL),
    "PlaceMolecules": W(
        "Show particle sets at their poses in their tomograms (or micrographs): context figures, a placement check.",
        "The particles have no poses yet (pick, extract and refine first).",
        "Particle sets with poses and the tomograms of their series.",
        "The scene and the placement check against random rotations; exports for ChimeraX / ArtiaX / Blender.",
        EXPERIMENTAL),
    "DownloadCZPortal": W(
        "Public tomograms with annotations for known-answer tests or training labels: the CryoET Data Portal's "
        "datasets (tomograms, tilt series, points, oriented points, segmentation masks).",
        "The data are on EMPIAR only (**Download from EMPIAR**).",
        "The dataset id; run names or a number of runs; the annotated objects (`annotations`).",
        "Tomograms, picks per object and label volumes, with each item's licence and citation; then **Crop "
        "subtomograms** on the picks.",
        EXPERIMENTAL + " Keep the selection small (`max_runs`, `max_gb`): one run's tomogram is often 1-2 GB. Name one "
        "object for picks to average: points of several objects share one picks table."),
    "TomoImportDynamo": W(
        "Continue a Dynamo project: a .tbl table and its tomogram list as 3D picks.",
        "No Dynamo table exists.",
        "The table and the tomogram list; the tomograms on this computer.",
        "Picks with poses and the pixel-size notes; then Crop subtomograms or Extract tilt stacks.",
        EXPERIMENTAL + " A table made at another binning is rescaled: read the warnings."),
    "TomoCropSubvolumes": W(
        "3D subtomograms (volumes cut from the tomograms) for 3D alignment and averaging.",
        "Refinement in the tilt images is the goal (**Extract tilt stacks**).",
        "Picks with a tomogram (Import from Dynamo, Pick in tomograms, Pick by hand in tomograms, a CryoET Data Portal "
        "download, a refinement).",
        "Counts and skipped edge particles; then **Subtomogram averaging (3D)**.",
        EXPERIMENTAL + " Box about 1.5-2x the particle."),
    "SubtomoRefine": W(
        "Align 3D subtomograms to a reference and average them, in rounds of alignment and averaging.",
        "Tilt-image refinement is possible (it uses the data better): **Subtomogram refinement**.",
        "Crop subtomograms and a reference. " + SYM_USER,
        "The half-map FSC per round; then Extract tilt stacks at the refined poses.",
        EXPERIMENTAL),
    "TomoExportWarp": W(
        "Continue in Warp / M: picks or refined particles of aligned tilt series with their tilt-series metadata.",
        "The particles are refined here (**Subtomogram refinement**) and nothing in M is planned.",
        "Picks or a refinement of aligned tilt series; the tilt images on this computer.",
        "warp/ in the job folder: tomostar/, warp_tiltseries/ (.xml), warp_frameseries/average/ (links), "
        "warp_tiltseries.settings and particles.star for MTools create_source / create_species.",
        EXPERIMENTAL + " Warp's tomogram is the z mirror of the one made here: the particles are written in Warp's "
        "frame; per-tilt image warps and particle motion are not exported."),
    "TomoExportDynamo": W(
        "Continue in Dynamo from a Celeris pick or refinement.",
        "Nothing will be done in Dynamo.",
        "A Pick in tomograms, Pick by hand in tomograms, Subtomogram refinement, Import from Dynamo, CryoET Data Portal "
        "download or Subtomogram averaging job.",
        "particles.tbl, tomograms.doc and the .em files.",
        EXPERIMENTAL),
    # -------------------------------------------------------------------------------------------------- utilities
    # pad numbers: tests/test_subtract.py test_model_box_past_the_edge (two-domain particle, 480 images at 1.5 A in a
    # 64 px box cut from a 256 px field, 1.2 - 2.7 um defocus, map at 3.6 A; energy share of the removed domain left).
    # Micelle numbers: case MP1, 90,992 particles, records/data/subtract-044.json (arm_sub / arm_orig: Refine3D 3.54 /
    # 3.64 A; map-model mean 4.5 - 3.6 A in the model's mask 0.659 / 0.658, in the receptor's 0.370 / 0.395)
    "Subtract": W(
        "Before focused classification or local refinement of one region: remove the rest of the particle "
        "(`mask_marks` keep). To remove one part and keep the rest - a detergent micelle, a nanodisc, a Fab - before "
        "2D or 3D work on the protein (`mask_marks` remove). After focused work on subtracted particles: `revert` gives "
        "back their original images with the poses carried back.",
        "**Local refinement** can subtract on the fly (`subtract`) and no separate particle set is needed.",
        "Particles, the refinement whose poses and map are used, and a mask made on that map; for `revert`, subtracted "
        "particles (or a refinement, classification or selection of them).",
        "The subtracted, re-boxed particles; then **2D classification**, **3D classification** or **Local "
        "refinement**. A revert: the original particles at the carried poses; then **3D refinement** or "
        "**Reconstruct from poses** of the whole particle.",
        "The mask's meaning is set by `mask_marks` (keep: the region kept; remove: the density removed) - a micelle mask "
        "with keep subtracts the protein. With `sym_expand` the copies of one particle share its images: halves follow "
        "the particle. `pad` 1 makes the models in the particle box, where the CTF's spread wraps round the edge: on a "
        "simulated particle cut from a field 4x its box, 1.6 % of the removed domain's energy was left with `pad` 1 and "
        "0.13 % with 2 (tests/test_subtract.py). A micelle removed from a membrane complex (91k particles) made "
        "the half-map FSC better (3.54 vs 3.64 Å) but not the map against a deposited model (0.659 vs 0.658; "
        "receptor 0.370 vs 0.395): judge by the model, or by the region's map, not by the FSC alone."),
    "SymExpand": W(
        "After a symmetric refinement, for focused work on one subunit in C1.",
        "The particle has no symmetry, or the subunits are expected to be identical.",
        "Poses from a refinement or classification with the user's symmetry.",
        "Rows per copy; then **Local refinement** in C1 (`sym` C1) or **3D classification**.",
        "The group expanded is the one the user stated."),
    "ExportParticles": W(
        "Continue in RELION or cryoSPARC, or check a result there; tomography particles (TomoExtract, TomoRefine3D, "
        "TomoReconstructParticle) continue in RELION 5.",
        "The work stays in Celeris: every job here reads the particles directly.",
        "Any job with particles.",
        "The files and the import steps on its page; for tomography the RELION 5 optimisation set in the particles "
        "job's relion/ folder.",
        "In cryoSPARC 5.0 use Import Particle Stack with particles_cryosparc.star: it refuses a .cs there. A series "
        "extraction's RELION export writes its per-particle stacks too, about as much disk as its series stacks."),
    "ExportPicks": W(
        "Extract the picks of a picking job in RELION or cryoSPARC from their own micrographs.",
        "The particles are extracted here (**Export particles** writes them with images).",
        "A picking job.",
        "Coordinate files and the import steps on its page.",
        "relion_preprocess cuts at floor(x): its boxes may be up to 1 pixel off Celeris's."),
}


def when(job_type: str) -> dict | None:
    """The guidance of a job type (a copy), or None."""
    w = WHEN.get(job_type)
    return dict(w) if w else None


def text(job_type: str, prefix: str = "") -> list[str]:
    """The guidance as lines "Use when: ...", for docstrings and plain-text tools."""
    w = WHEN.get(job_type) or {}
    return [f"{prefix}{LABELS[k]}: {w[k]}" for k in KEYS if w.get(k)]


BEGIN = "<!-- GENERATED: per-job guidance from celeris/jobguide.py (python -m celeris.jobguide --write) -->"
END = "<!-- END GENERATED -->"


def markdown() -> str:
    """The per-job section of docs/agent-guide.md: one entry per job type in the dashboard's groups and order."""
    from . import uimeta
    out = []
    for group, types in uimeta.GROUPS:
        rows = [t for t in types if t in WHEN]
        if not rows:
            continue
        out += [f"### {group}", ""]
        for t in rows:
            w = WHEN[t]
            name = uimeta.display_name(t)
            lv = uimeta.maturity(t)[0]
            tag = " (hidden)" if t in uimeta.HIDDEN else (" (experimental)" if lv == "experimental" else "")
            out.append(f"- **{name}** (`{t}`){tag}")
            for k in KEYS:
                if w.get(k):
                    out.append(textwrap.fill(f"  - *{LABELS[k]}:* {w[k]}", width=120, subsequent_indent="    ",
                                             break_on_hyphens=False, break_long_words=False))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def replace_generated(md: str) -> str:
    """md with the text between BEGIN and END replaced by markdown()."""
    i, j = md.index(BEGIN), md.index(END)
    return md[:i + len(BEGIN)] + "\n\n" + markdown() + "\n" + md[j:]


MISSING_GUIDE = ("docs/agent-guide.md is not installed with this copy of Celeris (a wheel or copied install has no "
                 "docs/ folder; the guides are read from a source checkout). It is docs/agent-guide.md in the source "
                 "repository. Its per-job part follows, from the package itself; job_help(type) gives one job type's.")


def guide_text() -> str:
    """docs/agent-guide.md, or (no docs/ beside the package: a wheel or copied install) a note saying so followed by
    the per-job guidance, which the package holds itself."""
    from .mdpage import docs_path
    p = docs_path("agent-guide")
    if not p:
        return "# Celeris: instructions for AI agents\n\n" + MISSING_GUIDE + "\n\n## Per-job guidance\n\n" + markdown()
    with open(p, encoding="utf-8") as f:
        return f.read()


def guide_sections(md: str) -> list[dict]:
    """The guide's ## sections and their ### parts, in order: dict(id, title, level, start, end) (character offsets into
    md; a ## section runs to the next ##, a ### part to the next ## or ###). Headings inside code blocks are skipped."""
    from .mdpage import _inline, _slug
    heads, pos, fence = [], 0, False
    for line in md.splitlines(keepends=True):
        if line.startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"(#{2,3})\s+(.*)", line)
        if m:
            heads.append(dict(id=_slug(_inline(m.group(2).strip())), title=m.group(2).strip(), level=len(m.group(1)),
                              start=pos))
        pos += len(line)
    for i, h in enumerate(heads):
        nxt = [x["start"] for x in heads[i + 1:] if x["level"] <= h["level"]]
        h["end"] = nxt[0] if nxt else len(md)
    return heads


def guide_page(section: str = "", offset: int = 0, limit: int = 20000) -> str:
    """The agent guide in pieces for a tool call: no section = its introduction and table of contents; a section by id
    or title words (the first match, ## before ###); offset / limit characters of it, with where it continues."""
    md = guide_text()
    heads = guide_sections(md)
    limit = max(1000, int(limit or 20000))
    if not section:
        intro = md[:heads[0]["start"]] if heads else md
        toc = "\n".join(f"{'  ' if h['level'] == 3 else ''}- {h['id']}: {h['title']} ({h['end'] - h['start']} characters)"
                        for h in heads)
        return (intro.rstrip() + "\n\n## Contents (agent_guide(section=<id>) gives one)\n\n" + toc + "\n")[:limit]
    q = section.strip().lower()
    hit = next((h for h in heads if h["id"] == q), None) or next(
        (h for lv in (2, 3) for h in heads if h["level"] == lv and q in h["title"].lower()), None)
    if hit is None:
        return f"No section {section!r}. Sections: " + ", ".join(h["id"] for h in heads if h["level"] == 2)
    body = md[hit["start"]:hit["end"]]
    offset = max(0, int(offset or 0))
    out = body[offset:offset + limit]
    if offset + limit < len(body):
        out += (f"\n\n[... {len(body) - offset - limit} more characters: agent_guide(section={hit['id']!r}, "
                f"offset={offset + limit})]")
    return out


def names(s: str) -> set:
    """`snake_case` names written in a guidance string."""
    return set(re.findall(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`", s))


def main(argv=None):
    import argparse
    import os
    ap = argparse.ArgumentParser(description="Print or write the per-job guidance of docs/agent-guide.md.")
    ap.add_argument("--write", action="store_true", help="rewrite the generated section of docs/agent-guide.md")
    ap.add_argument("type", nargs="?", help="print one job type's guidance")
    a = ap.parse_args(argv)
    if a.type:
        print("\n".join(text(a.type)) or f"no guidance for {a.type}")
        return
    if a.write:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "agent-guide.md")
        with open(path, encoding="utf-8") as f:
            md = f.read()
        new = replace_generated(md)
        if new != md:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new)
        print(path)
        return
    print(markdown())


if __name__ == "__main__":
    main()
