# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a 3D job's FSC can claim: the half-set history behind it, kept as the `validation` record of its summary. A label
only - nothing here changes a split, a reference or a resolution.

Status:
    verified     the job's own run and the lineage it reuses kept the half sets apart, references shared only below
                 `shared_reference_a`, and the FSC crossing is finer than that. Says how the half sets were kept apart, not that nothing
                 else is shared (mask, filter, noise model) and not that the map is right (a cylinder start can reach the same number with a wrong map: a note, carried to
                 the children). `checks` lists what was tested and passed (each image / filament / touching filament in
                 one half, picks of the other half, joined helical iterations, per-particle fits against their own
                 half's map), so a verified record says what it rests on
    unknown      independence is not established: a history outside this project, a job from before these records, a
                 resplit of poses that shared a reference, a selection made against pooled references, no usable FSC
                 (resolution missing, NaN or <= 0: a known split is not a gold-standard FSC). Missing evidence is
                 unknown, never compromised
    compromised  evidence in this project's run that the FSC is not independent: the two half maps are one map, one image or
                 filament (or two touching filaments) in both halves, or fixed
                 poses aligned to one reference, freshly split, with the crossing inside that reference's band

Lineage: a child that reuses its parent's half maps, or its poses with no search of its own, inherits the parent's
reasons; a clean restart (poses found again: Refine3D without poses, HeteroRefine global_search, helical_start cylinder /
lattice) starts a new lineage. The parent's record is never rewritten. A class's selection against pooled references
passes only to a child that reuses that class's half maps. Old jobs have no record: their pages show nothing, a child
of one says so (unknown).

A shared band is what the E-step really used: `align_limit_a` of the resolution given (refine_particles aligns to
align_shell, past the resolution it was told; helical lock_res_a likewise), not the number in the settings."""
from __future__ import annotations

import numpy as np

VERSION = 5            # 2: a crossing within SHARED_MARGIN_SHELLS of the shared band is unknown
                       # (fsc_near_shared_band); 3: with a shared band, a missing or
                       # invalid box is unknown (shared_band_margin_unknown) and verified needs the band-edge check
                       # (fscset.band_edge_curve) within EDGE_AGREE_SHELLS of the crossing; records of before keep what
                       # they said (never rewritten); 4: a helical refinement is at most unknown
                       # (helical_screw_shared: helical_reasons); 5: the band-edge crossing compared is the one with
                       # noise dips passed over (fscset.robust_crossing; EDGE_AGREE_SHELLS)
SHARED_MARGIN_SHELLS = 6    # the crossing must lie this many shells past the band the halves shared: a shared band's
#                             correlation runs a few shells past its edge in the masked FSC. Pure-noise helical
#                             refinements (synthetic, 3 seeds, lock 8 at 12 A: shared to 8.67 A at a 154 A box) crossed
#                             0.3 / 1.3 / 3.3 shells past it; a map start 0.2 / 5.2 / 0.2 shells
#                             (records/benchmarks/helical-null.md)
EDGE_AGREE_SHELLS = 2       # ... and the band-edge check (each shell's FSC without the mask's spread from the shells below
#                             it, fscset.band_edge_curve, with the job's own mask) must cross no more than this many shells
#                             coarser. SHARED_MARGIN_SHELLS alone is a screen: common signal to shell 12 and independent
#                             noise past it (box 64) crossed at shell 21 / 24 with narrow soft masks - 9 / 12 shells past
#                             the band - and was verified. Calibration (box 64, band to shell
#                             12, soft spheres): leakage carried past the
#                             band verified 6 / 6 -> 0 / 6 on the corrected curve (33 / 33 -> 0 / 33 on the plain masked
#                             one); real signal past it (corrected curve) 58 / 58 -> 55 / 58 (the 3: a steep fall-off,
#                             band edge 3 shells coarser). The crossing compared is crossing_robust_shell
#                             (fscset.robust_crossing): the strict one ends at the first shell below 0.143, so a curve
#                             lying along the threshold read "unknown" by one shell's noise - two of six refinements of
#                             one tutorial chain, each with the half-set history of its verified siblings (the curve
#                             0.1464, 0.1349, 0.1455, 0.1479 at shells 128 - 131, standard error 0.015: crossing 4
#                             shells coarser than the reported one). scripts/band_edge_noise_eval.py (box 128, soft
#                             spheres, 100 seeds a case): real signal falling slowly through 0.143 verified 65 -> 75,
#                             70 -> 83, 82 -> 98 of 100 (radius 40 / 40 / 56 px), 30 -> 30 with a radius of 20 px (too
#                             noisy to pass a dip over); a leak or a plateau at 0.10 past the band 0 -> 0 of 100 in
#                             every mask; the box-64 calibration above unchanged (leak 0 of 48 and 0 of 33 verified,
#                             real signal 50 of 50).
_RANK = dict(note=-1, verified=0, unknown=1, compromised=2)
RESPLITS = ("one_half", "filament_redone", "no_halves", "random_requested", "copies_redone", "copies_resplit")


def remade_halves(summ: dict, job_type: str, revert: bool = False) -> str | None:
    """The rule by which a poses job's halves were made again (not those of the refinement whose half maps it names):
    a SymExpand with halves_match_map False, or a Subtract (not a revert) of one, which carries its split_rule; None
    when its halves are the map's own."""
    from .jobrules import HALVES_REMADE_TYPES
    if job_type not in HALVES_REMADE_TYPES or revert or (summ or {}).get("halves_match_map") is not False:
        return None
    r_ = str((summ or {}).get("split_rule") or "")
    return r_ if r_ in RESPLITS else "filament_redone"
_PARENT_SPLIT = ("filament_in_both_halves", "image_in_both_halves", "near_duplicates_in_both_halves",
                 "collinear_pieces_in_both_halves")
NEAR_DUP_MAX = 0.02     # near duplicates in both halves above this share of the particles: compromised. A duplicated
                        # share f with a random split puts an FSC floor of ~f / (1 + f) in shells without signal (0.06 at
                        # 5 %, past 0.143 from ~17 %, simulated); 2 % is a floor of ~0.02
# about the parent's own FSC crossing, not its history: its shared band is inherited and tested on the child's crossing
# (else a 16 A ab initio would hold every refinement of it at unknown)
_OWN_CROSSING = ("fsc_in_shared_band", "fsc_near_shared_band", "fsc_inside_old_alignment", "invalid_fsc_resolution",
                 "no_usable_fsc", "no_fsc_crossing", "shared_band_margin_unknown", "band_edge_missing",
                 "band_edge_disagrees", "helical_screw_shared")
# a helical refinement's half maps are screw-averaged: the average carries content common to both halves past a band
# edge (null control on binned TMV, content past 8 A removed in every image: C1 halves uncorrelated past the cut, the
# helical halves 0.04-0.18 two shells past it, 0.18-0.36 at fixed poses; the record said verified every time -
# records/benchmarks/helical-rerun.md). Until a test separates that from signal, its record is at most unknown;
# about that job's own (screw-averaged) FSC, so a C1 child of its poses does not inherit it (_OWN_CROSSING)
HELICAL_SCREW_TEXT = ("The helical screw average shares content between the two half maps past the resolution limit, so "
                      "their FSC does not test independence there; read the map-model FSC.")


# pad 1 (refine_particles without padding, refinecore.pad1_summary): the gridding-corrected references can carry the
# halves' common start band into the next shells of both alike - pure noise from a 30 A start reported 10.6 A with this
# record "verified" (E1-sir, 100k images, box 320; pad 2 22.3 A; tests/test_refine_honesty.py). No reference treatment
# tried so far removes it without costing maps, so such a record
# is at most unknown.
PAD1_TEXT = "References without padding can share content between the half sets past the start."


def pad1_reasons(summ: dict | None) -> list:
    """The reason that caps a refinement run at pad 1 (summary key `padding`) at unknown; [] otherwise."""
    pad = (summ or {}).get("padding") or {}
    if pad.get("pad") != 1:
        return []
    return [dict(code="pad1_references", status="unknown", text=PAD1_TEXT)]


def helical_reasons() -> list:
    """The reason that caps a helical refinement's record at unknown (its other checks are kept)."""
    return [dict(code="helical_screw_shared", status="unknown", text=HELICAL_SCREW_TEXT)]
# reasons older records gave as unknown that are notes now (cylinder_start: about the map, not the half sets):
# a child reads them as notes
_NOTES_NOW = ("cylinder_start",)
_MAP_FROM_PARTICLES = ("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel", "Reconstruct", "Sieve", "MultiBody",
                       "ModeMaps", "SubParticles")
# "verified" names what the provenance check establishes (how the half sets were kept apart; the shared mask, filter
# and noise model remain), not the map: a wrong map (a bad start, a wrong hand, the wrong particles) can carry it
# (EMPIAR-10216 at the defaults: 3.04 A, map-model 25.5 A; pure noise refined from its ab initio poses and a 9.4 A
# start: 8.14 A, EMPIAR-10059, records/benchmarks/refine-noise-controls.md). So its headline - what every place showing a record in words shows, never the stored value - says so itself
HEADLINE = dict(verified="Half sets kept apart, not a test of the map", unknown="Half-set separation unknown",
                compromised="Half sets compromised")
# a compact cell (class table, job report, export numbers): the headline's words without "Half sets"
SHORT = dict(verified="kept apart, not a test of the map", unknown="unknown", compromised="compromised")
CLASS_ADVICE = "refine the selected class independently (from another reference or without poses: a new lineage)"


def align_shell(box_a: float, res_a: float, b: int | None = None) -> float:
    """The last Fourier shell refine_particles aligns to when its current resolution is res_a: somewhat beyond it, so
    the resolution does not limit itself (FSC weighting damps the noise there)."""
    k = 1.15 * box_a / res_a + 3
    return k if b is None else min(b / 2 - 1, k)


def align_limit_a(box_a: float, res_a: float, b: int | None = None) -> float:
    """That shell in A."""
    return box_a / align_shell(box_a, res_a, b)


REF_SHARE_APPLIED = False   # refine_particles measures ref_shared_shells every iteration (log, last_ref_shared), but the
#                             band does not enter the record: on three held-out real sets (20k particles, 30 A start,
#                             defaults; 3.71 / 4.11 / 3.08 A) it flagged shells past the crossing every time (references
#                             with local_reg / FSC weights before the mask agree more than their masked halves around the
#                             crossing: noise removal, not shared content, raises the FSC as well) - all three would
#                             read unknown.
REF_SHARE_Z = 4.0       # ref_shared_shells: an excess counts past this many standard errors of the difference of two
#                         FSCs (sqrt(2 / n_eff) a shell: n_eff its Fourier coefficients x the masks' effective volume
#                         fraction; 4 sd: one-sided 3e-5 a shell, ~0.03 false shells in a run of 1,000 shell tests)


def ref_shared_shells(f_ref, f_half, n_eff, z: float = REF_SHARE_Z) -> list:
    """The shells (>= 1) where the two alignment references of one iteration agree more than the half maps they were
    made from, both pairs in the references' own masks: FSC(ref 1, ref 2) - FSC(half 1 x mask 1, half 2 x mask 2) >
    z sqrt(2 / n_eff). The references are the halves weighted per shell, low-passed, masked and (with a prior)
    modified: a per-shell weight changes no shell's FSC, so an excess is content the making of the references put into
    both (a mask spreading the shells both halves share into shells where they share nothing, a prior, a shared map).
    Particles aligned to it make it common to the next half maps, and their FSC there no longer tests independence.
    Pure-noise particles from a 30 A start: references 0.4 - 0.8 where their halves read ~0. NaN (an empty shell) = 0."""
    fr, fh = (np.nan_to_num(np.asarray(x, np.float64), nan=0.0) for x in (f_ref, f_half))
    ne = np.asarray(n_eff, np.float64)
    k = min(len(fr), len(fh), len(ne))
    sd = np.sqrt(2.0 / np.maximum(ne[:k], 1.0))
    return [int(i) for i in range(1, k) if fr[i] - fh[i] > z * sd[i]]


def run_shared(entries, box_a, model: int | None = None) -> list:
    """The shared band a refinement's own references added (refine_particles.last_ref_shared: per iteration and model
    the shells ref_shared_shells found): [(limit A, what)] - the finest such shell of the run (of `model`, 1-based, or
    of any model), for decide()'s `shared`. [] when no shell was found or nothing was measured."""
    try:
        box_a = float(box_a)
    except (TypeError, ValueError):
        return []
    best = None
    for e in entries or ():
        if model is not None and int(e.get("model", 1)) != int(model):
            continue
        if e.get("shells"):
            k = max(int(s) for s in e["shells"])
            if best is None or k > best[0]:
                best = (k, int(e.get("it", 0)))
    if best is None or not (box_a > 0):
        return []
    return [(box_a / best[0], f"the alignment references agreed beyond their half maps to shell {best[0]} "
                              f"(iteration {best[1]})")]


def _reason(code: str, status: str, text: str, **kw) -> dict:
    return dict(code=code, status=status, text=text, **kw)


def _check(code: str, text: str) -> dict:
    """A test the record passed (its `checks`)."""
    return dict(code=code, text=text)


OVERLAP_PSI_DEG = 15.0  # filament_checks: segments of two filaments closer than a step, their axes within this angle -
                        # one filament traced twice side by side (the same image region); farther apart in angle - a
                        # crossing (EMPIAR-10031: 1,079 segments within a step of the other half's filaments, all crossings,
                        # psi difference 26 - 87 deg: each pixel lands at another 3D position in the two reconstructions)


def _band_edge_reason(be, box_a: float, res: float, limit: float) -> dict | None:
    """None when the band-edge check (fscset.band_edge_curve's result, or its class_numbers digest) agrees with the
    crossing res - crosses no more than EDGE_AGREE_SHELLS shells coarser, or stays above 0.143 past it -, else the
    unknown reason: no check made (band_edge_missing), or the check crossing coarser (band_edge_disagrees: the band the
    halves shared runs past its edge in the masked curve)."""
    k_rep = box_a / res
    kc = (be or {}).get("crossing_shell")
    if be and kc is not None and be.get("crossing_robust_shell") is not None:
        kc = max(float(kc), float(be["crossing_robust_shell"]))      # noise dips passed over (fscset.robust_crossing)
    if be and kc is not None:
        if k_rep - float(kc) <= EDGE_AGREE_SHELLS:
            return None
        return _reason("band_edge_disagrees", "unknown",
                       f"With each shell's FSC taken without the mask's spread from the shells below it (band-edge "
                       f"check) the curve crosses 0.143 at {box_a / float(kc):.2f} Å, {k_rep - float(kc):.1f} shells "
                       f"coarser than the reported {res:.2f} Å: correlation of the band the halves shared "
                       f"({limit:.1f} Å) runs past it in the masked curve, so the crossing does not test independence.",
                       band_edge_shell=int(kc), reported_shell=round(k_rep, 1), agree_shells=EDGE_AGREE_SHELLS)
    if be and be.get("censored") == "right" and be.get("bound_shell") is not None and \
            k_rep - float(be["bound_shell"]) <= EDGE_AGREE_SHELLS:      # above 0.143 to its last shell (Nyquist)
        return None
    if be and be.get("censored") == "left":
        return _reason("band_edge_disagrees", "unknown",
                       f"The band-edge check (each shell's FSC without the mask's spread from the shells below it) is "
                       f"below 0.143 from shell {be.get('bound_shell')} on, far coarser than the reported {res:.2f} Å: "
                       f"correlation of the band the halves shared ({limit:.1f} Å) carries the masked curve past it.",
                       band_edge_shell=None, reported_shell=round(k_rep, 1), agree_shells=EDGE_AGREE_SHELLS)
    return _reason("band_edge_missing", "unknown",
                   f"The halves shared a band to {limit:.1f} Å and no band-edge check of the crossing (each shell's FSC "
                   f"without the mask's spread from the shells below it, with the job's mask) is available: a crossing "
                   f"past a shared band is verified only with it.")


def decide(ev: dict) -> dict:
    """The record from the evidence (no project needed): job (name), resolution_a, box_a, split (kept / new / one_half /
    filament_redone / no_halves / random_requested / copies_redone / copies_resplit), parent_kind (none / record / no_record / import / template), parent
    (record), parent_job, parent_res_a, fresh (poses found again), fixed (no alignment in this job), own_half_start,
    start (dict), shared ([(limit A, what)]), lock (helical_lock), selection (text), leaks (dict), extra (reasons),
    band_edge (fscset.band_edge_curve's result for this crossing: needed for verified past a shared band)."""
    job, res = ev.get("job", ""), ev.get("resolution_a")
    box_a, split = ev.get("box_a"), ev.get("split", "new")
    pk, parent, pj = ev.get("parent_kind", "none"), ev.get("parent") or {}, ev.get("parent_job")
    fresh, fixed, own = bool(ev.get("fresh")), bool(ev.get("fixed")), bool(ev.get("own_half_start"))
    how = ev.get("split_how") or "split at random"     # the wording of a new split (SubtomoRefine: by tomogram x)
    reasons, shared = [], [(float(a), str(w)) for a, w in ev.get("shared", ()) if a]
    if res is not None:
        try:
            res = float(res)
            valid_resolution = bool(np.isfinite(res)) and res > 0
        except (TypeError, ValueError):
            valid_resolution = False
        if not valid_resolution:
            reasons.append(_reason("invalid_fsc_resolution", "unknown",
                                   "The FSC resolution is not a finite positive value; its validation is unknown."))
            res = None
    has_poses = pk != "none" and not fresh
    # ---- the split of poses that exist
    if has_poses and split in RESPLITS:
        code, text = dict(
            one_half=("one_half_resplit", f"Every particle was in one half set of {pj}: split again at random, but the new "
                                          f"halves share that reference in their poses' history."),
            filament_redone=("filament_redone", f"Halves of {pj} cut filaments: made again by filament, so the new halves "
                                                f"share references in their poses' history."),
            copies_redone=("copies_redone", f"Halves of {pj} split the symmetry copies of a particle (images of their "
                                            f"own): each particle's copies put in one half set, so the new halves "
                                            f"share references in their poses' history."),
            copies_resplit=("copies_resplit", f"Halves of {pj} split the symmetry copies of particles (images of their "
                                              f"own), and each particle's copies put together left one half set empty: "
                                              f"split again at random by particle, so the new halves share references "
                                              f"in their poses' history."),
            no_halves=("poses_without_halves", f"{pj} has no half sets: {how}, the poses were aligned to "
                                               f"references of both new halves."),
            random_requested=("random_split_requested", f"Split at random instead of {pj}'s half sets: the poses were "
                                                        f"aligned to references of both new halves."))[split]
        c_start = (ev.get("start") or {}).get("common_start_a")
        if c_start:                     # (refinecore.RESPLIT_START_A: a refinement at these poses started both halves there)
            text += (f" Both halves started from one map low-passed to {float(c_start):.0f} Å: the resolution after "
                     f"this re-split at existing poses is measured from that coarse common start.")
        if pk != "import" or split != "no_halves":
            reasons.append(_reason(code, "unknown", text))
        p_res = ev.get("parent_res_a")
        if p_res and box_a and pk in ("record", "no_record"):
            lim = align_limit_a(box_a, float(p_res))
            shared.append((lim, f"poses aligned in {pj}"))
            if fixed and res and res >= lim:
                reasons.append(_reason("fsc_inside_old_alignment", "compromised",
                                       f"These poses are fixed and were aligned to {lim:.1f} Å against one reference in "
                                       f"{pj}: the FSC crossing at {res:.2f} Å is inside that band."))
    if has_poses and pk == "import" and split in ("no_halves", "kept"):
        reasons.append(_reason("import_no_halves", "unknown", f"{pj}'s poses came from outside this project without half "
                                                              f"sets; {how}. Their history is not known.")
                       if split == "no_halves" else
                       _reason("import_halves", "unknown", f"Half sets as imported with {pj}: how they were kept apart "
                                                           f"cannot be checked here."))
    if has_poses and pk == "template":
        reasons.append(_reason("template_poses", "unknown", f"Poses of {pj}: every particle matched against one template; "
                                                            f"the split says nothing about that shared reference."))
    if has_poses and pk == "no_record":
        reasons.append(_reason("parent_no_record", "unknown", f"{pj} has no validation record (a job from before these "
                                                              f"records): its half-set history is not known."))
    # ---- what the parent's history passes on
    if has_poses and pk == "record":
        have = {r["code"] for r in reasons}
        for r in parent.get("reasons", ()):
            if r.get("code") in _NOTES_NOW and r.get("status") == "unknown":   # read by today's rule (parents' records
                r = dict(r, status="note", inherit=True)                       # are never rewritten)
            if (r.get("status") not in ("unknown", "compromised") and not r.get("inherit")) or r["code"] in have \
                    or r["code"] in _OWN_CROSSING:
                continue
            if split in RESPLITS and r["code"] in _PARENT_SPLIT:    # the parent's split, not this job's (made again:
                continue                                           # its own reason above says what the history shares)
            if split in RESPLITS and r["code"] == "halves_identical" and not own:   # one map as both halves: not
                continue                                                         # this job's halves either
            if r.get("halves_only") and not (own or fixed):
                continue
            text = r["text"] if r.get("from") else f"From {pj}: {r['text']}"
            reasons.append(dict(r, text=text, **{"from": r.get("from") or pj}))
        if parent.get("shared_reference_a"):
            shared.append((float(parent["shared_reference_a"]), f"lineage of {pj}"))
    # ---- this job's own run
    lock = ev.get("lock")
    if lock:
        fin, dec = lock.get("finest_align_a"), lock.get("declared_res_a")
        if fin:
            shared.append((float(fin), "helical joined iterations"))
        if fin and dec and fin < dec:
            reasons.append(_reason("helical_lock_band", "note",
                                   f"While joined ({lock.get('passes')} alignment passes) the halves aligned against one "
                                   f"reference to {fin:.1f} Å, finer than the declared {dec:g} Å "
                                   f"(helical_lock_res_a; the alignment band runs past the resolution)."))
        if lock.get("final_joined"):
            reasons.append(_reason("halves_identical", "compromised",
                                   "The run ended while the halves were joined (n_iter <= helical_lock_iters): the two "
                                   "half maps are one map and the FSC is meaningless."))
    if ev.get("selection"):
        reasons.append(_reason("selection_dependent", "unknown", ev["selection"], halves_only=True))
    leaks = ev.get("leaks") or {}
    if leaks.get("particles"):
        reasons.append(_reason("image_in_both_halves", "compromised",
                               f"{leaks['particles']:,} particles have copies in both half sets: the same image noise is "
                               f"in both half maps."))
    if leaks.get("near_duplicates"):
        nd, share = int(leaks["near_duplicates"]), leaks["near_duplicates"] / max(int(leaks.get("near_particles") or 1), 1)
        bad = share > NEAR_DUP_MAX
        reasons.append(_reason("near_duplicates_in_both_halves", "compromised" if bad else "note",
                               f"{nd:,} particles ({share:.1%}) have another particle of the other half set "
                               f"within {leaks.get('near_distance_a', 0):g} Å on their micrograph"
                               + (" (centres with their depths)" if leaks.get("near_with_depth") else "")
                               + (f" ({int(leaks['near_aligned']):,} of them only at their centres after alignment)"
                                  if leaks.get("near_aligned") else "")
                               + ": one particle picked twice puts its noise in both half maps" + (
                                   " - the FSC is inflated." if bad else f" (at most {NEAR_DUP_MAX:.0%}: a small effect).")))
    if leaks.get("duplicates_kept_setting"):
        reasons.append(_reason("duplicates_kept", "note",
                               "keep_duplicates was on: particles picked twice were not removed before the half split "
                               "(the near-duplicate check above judges those in different half sets)."))
    if leaks.get("filaments"):
        reasons.append(_reason("filament_in_both_halves", "compromised",
                               f"{leaks['filaments']:,} filaments are in both half sets: overlapping segments share "
                               f"signal and noise."))
    if leaks.get("touching"):
        reasons.append(_reason("touching_filaments_in_both_halves", "compromised",
                               f"{leaks['touching']:,} groups of touching filaments (segments closer than half a step: one "
                               f"filament picked twice) have segments in both half sets: the same pixels in both half "
                               f"maps."))
    if leaks.get("parallel_overlap"):
        # a note, not compromised: without the filament's width a filament traced twice (the same pixels at the same
        # 3D positions in both half maps) cannot be told from a tight bundle of distinct filaments a step apart or a
        # shallow crossing (their shared pixels land off the axis)
        po, share = int(leaks["parallel_overlap"]), leaks["parallel_overlap"] / max(int(leaks.get("segments") or 1), 1)
        reasons.append(_reason("filament_traced_twice", "note",
                               f"{po:,} segments ({share:.1%}) lie within a step of a filament of the other half set "
                               f"running beside them (axes within {OVERLAP_PSI_DEG:g} deg): one filament traced twice "
                               f"would put the same pixels in both half maps (a bundle of filaments a step apart, or a "
                               f"shallow crossing, would not)" + (
                                   " - check the picks." if share > NEAR_DUP_MAX else ".")))
    if leaks.get("collinear"):
        # the pieces' boxes overlap across the gap: the same pixels in both half maps. Compromised above NEAR_DUP_MAX of
        # the segments (as near duplicates), a note below; every split keeps such pieces in one half (split_groups):
        # jobs.filament_halves also replaces inherited halves that separate them (a HeteroRefine
        # made without the collinear rule passed 23 groups, 3.4 % of one class's segments, into its Refine3D)
        n_c = int(leaks.get("collinear_segments") or 0)
        share = n_c / max(int(leaks.get("segments") or 1), 1)
        bad = share > NEAR_DUP_MAX or not n_c          # (a record without the count: as compromised)
        reasons.append(_reason("collinear_pieces_in_both_halves", "compromised" if bad else "note",
                               f"{int(leaks['collinear']):,} filaments traced in collinear pieces (a gap shorter than "
                               f"the box) have pieces in both half sets" + (f" ({n_c:,} segments, {share:.1%})" if n_c
                                                                             else "") +
                               ": their boxes overlap across the gap, so some pixels are in both half maps" + (
                                   " - the FSC is inflated." if bad else f" (at most {NEAR_DUP_MAX:.0%}: a small "
                                                                         f"effect).") +
                               " Refining these particles again makes their half sets again with such pieces "
                               "together."))
    checks = list(ev.get("checks", ()))
    if leaks.get("crossing"):
        checks.append(_check("filament_crossings", f"{int(leaks['crossing']):,} segments "
                                                   f"({leaks['crossing'] / max(int(leaks.get('segments') or 1), 1):.1%}) "
                                                   f"lie within a step of a filament of the other half set where the two "
                                                   f"cross (axes {OVERLAP_PSI_DEG:g} deg or more apart): their shared "
                                                   f"pixels land at other 3D positions in the two half maps"))
    if "particles" in leaks and not leaks.get("particles"):
        checks.append(_check("one_half_per_image", "every image in one half set"))
    if "filaments" in leaks and not leaks.get("filaments"):
        n_f = leaks.get("filaments_checked")
        checks.append(_check("one_half_per_filament", f"every filament{f' ({n_f:,})' if n_f else ''} in one half set"))
    if "touching" in leaks and not leaks.get("touching"):
        checks.append(_check("one_half_per_touching_group", "filaments that touch (segments closer than half a step) in "
                                                            "one half set" + (f" ({int(leaks['touching_joined']):,} pairs)"
                                                                              if leaks.get("touching_joined") else "")))
    if "collinear" in leaks and not leaks.get("collinear"):
        checks.append(_check("one_half_per_collinear_group", "collinear pieces of one filament (a gap shorter than "
                                                             "the box) in one half set"))
    if "parallel_overlap" in leaks and not leaks.get("parallel_overlap"):
        checks.append(_check("no_filament_traced_twice", "no filament of one half set runs beside one of the other "
                                                         "within a step"))
    if "near_duplicates" in leaks and not leaks.get("near_duplicates"):
        d_ = " (centres with their depths)" if leaks.get("near_with_depth") else ""
        a_ = " or after alignment" if "near_aligned" in leaks else ""
        checks.append(_check("no_near_duplicates", f"no particle of the other half set within "
                                                   f"{leaks.get('near_distance_a', 0):g} Å of a particle on its "
                                                   f"micrograph, as picked{a_}{d_}"))
    reasons += list(ev.get("extra", ()))
    if res is None and not {r["code"] for r in reasons} & {"invalid_fsc_resolution", "no_fsc_crossing"}:
        # no resolution at all: provenance alone is not a gold-standard FSC (a NaN one is caught above)
        reasons.append(_reason("no_usable_fsc", "unknown", "No usable FSC was evaluated (no resolution given): the "
                                                           "half-set history alone does not make a gold-standard FSC."))
    limit = min((a for a, _ in shared), default=None)
    try:
        box_a = float(box_a) if box_a is not None else None
        box_a = box_a if box_a is not None and np.isfinite(box_a) and box_a > 0 else None
    except (TypeError, ValueError):
        box_a = None
    # shells between the shared band's edge and the crossing (None without a valid box: unknown below)
    past = None if not (limit and res and box_a) else box_a / res - box_a / limit
    joined = bool((lock or {}).get("final_joined"))
    if limit is not None and res and res >= limit:
        reasons.append(_reason("fsc_in_shared_band", "unknown",
                               f"The FSC crossing at {res:.2f} Å is inside the band shared by the halves ({limit:.1f} Å "
                               f"and coarser): it does not test independence."))
    elif limit is not None and res and past is None and not joined:
        reasons.append(_reason("shared_band_margin_unknown", "unknown",
                               f"The halves shared a band to {limit:.1f} Å, but the box size is missing or invalid, so how "
                               f"far the FSC crossing at {res:.2f} Å lies past that band cannot be measured: it is not "
                               f"verified."))
    elif past is not None and past < SHARED_MARGIN_SHELLS and not joined:
        reasons.append(_reason("fsc_near_shared_band", "unknown",
                               f"The FSC crossing at {res:.2f} Å lies {past:.1f} shells past the band shared by the halves "
                               f"({limit:.1f} Å): within {SHARED_MARGIN_SHELLS} shells of it the curve can still carry that "
                               f"band's correlation (the masked FSC spreads it over a few shells), so it does not test "
                               f"independence.",           # (pure-noise helical runs crossed 0.3-3.3 shells past it)
                               shells_past=round(past, 1), margin_shells=SHARED_MARGIN_SHELLS))
    elif limit is not None and res and not joined:
        fin = (lock or {}).get("finest_align_a")
        span = "" if past is None else (f" - the curve stays above 0.143 for {past:.0f} shells past that band "
                                        f"(at least {SHARED_MARGIN_SHELLS} required)")
        edge = _band_edge_reason(ev.get("band_edge"), box_a, res, limit)
        if edge is not None:
            reasons.append(edge)
        else:
            be = ev["band_edge"]
            span += (f"; the band-edge check crosses at shell "
                     f"{max(be['crossing_shell'], be.get('crossing_robust_shell') or 0)} ({box_a / res:.1f} reported)"
                     if be.get("crossing_shell") is not None else "; the band-edge check stays above 0.143 past it")
            if fin and abs(float(fin) - limit) < 1e-6:
                checks.append(_check("independent_after_lock", f"halves independent beyond {limit:.1f} Å after "
                                                               f"{lock.get('iters')} joined helical iterations; the FSC "
                                                               f"crossing at {res:.2f} Å is finer{span}"))
            else:
                checks.append(_check("independent_beyond_shared", f"references shared only to {limit:.1f} Å; the FSC "
                                                                  f"crossing at {res:.2f} Å is finer{span}"))
    status = max((r["status"] for r in reasons), key=lambda s: _RANK[s], default="verified")
    status = "verified" if status == "note" else status
    if status == "verified":
        text = (f"References shared only to {limit:.1f} Å. " if limit else "") + \
            ("This record is about the half sets only: it does not test whether the map is right (a wrong start, "
             "the wrong hand or the wrong particles can give the same record and a fine resolution), nor what both "
             "halves still share (the mask, the filter, the noise model).")
        if any(r["code"] == "cylinder_start" for r in reasons):
            text += " Started from a featureless cylinder (see below)."
    else:
        text = next(r["text"] for r in reasons if r["status"] == status)
    inherit = has_poses and pk == "record"
    return dict(version=VERSION, status=status, summary=text, reasons=reasons, checks=checks, split=split,
                scope="selection_dependent" if any(r.get("halves_only") for r in reasons) else "gold_standard",
                start=ev.get("start"), shared_reference_a=None if limit is None else round(limit, 2),
                shared=[dict(limit_a=round(a, 2), what=w) for a, w in sorted(set(shared), reverse=True)],
                helical_lock=lock,
                parent=None if pk == "none" else dict(job=pj, kind=pk, status=parent.get("status"), inherited=inherit,
                                                      halves_reused=own),
                lineage=(parent.get("lineage") or pj) if inherit else job)


def split_leaks(src, img, half) -> dict:
    """Particles (one uid: its copies) and filaments (micrograph, tube id) with rows in both half sets. src: a source's
    parts as the rows' images index them; img: the source image of each row; half: per row."""
    parts = src.parts
    img, half = np.asarray(img, np.int64), np.asarray(half, np.int64)

    def both(ids):
        _, inv = np.unique(ids, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        lo, hi = np.full(int(inv.max()) + 1, 2), np.full(int(inv.max()) + 1, -1)
        np.minimum.at(lo, inv, half)
        np.maximum.at(hi, inv, half)
        return int((lo != hi).sum())
    if not len(img):
        return {}
    out = {}
    if "celUid" in parts:
        out["particles"] = both(parts["celUid"].to_numpy(np.int64)[img])
    if "rlnHelicalTubeID" in parts and "celMovie" in parts:
        out["filaments"] = both(np.stack([parts["celMovie"].to_numpy(np.int64)[img],
                                          parts["rlnHelicalTubeID"].to_numpy(np.int64)[img]], 1))
    return out


def filament_checks(src, img, half) -> dict:
    """Filament segments (rlnHelicalTubeID with micrograph coordinates): {filaments_checked, segments, touching (groups
    of touching filaments - filament.touching_filaments, the groups filament_halves keeps in one half - with segments
    in both halves), touching_joined, and with psi priors parallel_overlap / crossing (segments within one step of a
    segment of another filament of the other half: axes within OVERLAP_PSI_DEG - one filament traced twice - or not)};
    {} for other particles."""
    parts = src.parts
    need = ("rlnHelicalTubeID", "celMovie", "rlnCoordinateX", "rlnCoordinateY")
    if not all(c in parts for c in need) or not len(img):
        return {}
    from scipy.spatial import cKDTree
    from .filament import touching_filaments
    img, half = np.asarray(img, np.int64), np.asarray(half, np.int64)
    pair = np.unique(np.stack([img, half], 1), axis=0)
    if len(pair) < len(img):        # symmetry copies: each segment (image) once per half set - a copy at distance 0
        img, half = pair[:, 0], pair[:, 1]          # is no segment step (copies split over halves: split_leaks)
    mov = parts["celMovie"].to_numpy(np.int64)[img]
    key = np.stack([mov, parts["rlnHelicalTubeID"].to_numpy(np.int64)[img]], 1)
    xy = np.stack([parts["rlnCoordinateX"].to_numpy(np.float64)[img], parts["rlnCoordinateY"].to_numpy(np.float64)[img]], 1)
    _, fil = np.unique(key, axis=0, return_inverse=True)
    fil = fil.reshape(-1)
    grp, joined = touching_filaments(key, xy)

    def both(g):
        lo, hi = np.full(int(g.max()) + 1, 2), np.full(int(g.max()) + 1, -1)
        np.minimum.at(lo, g, half)
        np.maximum.at(hi, g, half)
        return int((lo != hi).sum())
    _, g2 = np.unique(np.stack([mov, grp], 1), axis=0, return_inverse=True)
    g2 = g2.reshape(-1)
    out = dict(filaments_checked=int(fil.max()) + 1, segments=int(len(img)), touching=both(g2),
               touching_joined=int(joined))
    box_a = float(getattr(src, "box", 0) or 0) * float(getattr(src, "apix", 0) or 0)
    if box_a > 0 and "rlnAnglePsiPrior" in parts and "rlnHelicalTrackLengthAngst" in parts:
        #                 collinear pieces of one filament within a box length (the groups a new split keeps together;
        #                 split_groups needs the psi priors and track lengths to find them: without them not assessed;
        #                 a split inherited from before that rule may hold them in both halves): groups in both halves
        #                 whose touching groups each sit in one half - those counted above already
        from .filament import split_groups
        keys, ginfo = split_groups(parts, img, box_a)
        _, gc = np.unique(keys, axis=0, return_inverse=True)
        gc = gc.reshape(-1)
        lo, hi = np.full(int(gc.max()) + 1, 2), np.full(int(gc.max()) + 1, -1)
        np.minimum.at(lo, gc, half)
        np.maximum.at(hi, gc, half)
        tl, th = np.full(int(g2.max()) + 1, 2), np.full(int(g2.max()) + 1, -1)
        np.minimum.at(tl, g2, half)
        np.maximum.at(th, g2, half)
        t_both = np.zeros(int(gc.max()) + 1, bool)
        np.logical_or.at(t_both, gc, (tl != th)[g2])
        cb = (lo != hi) & ~t_both
        if ginfo.get("collinear_assessed"):           # (too few track steps to scale: not assessed, no check either)
            out["collinear"] = int(cb.sum())
            out["collinear_segments"] = int(cb[gc].sum())
    if "rlnAnglePsiPrior" not in parts:
        return out
    psi = parts["rlnAnglePsiPrior"].to_numpy(np.float64)[img]
    o = np.lexsort((xy[:, 1], xy[:, 0], fil))
    steps = []
    for j in np.split(o, np.flatnonzero(np.diff(fil[o])) + 1)[:2000]:
        if len(j) > 1:
            steps.append(cKDTree(xy[j]).query(xy[j], k=2)[0][:, 1])
    steps = np.concatenate(steps) if steps else np.zeros(0)
    steps = steps[steps > 0]
    if not len(steps):
        return out
    step = float(np.median(steps))
    par, cross = np.zeros(len(img), bool), np.zeros(len(img), bool)
    from .particleindex import movie_rows
    for i in movie_rows(mov).values():
        if len(np.unique(fil[i])) < 2:
            continue
        pr = cKDTree(xy[i]).query_pairs(step, output_type="ndarray")
        if not len(pr):
            continue
        a, b = i[pr[:, 0]], i[pr[:, 1]]
        sel = (half[a] != half[b]) & (fil[a] != fil[b])
        a, b = a[sel], b[sel]
        d = np.abs((psi[a] - psi[b] + 90.0) % 180.0 - 90.0)
        p_ = d < OVERLAP_PSI_DEG
        par[a[p_]] = par[b[p_]] = True
        cross[a[~p_]] = cross[b[~p_]] = True
    out.update(parallel_overlap=int(par.sum()), crossing=int((cross & ~par).sum()), step_px=round(step, 1))
    return out


def near_duplicate_leaks(project, pj, src, img, half, job=None) -> dict:
    """One physical particle picked twice under two uids, the picks in different half sets: particles
    with another particle of the other half set on their micrograph closer than jobs.duplicate_distance (picked
    centres; with template matching's depths in 3D, the rule jobs.remove_duplicates applied) - and, with job (the job
    whose poses these are), at their aligned centres too (pick + the job's own final shift, aligned_centres): two picks
    of one particle farther apart than the distance that alignment moved onto the same spot are the same pixels in
    both half maps. {near_duplicates, near_particles (distinct particles checked), near_distance_a, near_aligned (those
    found only at the aligned centres; with job)}; {} when it cannot be checked (no particle job, centres or picking
    diameter)."""
    from .jobs import _centres, duplicate_distance, near_duplicates, pick_depths
    parts = src.parts
    if pj is None or "celUid" not in parts or "celMovie" not in parts:
        return {}
    try:
        dist = float(duplicate_distance(project, pj) or 0)
        if not dist > 0:
            return {}
        img, half = np.asarray(img, np.int64), np.asarray(half, np.int64)
        uid = parts["celUid"].to_numpy(np.int64)[img]
        u, first = np.unique(uid, return_index=True)            # copies of one uid: split_leaks counts those
        cen = _centres(project, pj, u)
        dz = pick_depths(project, pj, u)                        # (template matching's picks: in 3D, as dropped)
        mv = parts["celMovie"].to_numpy(np.int64)[img][first]
        near = near_duplicates(cen, mv, dist, group=half[first], depth=dz)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return {}
    out = dict(near_duplicates=int(near.sum()), near_particles=int(len(u)), near_distance_a=round(dist, 1))
    al = aligned_centres(project, job, cen, u) if job is not None else None
    if al is not None:
        try:
            near_al = near_duplicates(al, mv, dist, group=half[first], depth=dz) & ~near
            out.update(near_duplicates=int((near | near_al).sum()), near_aligned=int(near_al.sum()))
        except (ValueError, KeyError, IndexError, TypeError):
            pass
    if dz is not None:
        out["near_with_depth"] = True
    return out


def aligned_centres(project, job, picked: np.ndarray, uids: np.ndarray) -> np.ndarray | None:
    """Each particle's centre after alignment: its picked centre (n, 2) A plus the shift in job's own particle table
    (the first row of a uid, its lowest symmetry copy; a particle the table lacks keeps its pick). None when job has no
    table with shifts yet."""
    try:
        tab = project.table(job, "particles")
        if "shift_x_a" not in tab.columns or "shift_y_a" not in tab.columns:
            return None
        cols = ["uid", "shift_x_a", "shift_y_a"] + (["copy"] if "copy" in tab.columns else [])
        t = tab.read(cols)
        tid = np.asarray(t["uid"], np.int64)
        if "copy" in t:                                # symmetry copies: the lowest copy's, as _centres takes its centre
            order = np.lexsort((np.asarray(t["copy"], np.int64), tid))
            t = {k: np.asarray(t[k])[order] for k in cols}
            tid = tid[order]
        tu, first = np.unique(tid, return_index=True)
        if not len(tu):
            return None
        pos = np.clip(np.searchsorted(tu, uids), 0, len(tu) - 1)
        hit = tu[pos] == uids
        sh = np.stack([np.asarray(t["shift_x_a"], np.float64)[first[pos]],
                       np.asarray(t["shift_y_a"], np.float64)[first[pos]]], 1)
        sh[~hit] = 0.0
        sh[~np.isfinite(sh)] = 0.0
        return np.asarray(picked, np.float64) + sh
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError):
        return None


def parent_of(project, qj) -> tuple:
    """(kind, the record or {}, name, its resolution) of the job a poses job's history comes from (a Subtract or
    SymExpand job's: its refinement's)."""
    if qj is None:
        return "none", {}, None, None
    j = project.job(qj)
    while j.type in ("Subtract", "SymExpand") and j.params.get("poses"):
        j = project.job(j.params["poses"])
    if j.type in ("Polish", "CtfRefine") and j.params.get("refine") not in (None, "", 0):
        j = project.job(j.params["refine"])     # its table's poses are the refinement's, its half sets too (a Polish's
        #                                         joint_rounds moved them a little, each particle against its own half's map)
    if j.type in ("ImportParticles", "TomoImportDynamo", "DownloadCZPortal"):     # poses from outside the project
        return "import", {}, j.name, None
    if j.type == "TomoHandPick":            # clicked models: poses are priors from the models, aligned to no reference;
        cand = j.params.get("candidates")   # a review of a candidates job keeps that job's picks: its kind (template /
        if cand not in (None, "", 0):       # import) carries over
            kind, rec, name, res = parent_of(project, cand)
            if kind != "none":
                return kind, rec, name, res
        return "none", {}, j.name, None
    if j.type == "TomoPick":                # by its mode: only a template match aligned every pick to one reference
        mode = str(j.params.get("mode") or "template")
        if mode == "template":
            return "template", {}, j.name, None
        if mode == "star":                  # a RELION particles.star: poses from outside the project
            return "import", {}, j.name, None
        return "none", {}, j.name, None     # blob / spheres / annotations / learned / filament: no reference behind them
    if j.type == "TemplateMatch":                            # every particle matched against one template
        return "template", {}, j.name, None
    s = project.summary_of(j)
    rec = s.get("validation")
    res = s.get("resolution_a")
    if not res:
        rows = [r.get("resolution_a") for r in s.get("class_table") or [] if r.get("resolution_a")]
        res = min(rows) if rows else None
    return ("record", rec, j.name, res) if isinstance(rec, dict) else ("no_record", {}, j.name, res)


def start_info(project, rj=None, src=None, reference_map: str = "", kind: str = "") -> dict:
    """What the first reference was: own_half_maps / cylinder / lattice (kind), or a map of this job's particles
    (same_particles) or of others (other_particles), or one whose source is not known here (external_file, imported_map)."""
    if kind:
        return dict(kind=kind, job=None if rj is None else project.job(rj).name)
    if reference_map:
        return dict(kind="external_file", job=None)
    if rj is None:
        return dict(kind="none", job=None)
    rj = project.job(rj)
    out = dict(kind="imported_map", job=rj.name)
    try:
        maker = next((project.job(n) for n in project.lineage(rj) if project.job(n).type in _MAP_FROM_PARTICLES), None)
        if maker is not None and src is not None and "celUid" in src.parts:
            uid = np.asarray(project.table(maker, "particles").read(["uid"])["uid"], np.int64)
            shared = int(np.isin(src.parts["celUid"].to_numpy(np.int64), uid).sum())
            out.update(kind="same_particles" if shared else "other_particles", particles_in_map=shared, map_of=maker.name)
    except Exception:           # a table gone (purged): not known
        out.update(kind="unknown")
    return out


def _split_lineage(project, j):
    """The split a job's half sets belong to (its record's lineage), or None: no record, or a split redone there."""
    try:
        rec = (project.summary_of(project.job(j)) or {}).get("validation") or {}
    except Exception:
        return None
    if not rec.get("lineage") or rec.get("split") in RESPLITS:
        return None
    return rec["lineage"]


def _fit_reasons(project, pj, qj, split: str, checks: list | None = None) -> list:
    """Per-particle CTF / motion fits made against the half maps of another refinement than these poses' split; the
    fits that were under this split go to checks (when given) as passed."""
    if pj is None:
        return []
    out, names = [], set(project.lineage(qj)) if qj is not None else set()
    mine = _split_lineage(project, qj) if qj is not None else None
    for n in project.lineage(pj):
        a = project.job(n)
        if a.type not in ("CtfRefine", "Polish") or not a.params.get("refine"):
            continue
        r = project.job(a.params["refine"])
        # a fit is under this split when its refinement is behind these poses, or carries the same split (its record's
        # lineage, kept since: CtfRefine / Polish compare each particle with its own half's map) - e.g. the poses of a
        # refinement, its particles CtfRefine'd against the half maps of a later refinement from it with the split kept
        same = r.name in names or (mine is not None and _split_lineage(project, r) == mine)
        if not same or split in RESPLITS or split == "new":
            out.append(_reason("fit_under_other_split", "unknown",
                               f"{a.name} fitted these particles against half maps of {r.name}, which is not this split's "
                               f"history."))
            break
        if checks is not None:
            checks.append(_check("fit_per_half", f"{a.name} ({a.type}) fitted each particle against its own half's "
                                                 f"map of {r.name}, under this split"))
    return out


def assess(project, job, resolution_a=None, box_a=None, qj=None, pj=None, src=None, img=None, half=None, history=None,
           fresh=False, fixed=False, own_half_start=False, start=None, shared=(), lock=None, selection=None, split=None,
           extra=(), band_edge=None, split_how=None) -> dict:
    """The record of a job about to finish: the evidence from its run (arguments) and from the project (the parent's
    record, the fits behind its particles, the split check). split_how: how this job split particles without half sets
    (the reasons' wording; default "split at random")."""
    return decide(dict(evidence(project, job, resolution_a, box_a, qj, pj, src, img, half, history, fresh, fixed,
                                own_half_start, start, shared, lock, selection, split, extra), band_edge=band_edge,
                       split_how=split_how))


def evidence(project, job, resolution_a=None, box_a=None, qj=None, pj=None, src=None, img=None, half=None, history=None,
             fresh=False, fixed=False, own_half_start=False, start=None, shared=(), lock=None, selection=None, split=None,
             extra=()) -> dict:
    """assess()'s evidence dict for decide() (attach_classes: one evidence, one decision per class's crossing)."""
    job = project.job(job)
    kind, rec, name, p_res = parent_of(project, qj)
    h = history or {}
    if split is None:
        split = "new" if qj is None else (h.get("rule") or "kept")
    leaks = {}
    if src is not None and half is not None:
        img_ = np.arange(len(half)) if img is None else img
        leaks = split_leaks(src, img_, half)
        try:                        # a check: never fails the record
            leaks.update(filament_checks(src, img_, half))
        except Exception:
            pass
        leaks.update(near_duplicate_leaks(project, pj, src, img_, half, job=job))
        if (getattr(job, "params", None) or {}).get("keep_duplicates"):
            leaks["duplicates_kept_setting"] = True       # the expert override of jobs.remove_duplicates
    checks = []
    fits = _fit_reasons(project, pj, qj, split, checks)
    q_ = project.job(qj) if qj is not None else None
    if q_ is not None and q_.type == "Polish" and q_.params.get("refine") not in (None, "", 0):
        joint = int(q_.params.get("joint_rounds") or 0)
        fits.append(_reason("poses_from_polish", "note",
                            f"The poses are {q_.name}'s: "
                            + (f"its joint fit's ({joint} rounds: small pose and defocus changes, each particle against "
                               f"its own half's map of {name})" if joint else f"{name}'s at its re-centred boxes")
                            + f", on the half sets of {name}."))
    return dict(job=job.name, resolution_a=resolution_a, box_a=box_a, split=split, parent_kind=kind, parent=rec,
                parent_job=name, parent_res_a=p_res, fresh=fresh, fixed=fixed, own_half_start=own_half_start, start=start,
                shared=shared, lock=lock, selection=selection, leaks=leaks, checks=checks,
                extra=list(extra) + fits)


def fsc_guard_notes(summ: dict) -> list:
    """Notes for a summary whose FSC curves rose again past their crossing (fscset.rise_guard: summary keys fsc_guard -
    the reported set - and fsc_guard_iterations - refine_particles' iterations)."""
    out = []
    g = (summ or {}).get("fsc_guard") or {}
    if not g:                       # a multi-class job: its classes' (the first that rose)
        g = next((v for v in ((summ or {}).get("fsc_guard_classes") or {}).values() if v), {})
    for k in ("corrected", "tight"):
        if k in g:
            r = g[k]
            out.append(_reason("fsc_rises_after_crossing", "note",
                               f"The {k} FSC rises again past its 0.143 crossing ({r.get('peak'):.2f} at "
                               f"{r.get('at_a', 0):.2f} Å): the half maps correlate where they hold no signal (a mask "
                               f"edge, or content given to both); the resolution is read from the curve before it."))
            break
    it = (summ or {}).get("fsc_guard_iterations") or []
    if it:
        out.append(_reason("fsc_guard_iterations", "note",
                           f"In {len(it)} iteration(s) the FSC rose again past its crossing; those shells were left out "
                           f"of the references' FSC weights."))
    return out


def _mask_edge_note(rec: dict, who: str = "") -> dict:
    c, e = rec.get("resolution_core_a"), rec.get("resolution_edge_a")
    nums = f" ({e:.2f} Å in the edge shell, {c:.2f} Å in the core)" if isinstance(c, (int, float)) and \
        isinstance(e, (int, float)) else ""
    return _reason("mask_edge_imprint", "note",
                   f"{who}The corrected FSC in the edge shell of the mask crosses 0.143 well past the FSC in its "
                   f"core{nums}: both half maps can carry the same imprint of the mask's edge, which the "
                   f"phase-randomisation correction does not remove; the core's crossing is the safer reading.")


def _row_mask_edge(row: dict) -> dict | None:
    """A per-class / per-body row's mask-edge record (fscset.class_numbers' digest, with the row's resolutions) when it
    warned, else None."""
    me = row.get("mask_edge") if isinstance(row, dict) else None
    if not isinstance(me, dict) or not me.get("warn"):
        return None
    return dict(me, resolution_core_a=me.get("resolution_core_a", row.get("resolution_mask_core_a")),
                resolution_edge_a=me.get("resolution_edge_a", row.get("resolution_mask_edge_a")))


def _row_name(row: dict) -> str:
    return f"Body {row['body']}" if "body" in row else f"Class {row.get('cls')}"


def mask_edge_notes(summ: dict, rows: bool = True) -> list:
    """A note for a summary whose mask-edge check warned (fscset.mask_edge_check): the edge shell of the tight mask
    crosses 0.143 well past its core, so the gold-standard crossing may hold an imprint of the mask both half maps
    share. Read from the summary's own record (summary key mask_edge) and, with rows, from every per-class / per-body
    row of the summary's lists (fscset.class_numbers in Class3D / ModeMaps / InitialModel class_table rows, MultiBody
    body_fsc, refinement_report's class_fsc, HeteroRefine's class table): one note naming each row that warned. A
    label: it does not change the record's status (the half sets stay apart either way)."""
    summ = summ or {}
    out = []
    top = summ.get("mask_edge")
    if isinstance(top, dict) and top.get("warn"):
        out.append(_mask_edge_note(top))
    if not rows:
        return out
    seen, hits = set(), []
    for v in summ.values():
        if not isinstance(v, list):
            continue
        for row in v:
            rec = _row_mask_edge(row)
            if rec is None:
                continue
            key = ("body", row["body"]) if "body" in row else ("cls", row.get("cls"))
            if key not in seen:
                seen.add(key)
                hits.append((row, rec))
    if len(hits) == 1:
        out.append(_mask_edge_note(hits[0][1], f"{_row_name(hits[0][0])}: "))
    elif hits:
        names = ", ".join(_row_name(r) for r, _ in hits)
        out.append(_reason("mask_edge_imprint", "note",
                           f"{names}: the corrected FSC in the edge shell of each one's mask crosses 0.143 well past "
                           f"the FSC in its core: both half maps can carry the same imprint of the mask's edge, which "
                           f"the phase-randomisation correction does not remove; the core's crossing is the safer "
                           f"reading."))
    return out


# (synthetic tests: the half-map FSC crossing read up to about one shell finer than the crossing against the truth at
# high signal-to-noise)
MULTI_POSE_NOTE = ("Multi-pose insertion (anneal_iters): each particle went into its half map at several weighted poses "
                   "chosen against that half's own reference. At high signal-to-noise the half-map FSC can read up to "
                   "about one shell finer than the map's true resolution.")


def multi_pose_notes(summ: dict) -> list:
    """A note for a refinement whose maps were made with annealed multi-basin marginalisation (summary key anneal:
    refine_particles.last_anneal; a run in which the option turned itself off has none)."""
    recs = (summ or {}).get("anneal") or []
    if any(isinstance(r, dict) and not r.get("skipped") for r in recs):
        return [_reason("multi_pose_insertion", "note", MULTI_POSE_NOTE)]
    return []


NOT_A_TEST = "not a test: the crossing lies in or near the band the halves shared"
_NOT_A_TEST_CODES = ("fsc_in_shared_band", "fsc_near_shared_band", "band_edge_disagrees")


def resolution_note(rec: dict | None) -> str | None:
    """NOT_A_TEST when the record says the FSC crossing lies inside the band the halves shared (fsc_in_shared_band),
    within SHARED_MARGIN_SHELLS of it (fsc_near_shared_band) or carried past it by that band's correlation (the
    band-edge check crossing coarser: band_edge_disagrees): the number is kept for reference, but it does not test the
    map (InitialModel on pure noise reported 10.7 - 14.8 A, its FSC 0.5 to any truth 101 - 111 A). None
    otherwise."""
    if isinstance(rec, dict) and any(r.get("code") in _NOT_A_TEST_CODES for r in rec.get("reasons") or ()):
        return NOT_A_TEST
    return None


_RES_KEYS = ("resolution_solvent_mask_a", "resolution_a", "resolution_corrected_a")


def pick_band_edge(cands: list, box_a, res) -> dict | None:
    """The band-edge check among cands made about this crossing (its reported_shell = round(box_a / res)); None
    without one."""
    try:
        k = int(round(float(box_a) / float(res)))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return next((b for b in cands if isinstance(b, dict) and b.get("reported_shell") == k), None)


def _conservative(edges: list) -> dict:
    """Of several checks about one crossing, the least favourable (left-censored, else the coarsest crossing)."""
    return min(edges, key=lambda b: (b.get("censored") != "left", b.get("crossing_shell") is None,
                                     b.get("crossing_shell") or 0))


def job_band_edge(summ: dict, box_a, res) -> dict | None:
    """The band-edge check behind a job's own crossing res: the summary's (one model: report_halves' band_edge);
    for a job that reports its best class / body, the check of every row (class / body) whose own resolution is res -
    each needs its own (a row without one, or with one about another crossing: None), the least favourable is taken.
    A sibling's check never stands in for a row."""
    top = pick_band_edge([(summ or {}).get("band_edge")], box_a, res)
    if top is not None:
        return top
    try:
        r = float(res)
    except (TypeError, ValueError):
        return None
    rows = [x for v in (summ or {}).values() if isinstance(v, list) for x in v if isinstance(x, dict)
            and any(isinstance(x.get(k), (int, float)) and abs(float(x[k]) - r) < 1e-3 for k in _RES_KEYS)]
    if not rows:
        return None
    edges = [pick_band_edge([x.get("band_edge")], box_a, res) for x in rows]
    return None if any(e is None for e in edges) else _conservative(edges)


def row_band_edge(summ: dict, row: dict, box_a, res) -> dict | None:
    """One class's / body's own band-edge check (attach_classes): the row's, or the per-class list entry with the same
    cls / body number; never a sibling's at the same crossing."""
    ident = [(k, row[k]) for k in ("cls", "body") if k in row]
    own = [row.get("band_edge")]
    for v in (summ or {}).values():
        if isinstance(v, list):
            own += [x.get("band_edge") for x in v if isinstance(x, dict) and x is not row and ident
                    and all(x.get(k) == i for k, i in ident)]
    return pick_band_edge(own, box_a, res)


def row_mask_edge(summ: dict, row: dict) -> dict | None:
    """One class's / body's own mask-edge record when it warned (attach_classes): the row's, or the per-class list
    entry with the same cls / body number (HeteroRefine pops class_fsc into its table rows; refinement_report keeps
    it); never a sibling's."""
    own = _row_mask_edge(row)
    if own is not None:
        return own
    ident = [(k, row[k]) for k in ("cls", "body") if k in row]
    for v in (summ or {}).values():
        if isinstance(v, list) and ident:
            for x in v:
                if isinstance(x, dict) and x is not row and all(x.get(k) == i for k, i in ident):
                    r = _row_mask_edge(x)
                    if r is not None:
                        return r
    return None


def attach(project, job, summ: dict, log=print, **evidence) -> dict:
    """assess() into summ["validation"]; a compromised job's reason also among its warnings. A label must not lose a
    finished refinement: if it cannot be made, the job says unknown. FSC curves that rose again past their crossing
    (summ's fsc_guard) are notes in it. The band-edge check of the crossing (needed for verified past a shared band) is
    taken from summ unless given (band_edge)."""
    try:
        if "band_edge" not in evidence:
            evidence["band_edge"] = job_band_edge(summ, evidence.get("box_a"), evidence.get("resolution_a"))
        have = {r.get("code") for r in evidence.get("extra", ())}
        evidence = dict(evidence, extra=list(evidence.get("extra", ()))
                        + [r for r in fsc_guard_notes(summ) + multi_pose_notes(summ) + mask_edge_notes(summ)
                           + pad1_reasons(summ) if r["code"] not in have])
        rec = assess(project, job, **evidence)
    except Exception as e:
        log(f"[validation] could not make the record ({type(e).__name__}: {e})")
        rec = dict(version=VERSION, status="unknown", summary="The half-set record could not be made.",
                   reasons=[_reason("record_failed", "unknown", f"{type(e).__name__}: {e}")], split="unknown",
                   scope="gold_standard", start=None, shared_reference_a=None, shared=[], helical_lock=None, parent=None,
                   lineage=None)
    summ["validation"] = rec
    log(f"[validation] {status_text(rec)}")
    if rec["status"] == "compromised":
        summ["warnings"] = [rec["summary"]] + list(summ.get("warnings") or [])
    return rec


def _failed(e) -> dict:
    return dict(version=VERSION, status="unknown", summary="The half-set record could not be made.",
                reasons=[_reason("record_failed", "unknown", f"{type(e).__name__}: {e}")], split="unknown",
                scope="gold_standard", start=None, shared_reference_a=None, shared=[], helical_lock=None, parent=None,
                lineage=None)


def attach_classes(project, job, summ: dict, table: list, log=print, res_key: str = "resolution_solvent_mask_a",
                   **evidence_) -> dict:
    """One record per class of a multi-class job (HeteroRefine): each class's own FSC crossing against the shared band,
    so one class's fine crossing cannot qualify another's. Each row of `table` (with particles) gets its record as
    row["validation"] (status, summary, reasons); the job's own record (summ["validation"]) is the least favourable
    class's, with every class's status in its `classes`. A class without a usable crossing is unknown, never verified.
    evidence_: as attach(), without resolution_a (split_how: as assess()'s)."""
    import math
    evidence_.pop("resolution_a", None)
    evidence_.pop("band_edge", None)
    split_how = evidence_.pop("split_how", None)
    try:
        evidence_["extra"] = (list(evidence_.get("extra", ())) + fsc_guard_notes(summ)
                              + mask_edge_notes(summ, rows=False)     # (each class's own: below, per row)
                              + pad1_reasons(summ))
    except Exception as e:          # a label: never fails the job
        log(f"[validation] FSC guard notes left out ({type(e).__name__}: {e})")
    fail = None
    try:
        ev = evidence(project, job, **evidence_)
    except Exception as e:
        log(f"[validation] could not make the record ({type(e).__name__}: {e})")
        ev, fail = None, _failed(e)
    recs = []
    for row in table:
        if not row.get("particles"):
            continue
        res = row.get(res_key)
        ok = isinstance(res, (int, float)) and math.isfinite(res) and res > 0
        if ev is None:
            rec = fail
        else:
            extra = list(ev.get("extra", ()))
            if not ok:
                extra.append(_reason("no_fsc_crossing", "unknown", f"Class {row['cls']} has no usable FSC crossing: "
                                                                   f"its half-set independence was not tested."))
            be = row_band_edge(summ, row, ev.get("box_a"), res) if ok else None
            me = row_mask_edge(summ, row)                   # this class's own mask-edge check, never a sibling's
            if me is not None and "mask_edge_imprint" not in {r.get("code") for r in extra}:
                extra.append(_mask_edge_note(me, f"Class {row['cls']}: "))
            rec = decide(dict(ev, resolution_a=res if ok else None, extra=extra, band_edge=be, split_how=split_how))
        row["validation"] = dict(status=rec["status"], summary=rec["summary"], reasons=rec["reasons"],
                                 shared_reference_a=rec.get("shared_reference_a"))
        recs.append((row, rec))
        log(f"[validation] class {row['cls']}: {status_text(rec)}")
    if not recs:                    # no class with particles: no crossing to test
        extra = list(evidence_.pop("extra", ())) + [_reason("no_fsc_crossing", "unknown", "No class has particles: "
                                                            "half-set independence was not tested.")]
        return attach(project, job, summ, log=log, extra=extra, split_how=split_how, **evidence_)
    row, worst = max(recs, key=lambda x: (_RANK[x[1]["status"]], x[0].get("particles") or 0))
    rec = dict(worst, summary=f"Class {row['cls']} (the least favourable of {len(recs)}): {worst['summary']}",
               per_class=True, classes=[dict(cls=r["cls"], status=v["status"], summary=v["summary"]) for r, v in recs])
    summ["validation"] = rec
    bad = [f"class {r['cls']}: {v['summary']}" for r, v in recs if v["status"] == "compromised"]
    if bad:
        summ["warnings"] = ["Half sets compromised in " + "; ".join(bad)] + list(summ.get("warnings") or [])
    return rec


NOT_ASSESSED = "Half-set separation not assessed"


def not_assessed(summ: dict, why: str, source=None, project=None) -> dict:
    """A map job without a half-set record says so (summary key validation_scope, shown in its FSC card and the report)
    instead of showing nothing: why = what this job type does not track. source: the job whose half maps it works on
    (Sharpen, DensityModify): that job's own status is quoted, not taken over."""
    out = dict(assessed=False, status="not_assessed", summary=f"{why}")
    if source is not None and project is not None:
        try:
            c = carried(project, source)
            if c is None:
                j = project.job(source)
                c = dict(job=j.name, status=None, summary="")
            out["source"] = dict(job=c.get("job"), status=c.get("status"), summary=c.get("summary") or "")
        except Exception:           # a label: never fails the job
            pass
    summ["validation_scope"] = out
    return out


DENMOD_STEP = ("Density modification works on these half maps; each half is modified alone and its per-shell weights are "
               "fitted against the other half's input (the cross-validated FSC).")
SHARPEN_STEP = "Sharpening filters both halves with one FSC-derived filter."
_MODIFIED_HALVES = ("{name}'s half maps are density-modified (each fitted against the other half's input): they are not "
                    "independent reconstructions, so no half-set record is carried past it.")


def source_record(project, ref, cls: int = 0) -> tuple:
    """The half-set record behind the half maps of map job ref (class cls; ref may be "job:class"): (job holding it,
    the record - a class's own where the job keeps one per class -, the class, None), or (None, None, 0, why) when
    there is none to carry. Walk: a Sharpen's half maps are its refinement's (jobinputs.map_paths), so it is followed
    to `refine`; a job with a record (a refinement, or a map job that carried one: VolumeTools, Sharpen, RefineChain)
    ends the walk; a DensityModify's halves are modified (not independent) and every other job without a record
    (ImportMap, VolumeTools that combined halves, jobs from before the record, tomography) ends it with nothing."""
    from .jobinputs import map_class, parse_ref
    from .project import class_table, has_classes
    jr, k = parse_ref(ref)
    j, cls, seen = project.job(jr), int(k or cls or 0), set()
    while j.id not in seen:
        seen.add(j.id)
        if j.type == "DensityModify":
            return None, None, 0, _MODIFIED_HALVES.format(name=j.name)
        if j.type == "Sharpen" and j.params.get("refine") not in (None, ""):
            cls = int(j.params.get("cls") or 0)
            j = project.job(j.params["refine"])
            continue
        s = project.summary_of(j) or {}
        rec = s.get("validation")
        if not (isinstance(rec, dict) and rec.get("status") in HEADLINE):
            return None, None, 0, None
        multi = has_classes(j) or int((j.params or {}).get("n_models") or 1) > 1 or len(class_table(s)) > 1
        if not multi:
            return j, rec, 0, None
        # several maps: only the chosen class's own record (its own crossing) speaks for its half maps - never the
        # job's record (the least favourable class's, or one for all models) nor a sibling's
        kk = map_class(j, cls, s)
        row = next((r for r in class_table(s) if kk and r.get("cls") == kk and isinstance(r.get("validation"), dict)
                    and r["validation"].get("status") in HEADLINE), None)
        if row is None:
            return None, None, 0, (f"Class {kk} of {j.name} has no half-set record of its own (the job's record is "
                                   f"not about that class's half maps alone), so none is carried.")
        return j, row["validation"], kk, None
    return None, None, 0, None


def _job_label(project, ref) -> str:
    """'015 3D refinement': a job's number and its type's plain name."""
    j = project.job(ref)
    try:
        from .uimeta import display_name
        t = display_name(j.type)
    except Exception:               # a label only
        t = j.type
    return f"{j.id:03d} {t}"


def inherited(summ: dict, project, source, step: str, why: str, cls: int = 0, job=None, log=print) -> dict:
    """A map job that only post-processes another job's half maps (DensityModify, Sharpen, VolumeTools keeping the
    halves) carries the half-set record of the job those half maps come from (source_record), as summ["validation"]:
    that record's status, summary, reasons and checks - never upgraded, a compromised or unknown source stays so -
    with carried_from / carried_label naming it, `step` what this job did to the halves and `steps` the map jobs
    between (this one last). Resolved here, at the job's end (pages never walk the project). Nothing to carry
    (imported half maps, jobs from before the record, density-modified halves): not_assessed(summ, why) as before."""
    stop = None
    try:                            # a label: never fails the job (a lookup gone wrong, a malformed stored record)
        out, stop = _carry(project, source, step, cls, job)
    except Exception as e:
        log(f"[validation] no record carried ({type(e).__name__}: {e})")
        out = None
    if out is None:
        return not_assessed(summ, why + (f" {stop}" if stop else ""), source=source, project=project)
    summ["validation"] = out        # (built whole before anything is written)
    log(f"[validation] {status_text(out)}")
    if out["status"] == "compromised":
        summ["warnings"] = [f"Record of {out['carried_label']}: {out['summary']}"] + list(summ.get("warnings") or [])
    return out


def _carry(project, source, step: str, cls: int, job) -> tuple:
    """inherited()'s record and None, or (None, why there is none / None)."""
    j, rec, k, stop = source_record(project, source, cls)
    if rec is None:
        return None, stop
    origin = rec.get("carried_from") or j.name
    label = rec.get("carried_label") or _job_label(project, origin)
    mine = dict(job=project.job(job).name, text=step) if job is not None else dict(text=step)
    out = dict(version=VERSION, status=rec["status"], summary=rec.get("summary", ""),
               reasons=[dict(r) for r in rec.get("reasons") or ()], checks=[dict(c) for c in rec.get("checks") or ()],
               scope=rec.get("scope", "gold_standard"), shared_reference_a=rec.get("shared_reference_a"),
               shared=list(rec.get("shared") or ()), start=rec.get("start"), carried_from=origin, carried_label=label,
               carried_class=(rec.get("carried_class") or k or None), via=None if j.name == origin else j.name,
               step=step, steps=[dict(s) for s in rec.get("steps") or ()] + [mine])
    if rec.get("chosen_by"):
        out["chosen_by"] = rec["chosen_by"]
    return out, None


def steps_text(v: dict) -> str:
    """Every step a carried record went through (inherited's `steps`, in order, each with its caveat: '<job>: <what
    it did>'); the job's own `step` for a record without them; '' for a record not carried."""
    st = [x for x in (v or {}).get("steps") or () if isinstance(x, dict) and x.get("text")]
    if not st:
        return (v or {}).get("step") or ""
    return " ".join((f"{x['job']}: " if x.get("job") else "") + str(x["text"]) for x in st)


def headline(v: dict) -> str:
    """A record's headline, naming the job whose record it is when carried (inherited): 'Half sets kept apart
    (record of 015 3D refinement)'."""
    h = HEADLINE.get((v or {}).get("status"), "")
    if h and v.get("carried_label"):
        h += f" (record of {v['carried_label']}" + (f", class {v['carried_class']}" if v.get("carried_class") else "") + ")"
    return h


def status_text(v: dict) -> str:
    """'<headline>. <summary>' - the one line every place that shows a record in words uses (Checks, run log,
    methods): the stored status value ("verified") is never shown as such."""
    h = headline(v) or str((v or {}).get("status") or "")
    st = str((v or {}).get("summary") or "")
    return f"{h}. {st}" if st else h


def short(status) -> str:
    """A status in a compact cell (SHORT), the stored value only when it is none of the three."""
    return SHORT.get(status, str(status or ""))


def carried(project, ref) -> dict | None:
    """A job's status for a job that takes its result elsewhere (ExportParticles); None without a record: no claim."""
    if ref in (None, "", 0):
        return None
    j = project.job(ref)
    while j.type in ("Select", "ParticleSets"):
        if j.type == "ParticleSets":                # the poses it kept (none: a join of different lineages, no claim)
            if not j.params.get("poses"):
                return None
            j = project.job(j.params["poses"])
            continue
        if not j.params.get("source"):
            break
        j = project.job(j.params["source"])
    cls = 0
    if j.type == "CtfRefine" and j.params.get("refine"):       # its table's poses are the refinement's
        from .ctfrefine import class_output
        cls = int(j.params.get("cls") or 0) if class_output(j) else 0    # (one class's particles: that class's record)
        j = project.job(j.params["refine"])
    kind, rec, name, _ = parent_of(project, j)
    if kind != "record":
        return dict(job=name, status="unknown", summary=f"Poses of {name}: their half-set history is not known here.",
                    reasons=[]) if kind in ("import", "template") else None
    row = next((r for r in project.summary_of(j).get("class_table") or [] if cls and isinstance(r, dict)
                and int(r.get("cls", -1)) == cls and isinstance(r.get("validation"), dict)), None)
    if row is not None:                             # (HeteroRefine: one record per class, attach_classes)
        rec = dict(row["validation"], lineage=row["validation"].get("lineage", rec.get("lineage")))
    return dict(job=name, status=rec.get("status"), summary=rec.get("summary"), reasons=rec.get("reasons", []),
                lineage=rec.get("lineage"), shared_reference_a=rec.get("shared_reference_a"),
                **({"cls": cls} if row is not None else {}))


def report_line(summary: dict) -> str:
    """The sentence of a job's half-set status for methods.md; empty without a record."""
    v = summary.get("validation")
    if not isinstance(v, dict) or v.get("status") not in HEADLINE:
        sc = summary.get("validation_scope")
        if isinstance(sc, dict) and sc.get("assessed") is False:
            return f"{NOT_ASSESSED}: {sc.get('summary', '')}"
        return ""
    out = f"{headline(v)}: {v.get('summary', '')}"
    st = steps_text(v)
    return out + (f" {st}" if st else "")
