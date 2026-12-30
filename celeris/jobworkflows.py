# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Workflows (docs/workflows.md): a set of jobs saved under a name - their types, each job's settings as preset-like
partial values, the edges between them and the inputs from outside as named slots - and applied again to other inputs
(this project or another), every job queued through the ordinary path (jobs.new_job + the queue), queued on the jobs
before it as "Then: X" does. Kept as plain data and checked like presets.

A workflow (as stored):

    name, description, version (FORMAT)
    slots   [{name, doc, from, types}]   the inputs from outside: name ("particles", "map", ...), what it was made from;
                                         types (optional): only these job types (a built-in's "a finished Sieve")
    jobs    [{key, type, version, label, preset, values, ask, choose, inputs, from}]   in the order they are made
        key      a short name in this workflow ("class2d", "refine3d_2"): what edges and overrides use
        values   the settings it sets (jobpresets.check reads them: a renamed setting is left out and reported, never an
                 error); a job type's settings version is kept per job so its migrate upgrades them
        preset   a preset of the type by name whose values go under `values` (the built-in workflows use them)
        ask      settings the user sets when applying it (a symmetry, a movie folder)
        choose   class choices of an internal input (classes / cls / reference_class: Refine3D on class 2 of the
                 Class3D before it), kept only when that input is inside the workflow
        inputs   {input or job-naming setting: edge | [edges]}; edge = {"job": key} (a job before it here),
                 {"slot": name} (from outside), {"special": "decoy"} (or "none" for an optional poses input: from
                 the reference map alone); an edge may carry "cls" (class of that job)
        label    the job's label when applied (with the apply's label prefix); from = the job it was saved from

Saving (capture): the jobs chosen (the rail's flow focus, a selection, a job and everything made from it) in the order
they depend on each other; each job's settings that differ from its type's defaults (jobpresets.non_default: settings
naming jobs, classes or files are kept out exactly as for presets), without `gpus` (where it runs is the apply's and
the queue's choice) and without values its context gave (stain.defaults, the sample's sizes: the target project's
context gives them again); a setting naming a file of the project (an Import's movies) becomes `ask`. Inputs made by a
job of the set are edges, the others slots - one slot per job outside, so a particles input and the poses that came with
it (stored apart by jobinputs.apply) are one slot again, as the user chose them, and a Curate's micrographs one slot.

Applying: the slots' jobs (and "job:class" references), optional settings per job key ("*": every job that has the
setting), a label prefix and a lane; `plan` previews it (settings each job gets, where from, what is missing), `apply`
makes every job (preset values under the workflow's under the given; the sample's sizes under all of it; stain defaults
by new_job), then queues them; when one cannot be made none is queued (the ones made go to the Trash). No job is made
later: a job taking the particles or poses of a job whose particles are decided when it runs (jobinputs.AFTER_RUN: a
Sieve) needs that job finished, so a workflow ends at such a job and another takes it as a slot (_slot_refs refuses it
unfinished; "Movies to a sieve, unattended" then "Sieved particles to a sharpened map"). Places: built-in
(BUILTIN), the user's ~/.config/celeris/workflows.yaml (CELERIS_WORKFLOWS; beside presets.yaml), project.json
"workflows".
"""
from __future__ import annotations

import copy
import dataclasses
import os
import re

from . import pathmap
from . import jobpresets as jp

FORMAT = 1                      # the workflow format's version (each job keeps its settings version too)
_NOT_KEPT = ("gpus", "particle_format", "micrograph_format")   # where it runs / the project's disk format (stored resolved): never baked in
_CLASS_FIELDS = ("classes", "cls", "reference_class", "template_classes")
_SKIP_PARAMS = ("live", "rejected_of", "child_of")    # jobs another job made or a Live session runs: not saved

# ------------------------------------------------------------------------------------------------- built-in workflows
# The tutorial's chain after 2D (tutorial.build_chain reads "2D classes to a sharpened map" for its last stages, so the
# tutorial and this workflow cannot drift apart): the class choice is the user's (Select waits), the symmetry is stated
# by the user (ask), never applied unless the user states it.
# Subtomogram averaging after picking (docs/guide-sta.md "The straight route"): RELION 5's tutorial route with a first
# map from the picks alone (TomoRefine3D global search, RELION's Refine3D/job012), measured on its HIV-1 Gag data.
# sym and diameter_a asked once per job that has them ("*" in an apply).
# The last block (tilt CTF, polish, re-extraction, refinement with local motion) is repeated (TOMO_ROUNDS): each round's
# tilt fits use the previous round's final map. Rounds 1 by default, 2 - 4 opt-in on the workflow's page (a second
# round: +30-60 min, neutral on HIV; records/benchmarks/sta-tilt-fit-rounds.md):
# EMPIAR-10499 (65 in-cell series, no gold; sta-public case B, replays of its C-def s0 jobs) fits the tilts of round 1
# against the 9.3 A bin-1 map (616 tilts fitted, 417 not confirmed) and ends at 5.11 A, map-model 6-4.5 / 4.5-3.5 A
# 0.424 / 0.093; round 2 fits them against that map (944 fitted, 95 not confirmed) and ends at 4.35 A, 0.578 / 0.299.
# HIV-1 CA (development, its tilts fitted against a 4.1 A map in round 1): 3.480 / 3.498 A in RELION's mask, model
# 4.5-3.5 A 0.480 / 0.490 - neutral to slightly positive. Round 3 on case B: +0.013 at 6-4.5 A.
TOMO_ROUNDS = dict(keys=["ctf2", "polish2", "extract1b", "final"], rounds=1, max=4, carry={"refine1": "final"},
                   doc="tilt CTF and alignment fits against the last map, re-extraction and refinement with local "
                       "motion, repeated")
TOMO_TAIL: list[dict] = [
    dict(key="extract6", type="TomoExtract", preset="Bin 6 for a first map", inputs=dict(picks={"job": "pick"})),
    dict(key="denovo", type="TomoRefine3D", preset="De novo from picks (bin 6)", ask=["sym", "diameter_a"],
         inputs=dict(stacks={"job": "extract6"})),
    dict(key="extract2", type="TomoExtract", preset="Bin 2 for refinement", inputs=dict(picks={"job": "denovo"})),
    dict(key="refine2", type="TomoRefine3D", preset="Bin 2 from picks", ask=["sym", "diameter_a"],
         inputs=dict(stacks={"job": "extract2"}, reference={"job": "denovo"})),
    dict(key="ctf1", type="TomoCtfRefine", inputs=dict(stacks={"job": "refine2"})),
    dict(key="polish1", type="TomoPolish", inputs=dict(stacks={"job": "refine2"}, tilts={"job": "ctf1"})),
    dict(key="extract1", type="TomoExtract", preset="Bin 1 for high resolution",
         inputs=dict(picks={"job": "refine2"}, tilts={"job": "polish1"})),
    dict(key="refine1", type="TomoRefine3D", preset="Bin 1 from a bin-2 refinement", ask=["sym", "diameter_a"],
         inputs=dict(stacks={"job": "extract1"}, reference={"job": "refine2"})),
    dict(key="ctf2", type="TomoCtfRefine", inputs=dict(stacks={"job": "refine1"})),
    dict(key="polish2", type="TomoPolish", values=dict(max_grid=2), inputs=dict(stacks={"job": "refine1"},
                                                                                  tilts={"job": "ctf2"})),
    dict(key="extract1b", type="TomoExtract", preset="Bin 1 for high resolution", values=dict(crop=224),
         inputs=dict(picks={"job": "refine1"}, tilts={"job": "polish2"})),
    dict(key="final", type="TomoRefine3D", preset="Bin 1 with local motion", ask=["sym", "diameter_a"],
         inputs=dict(stacks={"job": "extract1b"}, reference={"job": "refine1"})),
]

AMYLOID_2D = "Amyloid movies to 2D classes"
AMYLOID_3D = "Amyloid 2D classes to a helical map"
UNATTENDED = "Movies to a sieve, unattended"            # its Sieve's page offers SIEVE_TAIL first (suggest_next)
SIEVE_TAIL = "Sieved particles to a sharpened map"

BUILTIN: list[dict] = [
    dict(name="2D classes to a sharpened map",
         description="Choose the good 2D classes, then ab initio, refinement and sharpening, as the tutorial does. You "
                     "state the symmetry (it is never chosen for you).",
         version=FORMAT,
         slots=[dict(name="class2d", doc="the 2D classification whose good classes you choose")],
         jobs=[dict(key="select", type="Select", values=dict(mode="wait"), inputs=dict(source={"slot": "class2d"})),
               dict(key="initial", type="InitialModel", ask=["sym"],
                    inputs=dict(class2d={"job": "select"})),
               dict(key="refine", type="Refine3D", ask=["sym"],
                    inputs=dict(particles={"job": "initial"})),
               dict(key="sharpen", type="Sharpen", inputs=dict(refine={"job": "refine"}))]),
    dict(name="Small particle: re-centred re-extraction to ab initio",
         description="For a small particle (a mask of 180 Å or less, about 150 kDa or less): choose the good 2D "
                     "classes, cut their particles again from the micrographs at the micrographs' pixel size (no "
                     "binning), each box re-centred on the particle's 2D alignment, then ab initio in the high "
                     "resolution band and a refinement from it. You state the symmetry (it is never chosen for you). "
                     "On streptavidin (EMPIAR-10641, 53 kDa, D2) the same picks at their picked centres gave no right "
                     "ab initio map in 2 seeds of any setting; re-centred this way (0.8 A/px) the default ab initio "
                     "was right on 1 of 2 seeds and the high band's direct route on 2 of 4.",
         version=FORMAT,
         slots=[dict(name="class2d", doc="the 2D classification of the particles (a binned extraction is fine)")],
         jobs=[dict(key="select", type="Select", values=dict(mode="wait"), inputs=dict(source={"slot": "class2d"})),
               dict(key="extract", type="Extract", inputs=dict(picks={"slot": "class2d"}, select={"job": "select"})),
               dict(key="initial", type="InitialModel", values=dict(band="high"), ask=["sym"],
                    inputs=dict(class2d={"job": "extract"})),
               dict(key="refine", type="Refine3D", ask=["sym"], inputs=dict(particles={"job": "initial"}))]),
    dict(name="Filament segments to helical symmetry",
         description="For filament segments whose helical symmetry is not known: the layer lines of the 2D classes "
                     "indexed (a Helical symmetry job on the segments: a symmetry chosen on its page before the map "
                     "search runs is tried first), an ab initio map and a refinement without symmetry (C1) to 8 Å, a "
                     "second Helical symmetry job searching the C1 map with the first job's candidates, then the "
                     "helical refinement with the symmetry the search holds, through its Helical symmetry from input "
                     "(the map search waits for the first job: if that fails, so does the search - run Helical "
                     "symmetry on the C1 map alone then). "
                     "When the C1 map does not resolve the rise, the search first refines k subunits as one (a coarse "
                     "operator coarser than the map's resolution), searches that map again among the coarse "
                     "operator's k fine candidates, and then refines with the fine one. When the C1 map is coarser "
                     "than 10 Å, or when neither the search's best nor any correlation peak of the map lies on a "
                     "layer-line lattice, the helical refinement starts from the best layer-line lattice (the chosen "
                     "one when a symmetry was chosen on the first job). The search queues these "
                     "refinements itself when it has finished (then_refine). You give the 2D classification of the "
                     "segments (or a selection of its good classes).",
         version=FORMAT,
         slots=[dict(name="class2d", doc="the 2D classification of the filament segments, or a Select of its good "
                                         "classes")],
         # (the layer lines only, and the map search only: what the HelicalIndex -> HelicalSearch pair of this workflow
         # ran when its TMV / MAVS numbers in docs/guide-helical.md were measured)
         # The helical tutorial (tutorial._helical_chain) repeats initial -> refine_c1 -> search by hand: a change here
         # (e.g. the 8 A limit) is made there too. It differs on purpose: its screw is stated, so the search gets the
         # point group and no index job, and runs with then_refine off (a check to read; its refinements start from
         # the stated screw).
         jobs=[dict(key="index", type="HelicalSymmetry", values=dict(scan="off"),
                    inputs=dict(segments={"slot": "class2d"})),
               dict(key="initial", type="InitialModel", values=dict(sym="C1"), inputs=dict(class2d={"slot": "class2d"})),
               # the C1 refinement to 8 A: TMV's full-resolution C1 map (3.7 A) showed the 1-start groove, not the
               # lattice (the search's best 23.0 A / 3.2 deg), its 8 A one the lattice point 16 x the generator
               dict(key="refine_c1", type="Refine3D", values=dict(sym="C1", max_res_a=8.0),
                    inputs=dict(particles={"job": "initial"})),
               dict(key="search", type="HelicalSymmetry", values=dict(then_refine="auto", map_layer_lines=False),
                    inputs=dict(map={"job": "refine_c1"}, index={"job": "index"}))]),
    # Amyloid filaments in two workflows (docs/guide-helical.md "Amyloids"): the initial model reads the finished
    # 2D classes when it is made, so a workflow ends at the Class2D and the second takes it as a slot
    dict(name=AMYLOID_2D,
         description="Amyloid filaments (tau, alpha-synuclein, amyloid-beta, transthyretin) from movies to 2D classes: "
                     "import, motion and CTF, traced filaments of the width you give, the segments twice (long boxes "
                     "for the initial model, boxes for the refinement) and 2D classes of the long ones, masked to the "
                     "filament's width. You give the movies, the pixel size, voltage, spherical aberration, total "
                     "dose, gain and the filament width. Its next step is Amyloid 2D classes to a helical map.",
         version=FORMAT, slots=[],
         jobs=[dict(key="import", type="Import", ask=["movies"]),
               dict(key="motion", type="MotionCtf", ask=["apix", "kv", "cs_mm", "dose_total", "gain", "bin"],
                    inputs=dict(movies={"job": "import"})),
               dict(key="pick", type="Pick", preset="Filaments (traced)", ask=["filament_width_a"],
                    inputs=dict(micrographs={"job": "motion"})),
               dict(key="long", type="Extract", preset="Amyloid segments in long boxes",
                    inputs=dict(picks={"job": "pick"})),
               dict(key="segments", type="Extract", preset="Amyloid segments to refine (Nyquist ~3.6 Å)",
                    inputs=dict(picks={"job": "pick"})),
               dict(key="class2d", type="Class2D", preset="Amyloid segments (long boxes, tube from the filament width)",
                    inputs=dict(particles={"job": "long"}))]),
    dict(name=AMYLOID_3D,
         description="The 2D classes of amyloid segments in long boxes to a helical map: the amyloid initial model "
                     "(cross-section, crossover and twist measured from the classes you name in use_classes - the ones "
                     "that show the filament turning, as a Select of them would give - or, left empty, from every "
                     "class holding enough segments), then, queued by it once it has "
                     "measured the twist, the helical refinement of the segments to refine (with the pseudo-2_1 "
                     "screw when you state two protofilaments) and a sharpening. You give the classes, the hand and the number "
                     "of protofilaments (the last two are never detected).",
         version=FORMAT,
         slots=[dict(name="class2d", doc="the 2D classification of the long segments (or a Select of its classes)"),
                dict(name="segments", doc="the extraction of the same picks at the refinement's box", types=["Extract"])],
         jobs=[dict(key="amyloid", type="AmyloidInitialModel", values=dict(then_refine="helical"),
                    ask=["use_classes", "hand", "protofilaments", "crossover_a"],
                    inputs=dict(class2d={"slot": "class2d"}, particles={"slot": "segments"}))]),
    dict(name="Movies to 2D classes",
         description="Import, motion and CTF, blob picking, extraction and 50 2D classes. You give the movies, the pixel "
                     "size and the particle diameter.",
         version=FORMAT, slots=[],
         jobs=[dict(key="import", type="Import", ask=["movies"]),
               dict(key="motion", type="MotionCtf", ask=["apix", "dose_total", "gain"],
                    inputs=dict(movies={"job": "import"})),
               dict(key="pick", type="Pick", ask=["diameter_a"], inputs=dict(micrographs={"job": "motion"})),
               dict(key="extract", type="Extract", inputs=dict(picks={"job": "pick"})),
               dict(key="class2d", type="Class2D", values=dict(n_classes=50),
                    inputs=dict(particles={"job": "extract"}))]),
    # Route B2 of the unattended-chain study (records/benchmarks/auto-chain.md, its sibling
    # auto-chain-rescore-relion.md; driver scripts/autochain_run.py), in two workflows: which particles a Sieve
    # keeps is known only when it has run (jobinputs.AFTER_RUN), so a job taking them cannot be made at apply. Every
    # job at its defaults but what a user states (acquisition, gain, binning, the pick diameter, the symmetry),
    # InitialModel on the Class2D job itself (every particle it classified, start auto: no 2D class choice, no automatic
    # selection), Sieve on the first refinement, then (second workflow, one click on the Sieve's page: Next) the
    # refinement at the Sieve's particles and poses and Sharpen. One run per data set, one RTX A5000; map-model FSC 0.5
    # against the deposited model (read from 20 A inward), the job's own corrected masked FSC 0.143 in brackets,
    # particles of the final refinement; route A (the same without Sieve and the second refinement) after the slash:
    #   EMPIAR-10204 (24 movies, RELION tutorial subset, D2)   2.980 A (2.99) 4,770  / A 2.981 A 5,626
    #   EMPIAR-10025 (20 movies, tutorial subset, D7)          2.961 A (2.94) 7,872  / A 2.969 A 12,922
    #   EMPIAR-10028 (100 movies, 80S ribosome, C1)            4.101 A (3.92) 11,696 / A 4.095 A 13,767
    #   EMPIAR-10345 (100 movies, integrin with Fabs, C1)      6.229 A (6.15) 15,042 / A 7.858 A 34,759
    #   EMPIAR-10444 (100 movies, CALHM1 channel, C8)          7.602 A (3.32) 79,802 / A 7.663 A 80,930
    # (10444: every route and the deposited particles at their poses read ~2 x the reported resolution; Refine3D warns
    # `anisotropy` there.) The fold was right on all five (8 A correlation with the deposited map in the model's mask
    # 0.755-0.980). Movies to the sharpened map about 17.5 / 19.4 / 44.8 / 26.3 / 68.1 min on one RTX A5000. RELION 5's
    # unattended Schemes route with the same user inputs gave the right fold on 2 of the 5 (EMPIAR-10204 3.509 A at its
    # 3.49 A Nyquist, EMPIAR-10028 4.994 A). Limits: one run per route and set (seed spread not measured; on
    # EMPIAR-10345 the margin over route A rests on that one run), and the pass rule (2.5 x, fold correlation) was set
    # after the results were seen.
    # The first Refine3D differs from the measured route: it refines every particle the Class2D
    # classified (never only the max_particles InitialModel drew) from the InitialModel's map
    # with no poses (poses "none", _special_ok: every particle searches all orientations from the map first, the
    # ordinary route of a refinement from a map alone, at refinecore.search_start_res: diameter / search_res_elements
    # within 8 - 30 A when the InitialModel reports a resolution 1.5 x finer, else 30 A; res_start_a over both - not
    # global_res_a, which only global_iters / search_new use), where the driver refined InitialModel's own particles
    # from its poses. Not measured on the five sets above. Check it on the unattended runs: restarting every particle
    # from a 30 A map once diverged on a crowded set in a Live session, where refinements now go on
    # from the best refinement's poses instead. Its particles are the Extract's - the set the Class2D classified -
    # since a Class2D job given as Refine3D particles is refused (it holds 2D classes: jobinputs_core._instead) and
    # a row with particles = the Class2D could not be made. An empty symmetry is C1, as in each job's form.
    dict(name=UNATTENDED,
         description="From movies to sieved particles without choosing 2D classes: import, motion and CTF, blob "
                     "picking, extraction and 50 2D classes (to look at; none is selected), ab initio from every "
                     "particle the 2D classification classified, refinement of all of them from the ab initio map, "
                     "and the particle sieve (each half set's particles scored against their own half's map, so the "
                     "FSC stays gold-standard). You give the movies, the pixel size, voltage, spherical aberration, "
                     "total dose, gain, the binning of super-resolution movies, the particle diameter and the "
                     "symmetry (it is never chosen for you). When the sieve has finished, its Next step is Sieved particles "
                     "to a sharpened map.",
         version=FORMAT, slots=[],
         jobs=[dict(key="import", type="Import", ask=["movies"]),
               dict(key="motion", type="MotionCtf", ask=["apix", "kv", "cs_mm", "dose_total", "gain", "bin"],
                    inputs=dict(movies={"job": "import"})),
               dict(key="pick", type="Pick", ask=["diameter_a"], inputs=dict(micrographs={"job": "motion"})),
               dict(key="extract", type="Extract", inputs=dict(picks={"job": "pick"})),
               dict(key="class2d", type="Class2D", inputs=dict(particles={"job": "extract"})),
               dict(key="initial", type="InitialModel", ask=["sym"], inputs=dict(class2d={"job": "class2d"})),
               dict(key="refine", type="Refine3D", ask=["sym"],
                    inputs=dict(particles={"job": "extract"}, poses={"special": "none"}, reference={"job": "initial"})),
               dict(key="sieve", type="Sieve", inputs=dict(refine={"job": "refine"}))]),
    dict(name=SIEVE_TAIL,
         description="The particles a finished particle sieve kept, refined from their poses (each half set from its "
                     "own half map), then sharpened. You give the sieve and the symmetry (it is never chosen for you).",
         version=FORMAT,
         slots=[dict(name="sieve", doc="a finished particle sieve", types=["Sieve"])],
         jobs=[dict(key="refine", type="Refine3D", ask=["sym"],
                    inputs=dict(particles={"slot": "sieve"}, poses={"slot": "sieve"})),
               dict(key="sharpen", type="Sharpen", inputs=dict(refine={"job": "refine"}))]),
    dict(name="Tilt series to a refined map",
         description="Subtomogram averaging from tilt movies: import, motion and CTF, alignment, tomograms, sphere "
                     "picks (vesicles, virus-like particles), a first map without a reference at bin 6, refinement at "
                     "bin 2, tilt CTF and alignment fits, a refinement at bin 1, then rounds of tilt fits against the "
                     "last map and refinement with local motion (one by default, up to four). You give the mdoc "
                     "files, the movies, "
                     "the dose per tilt, the binning of super-resolution movies, the sphere radii, the particle "
                     "diameter and the symmetry (it is never chosen for you). For other samples pick yourself and use "
                     "Picks to a refined map.",
         version=FORMAT, slots=[], repeat=TOMO_ROUNDS,
         jobs=[dict(key="import", type="TomoImport", ask=["mdoc", "frames", "dose_per_tilt"]),
               dict(key="motion", type="TomoMotionCtf", ask=["bin"], inputs=dict(tilts={"job": "import"})),
               dict(key="align", type="TomoAlign", inputs=dict(tilts={"job": "motion"})),
               dict(key="tomograms", type="TomoReconstruct", preset="For looking and picking (10 Å, deconvolved)",
                    inputs=dict(tilts={"job": "align"})),
               dict(key="pick", type="TomoPick", preset="Spheres: virus-like particles",
                    ask=["radius_min_a", "radius_max_a"], inputs=dict(tomograms={"job": "tomograms"}))]
         + TOMO_TAIL),
    dict(name="Picks to a refined map",
         description="Subtomogram averaging from 3D picks of any picking mode (spheres, template matching, learned, "
                     "blobs, RELION picks): a first map without a reference at bin 6, refinement at bin 2, tilt CTF "
                     "and alignment fits, a refinement at bin 1, then rounds of tilt fits against the last map and "
                     "refinement with local motion (one by default, up to four). You give the particle diameter "
                     "and the symmetry "
                     "(it is never chosen for you).",
         version=FORMAT, repeat=TOMO_ROUNDS,
         slots=[dict(name="pick", doc="the 3D picks (a Pick in tomograms job)")],
         jobs=[dict(job, inputs={k: ({"slot": "pick"} if v == {"job": "pick"} else v) for k, v in job["inputs"].items()})
               for job in TOMO_TAIL]),
    # wiki symmetry-relaxation "Expansion and focused classification": the copies of one subunit refined locally, then
    # classified in its mask without alignment, the good classes kept (the user's choice: Select waits), the kept copies
    # refined with High resolution from the SymExpand's poses; rounds 1 by default
    dict(name="Symmetry expansion and focused classification",
         description="Every particle of a symmetric refinement once per symmetry copy, one subunit of each copy refined "
                     "locally in a mask of it, then classified in that mask without alignment; you keep the classes of "
                     "good copies, and those copies are refined locally again from the consensus's poses with the High "
                     "resolution preset. More rounds (classification, your choice, refinement) can be set; one is the "
                     "default. The map is made from the copies kept. You give the refinement, a mask of one subunit "
                     "made on its map, and its symmetry (never chosen for you).",
         version=FORMAT,
         slots=[dict(name="consensus", doc="the symmetric refinement (its poses and map)"),
                dict(name="mask", doc="a mask of one subunit, made on that refinement's map")],
         jobs=[dict(key="expand", type="SymExpand", ask=["sym"], inputs=dict(poses={"slot": "consensus"})),
               dict(key="local0", type="LocalRefine", values=dict(sym="C1"),
                    inputs=dict(particles={"job": "expand"}, poses={"job": "expand"}, mask={"slot": "mask"})),
               dict(key="classify", type="Class3D", values=dict(sym="C1", n_classes=4),
                    inputs=dict(particles={"job": "local0"}, poses={"job": "local0"}, mask={"slot": "mask"})),
               dict(key="select", type="Select", values=dict(mode="wait"), inputs=dict(source={"job": "classify"})),
               dict(key="local", type="LocalRefine", preset="High resolution", values=dict(sym="C1"),
                    inputs=dict(particles={"job": "select"}, poses={"job": "expand"}, mask={"slot": "mask"}))],
         repeat=dict(keys=["classify", "select", "local"], rounds=1, max=6, carry={"local0": "local"},
                     doc="classification, your choice of classes and local refinement, repeated")),
]


# ------------------------------------------------------------------------------------------------- job types
def _spec(job_type):
    return jp._spec(job_type)


def _ref_fields(spec) -> dict:
    """{setting: (free, choices, job types)}: the settings of a type that may name a job (uimeta job_types)."""
    from .uimeta import TYPES
    out = {}
    for k, e in TYPES.get(spec.type, {}).get("fields", {}).items():
        if e.get("job_types"):
            out[k] = (bool(e.get("free")), [str(c[0]) for c in e.get("choices", [])], list(e["job_types"]))
    return out


def _is_job_ref(v) -> bool:
    if isinstance(v, bool) or v in (None, "", 0):
        return False
    if isinstance(v, int):
        return v > 0
    return re.fullmatch(r"\d+(_\w*)?(:\d+)?", str(v).strip()) is not None


def _required(cls) -> set:
    return {f.name for f in dataclasses.fields(cls)
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}


def tname(job_type: str) -> str:
    from .uimeta import TYPES
    return TYPES.get(job_type, {}).get("name") or job_type


# ------------------------------------------------------------------------------------------------- context
def context(project, job_type: str, inputs: dict) -> dict:
    """What a new job of this type starts from because of its inputs or the project (the form's /api/project/context):
    stain.defaults (negative stain), the sample's sizes (sample.form_defaults; never symmetry), a MotionCtf's values from
    an EMPIAR download, a CTF refit's source's CTF settings (ctfrefit.form_defaults), the symmetry of the refinement
    its inputs come from (jobinputs.input_symmetry). {settings, why {field: "stain" | reason}, source, sample_source,
    from_empiar, empiar_source, from_helix, helix_source, from_job, job_source, from_sym, sym_source (its job's
    number)}."""
    from .empiar import form_defaults as empiar_defaults
    from .sample import form_defaults
    from .stain import defaults
    st = defaults(project, job_type, inputs or {})
    why = {k: "stain" for k in st["settings"]}
    try:
        sd = form_defaults(project, job_type)
    except ValueError:                          # a broken sample record: without it
        sd = dict(settings={}, source="", why={})
    add = {k: v for k, v in sd["settings"].items() if k not in st["settings"]}
    why.update({k: sd["why"][k] for k in add})
    try:
        ed = empiar_defaults(project, job_type, inputs or {})
    except Exception:                           # noqa: BLE001 - without them
        ed = dict(settings={}, why={}, source="")
    emp = {k: v for k, v in ed["settings"].items() if k not in st["settings"] and k not in add}
    why.update({k: ed["why"][k] for k in emp})
    hx, hx_source = helix_context(project, inputs or {})
    why.update({k: hx_source for k in hx})
    rf, rd = {}, dict(settings={}, why={}, source="")
    if job_type == "RefitCtf":                  # a CTF refit: the source job's CTF settings, to change from there
        from .ctfrefit import form_defaults as refit_defaults
        try:
            rd = refit_defaults(project, inputs or {})
        except Exception:                       # noqa: BLE001 - without them (empty fields: the source's values)
            pass
        rf = {k: v for k, v in rd["settings"].items() if k not in st["settings"] and k not in add and k not in emp}
        why.update({k: rd["why"][k] for k in rf})
    sym, sym_source = {}, ""
    from .jobinputs import input_symmetry
    try:                                        # a job on a refinement: that refinement's symmetry
        sr = input_symmetry(project, job_type, inputs or {})
    except Exception:                           # noqa: BLE001 - without it (the field keeps its default)
        sr = None
    if sr is not None and "sym" not in st["settings"] and "sym" not in add and "sym" not in emp and "sym" not in hx:
        sym, sym_source = {"sym": sr["sym"]}, f"{sr['job']:03d}"
        why["sym"] = sr["why"]
    return dict(st, settings={**st["settings"], **add, **emp, **hx, **rf, **sym}, why=why,
                sample_source=sd["source"] if add else "", from_empiar=sorted(emp),
                empiar_source=ed["source"] if emp else "", from_helix=sorted(hx), helix_source=hx_source,
                from_job=sorted(rf), job_source=rd["source"] if rf else "", from_sym=sorted(sym),
                sym_source=sym_source)


def helix_context(project, inputs: dict) -> tuple[dict, str]:
    """A `helix` input's settings (helindexjob.chosen_of: the symmetry the user chose on a HelicalSymmetry job, or an
    older HelicalIndex / HelicalScan / HelicalSearch) for the form, and its source ("HelicalSymmetry 012");
    ({}, "") without one or with nothing chosen
    (the server then refuses the job: helindexjob.fill_settings)."""
    from .helindexjob import HELIX_FIELDS, chosen_of
    from .jobinputs import parse_ref
    ref = inputs.get("helix")
    if ref in (None, "", "none", 0, "0"):
        return {}, ""
    try:
        j = project.job(parse_ref(ref)[0])
    except (KeyError, ValueError):
        return {}, ""
    h = chosen_of(j)
    if h is None:
        return {}, ""
    return {f: h[k] for f, k, _ in HELIX_FIELDS}, f"{j.type} {j.id:03d}"


# ------------------------------------------------------------------------------------------------- capture
def family(project, ref, before: bool = False) -> list[str]:
    """A job and every job made from it (before=True: also every job it was made from, the rail's "Before and after").
    Folder names, oldest first."""
    j = project.job(ref)
    names = {j.name, *project.descendants(j)}
    if before:
        names |= set(project.lineage(j))
    return [n for n in (r.name for r in project.jobs().itertuples()) if n in names]


def _edges_of(project, job, spec) -> dict:
    """{input or setting: ref | [refs]} of a made job, as the user chose them: input_refs (an InitialModel's Select,
    a CtfRefine's particle job), a particles input with the poses that came with it as the alignment job again, the
    micrographs of a Curate / Starred job as that job."""
    from .jobinputs import images_of, parse_ref
    from .jobspec import input_refs, make_inputs
    p = job.params
    out = {}
    for i, v in zip(make_inputs(spec), input_refs(spec, p)):
        if i.many:
            vs = [x for x in (v or []) if x not in (None, "")]
            if vs:
                out[i.name] = list(vs)
        elif v not in (None, "", 0):
            out[i.name] = v
    for i in spec.inputs:                       # inputs kept as settings (HeteroRefine's references)
        if i.setting and p.get(i.name) not in (None, "", [], ()):
            v = p[i.name]
            out[i.name] = list(v) if isinstance(v, (list, tuple)) else v
    for k, (_free, choices, _types) in _ref_fields(spec).items():
        v = p.get(k)
        if k not in out and _is_job_ref(v) and str(v) not in choices:
            out[k] = v
    poses_in = next((i for i in spec.inputs if i.kind == "poses"), None)
    for i in spec.inputs:                       # particles + the poses jobinputs.apply stored apart: one choice again
        if i.kind != "particles" or i.many or poses_in is None or i.name not in out or poses_in.name not in out:
            continue
        try:
            pj = project.job(parse_ref(out[poses_in.name])[0])
            im_ = project.job(parse_ref(out[i.name])[0])
            # the poses job's own images, or the Select made for a refinement of a capped InitialModel (params
            # drawn_for: jobinputs.make_drawn makes it again when the workflow is applied)
            same = images_of(project, pj).id == im_.id or im_.params.get("drawn_for") == pj.id
        except (KeyError, ValueError):
            same = False
        if same and pj.type in i.types:
            out[i.name] = out.pop(poses_in.name)
    if "curate" in out and out.get("micrographs") not in (None, "", 0):     # a Curate / Starred job's micrographs
        try:
            cj = project.job(parse_ref(out["curate"])[0])
            if int(cj.params.get("micrographs", -1)) == project.job(parse_ref(out["micrographs"])[0]).id:
                out["micrographs"] = out.pop("curate")
        except (KeyError, ValueError, TypeError):
            pass
    return out


def _settings_of(project, job, spec):
    from .jobspec import settings_of
    if job.type == "Extract":
        from .pipeline import extract_settings
        return extract_settings(project, job)
    return settings_of(job, spec.settings)


def _made_by_make(project, job, vals: dict) -> list:
    """Settings a job's make() resolved from "automatic" and stored resolved (an Extract's dark from its picks, its
    particle size from the pick diameter; an InitialModel's start from its input): dropped from a workflow's values, so
    the jobs it makes resolve them again from their own inputs. Returns their names."""
    out = []
    p = job.params
    try:
        if job.type == "Extract" and p.get("picks"):
            pk = project.job(p["picks"]).params
            dk = str(vals.get("dark", "")).strip().lower()         # (stored as the bool used; a str setting)
            if dk in ("true", "false") and pk.get("dark") is not None and bool(pk.get("dark")) == (dk == "true"):
                out.append("dark")
            d = float(pk.get("diameter_a") or 0)
            if "particle_a" in vals and d > 0 and abs(float(vals["particle_a"]) - 1.3 * d) < 1e-6:
                out.append("particle_a")
        if p.get("tomograms_input") and "tomogram" in vals:   # a TomoPick made on a Denoise / TomoDewedge job: that
            out.append("tomogram")                  # input set it (tomo_pick_job), the slot's job sets it again
        if job.type == "Pick" and p.get("shape_votes") and str(vals.get("blob_shape", "")) in p["shape_votes"]:
            out.append("blob_shape")                # the shape this job's own first micrographs voted for
                                                    # (pipeline._vote_shape stores it over "auto"): other micrographs
                                                    # vote again
        if job.type == "InitialModel" and vals.get("start") in ("classes", "particles"):
            src = project.job(p.get("select") or p.get("class2d"))
            if vals["start"] == "particles":        # (what "auto" resolves to)
                out.append("start")
    except (KeyError, ValueError, TypeError):
        pass
    for k in out:
        vals.pop(k, None)
    return out


def capture(project, refs, name: str = "", description: str = "") -> dict:
    """The jobs `refs` (numbers / names / Jobs; one job: it and every job made from it) as a workflow (not saved:
    save() keeps it). Returns {workflow, notes, left_out}: notes say what was left out and why (a setting naming a
    file, a value the project's context gave, a job another job made)."""
    from .jobinputs import parse_ref
    from .jobspec import version_of
    if not isinstance(refs, (list, tuple, set)):
        refs = family(project, refs)
    chosen = {}
    from .scheduler import _as_made
    for r in refs:
        j = _as_made(project.job(r))                    # (a CTF refit: as its form made it - RefitCtf on its source)
        if j.status != "deleted":
            chosen[j.id] = j
    if not chosen:
        raise ValueError("no jobs to save")
    notes, left = [], []
    keep = {}
    for jid, j in sorted(chosen.items()):
        try:
            spec = _spec(j.type)
        except ValueError:
            left.append(j.name)
            notes.append(f"{j.name}: {j.type} jobs cannot be made from a workflow (left out)")
            continue
        own = j.params.get("made_by")
        if any(j.params.get(k) for k in _SKIP_PARAMS) or (own is not None and int(own) != j.id):
            left.append(j.name)
            why = "a Live session's job" if j.params.get("live") else "made by another job"
            notes.append(f"{j.name}: {why} (left out; the job that makes it makes it again)")
            continue
        keep[jid] = (j, spec)
    if not keep:
        raise ValueError("none of these jobs can be part of a workflow: " + "; ".join(notes))
    edges = {jid: _edges_of(project, j, spec) for jid, (j, spec) in keep.items()}

    def ids_in(v):
        out = []
        for x in (v if isinstance(v, list) else [v]):
            if _is_job_ref(x):
                try:
                    out.append(project.job(parse_ref(x)[0]).id)
                except KeyError:                        # (a job that is gone: left out with a note below)
                    pass
        return out

    # the order they are made: every job after the jobs of the set it takes (Kahn; ties by number)
    deps = {jid: {x for v in e.values() for x in ids_in(v)} & set(keep) for jid, e in edges.items()}
    order, done = [], set()
    while len(order) < len(keep):
        ready = sorted(jid for jid in keep if jid not in done and deps[jid] <= done)
        if not ready:                                   # (a cycle cannot happen in a project; be safe)
            ready = [min(jid for jid in keep if jid not in done)]
        order.append(ready[0])
        done.add(ready[0])
    keys, used = {}, set()
    for jid in order:
        base = keep[jid][0].type.lower()
        k, n = base, 1
        while k in used:
            n += 1
            k = f"{base}_{n}"
        keys[jid] = k
        used.add(k)
    slots, slot_of = [], {}

    def slot_for(ref, inp_name, cls):
        jr, k = parse_ref(ref)
        try:
            xj = project.job(jr)
        except KeyError:
            return None
        sk = (xj.id, cls or k)
        if sk not in slot_of:
            base, n = inp_name, 1
            nm = base
            while any(s["name"] == nm for s in slots):
                n += 1
                nm = f"{base}_{n}"
            slots.append(dict(name=nm, doc="", **{"from": xj.name + (f" class {cls or k}" if (cls or k) else "")}))
            slot_of[sk] = nm
        return slot_of[sk]

    out_jobs = []
    for jid in order:
        j, spec = keep[jid]
        s = dataclasses.asdict(_settings_of(project, j, spec))
        from .jobspec import when_reset            # (settings gated off in that job did nothing: their defaults, so a
        s = when_reset(j.type, spec.settings, s)   # value stored before the gate does not refuse the workflow)
        vals, dropped = jp.non_default(j.type, s)
        jn = [n for n in _NOT_KEPT if n in vals]
        for n in jn:
            vals.pop(n)
        _made_by_make(project, j, vals)
        names_in = {i.name: i for i in spec.inputs}
        e_out, inner = {}, True
        for nm, v in edges[jid].items():
            many = isinstance(v, list)
            lst = []
            for x in (v if many else [v]):
                if not _is_job_ref(x):
                    if nm in names_in and _special_ok(names_in[nm], x):
                        lst.append({"special": str(x)})
                    continue
                xr, k = parse_ref(x)
                try:
                    xid = project.job(xr).id
                except KeyError:
                    notes.append(f"{j.name}: {nm} names job {xr}, which is gone (left out)")
                    continue
                if xid in keep:
                    lst.append(dict({"job": keys[xid]}, **({"cls": k} if k else {})))
                else:
                    # (an InitialModel's input of any particle job: classes of a 3D classification are a class of that
                    # job, so they go with the slot; a Class2D's 2D classes stay a choice, as they always were)
                    inner = False if (nm in names_in and (names_in[nm].kind in ("particles", "poses", "map")
                                                          or getattr(names_in[nm], "any_particles", False)
                                                          and project.job(xr).type != "Class2D")) else inner
                    lst.append({"slot": slot_for(x, nm, k)})
            if lst:
                e_out[nm] = lst if many else lst[0]
        for nm, i in names_in.items():                  # a helix input (a settings input, filled when the job is made
            if i.kind == "helix" and i.setting and nm in e_out:      # from a finished job's choice): a job of this set is
                if "job" in e_out[nm]:                  # still queued then - its values kept as they were, no edge; from a
                    e_out.pop(nm)                       # slot: the slot's job fills them
                    notes.append(f"{j.name}: the helical symmetry from {nm} kept as values (a workflow makes a job "
                                 "before the one holding its symmetry has finished)")
                else:
                    for f in ("helical_rise_a", "helical_twist_deg", "helical_sym"):
                        vals.pop(f, None)
        choose = {}
        for f in _CLASS_FIELDS + tuple(f"{i.name}_class" for i in spec.inputs):
            if f in s and f not in e_out and s[f] not in (None, "", 0, [], ()):
                d = next((x.default for x in dataclasses.fields(spec.settings) if x.name == f), None)
                if s[f] == d:
                    continue
                if inner:
                    choose[f] = jp._plain(list(s[f]) if isinstance(s[f], tuple) else s[f])
                else:
                    notes.append(f"{j.name}: its class choice ({f} {s[f]}) comes from outside the workflow: choose the "
                                 "class with that input (job:class) when you apply it")
        ask = []
        refs = set(_ref_fields(spec)) | set(names_in)
        for n in dropped:                               # a setting naming a file of the project: the user's (job
            if n in e_out or n in choose or n in _CLASS_FIELDS or n in refs or n.endswith("_class"):    # refs: edges
                continue
            ask.append(n)
            notes.append(f"{j.name}: {n} ({s.get(n)!s:.60}) names a file or job of this project: you set it when "
                         "you apply the workflow")
        for n in _required(spec.settings):              # (an Import's movies: never a value of a workflow)
            if n not in vals and n not in ask and n not in e_out and jp.excluded(spec, n, s.get(n)):
                ask.append(n)
        ins = {}
        for nm, v in edges[jid].items():                # the inputs as stored: what its context was read from
            ins[nm] = v
        try:
            cx = context(project, j.type, {k: v for k, v in ins.items() if k in names_in})
            ctx = {k: v for k, v in cx["settings"].items() if k not in cx.get("from_helix", ())}  # (a helix input's
        except Exception:                               # noqa: BLE001 - no context: every value kept   symmetry: its own)
            ctx = {}
        for k, v in ctx.items():
            if k in vals and _same(vals[k], v):
                vals.pop(k)
                notes.append(f"{j.name}: {k} = {v} came from the project (stain / sample): the project you apply it "
                             "to gives its own")
        if jn:
            notes.append(f"{j.name}: {', '.join(jn)} not kept (where a job runs is chosen when it is queued)")
        row = dict(key=keys[jid], type=j.type, version=version_of(spec.settings), values=vals,
                   inputs=e_out, **{"from": j.name})
        if ask:
            row["ask"] = ask
        if choose:
            row["choose"] = choose
        out_jobs.append(row)
    w = dict(name=str(name or ""), description=str(description or ""), version=FORMAT, slots=slots, jobs=out_jobs)
    return dict(workflow=w, notes=notes, left_out=left)


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return [str(x) for x in (a or [])] == [str(x) for x in (b or [])]
    if isinstance(a, bool) or isinstance(b, bool):
        return str(a).lower() == str(b).lower()
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


# ------------------------------------------------------------------------------------------------- check
def check(w: dict, scope: str = "builtin", project=None) -> dict:
    """A workflow as read from anywhere, made usable now: each job's values through jobpresets.check (an old settings
    version upgraded, a setting that no longer exists or a value that does not convert left out, listed in
    `problems`), its edges checked against the type's inputs, slots described from the inputs that take them (kind,
    job types accepted, optional). `broken`: it cannot be applied (an unknown job type, an edge to a job not before
    it). Never raises for the workflow's content."""
    from .jobspec import describe_input
    out = dict(name=str(w.get("name") or ""), description=str(w.get("description") or ""), scope=scope,
               version=FORMAT, slots=[], jobs=[], problems=[], broken=False)
    v = int(w.get("version") or 1)
    if v > FORMAT:
        out["problems"].append(f"it was saved by a newer Celeris (workflow format {v}, this one reads {FORMAT})")
    slot_rows = {str(s.get("name")): dict(s) for s in (w.get("slots") or []) if isinstance(s, dict) and s.get("name")}
    keys = []
    consumers: dict = {}
    for row in w.get("jobs") or []:
        if not isinstance(row, dict):
            continue
        key, t = str(row.get("key") or ""), str(row.get("type") or "")
        jprob = []
        job = dict(key=key, type=t, name=tname(t), label=str(row.get("label") or ""), preset=row.get("preset") or "",
                   values={}, ask=[], choose={}, inputs={}, problems=jprob, **{"from": row.get("from") or ""})
        out["jobs"].append(job)
        if not key or key in keys:
            out["problems"].append(f"a job without a key of its own ({key!r})")
            out["broken"] = True
        keys.append(key)
        try:
            spec = _spec(t)
        except ValueError:
            jprob.append(f"{t!r} is not a job type of this version")
            out["broken"] = True
            continue
        p = jp.check(dict(type=t, name=key, values=row.get("values") or {}, ask=row.get("ask") or [],
                          version=row.get("version") or 1), spec)
        job.update(values=p["values"], ask=p["ask"], version=p.get("version"))
        jprob += p["problems"]
        if job["preset"]:
            try:
                pr = jp.get(t, job["preset"], project)
                job["preset_values"] = pr["values"]
                job["preset_extract"] = {k: pr[k] for k in jp._EXTRACT_KEYS if pr.get(k)}   # (pixel boxes, resolved at make)
                job["ask"] = list(dict.fromkeys([*pr["ask"], *job["ask"]]))
                for k in p.get("kept_old_default") or ():   # the row's earlier default yields to its preset's own value
                    if k in pr["values"]:
                        job["values"].pop(k, None)
            except ValueError:
                jprob.append(f"its preset {job['preset']!r} is gone: only the workflow's own values are used")
                job["preset"] = ""
        names = {f.name for f in dataclasses.fields(spec.settings)}
        for f, val in (row.get("choose") or {}).items():
            if f in names:
                job["choose"][f] = val
            else:
                jprob.append(f"{f!r} is no longer a setting of {t} (class choice left out)")
        inputs = {i.name: i for i in spec.inputs}
        refs = _ref_fields(spec)
        for nm, e in (row.get("inputs") or {}).items():
            if nm not in inputs and nm not in refs:
                jprob.append(f"{t} has no input {nm!r} any more (left out)")
                continue
            many = isinstance(e, list)
            if many and nm in inputs and not inputs[nm].many:
                e, many = (e[0] if e else None), False
            lst = []
            for x in (e if many else [e]):
                if not isinstance(x, dict):
                    continue
                if "job" in x:
                    if str(x["job"]) not in keys[:-1]:
                        out["problems"].append(f"{key}: its {nm} names {x['job']!r}, not a job before it")
                        out["broken"] = True
                        continue
                    lst.append(dict(job=str(x["job"]), **({"cls": int(x["cls"])} if x.get("cls") else {})))
                elif "slot" in x:
                    sn = str(x["slot"])
                    slot_rows.setdefault(sn, dict(name=sn))
                    consumers.setdefault(sn, []).append((key, nm, spec))
                    lst.append(dict(slot=sn))
                elif "special" in x and nm in inputs and _special_ok(inputs[nm], x["special"]):
                    lst.append(dict(special=str(x["special"])))
            if lst:
                job["inputs"][nm] = lst if many else lst[0]
        for i in spec.inputs:
            if not i.optional and not i.setting and i.name not in job["inputs"]:
                out["problems"].append(f"{key} ({t}): its input {i.name!r} is not given in the workflow")
                out["broken"] = True
    for sn, s in slot_rows.items():
        cons = consumers.get(sn, [])
        kinds, types, optional = [], None, True
        for key, nm, spec in cons:
            i = next((x for x in spec.inputs if x.name == nm), None)
            if i is not None:
                d = describe_input(spec, i)
                kinds.append(d["kind"])
                ts, opt = d["types"], d["optional"]
            else:
                kinds.append("setting")
                ts, opt = _ref_fields(spec)[nm][2], True
            types = list(ts) if types is None else [t for t in types if t in ts]
            optional = optional and opt
        only = [str(t) for t in (s.get("types") or [])]       # a slot narrowed to some types (a Sieve): kept as stored
        if only:
            types = [t for t in (types if types is not None else only) if t in only]
            if not types:
                used = ", ".join(f"{k}.{n}" for k, n, _ in cons)
                out["problems"].append(f"input {sn}: none of {', '.join(only)} is taken by {used}")
                out["broken"] = True
        out["slots"].append(dict(name=sn, doc=str(s.get("doc") or ""), **{"from": str(s.get("from") or "")},
                                 kind=kinds[0] if kinds else "job", kinds=kinds, types=types or [], optional=optional,
                                 used_by=[f"{k}.{n}" for k, n, _ in cons], **({"only": only} if only else {})))
    rep = w.get("repeat")
    if isinstance(rep, dict) and rep.get("keys"):
        ks = [str(k) for k in rep["keys"]]
        at = [i for i, j in enumerate(out["jobs"]) if j["key"] in ks]
        if len(at) != len(ks) or at != list(range(at[0], at[0] + len(ks))):
            out["problems"].append(f"repeat: {', '.join(ks)} are not consecutive jobs of the workflow")
            out["broken"] = True
        else:
            out["repeat"] = dict(keys=ks, rounds=max(1, int(rep.get("rounds") or 1)),
                                 max=max(1, int(rep.get("max") or 8)),
                                 carry={str(a): str(b) for a, b in (rep.get("carry") or {}).items()},
                                 doc=str(rep.get("doc") or ""))
    return out


def with_rounds(w: dict, rounds=None) -> dict:
    """A checked workflow with a repeated block (repeat: keys, rounds, max, carry) written out for this many rounds
    (None: its own default): round r's jobs are keyed <key>_<r> (round 1 keeps the keys), their edges to jobs of the
    block go to the same round's, an edge to a carry key (the job before the block whose part the block's last job
    takes) goes to the previous round's job, and the jobs after the block take the last round's. A workflow without a
    block is returned as it is; asking rounds of it is an error."""
    rep = w.get("repeat")
    if not rep:
        if rounds not in (None, "", 0):
            raise ValueError(f"workflow {w.get('name')!r} has no repeated block: rounds does not apply")
        return w
    n = int(rounds) if rounds not in (None, "") else rep["rounds"]
    if not 1 <= n <= rep["max"]:
        raise ValueError(f"rounds {n}: 1 to {rep['max']}")
    keys, carry = rep["keys"], rep["carry"]
    nm = lambda k, r: k if r == 1 else f"{k}_{r}"

    def remap(inputs, r):
        def one(x):
            x = dict(x)
            k = x.get("job")
            if k in keys:
                x["job"] = nm(k, r)
            elif k in carry and r > 1:
                x["job"] = nm(carry[k], r - 1)
            return x
        return {i: [one(x) for x in e] if isinstance(e, list) else one(e) for i, e in inputs.items()}

    jobs = w["jobs"]
    i0 = next(i for i, j in enumerate(jobs) if j["key"] == keys[0])
    i1 = i0 + len(keys)
    out = [copy.deepcopy(j) for j in jobs[:i0]]
    for r in range(1, n + 1):
        for j in jobs[i0:i1]:
            jj = copy.deepcopy(j)
            jj["key"] = nm(j["key"], r)
            jj["inputs"] = remap(j["inputs"], r)
            if r > 1:
                jj["round_of"] = j["key"]               # settings given for the block's key reach every round
            if r > 1 and jj.get("label"):
                jj["label"] = f"{jj['label']}{r}"
            out.append(jj)
    last = {k: nm(k, n) for k in keys}
    for j in jobs[i1:]:
        jj = copy.deepcopy(j)
        jj["inputs"] = {i: [dict(x, job=last.get(x.get("job"), x.get("job"))) if "job" in x else x for x in e]
                        if isinstance(e, list) else (dict(e, job=last.get(e.get("job"), e.get("job"))) if "job" in e
                                                     else e) for i, e in jj["inputs"].items()}
        out.append(jj)
    return dict(w, jobs=out, repeat=dict(rep, rounds=n), rounds_applied=n)


def _split_rounds(settings):
    """(settings without the workflow-level "rounds", rounds or None)."""
    st = dict(settings or {})
    r = st.pop("rounds", None)
    if isinstance(r, dict):                     # ({"rounds": {"n": 3}} from a form)
        r = r.get("n")
    return st, (None if r in (None, "") else int(r))


# ------------------------------------------------------------------------------------------------- files
def user_path() -> str:
    p = os.environ.get("CELERIS_WORKFLOWS")
    if p:
        return os.path.expanduser(p)
    return os.path.join(os.path.dirname(jp.user_path()), "workflows.yaml")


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


def _change_user(fn):
    return jp._change_file(user_path(), fn)


def _rows(scope: str, project=None) -> list:
    d = _read_user() if scope == "user" else jp._read_project(project) if scope == "project" else {}
    return [r for r in (d.get("workflows") or []) if isinstance(r, dict) and r.get("name")]


def _key(s) -> str:
    return re.sub(r"[\s\-–_]+", " ", str(s)).strip().lower()


def load(project=None) -> list[dict]:
    """Every workflow, checked: built-in first, then the user's, then the project's."""
    out = []
    for scope, rows in (("builtin", BUILTIN), ("user", _rows("user")),
                        ("project", _rows("project", project) if project is not None else [])):
        for r in rows:
            out.append(check(copy.deepcopy(r), scope, project))
    return out


def builtin(name) -> dict:
    """A built-in workflow, checked (no user or project files read: tutorial.build_chain)."""
    r = next((b for b in BUILTIN if _key(b["name"]) == _key(name)), None)
    if r is None:
        raise ValueError(f"no built-in workflow {name!r}")
    return check(copy.deepcopy(r))


def get(name, project=None) -> dict:
    """One workflow by name (case and dashes ignored): the project's, else the user's, else the built-in one."""
    if isinstance(name, dict):
        return name if "broken" in name else check(name, "given", project)
    hits = [w for w in load(project) if _key(w["name"]) == _key(name)]
    if not hits:
        raise ValueError(f"no workflow {name!r} (workflows: {', '.join(w['name'] for w in load(project)) or 'none'})")
    order = {"project": 0, "user": 1, "builtin": 2}
    return sorted(hits, key=lambda w: order.get(w["scope"], 3))[0]


def raw(name, project=None) -> dict:
    """A workflow as stored (for editing): the dict in its file / BUILTIN, with its scope."""
    w = get(name, project)
    rows = BUILTIN if w["scope"] == "builtin" else _rows(w["scope"], project)
    r = next(r for r in rows if _key(r["name"]) == _key(w["name"]))
    return dict(copy.deepcopy(r), scope=w["scope"])


def save(w: dict, name: str | None = None, description: str | None = None, scope: str = "user", project=None,
         old_name: str | None = None) -> dict:
    """Keep a workflow (from capture, or edited): scope "user" (workflows.yaml) or "project" (project.json). Checked
    first: a value that does not convert, a setting naming a job, an edge to a job not before it or an unknown type is
    an error here (a saved workflow must apply). A built-in name cannot be taken; old_name renames. Returns it checked."""
    w = copy.deepcopy(w.get("workflow", w))
    if name is not None:
        w["name"] = name
    if description is not None:
        w["description"] = description
    w["name"] = str(w.get("name") or "").strip()
    if not w["name"]:
        raise ValueError("a workflow needs a name")
    if any(_key(b["name"]) == _key(w["name"]) for b in BUILTIN):
        raise ValueError(f"{w['name']!r} is a built-in workflow: choose another name")
    w.pop("scope", None)
    w["version"] = FORMAT
    for row in w.get("jobs") or []:
        spec = _spec(row.get("type", ""))
        bad = [k for k, v in (row.get("values") or {}).items() if jp.excluded(spec, k, v)]
        if bad:
            raise ValueError(f"{row.get('key')}: a workflow's values cannot hold {bad} (they name jobs, classes or "
                             "files of one project: inputs are edges or slots)")
        from .jobspec import coerce, version_of
        coerce(spec.settings, dict(row.get("values") or {}))     # an unknown setting / a bad value: an error
        row.setdefault("version", version_of(spec.settings))
        for drop in ("problems", "name", "preset_values", "preset_extract"):
            row.pop(drop, None)
    chk = check(w, scope, project)
    probs = chk["problems"] + [f"{j['key']}: {x}" for j in chk["jobs"] for x in j["problems"]]
    if probs:
        raise ValueError("; ".join(probs))
    w["slots"] = [dict(name=s["name"], doc=s["doc"], **{"from": s["from"]}, **({"types": s["only"]} if s.get("only")
                                                                              else {})) for s in chk["slots"]]
    drop = {_key(w["name"]), _key(old_name or w["name"])}
    if scope == "user":
        _change_user(lambda d: d.__setitem__("workflows", [
            r for r in (d.get("workflows") or []) if _key(r.get("name", "")) not in drop] + [w]))
    elif scope == "project":
        if project is None:
            raise ValueError("a project workflow needs the project")
        jp._change_project(project, lambda d: d.__setitem__("workflows", [
            r for r in (d.get("workflows") or []) if _key(r.get("name", "")) not in drop] + [w]))
    else:
        raise ValueError("scope: user or project")
    return dict(chk, scope=scope)


def delete(name: str, scope: str = "user", project=None):
    """Remove one of the user's (or the project's) workflows; built-in ones stay."""
    if scope not in ("user", "project"):
        raise ValueError("built-in workflows cannot be deleted")
    if scope == "project" and project is None:
        raise ValueError("a project workflow needs the project")
    def cut(d):
        rows = d.get("workflows") or []
        keep = [r for r in rows if _key(r.get("name", "")) != _key(name)]
        if len(keep) == len(rows):
            raise ValueError(f"no {scope} workflow {name!r}")
        d["workflows"] = keep
    if scope == "user":
        _change_user(cut)
    else:
        jp._change_project(project, cut)


# ------------------------------------------------------------------------------------------------- applying
def _overrides(w: dict, settings: dict | None) -> dict:
    """{key: {setting: value}} from the caller's settings: by key, by job type when only one job has it, "*" = every
    job whose type has the setting. A key of a repeated block (or the type of one of its jobs) means that job in every
    round; a round's own key (final_2) only that round's job."""
    out = {j["key"]: {} for j in w["jobs"]}
    base = lambda j: j.get("round_of", j["key"])
    for k, vals in (settings or {}).items():
        if not isinstance(vals, dict):
            raise ValueError(f"settings[{k!r}] must be a dict of settings")
        if k == "*":
            for j in w["jobs"]:
                names = {f.name for f in dataclasses.fields(_spec(j["type"]).settings)}
                out[j["key"]].update({n: v for n, v in vals.items() if n in names})
            continue
        own = [j for j in w["jobs"] if j["key"] == k]
        if own and "round_of" in own[0]:
            out[k].update(vals)
            continue
        bases = list(dict.fromkeys(base(j) for j in (own or [j for j in w["jobs"] if j["type"] == k])))
        if len(bases) != 1:
            raise ValueError(f"no job {k!r} in workflow {w['name']!r} (jobs: {', '.join(j['key'] for j in w['jobs'])})"
                             if not bases else f"{k!r} names {len(bases)} jobs: use their keys ({', '.join(bases)})")
        for j in w["jobs"]:
            if base(j) == bases[0]:
                out[j["key"]].update(vals)
    return out


def _slot_refs(project, w, inputs: dict | None) -> dict:
    """{slot: reference as new_job takes it} - checked: every slot known, the required ones given, a job of a type the
    inputs that take it accept."""
    from .jobinputs import parse_ref
    inputs = dict(inputs or {})
    names = {s["name"]: s for s in w["slots"]}
    bad = [k for k in inputs if k not in names]
    if bad:
        raise ValueError(f"workflow {w['name']!r} has no input {bad} (inputs: {', '.join(names) or 'none'})")
    out = {}
    for sn, s in names.items():
        v = inputs.get(sn)
        if v in (None, "", 0):
            if not s["optional"]:
                raise ValueError(f"the workflow's input {sn!r} is needed ({'/'.join(s['types'][:6])}"
                                 f"{'...' if len(s['types']) > 6 else ''} job{', was ' + s['from'] if s['from'] else ''})")
            continue
        if hasattr(v, "id") and not isinstance(v, (str, int)):
            v = v.id
        jr, k = parse_ref(v)
        j = project.job(jr)
        if j.status == "deleted":
            raise ValueError(f"{j.name} is deleted")
        if s["types"] and j.type not in s["types"]:
            raise ValueError(f"the input {sn!r} takes a {'/'.join(s['types'])} job, not {j.name}")
        from .jobinputs import AFTER_RUN
        uses = set(s.get("kinds") or [s["kind"]])        # every job's input the slot feeds, not only the first's
        if j.type in AFTER_RUN and uses & {"particles", "poses"} and j.status != "finished":
            raise ValueError(f"the input {sn!r}: {j.name} has not finished - which particles it keeps is known only "
                             "then; apply the workflow once it has finished")
        out[sn] = f"{j.id}:{k}" if k else j.id
    return out


def _special_ok(inp, value) -> bool:
    """A value of an input that names no job and is kept in a workflow: the input's own special values (decoys), or
    "none" for an optional poses input (no poses: the particles search from the reference map alone)."""
    v = str(value)
    return v in inp.special or (v == "none" and inp.kind == "poses" and inp.optional)


def _job_inputs(job: dict, slots: dict, made: dict, spec) -> tuple[dict, dict]:
    """(inputs, job-naming settings) of one workflow job: edges to the jobs made before it, slots to the given jobs."""
    ins, st = {}, {}
    names = {i.name for i in spec.inputs}

    def ref(e):
        if "special" in e:
            return e["special"]
        if "slot" in e:
            return slots.get(e["slot"])
        jid = made.get(e["job"])
        if jid is None:
            return None
        return f"{jid}:{e['cls']}" if e.get("cls") else jid
    for nm, e in job["inputs"].items():
        v = [x for x in (ref(x) for x in e) if x not in (None, "")] if isinstance(e, list) else ref(e)
        if v in (None, "", []):
            continue
        (ins if nm in names else st)[nm] = v
    return ins, st


def _merged(job: dict) -> dict:
    """The job's values over its preset's (a preset the workflow names), as one preset dict for jobpresets.apply."""
    vals = {**(job.get("preset_values") or {}), **job["values"]}
    return dict(type=job["type"], name=job["preset"] or job["key"], values=vals, special={}, ask=job["ask"],
                problems=[], **(job.get("preset_extract") or {}))


def plan(project, name, inputs: dict | None = None, settings: dict | None = None, label: str = "") -> dict:
    """What apply() would make, nothing made: per job its inputs (slot -> the job given, or the workflow job before it),
    the settings it gets with where each comes from (preset, workflow, given, sample, stain) and what is missing
    (asked settings not set, required ones without a value), the edges for drawing the graph. `ok`: apply would
    try (missing required slots and settings are `errors`)."""
    settings, rounds = _split_rounds(settings)
    w = get(name, project)
    errors = list(w["problems"]) if w["broken"] else []
    if not w.get("rounds_applied"):
        try:
            w = with_rounds(w, rounds)
        except ValueError as e:
            errors.append(str(e))
    try:
        ov = _overrides(w, settings)
    except ValueError as e:
        ov, errors = {j["key"]: {} for j in w["jobs"]}, errors + [str(e)]
    try:
        slots = _slot_refs(project, w, inputs)
    except (ValueError, KeyError) as e:
        slots, errors = {}, errors + [str(e).strip("'\"")]
        for s in w["slots"]:
            try:
                slots.update(_slot_refs(project, dict(w, slots=[dict(s, optional=True)]), {s["name"]: (inputs or {}).get(s["name"])}))
            except (ValueError, KeyError):
                pass
    stain = ""
    if project is not None:
        from .stain import stain_inputs
        stain = stain_inputs(project, {k: v for k, v in slots.items()})
    rows, edges = [], []
    from .jobspec import schema
    for j in w["jobs"]:
        try:
            spec = _spec(j["type"])
        except ValueError:
            rows.append(dict(key=j["key"], type=j["type"], name=j["name"], problems=j["problems"], settings=[]))
            continue
        sch = {f["name"]: f for f in schema(spec.settings)}
        ins, refst = _job_inputs(j, slots, {x["key"]: f"<{x['key']}>" for x in w["jobs"]}, spec)
        src = {}
        for nm, e in j["inputs"].items():
            for x in (e if isinstance(e, list) else [e]):
                if "job" in x:
                    edges.append(dict(src=x["job"], dst=j["key"], input=nm))
                elif "slot" in x:
                    edges.append(dict(src="slot:" + x["slot"], dst=j["key"], input=nm))
            src[nm] = e
        ctx = {}
        if project is not None:
            try:
                c = context(project, j["type"], {k: v for k, v in ins.items() if not str(v).startswith("<")})
                ctx = {k: (v, c["why"].get(k, "")) for k, v in c["settings"].items()}
            except Exception:                           # noqa: BLE001 - without the context
                ctx = {}
            if stain:
                from .stain import DEFAULTS
                ctx.update({k: (v, "stain") for k, v in DEFAULTS.get(j["type"], {}).items() if k in sch})
        out = {}
        for k, (v, why) in ctx.items():
            if k in sch:
                out[k] = dict(value=v, src="stain" if why == "stain" else f"project: {why}")
        for k, v in (j.get("preset_values") or {}).items():
            out[k] = dict(value=v, src=f"preset {j['preset']}")
        for k, v in j["values"].items():
            out[k] = dict(value=v, src="workflow")
        for k, v in j["choose"].items():
            out[k] = dict(value=v, src="workflow (class choice)")
        for k, v in ov[j["key"]].items():
            if k not in sch and k not in {i.name for i in spec.inputs}:
                errors.append(f"{j['key']}: {j['type']} has no setting {k!r}")
                continue
            out[k] = dict(value=v, src="given")
        for k, v in refst.items():
            out[k] = dict(value=v, src="input")
        missing = [k for k in sorted(_required(spec.settings)) if k not in out or out[k]["value"] in (None, "")]
        for k in missing:
            errors.append(f"{j['key']} ({j['name']}): set {sch[k].get('name', k)} - it has no default")
        unset = [k for k in j["ask"] if k not in ov[j["key"]] and k not in j["values"]]
        rows.append(dict(key=j["key"], type=j["type"], name=j["name"], label=_label(label, j["label"]),
                         inputs={nm: _show(e, slots) for nm, e in src.items()}, problems=j["problems"],
                         settings=[dict(name=k, value=x["value"], src=x["src"], default=sch[k]["default"] if k in sch else None)
                                   for k, x in out.items()],
                         ask=j["ask"], unset=unset, missing=missing, **{"from": j.get("from") or ""}))
    return dict(name=w["name"], description=w["description"], scope=w["scope"], slots=w["slots"], jobs=rows,
                edges=edges, stain=stain, errors=errors, ok=not errors, problems=w["problems"])


def _show(e, slots):
    def one(x):
        if "slot" in x:
            v = slots.get(x["slot"])
            return f"input {x['slot']}" + (f" = {v}" if v not in (None, "") else " (not given)")
        if "job" in x:
            return f"{x['job']}" + (f" class {x['cls']}" if x.get("cls") else "")
        return x.get("special", "")
    return [one(x) for x in e] if isinstance(e, list) else one(e)


def _label(prefix: str, label: str) -> str:
    return "_".join(x for x in (str(prefix or "").strip(), str(label or "").strip()) if x)


def apply(project, name, inputs: dict | None = None, settings: dict | None = None, label: str = "", lane=None,
          log=None) -> dict:
    """Make every job of a workflow on these inputs ({slot: job or "job:class"}) and queue them, each through
    jobs.new_job as a hand-made job (queued on the ones before it). settings: {key | type | "*": {setting: value}} over
    the workflow's; label: a prefix of every job's label; lane: where they run (None: this machine; a lane's name).
    Nothing is queued unless every job could be made (the ones made are moved to the Trash). Returns {jobs: [{key,
    name, type, status}], notes}."""
    from .cluster import check_queueable
    from .jobs import new_job
    from .scheduler import HOLD
    settings, rounds = _split_rounds(settings)
    w = get(name, project)
    if not w.get("rounds_applied"):
        w = with_rounds(w, rounds)
    pl = plan(project, w, inputs, settings, label)
    if pl["errors"]:
        raise ValueError("; ".join(pl["errors"]))
    ov = _overrides(w, settings)
    slots = _slot_refs(project, w, inputs)
    made, jobs_made, notes = {}, [], []
    with HOLD:
        try:
            for j in w["jobs"]:
                spec = _spec(j["type"])
                ins, refst = _job_inputs(j, slots, made, spec)
                explicit = {**j["choose"], **refst, **ov[j["key"]]}
                ins, st, used = jp.apply(project, j["type"], _merged(j), ins, explicit)
                notes += [f"{j['key']}: {x}" for x in used["notes"]]
                ctx = context(project, j["type"], ins)["settings"]
                names = {f.name for f in dataclasses.fields(spec.settings)}
                st = {**{k: v for k, v in ctx.items() if k in names and k not in st}, **st}
                lv = check_queueable(project, j["type"], lane, st)
                from . import audit
                with audit.making(workflow=w["name"], workflow_key=j["key"], preset=j.get("preset") or None):
                    nj = new_job(project, j["type"], ins, st, _label(label, j["label"]))
                more = dict(workflow=w["name"], workflow_key=j["key"])
                if lv is not None:
                    more["lane"] = lv
                project.update_params(nj, **more)
                made[j["key"]] = nj.id
                jobs_made.append(nj)
                if log:
                    log(f"[workflow {w['name']}] {j['key']}: {nj.name}")
        except Exception as e:
            for nj in reversed(jobs_made):             # none queued: what was made goes to the Trash
                try:
                    cur = project.job(nj.id)
                    if cur.status == "running" and cur.params.get("run_pid") == os.getpid():
                        project.set_status(cur, "cancelled")
                    project.delete_job(cur, force=True)
                except Exception:                      # noqa: BLE001 - leave it (reported below)
                    notes.append(f"{nj.name} could not be removed")
            key = j["key"] if "j" in locals() else "?"
            raise ValueError(f"{key} ({tname(j['type']) if 'j' in locals() else ''}): {e} - nothing was queued"
                             + (f" ({'; '.join(notes)})" if notes else "")) from e
        out = []
        for nj in jobs_made:
            cur = project.job(nj.id)
            if cur.status not in ("finished", "waiting"):  # an Import is done when made; a ManualPick waits
                project.set_status(cur, "queued")
            cur = project.job(nj.id)
            out.append(dict(key=cur.params.get("workflow_key"), name=cur.name, type=cur.type, status=cur.status))
    return dict(workflow=w["name"], jobs=out, notes=notes)


# ------------------------------------------------------------------------------------------------- command line
def cli(argv) -> int:
    """celeris workflow list | show NAME | save -p PROJECT JOB NAME [--scope] | apply NAME -p PROJECT [--input slot=job]
    [--set key.setting=value] [--label X] [--dry-run]."""
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="celeris workflow", description="Saved sets of jobs (docs/workflows.md)")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list")
    s = sub.add_parser("show")
    s.add_argument("name")
    s.add_argument("-p", "--project", default="")
    s = sub.add_parser("save", help="a job and every job made from it, as a workflow")
    s.add_argument("job")
    s.add_argument("name")
    s.add_argument("-p", "--project", required=True)
    s.add_argument("--description", default="")
    s.add_argument("--scope", default="user", choices=["user", "project"])
    s = sub.add_parser("apply")
    s.add_argument("name")
    s.add_argument("-p", "--project", required=True)
    s.add_argument("--input", action="append", default=[], help="slot=job (e.g. particles=12 or class2d=15)")
    s.add_argument("--set", action="append", default=[], help="key.setting=value (key: a job of the workflow, or *)")
    s.add_argument("--label", default="")
    s.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    from .project import Project
    prj = Project(os.path.abspath(a.project)) if getattr(a, "project", "") else None
    try:
        if a.cmd in (None, "list"):
            for w in load(prj):
                rep = w.get("repeat")
                print(f"{w['name']}  [{w['scope']}]  {len(w['jobs'])} jobs: {' -> '.join(j['key'] for j in w['jobs'])}"
                      + (f"  inputs: {', '.join(s['name'] for s in w['slots'])}" if w["slots"] else "")
                      + (f"  repeated: {', '.join(rep['keys'])} x {rep['rounds']} (--set rounds.n=N, 1-{rep['max']})"
                         if rep else ""))
            return 0
        if a.cmd == "show":
            print(json.dumps(get(a.name, prj), indent=1, default=str))
            return 0
        if a.cmd == "save":
            c = capture(prj, a.job)
            w = save(c["workflow"], a.name, a.description, scope=a.scope, project=prj)
            print(f"saved {w['name']!r}: {len(w['jobs'])} jobs, inputs {[s['name'] for s in w['slots']]}")
            for n in c["notes"]:
                print("  " + n)
            return 0
        ins = dict(x.split("=", 1) for x in a.input)
        st: dict = {}
        for x in a.set:
            k, v = x.split("=", 1)
            key, field = k.split(".", 1)
            st.setdefault(key, {})[field] = v
        if a.dry_run:
            print(json.dumps(plan(prj, a.name, ins, st, a.label), indent=1, default=str))
            return 0
        r = apply(prj, a.name, ins, st, a.label, log=print)
        print(f"queued {len(r['jobs'])} jobs: {', '.join(j['name'] for j in r['jobs'])}")
        return 0
    except (ValueError, KeyError) as e:
        print(f"error: {str(e).strip(chr(39))}")
        return 2
