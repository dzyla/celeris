# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Learn: lessons over the real job pages. State in <project>/learn.json; the panel is web/learn.js.

Three routes, chosen by `mode`: single particles (STEPS, "spa"), tomography with subtomogram averaging (STEPS_STA,
"sta") and helical filaments (STEPS_HELICAL, "helical"). A tutorial's mode is its dataset's kind; another project's is the
user's choice in the panel (learn.json `mode`).
A step belongs to one or more stages of the route (tutorial.build_chain's names; `stages`, else `stage`) and to a job
type. The panel shows the lesson of the job on screen, so going off route costs nothing: another job of the same type
gets the same lesson, a type with no lesson gets its plain description and guide link, and the route's place is kept.
Off unless a tutorial project switched it on or the user asked (Project > Learn this app); dismissing it is one click
and is remembered per project.

`measured` holds what one real run gave, said as such: never a
promise; `stated` what a tutorial's dataset states before any run (STATED: its optics, the values the route fills in).
The lesson texts themselves hold true for any project of the route. Ordinary projects get the same lessons without
those numbers and facts and without the download and comparison steps.
Every lesson field: `does` what the job does, `look` what to look at (selectors for Show me), `good` / `bad` what a
good and a poor result look like, `pitfalls` (jobguide.WHEN), `practice` (the guides' advice), `back` when to go back.
"""
from __future__ import annotations

import json
import os
from . import pathmap

FILE = "learn.json"
FALLBACK = "This job is not one the route uses. Its form and page work as usual; the guide link explains it."
G = "/docs/guide-tutorial#"
S = "/docs/guide-sta#"
MODES = ("spa", "sta", "helical")

STEPS = (
    dict(id="data", stage="", type="", tutorial_only=True, title="The data",
         does="The tutorial's files come from the public archive and are checked by size and checksum. When they are here, "
              "the jobs are queued by themselves: ordinary jobs, as if you had made them with New job. You can read ahead with Next while this runs.",
         look=[dict(text="The bar above: stop it whenever you like, and Continue goes on from where it was.")],
         guide=G + "the-single-particle-datasets"),
    dict(id="tour", stage="", type="", title="Find your way around",
         does="The list on the left holds every job. The top bar has New job, the End to end view and the Project menu. "
              "A job page always has the same parts: head, key numbers, the main view, and folded Results, Log, Settings and Files panels at the bottom.",
         look=[dict(text="The job list, with List, Stages and Flow views.", sel="#rv"),
               dict(text="The End to end button: the whole chain with counts, times and key numbers.", sel="#e2ebtn")],
         try_=dict(text="Switch the job list to Flow to see which job was made from which, then open End to end.", label="Open End to end", e2e=True),
         guide=G + "find-your-way-around"),
    dict(id="import", stage="import", type="Import", title="Import movies",
         does="Import lists the movies in the project. Nothing is copied or changed; a movie stays where it is.",
         look=[dict(text="The key numbers: how many movies came in.", sel="#kpis")],
         good="As many movies as the dataset has.", bad="Fewer: a file was cut short or unreadable; the job's warnings name them.",
         guide=G + "import-and-motion"),
    dict(id="motion", stage="motion", type="MotionCtf", title="Motion correction and CTF",
         does="Each movie's frames are aligned and summed with dose weighting, then the contrast transfer function is fitted. "
              "The optics are facts about the microscope: pixel size, voltage, spherical aberration, total dose. The tutorial filled them in from the dataset's publication.",
         look=[dict(text="The plot of every micrograph: click a point to see that micrograph and its fit.", sel="card:Every micrograph|#stage"),
               dict(text="The key numbers above them.", sel="#kpis"),
               dict(text="Change settings at the top: the optics values the tutorial filled in.", sel="#edit")],
         good="CTF fit resolution near the data's real limit, in every micrograph; drift of a few pixels; steady defocus across the session.",
         bad="A micrograph whose fit stays at the band's low end has no rings: empty, thick ice or a failed exposure. A row far from the rest deserves a look.",
         try_=dict(text="Click a micrograph row and move the low-pass slider: it changes only what you see, nothing is re-run."),
         guide=G + "import-and-motion"),
    dict(id="pick", stage="pick", type="Pick", title="Pick particles",
         does="A blob picker finds dark spots of a given diameter. Every candidate keeps its score, so a threshold can change later without picking again.",
         look=[dict(text="The picks drawn on a micrograph.", sel=".mp canvas|#stage"),
               dict(text="The picks per micrograph in the key numbers.", sel="#kpis")],
         good="Picks sit on particles, few on carbon or ice blobs, and the count is steady from micrograph to micrograph.",
         bad="Rows of picks along an edge or a contamination spot, or empty areas full of picks: 2D classes will throw these out, but only up to a point.",
         try_=dict(text="Move the score threshold on this page and press Apply to all. The route's Extract has used these picks, so the "
                        "page asks first: Make a new Pick job is a branch of your own on the same candidates, and the route's jobs do "
                        "not change, so you can compare."),
         guide=G + "pick-and-extract"),
    dict(id="extract", stage="extract", type="Extract", title="Extract particles",
         does="Each pick is cut out as a square box. The box is larger than the particle, so the signal the CTF spreads outside it is kept.",
         look=[dict(text="The averaged picks with the box drawn on them.", sel=".xpage|#stage"),
               dict(text="Particles, box and pixel size in the key numbers.", sel="#kpis")],
         good="The averaged picks show a centred blob well inside the box.",
         bad="Zero particles means the stage lost everything: End to end marks it in red, and the picks are the place to look.",
         guide=G + "pick-and-extract"),
    dict(id="class2d", stage="class2d", type="Class2D", title="2D classification",
         does="Particles are sorted by view into class averages. Averages show far more than single images: secondary structure in the best classes, smears in the junk.",
         look=[dict(text="The class gallery, largest classes first.", sel="#gal|#stage"),
               dict(text="Classes turned the same way: the switch 'as classified / one way' above the gallery.", sel="btn:one way")],
         good="Sharp classes with visible features, in several different views.",
         bad="Only blurry blobs, one view alone, or many near-empty classes.",
         try_=dict(text="Compare two classifications: run this again with fewer classes, then shift-click both jobs in the list and press Compare.",
                   label="Run with 10 classes", form=dict(type="Class2D", params=dict(n_classes=10), **{"from": dict(particles="extract")})),
         guide=G + "2d-classes-and-your-choice"),
    dict(id="select", stage="select", type="Select", title="Choose the good classes",
         you="Tick the classes you would keep, then confirm. Nothing further runs until you do.",
         does="This is your decision: the Select job waits for it, and every job after it waits behind. Keep the classes that show the protein. "
              "Leave out edges, ice and blurry averages. A few doubtful ones do little harm: 3D refinement tolerates them better than it tolerates losing a rare view.",
         look=[dict(text="The waiting job's gallery: click classes to tick them.", sel="#gal|#stage"),
               dict(text="The button that saves your choice.", sel="#gsave")],
         good="Most of the particles in classes with clear features, and more than one view kept.",
         bad="Keeping one view only: the 3D map will be stretched along it.",
         guide=G + "2d-classes-and-your-choice"),
    dict(id="initial", stage="initial", type="InitialModel", title="First 3D model",
         does="A 3D map is built from the particles of your selected classes, from a random start, with no reference. The symmetry is stated by you: it is never applied unless the user states it. "
              "This tutorial's value comes from the literature, shown on the first step. The hand is not known at this stage: the map may be the mirror image of the true structure.",
         look=[dict(text="The map: open the 3D view, rotate it and look for the shape you expect.", sel="#v3open|#stage"),
               dict(text="The symmetry and resolution in the key numbers.", sel="#kpis")],
         good="A compact object of the expected size, with the symmetry visible.", bad="A hollow or spiky shape: go back to the classes.",
         try_=dict(text="Open the 3D view and change the threshold and the style.", label="Open the 3D view", click="#v3open"),
         guide=G + "first-map-and-refinement"),
    dict(id="refine", stage="refine", type="Refine3D", title="3D refinement",
         does="The particles are aligned against the map in two independent half sets; the two half maps give the FSC curve, and its 0.143 crossing is the resolution. "
              "The mask is made automatically from the map.",
         look=[dict(text="The FSC card: masked, unmasked and corrected curves. Click a legend entry to hide a curve.", sel="card:Fourier shell correlation|#jcards"),
               dict(text="The map: in the 3D view, colour it by local resolution.", sel="#v3open"),
               dict(text="The directional FSC and the angular distribution, for missing orientations.", sel="card:Directional FSC|#jcards")],
         good="The curves fall smoothly; the corrected one crosses 0.143 near the masked one. Directional FSC stays close to round.",
         bad="A corrected curve far from the unmasked one with a high plateau means the mask is too tight or the halves share noise. A low cFAR warns of preferred views.",
         try_=dict(text="Make a different mask and refine again, then shift-click the two refinements in the list and press Compare: settings that differ and FSC curves, side by side.",
                   label="Open a new mask", form=dict(type="MaskCreate", params={}, **{"from": dict(map="refine")})),
         guide=G + "first-map-and-refinement"),
    dict(id="sharpen", stage="sharpen", type="Sharpen", title="Sharpen",
         does="High frequencies are boosted by a global B-factor fitted to the map's own Guinier plot, then the map is low-passed at its resolution.",
         look=[dict(text="The Guinier plot and the fitted B-factor.", sel="card:Guinier|card:Statistics|#jcards"),
               dict(text="The sharpened map, in the 3D view.", sel="#v3open")],
         good="A straight Guinier fit at high resolution, and a map whose secondary structure is clearer than before.",
         bad="Speckled noise inside the mask: sharpened too far, or poses that are not good yet.",
         guide=G + "sharpen-and-check"),
    dict(id="compare", stage="", type="", also=("ImportMap", "VolumeTools"), tutorial_only=True, title="Check it against a deposited map",
         does="Resolution from half maps says how self-consistent a map is, not that it is right. Import a deposited map of the same protein, align yours onto it, and look at the FSC between them. "
              "Reconstruction from images alone cannot tell a structure from its mirror image: if the alignment prefers the mirrored map, flip your map's hand.",
         try_=dict(text="Make an Import a map job with the deposited entry, then a Map tools job (operation align) with both maps.",
                   label="Import the deposited map", deposited=True),
         guide=G + "sharpen-and-check"),
    dict(id="next", stage="", type="", title="Where to go from here",
         does="The route ends here, but the project is yours. CTF refinement and polishing are the usual next steps for resolution; 3D classification for mixtures. "
              "Run any job from New job; Next on a job page suggests what usually follows it.",
         look=[dict(text="Mark a job final and open Publication report in the Project menu: flowchart, methods and settings of the chain.", sel="#report")],
         try_=dict(text="Open End to end once more: the whole chain, with what each stage kept and how long it took.", label="Open End to end", e2e=True),
         guide=G + "where-to-go-next"),
)

# Tomography and subtomogram averaging: the built-in workflow "Tilt series to a refined map" (tutorial._sta_chain), its
# job keys the stages. Numbers in the texts: docs/guide-sta.md, each with its
# data set; this route's own run is in MEASURED["hiv"].
STEPS_STA = (
    dict(id="data", stage="", type="", tutorial_only=True, title="The data",
         does="The tutorial's tilt movies and .mdoc files come from the PDBj mirror of EMPIAR, one file at a time, and each is "
              "checked by size and checksum. When they are here, the jobs are queued by themselves: ordinary jobs, as if you had "
              "made them with New job (the built-in workflow Tilt series to a refined map, its last block once). You can read ahead with Next while this runs.",
         look=[dict(text="The bar above: stop it whenever you like, and Continue goes on from where it was.")],
         practice="A tilt series is about 18 GB of movies here. Keep the data on a local disk, not a network share: the motion "
                  "correction reads every movie once.",
         guide=G + "the-tomography-dataset"),
    dict(id="tour", stage="", type="", title="Find your way around",
         does="The list on the left holds every job. The top bar has New job, the End to end view and the Project menu. A tomography "
              "job page has the usual head and key numbers, and a view switch above the result: Tilt series, Tomogram, Picks or "
              "Particle images, and Map for refinements, with the tilt series chosen beside it.",
         look=[dict(text="The job list, with List, Stages and Flow views.", sel="#rv"),
               dict(text="The End to end button: the whole chain with counts, times and key numbers.", sel="#e2ebtn")],
         try_=dict(text="Switch the job list to Flow: the route is one line, each job made from the one before.", label="Open End to end", e2e=True),
         guide=G + "find-your-way-around"),
    dict(id="import", stage="import", type="TomoImport", title="Import tilt series",
         does="Import reads the SerialEM .mdoc files and lists every tilt's movie, angle and dose. Nothing is copied. The optics, "
              "the dose per tilt (the tutorial's .mdoc files hold none) and the defocus handedness are facts about the data: the "
              "tutorial filled them in from RELION 5's tutorial.",
         look=[dict(text="The key numbers: series, tilts per series, tilt range, and the movie pixel size with where it came from.", sel="#kpis"),
               dict(text="The Tilts list of a series: angle, dose order and pre-exposure.", sel="card:Tilts|#stage")],
         good="Every series with all its tilts (41 per series here, -60 to +60 degrees), and the pixel size of the movies, 0.675 Å.",
         bad="Tilts marked missing, or a pixel size 4 or 8 times too large: SerialEM's .mdoc gives the pixel of its binned preview.",
         pitfalls="The defocus handedness (hand -1) depends on the data set; a stack stored mirrored needs +1, and the defocus "
                  "gradient cannot tell, so the tomograms come out mirrored.",
         practice="State the dose per tilt and check the pixel size the summary reports; give the movies' pixel size when it says "
                  "it was inferred and the value is wrong.",
         back="If the pixel size or the dose is wrong, import again with the right value: every later number depends on them.",
         guide=G + "tilt-series-import-motion-and-ctf", ref=S + "import-tilt-series"),
    dict(id="motion", stage="motion", type="TomoMotionCtf", title="Motion correction and CTF per tilt",
         does="Each tilt movie's frames are aligned and summed (binned by 2: these are super-resolution movies), and each tilt's CTF "
              "is fitted on a strip along the tilt axis, where the defocus is nearly constant. The job also checks the tilt axis "
              "and the defocus hand from the gradient of the defocus across tilted images.",
         look=[dict(text="The Tilts list and the CTF of one tilt: the spectrum beside the fitted CTF.", sel="card:CTF|card:Tilts|#stage"),
               dict(text="Defocus and fit resolution against the tilt angle.", sel="card:Defocus|#stage"),
               dict(text="The key numbers: median defocus, fit resolution, the tilt axis and the hand from the CTF.", sel="#kpis")],
         good="A defocus that stays near the series' median at every tilt, fits that are finest near 0 degrees and coarsen with tilt, "
              "and a hand from the CTF that agrees with the import's (on TS_01 the gradient's slope was +0.88 +- 0.06: hand -1, "
              "the STA guide).",
         bad="A tilt whose defocus is far from its neighbours (a wrong ring alias, fitted again within df_consistency_a), or a hand "
             "that disagrees with the import's.",
         pitfalls="Images mirrored against the .mdoc's frame still align, but the tomograms are mirror images. TIFF movies are read flipped in y as RELION reads them; these are MRC files, read as stored.",
         practice="Leave local motion (patches) at 0: tilt movies have too little dose for it. Bin super-resolution movies by 2.",
         back="If the hand from the CTF disagrees with the import, set hand and import again, then repeat from this step.",
         guide=G + "tilt-series-import-motion-and-ctf", ref=S + "motion-correction-and-ctf-of-the-tilts"),
    dict(id="align", stage="align", type="TomoAlign", title="Align the tilt series",
         does="Each tilt's shift, the tilt axis and the tilt angles are found. The job looks for gold beads first (this data set has "
              "them), runs the alignment methods that apply and keeps the one an independent measure scores best. Tilts that do "
              "not follow the series (a blank image, another area) are left out and the series is aligned again.",
         look=[dict(text="The Alignment engines card: every engine's scores and the one chosen.", sel="card:Alignment engines|#stage"),
               dict(text="The Tilts list: residual and Jump per tilt, and the tilts left out.", sel="card:Tilts|#stage"),
               dict(text="The key numbers: residual and landmark halves.", sel="#kpis")],
         good="A residual of a few angstroms, landmark halves under 6 Å, and no jumps. On the five tutorial series the gold "
              "alignment's mean residual was 2.4 Å (one run), and TS_01 and TS_03 "
              "lost only their blank -60 degree tilt.",
         bad="Landmark halves above 6 Å (the job warns: the alignment is poorly determined, whatever the residual), large jumps, or "
             "many tilts left out.",
         pitfalls="Do not judge alignments by held-out correlation at 20 Å: projection matching drifts self-consistently.",
         practice="Step through the aligned tilts on the Tilt series view: a tilt out of line with its neighbours shows at once. "
                  "Remove a defective tilt by ticking it and pressing Align again without them.",
         back="If a series is not aligned or keeps large jumps, leave out its bad tilts (or the series) and align again before "
              "reconstructing.",
         guide=G + "align-and-reconstruct", ref=S + "align-the-tilt-series"),
    dict(id="tomograms", stage="tomograms", type="TomoReconstruct", title="Reconstruct tomograms",
         does="The aligned tilts are back-projected into tomograms at 10 Å voxels, deconvolved for contrast (preset For looking and "
              "picking). They are for looking and for picking: the particles are later cut from the tilt images at full resolution.",
         look=[dict(text="The Tomogram view: XY, XZ and YZ slices linked by a crosshair; the mouse wheel steps through slices.", sel="card:View|#stage"),
               dict(text="The key numbers, with the half tomograms' agreement half_cc_20_60.", sel="#kpis")],
         good="Round virus-like particles about 100 nm across in XY, their membrane and the Gag layer under it as a double ring; "
              "in XZ the particles sit in one layer of ice, smeared along z by the missing wedge.",
         bad="Doubled or smeared edges in XY (an alignment error), or the ice layer cut by the slab.",
         pitfalls="For template matching reconstruct with ctf none (the measured combination); the deconvolved preset is for the eye "
                  "and for spheres.",
         practice="Look at XZ as well as XY: the dark wedge about z is the missing wedge, and the dashed lines mark its edges.",
         back="Blurred or doubled tomograms point to the alignment: go back to it.",
         guide=G + "align-and-reconstruct", ref=S + "reconstruct-tomograms"),
    dict(id="pick", stage="pick", type="TomoPick", title="Pick: spheres on the VLPs",
         does="Spherical shells with radii between 300 and 650 Å are found (preset Spheres: virus-like particles), and particles are "
              "placed on their surfaces every 60 Å, each with the surface normal as the direction of its tilt prior. The angle about "
              "the normal is not known yet: the first map finds it.",
         look=[dict(text="The picks drawn on the tomogram slices, coloured by sphere.", sel="card:Picks|card:View|#stage"),
               dict(text="The key numbers: spheres and picks per tomogram.", sel="#kpis")],
         good="Each VLP covered by one sphere of picks, few spheres on gold beads or ice. With this preset on the five tutorial "
              "tomograms 32 of the 47 VLPs RELION's annotators marked were found (the STA guide).",
         bad="Spheres missing on clear VLPs: their best radius lies at a limit of the range and they were dropped.",
         pitfalls="A sphere range must bracket the spheres; spheres at a range limit are dropped.",
         practice="The threshold can be changed later on this page without picking again (Apply to this job, or Keep these: new job).",
         back="If many VLPs are missed, widen radius_min_a / radius_max_a and pick again; the later jobs then need to be made again "
              "from the new picks (New job, workflow Picks to a refined map).",
         guide=G + "pick-spheres-and-extract", ref=S + "pick-in-tomograms"),
    dict(id="extract", stage="extract6", stages=("extract6", "extract2", "extract1", "extract1b"), type="TomoExtract",
         title="Extract tilt stacks",
         does="Each particle is cut from every tilt image at its projected position, multiplied by its CTF at the particle's depth "
              "and by its dose weight (RELION 5's stack2d). The route extracts four times: at bin 6 for the first map, at bin 2, "
              "and twice at bin 1 from the refined positions and the corrected tilt series.",
         look=[dict(text="Particle images: the same particles at every tilt.", sel="card:This tilt|#stage"),
               dict(text="The tilt's defocus against particle depth.", sel="card:Defocus against depth|#stage"),
               dict(text="Particles, box and pixel size in the key numbers.", sel="#kpis")],
         good="Particle counts close to the picks (a few are seen on too few tilts and left out), and defocus that changes with depth "
              "across the tilt.",
         bad="Far fewer particles than picks, or a pixel size that is not the tilts' times the binning.",
         pitfalls="The box must hold the CTF delocalisation at the tilts' defocus.",
         practice="layout series writes one stack per tilt series and reads it memory-mapped: far fewer files and less RAM.",
         guide=G + "pick-spheres-and-extract", ref=S + "extract-tilt-stacks"),
    dict(id="denovo", stage="denovo", type="TomoRefine3D", title="A first map from the picks",
         does="Sphere picks know their membrane normal but not their angle about it. This refinement (preset De novo from picks, "
              "bin 6) first searches every angle about the normal and axis directions within 30 degrees of it, origins within "
              "40 Å of the pick, from 60 Å, with the two half sets sharing their reference below 40 Å; then it refines locally. "
              "No reference map is needed. The symmetry, C6, is stated from the literature; symmetry is never applied unless the user states it.",
         look=[dict(text="The FSC card and the resolution per iteration.", sel="card:Fourier shell correlation|#jcards"),
               dict(text="The map in the 3D view: the hexagonal Gag lattice.", sel="#v3open")],
         good="A lattice of six-fold rings at the bin-6 Nyquist (16.2 Å). From RELION's picks of the five tutorial series this preset "
              "reached 16.20 Å in 8 min on one RTX 5090 and agreed with RELION's own first map to Nyquist.",
         bad="A featureless blob or rings without six-fold order: the search found no common frame.",
         pitfalls="Duplicates: without duplicate_distance_a the refinement removes particles closer than 0.15 x the diameter, "
                  "75 Å for 500 Å, about one lattice spacing. On TS_01 + TS_03 that removed 5,704 of 7,981 particles and the "
                  "bin-2 refinement stopped at 8.04 Å; the tutorial sets 30 Å (RELION's tutorial value): 6.40 Å. A half set "
                  "can also drift as a whole on small sets: compare poses per half.",
         practice="A first map at its pixel's Nyquist says nothing about the next pixel: the route goes on to bin 2 regardless.",
         back="If no lattice appears, check the picks (spheres on the VLPs, not on gold) before anything else.",
         guide=G + "a-first-subtomogram-map", ref=S + "the-straight-route-one-workflow"),
    dict(id="refine2", stage="refine2", type="TomoRefine3D", title="Refinement at bin 2",
         does="The particles are cut again at bin 2 (2.7 Å pixels) at the first map's poses and refined locally against it in two "
              "independent half sets, with a tilt prior of 10 degrees about the picks' normal; duplicates closer than 30 Å are "
              "removed (preset Bin 2 from picks).",
         look=[dict(text="The FSC card: masked and corrected curves; resolution at 0.143.", sel="card:Fourier shell correlation|#jcards"),
               dict(text="The map in the 3D view.", sel="#v3open")],
         good="The bin-2 Nyquist, 5.4 Å. On the five tutorial series (21,346 particles, each job's automatic mask) the bin-2 "
              "refinement reached 5.40 Å (the STA guide).",
         bad="A resolution far from Nyquist, or many particles removed as duplicates (the picks were too dense).",
         pitfalls="Compare resolutions only with the same mask, box and frame.",
         practice="Once the bin-2 map is at Nyquist, the remaining errors are in the tilt series: the next steps fit them from the particles.",
         guide=G + "a-first-subtomogram-map", ref=S + "first-map-and-refinement-at-bin-2"),
    dict(id="ctf", stage="ctf1", stages=("ctf1", "ctf2"), type="TomoCtfRefine", title="Tilt CTF refinement",
         does="Each tilt's defocus offset and amplitude scale are fitted from all the particles in that tilt against their half "
              "map. The output is a corrected tilt series; the route runs it twice, after the bin-2 and the first bin-1 refinement.",
         look=[dict(text="The defocus change per tilt against the tilt angle.", sel="card:Tilts|#stage"),
               dict(text="The key numbers: tilts fitted and kept.", sel="#kpis")],
         good="Small, smooth defocus changes, both half sets agreeing.",
         bad="Many tilts kept unfitted (the job warns): the refinement's resolution did not pass the tilts' first CTF zero.",
         pitfalls="astigmatism is off by default; dose B-factors per tilt (dose_bfactor) are refused, since their fit would use the other half map.",
         guide=G + "refinement-and-tilt-fits", ref=S + "tilt-fits-and-bin-1"),
    dict(id="polish", stage="polish1", stages=("polish1", "polish2"), type="TomoPolish", title="Tilt alignment polishing",
         does="Per-tilt shift corrections (and in the second round an image warp per tilt, max_grid 2) are fitted from the particles; "
              "each correction is tested by the two half sets and kept only where held-out particles improve.",
         look=[dict(text="The shift change per tilt against the tilt angle, and the warp as arrows on a tilt.", sel="card:Tilts|#stage"),
               dict(text="The key numbers: how many tilts passed the half-set test.", sel="#kpis")],
         good="Most tilts pass the half-set test; shifts of a few angstroms.",
         bad="Most tilts fail the test: another round is not expected to help (the job says so).",
         pitfalls="A warp is kept only where held-out particles improve.",
         guide=G + "refinement-and-tilt-fits", ref=S + "tilt-fits-and-bin-1"),
    dict(id="refine1", stage="refine1", type="TomoRefine3D", title="Refinement at bin 1",
         does="Unbinned stacks (1.35 Å pixels) are cut at the bin-2 poses with the corrected tilt series and refined from the bin-2 "
              "map, starting at 8 Å with a 1 degree step refined down to 0.25 degrees (preset Bin 1 from a bin-2 refinement).",
         look=[dict(text="The FSC card.", sel="card:Fourier shell correlation|#jcards"),
               dict(text="The map in the 3D view, coloured by local resolution.", sel="#v3open")],
         good="A clear gain over bin 2. On the five tutorial series: 4.47 Å with the tilt fits, 4.25 Å after refinement at bin 1 "
              "(21,346 particles, automatic masks; the STA guide).",
         bad="No gain over bin 2: the tilt fits did not pass, or the bin-2 map was not at Nyquist.",
         guide=G + "refinement-and-tilt-fits", ref=S + "tilt-fits-and-bin-1"),
    dict(id="final", stage="final", type="TomoRefine3D", title="Last refinement: local motion",
         does="After a second round of tilt fits and extraction at crop 224, the last refinement gives each tilt image its own shift "
              "from its neighbours within 500 Å (local motion) and leaves the worst-fitting 20 % of each series out of the "
              "reconstructions (preset Bin 1 with local motion).",
         look=[dict(text="The FSC card: corrected masked FSC at 0.143, and the mask core / edge numbers.", sel="card:Fourier shell correlation|#jcards"),
               dict(text="The map: CA hexamers with their helices.", sel="#v3open")],
         good="On the five tutorial series, each job in its automatic mask: 4.11 Å after the second round, 3.99 Å with local motion, "
              "3.93 Å with 20 % left out (21,346 particles; about 0.4 Å finer in RELION's FSC mask, the STA guide).",
         bad="A mask-edge warning (the resolution comes from the mask's edge), or a resolution worse than the previous round.",
         pitfalls="A selection by fit raises the half-map FSC more than the agreement with an independent model: judge it by a model "
                  "(the STA guide, Results on the tutorial).",
         back="If the last round is worse than refine1, keep refine1's map: the route's later jobs are optional improvements.",
         guide=G + "refinement-and-tilt-fits", ref=S + "tilt-fits-and-bin-1"),
    dict(id="compare", stage="", type="", also=("ImportMap", "VolumeTools"), tutorial_only=True, title="Check it against a deposited map",
         does="Half-map resolution says how self-consistent a map is, not that it is right. Import EMD-4015 (the immature CA-SP1 "
              "lattice from this data set's full collection), align your map onto it with Map tools (operation align, check_hand "
              "on) and read the FSC between them.",
         try_=dict(text="Make an Import a map job with the deposited entry, then a Map tools job (operation align) with both maps.",
                   label="Import the deposited map", deposited=True),
         guide=G + "check-against-the-deposited-map"),
    dict(id="next", stage="", type="", title="Where to go from here",
         does="The route ends here, but the project is yours. Subtomogram 3D classification sorts states and junk at the refined "
              "poses; Place molecules shows the particles back in their tomograms. Run any job from New job; Next on a job page "
              "suggests what usually follows it.",
         look=[dict(text="Mark a job final and open Publication report in the Project menu.", sel="#report")],
         try_=dict(text="Open End to end once more: the whole chain, with what each stage kept and how long it took.", label="Open End to end", e2e=True),
         guide=G + "where-to-go-next", ref=S + "subtomogram-3d-classification"),
)

# Helical filaments: tutorial._helical_chain, its stages. The texts hold for any helical project (movies or single
# images, any filament; docs/guide-helical.md); the tutorial dataset's facts (TMV, EMPIAR-13339) are in STATED["tmv"],
# this route's own run in MEASURED["tmv"].
H = "/docs/guide-helical#"
STEPS_HELICAL = (
    dict(id="data", stage="", type="", tutorial_only=True, title="The data",
         does="The tutorial's micrographs come from EMBL-EBI's copy of EMPIAR, three files at a time, and each is checked by size "
              "and checksum. They are already motion-corrected and dose-weighted. When they are here, the jobs are queued by "
              "themselves: ordinary jobs, as if you had made them with New job. You can read ahead with Next while this runs.",
         look=[dict(text="The bar above: stop it whenever you like, and Continue goes on from where it was.")],
         guide=G + "helical-filaments-tobacco-mosaic-virus"),
    dict(STEPS[1], guide=G + "find-your-way-around"),
    dict(id="import", stage="import", type="Import", title="Import movies or micrographs",
         does="Import lists the movies in the project. Nothing is copied or changed. Files that hold one image each "
              "(micrographs already summed from their movies) are marked as single images.",
         look=[dict(text="The key numbers: how many files came in, and their frames.", sel="#kpis")],
         good="As many files as the dataset has.", bad="Fewer: a file was cut short or unreadable; the job's warnings name them.",
         guide=G + "helical-filaments-tobacco-mosaic-virus"),
    dict(id="motion", stage="motion", type="MotionCtf", title="Motion correction and CTF",
         does="Each movie's frames are aligned and summed with dose weighting, then the contrast transfer function is fitted. "
              "A file that holds a single image has no motion to correct: the job only bins it (bin) and fits its CTF. "
              "The optics are facts about the microscope: pixel size, voltage, spherical aberration, total dose.",
         look=[dict(text="The plot of every micrograph: click a point to see that micrograph and its fit.", sel="card:Every micrograph|#stage"),
               dict(text="The key numbers: fit resolution and defocus.", sel="#kpis")],
         good="CTF fit resolution near the data's real limit, in every micrograph. At small defocus the rings are few and wide.",
         bad="A fit at the band's low end: no rings found. The job then marks the micrograph's CTF as failed.",
         guide=G + "helical-filaments-tobacco-mosaic-virus"),
    dict(id="pick", stage="pick", type="Pick", title="Trace the filaments",
         does="With a filament width (filament_width_a, about the filament's diameter) the picker traces filaments instead of "
              "finding blobs, and places a segment every filament_step_a along each one, usually a whole number of helical "
              "rises. Each segment keeps its filament's number and its direction.",
         look=[dict(text="The traced filaments drawn on a micrograph.", sel=".mp canvas|#stage"),
               dict(text="Filaments and segments in the key numbers.", sel="#kpis")],
         good="Every straight stretch of filament traced once, crossings passed through, no traces along carbon or hole edges.",
         bad="Traces on the edge of the hole or on ice, or one filament broken into many short pieces.",
         pitfalls="The segments overlap by design: each box is many steps long. Count filaments, not segments, when you "
                  "judge how much data there is.",
         back="If filaments are missed, lower the threshold on this page; Pick filaments by hand edits them one by one.",
         guide=H + "pick-filaments"),
    dict(id="extract", stage="extract", stages=("extract", "extract_full"), type="Extract", title="Extract segments",
         does="Each segment is cut out with its direction and filament number. The route extracts twice: binned (preset Filament "
              "segments) for 2D classes, the C1 map and the first helical refinement, then at the micrographs' own pixel size for the high-resolution refinements. Segments keep their identity, so the poses "
              "carry over.",
         look=[dict(text="Segments, box and pixel size in the key numbers.", sel="#kpis")],
         good="The same number of segments in both extractions; a box wider than the filament, with room for the signal the "
              "CTF spreads.",
         pitfalls="Do not re-centre segments: re-centring moves them along their filament.",
         guide=H + "extract-segments"),
    dict(id="class2d", stage="class2d", type="Class2D", title="2D classes of segments",
         does="Segments are classified with their in-plane angle held near their filament's direction, and the classes are "
              "written turned one way, the filament along x. The averages show the filament's grooves and its layer lines.",
         look=[dict(text="The class gallery: straight, sharp tubes with regular stripes.", sel="#gal|#stage"),
               dict(text="The Layer lines card: the summed power spectra of each class's segments.", sel="card:Layer lines|#jcards")],
         good="Most classes straight and sharp, with layer lines in the power spectra.",
         bad="Bent or smeared tubes, classes of carbon edge or ice.",
         guide=H + "2d-classification"),
    dict(id="select", stage="select", type="Select", title="Choose the filament classes",
         you="Tick the classes that show straight, centred tubes with clear stripes, then confirm. Nothing further runs until you do.",
         does="This is your decision: the Select job waits for it. Keep the classes that show the filament's features; leave "
              "out those that show something else (edges, ice) or are badly blurred. A sample of one filament type keeps "
              "most of its classes.",
         look=[dict(text="The waiting job's gallery: click classes to tick them.", sel="#gal|#stage"),
               dict(text="The button that saves your choice.", sel="#gsave")],
         good="Most of the segments kept.", bad="Keeping only a few of the largest classes: fewer segments, no better map.",
         guide=H + "2d-classification"),
    dict(id="initial", stage="initial", type="InitialModel", title="A first map without symmetry",
         does="A 3D map is built from the selected classes with no symmetry imposed (C1): the segments are treated as ordinary "
              "particles. The helical symmetry comes later, stated by you.",
         look=[dict(text="The map: a straight tube with grooves.", sel="#v3open|#stage")],
         good="A straight, centred rod of the filament's width.", bad="A bent or hollow blob: go back to the classes.",
         guide=H + "c1-map-ab-initio-and-c1-refinement"),
    dict(id="c1", stage="c1", type="Refine3D", title="C1 refinement",
         does="The segments are aligned against the first map in two half sets, still without symmetry, to 8 Å. Segments of one "
              "filament stay in one half set, so the half maps do not share overlapping images.",
         look=[dict(text="The FSC card and the map.", sel="card:Fourier shell correlation|#jcards")],
         good="A map near 8 Å whose grooves run regularly along the tube.",
         guide=H + "c1-map-ab-initio-and-c1-refinement"),
    dict(id="search", stage="search", type="HelicalSymmetry", title="What the C1 map says about the symmetry",
         does="The helical symmetry (rise, twist and point group) is stated by you, and the helical refinements start from it. "
              "This job lists the screws that fit the C1 map best, as a check you read: nothing waits for it, and it "
              "changes nothing.",
         look=[dict(text="The candidate table and the score landscape over rise and twist.", sel="#stage"),
               dict(text="The job's checks: whether the map resolves the subunits around the axis at all.", sel="#jchecks|#stage")],
         good="Either the stated screw (or a multiple of it) among the best candidates, or a warning that the best screw scores "
              "no better than the same rise without twist. The second is common for a C1 map at this stage: segments of a "
              "nearly cylindrical filament align on its grooves, not on its subunits, so the map shows the grooves only and "
              "cannot confirm or contradict the stated screw. The twist may come out with the opposite sign: a C1 map can be "
              "the mirror image, and the helical refinement handles the hand.",
         bad="A clear best candidate that is neither the stated screw nor a multiple of it: check the stated symmetry against "
             "its source before refining.",
         pitfalls="Rises finer than half the map's pixel are not searched, and a map coarser than the subunit spacing shows a "
                  "groove rather than a lattice. With an unknown filament this job is where the symmetry is chosen, and a choice "
                  "is checked against a deposited map or model whenever one exists.",
         guide=H + "search-the-map"),
    dict(id="helical", stage="helical", stages=("helical", "full", "refine1", "refine"), type="Refine3D",
         title="Helical refinement",
         does="The screw is imposed on each half map after every iteration, and rise and twist are refined from the stated "
              "values. The first refinement starts from the C1 map and the C1 poses. It keeps each segment's tilt and in-plane "
              "angle, but searches the angle about the axis and the shift along it within the priors in its first two "
              "iterations, starting at 30 Å: a C1 map of a nearly cylindrical filament fixes neither. Later refinements start "
              "from the helical poses before them and keep them. The route refines four times: on the binned segments, on the "
              "segments at the micrographs' pixel size, and after each of two CTF refinements.",
         look=[dict(text="The FSC card: the corrected curve in the helical mask.", sel="card:Fourier shell correlation|#jcards"),
               dict(text="The refined rise and twist in the key numbers.", sel="#kpis"),
               dict(text="The map: the subunits and their helices.", sel="#v3open")],
         good="Rise and twist refined close to the stated values, and a finer resolution at each finer step. After a CTF "
              "refinement the rise may move by a few tenths of a percent: the CTF refinement fits the magnification "
              "(fit_mag, on by default), a change of pixel scale that the refined rise absorbs. Compare rises only between "
              "refinements on the same pixel scale.",
         bad="A rise far from the stated one, by more than a magnification change explains, or a map without subunits.",
         pitfalls="A neighbouring lattice on the same groove (one subunit more or fewer per few turns) lies within the refined "
                  "range of rise and twist, and a refinement that settles on it reports a half-map resolution as fine as on "
                  "the right one. The comparison with a deposited map or model is the check. The 'density outside the mask' "
                  "warning of a helical map comes from the mask's taper along z, by design.",
         guide=H + "helical-refinement-with-pose-refinement"),
    dict(id="ctf", stage="ctf1", stages=("ctf1", "ctf2"), type="CtfRefine", title="CTF refinement",
         does="Each segment's defocus is fitted against its own half map, and with it the beam tilt, trefoil and magnification. "
              "The first round searches a wide defocus range: at small defocus the micrograph fits can be a thousand Å off.",
         look=[dict(text="The defocus changes and the fit scores.", sel="#jcards")],
         good="A large median change in the first round and a small one in the second.",
         guide=H + "high-resolution-re-extract-ctf-refinement-refinement-again"),
    dict(STEPS[-3], guide=G + "helical-filaments-tobacco-mosaic-virus"),
    dict(STEPS[-2], does="Half-map resolution says how self-consistent a map is, not that it is right. Import EMD-55006 (the "
                         "deposited map from all 5,824 micrographs of this entry), align your map onto it with Map tools (operation "
                         "align) and read the FSC between them. For a helical refinement's map the job measures that FSC in the "
                         "map's own helical mask (the cylinder times the taper along z): the map is tapered along its axis and the "
                         "deposited map runs through the whole box, so their unmasked FSC falls to 0.5 near 36 Å on the right "
                         "lattice and on a wrong one alike. On this data a helical refinement that kept the C1 poses' angle about "
                         "the axis settled on the neighbouring lattice (50 subunits in 3 turns instead of 49, rise 1.374 Å, twist "
                         "21.604°) and reported 2.43 Å from its half maps; only this comparison showed it: FSC 0.5 at 27 Å in the "
                         "helical mask, against about 2 Å for a map on the right lattice.",
         guide=H + "measure-against-a-deposited-map"),
    dict(STEPS[-1], does="The route ends here, but the project is yours. Helical 3D classification sorts filament types; the "
                         "Helical symmetry job finds the symmetry of a filament whose symmetry is not known. Run any job from New job; "
                         "Next on a job page suggests what usually follows it.",
         guide=G + "where-to-go-next"),
)

# what one real run gave, per dataset and step
MEASURED = {
    "hiv": {
        "data": "37.4 GB from the PDBj mirror, one file at a time, in about 3 hours on one afternoon (between 0.2 and 9 MB/s).",
        "import": "2 tilt series, 82 tilts, movie pixel 0.675 Å.",
        "motion": "CTF fit 8.3 Å (median over the tilts; tilt images hold little dose), defocus about 2.6 µm, drift 2.3 Å; hand from the CTF -1 (slope 0.92 +- 0.06), as imported. 115 s of computing.",
        "align": "Gold on both series (59 and 60 beads), mean residual 2.4 Å; each series lost only its blank -60 degree tilt. 588 s.",
        "tomograms": "Two tomograms of 300 x 518 x 500 voxels at 10 Å, half-tomogram agreement half_cc_20_60 0.445. 50 s.",
        "pick": "15 spheres, 9,229 picks. 7 s.",
        "extract": "Bin 6: 7,981 particles (1,248 seen on too few tilts). Bin 2: 5,769, after the first map's duplicates. Bin 1: 5,540, then 5,411 at crop 224.",
        "denovo": "16.54 Å (the bin-6 Nyquist is 16.2 Å) from 7,981 particles in 432 s; 2,212 particles ended on the same lattice point as another and were left out of the next extraction.",
        "refine2": "6.40 Å from 5,769 particles in 232 s: short of the bin-2 Nyquist (5.4 Å). The job warned of anisotropy (cFAR 0.05) and marked the map for review; at bin 1 the cFAR was 0.38.",
        "ctf": "First round: 33 of 82 tilts fitted (the others' signal does not pass their first CTF zero), median change 76 Å; second round 32 tilts, 21 Å.",
        "polish": "34 tilts shifted, median 0.27 Å. The half sets confirmed 8 of them and a random split of each tilt's particles 26 (a sign of a displacement that varies over the image: the second round fits a warp, median shift 0.21 Å).",
        "refine1": "4.55 Å from 5,441 particles in 316 s (each job's automatic mask, corrected FSC 0.143); directional resolution 4.2 to 6.5 Å.",
        "final": "4.58 Å from 5,411 particles, 1,083 of them (20 %) left out of the reconstructions, in 660 s: no better than the first bin-1 round on these two series.",
        "compare": "The last refinement's map aligned onto EMD-4015 (3.9 Å, this entry's full data set): the hand as it came (score 0.69, mirrored 0.43), FSC 0.5 at 6.17 Å and 0.143 at 4.32 Å between the two maps, in 25 s.",
        "next": "Tilt movies to map in 50 min of computing on one RTX PRO 4000 Blackwell (24 GB): the sum of the 16 jobs' times.",
    },
    "tmv": {
        "data": "2.5 GB to download: 75 single-image MRC files of 33.6 MB from EMBL-EBI.",
        "import": "75 files, each marked as a single image (one frame).",
        "motion": "CTF fit 4.47 Å (median; 3.60 to 5.78 Å), defocus 0.74 µm (median; 0.36 to 1.0 µm), one micrograph's fit marked as failed. 85 s.",
        "pick": "211 filaments, 9,563 segments, 86 s.",
        "extract": "9,544 segments at 1.71 Å per pixel (19 duplicates removed), 86 s; the same 9,544 at 0.91 Å per pixel, 60 s.",
        "class2d": "30 classes in 186 s; 47 segments per filament on average.",
        "select": "27 of 30 classes kept by eye: 8,977 segments; 567 left out.",
        "initial": "C1, 5.87 Å at a 2.9 Å working pixel, in 66 s.",
        "c1": "7.76 Å at 3.8 Å per pixel in 54 s: a rod with grooves, no subunits.",
        "search": "71 s. Best screw 23.36 Å and -0.49°, the groove, with the warnings that rises below 1.9 Å were not searched and that this screw scores no better than the same rise without twist.",
        "helical": "Searched start, first iteration at 30 Å: 1.3993 Å and 22.036°, 3.45 Å (the Nyquist limit at 1.71 Å per pixel is 3.43 Å) from 8,952 segments in 209 s. At 0.91 Å per pixel: 2.32 Å in 323 s; after the first CTF refinement 2.12 Å in 340 s; after the second 2.12 Å in 348 s, rise 1.3991 Å, twist 22.036°.",
        "ctf": "First round: median defocus change 56 Å, 226 s; second round 9 Å, 228 s. Magnification within 0.05 % of 1.",
        "sharpen": "B-factor -32 Å², 2.12 Å, 29 s; local resolution 2.18 Å median.",
        "compare": "The last refinement's map aligned onto EMD-55006: the hand as it came (score 0.80), FSC 0.5 at 2.15 Å and 0.143 at 1.93 Å in the map's helical mask, 44 s. The first helical refinement's map (1.71 Å per pixel) read 3.42 Å and 3.39 Å against it.",
        "next": "Micrographs to map in 40 minutes of computing on one RTX 4500 Ada: the sum of the jobs' times from Import to Sharpen.",
    },
    "betagal": {
        "data": "6.4 GB to download.",
        "import": "24 movies.",
        "motion": "CTF fit 3.35 A (median of 24, worst 4.9 A), drift 12 A, defocus about 1.05 um. 96 s of computing for this step, Pick and Extract together, on one GPU (RTX 4500 Ada).",
        "pick": "5,774 picks, 241 per micrograph, at the automatic threshold, from 10,539 candidates. The first 8 micrographs chose the disk of 0.6 of the diameter (the job's settings name it).",
        "extract": "5,774 particles, box 450 px at 0.885 A/px (398 A): large, because this data's defocus spreads high-resolution signal far.",
        "class2d": "23 classes in 60 s (50 asked for; a set of 5,774 particles gets one class per 250 particles, min_per_class). The 15 largest classes were sharp, in several views (228 to 445 particles each, 8.5 to 12 A); the 8 smallest were blurred.",
        "select": "15 of 23 classes kept by eye: 4,783 particles (83 %). Kept: every class that shows the particle with internal features, in top, side and tilted views. Left out: the 8 smallest classes (79 to 183 particles), smooth blobs at 17 to 25 A without features; one of them had the particle's outline but nothing inside it.",
        "initial": "D2, 5.8 A at a 2.9 A/px working pixel, in 146 s.",
        "refine": "2.95 A in 197 s from 4,774 particles (masked, corrected, FSC 0.143). Loose mask 3.24 A, spherical 3.52 A, unmasked 4.02 A: the unmasked number suffers from a 398 A box mostly full of solvent. Directional FSC 2.86 to 3.24 A, cFAR 0.73.",
        "sharpen": "B-factor -59 A2, 2.95 A, 111 s with the local resolution. The job notes a curved Guinier plot (B -27 A2 over the lower half of the fit range, -81 A2 over the upper half).",
        "compare": "Against EMD-7770 (1.9 A, other data): the map as it came fitted (score 0.81, mirrored 0.23), so this run's hand was right; FSC 0.5 at 3.53 A. The hand differs between runs by chance: an earlier run of the same chain came out mirrored.",
        "next": "Movies to map in about 10 minutes of computing on one RTX 4500 Ada (96 + 60 + 146 + 197 + 111 s). Times depend on the GPU and the disk.",
    },
    "t20s": {
        "data": "43.5 GB to download from EMBL-EBI; at 5 MB/s this takes about 2.5 hours.",
        "import": "20 movies, with the gain reference beside them.",
        "motion": "CTF fit 3.55 A (median), drift 12 A, defocus about 1.7 um; about 1 minute of computing for this step, Pick and Extract together. The job warns that the frames look as smooth without the gain as with it (0.276 vs 0.28); with the gain applied, flipped in y, the map below is right.",
        "pick": "10,735 picks, 537 per micrograph, at diameter 150 A. A diameter of 120 A with closer spacing gave 33,061 picks, 10,963 of them later removed as duplicates, and a wrong map (see the deposited-map step).",
        "extract": "10,735 particles, box 288 px at 1.315 A/px (379 A).",
        "class2d": "50 classes asked for; the current default makes 42 from 10,735 particles (one per 250, min_per_class). The recorded run had 50 classes, in 3 minutes: stacked rings from the side, seven-fold rings from the top, and a tail of small blurred classes.",
        "select": "In the recorded run, 33 of 50 classes kept: 8,728 particles (81 %), every side and top view; the speckled discs and the small blurred classes left out.",
        "initial": "D7, 5.7 A at a 2.9 A/px working pixel, in 64 s.",
        "refine": "3.10 A in 67 s from 8,619 particles (masked, corrected, FSC 0.143). Loose mask 3.27 A, spherical 3.29 A, unmasked 3.64 A. Directional FSC 2.90 to 3.24 A, cFAR 0.74. Nyquist here is 2.63 A.",
        "sharpen": "B-factor -83 A2, 3.10 A, 4 s.",
        "compare": "Against EMD-6287 (2.8 A, the same dataset's published map): the hand was right (score 0.83, mirrored 0.66), FSC 0.5 at 3.51 A. A run with over-picked particles (120 A diameter) reported 3.87 A with a directional-resolution warning but no error: FSC 0.5 against this map at 42 A or worse, with the chambers in the wrong places. Half-map resolution did not show that; this comparison did.",
        "next": "Movies to map in about 6 minutes of computing. Times depend on the GPU and the disk.",
    },
}
# what a tutorial's dataset states, per step: facts of the deposit and the values the route fills in, known before any
# run (the lessons stay true for any project of the route; MEASURED holds what a run gave). The panel shows them as
# "On this data", only on that dataset.
STATED = {
    "tmv": {
        "import": "Each file of this deposit holds one micrograph, already summed from its movie and dose-weighted, so "
                  "Import marks them as single images: one frame each.",
        "motion": "Single images: no motion to correct. The job bins each micrograph by 2, from 0.4568 to 0.91 Å per pixel, "
                  "and fits its CTF. The optics come from the deposited entry, whose defocus range is 0.35 to 0.85 µm.",
        "pick": "Filament width 180 Å, the diameter of tobacco mosaic virus; a segment every 28.16 Å, 20 times the "
                "entry's nominal rise of 1.408 Å.",
        "extract": "First at 1.71 Å per pixel (a 411 Å box of 450 pixels cut to 240), then at the micrographs' 0.91 Å per "
                   "pixel (after MotionCtf's bin 2).",
        "class2d": "The virus's 23 Å helical pitch gives layer lines at 23 Å and 11.5 Å.",
        "select": "One rigid filament type: nearly every class is expected to show it.",
        "initial": "A rod about 180 Å wide, the filament width.",
        "search": "The tutorial states the screw of the deposited entry: rise 1.40 Å, twist +22.035 degrees, point group "
                  "C1 (the entry's nominal rise of 1.408 Å is on another pixel scale). The C1 map's working pixel is about "
                  "3.8 Å, and rises finer than half of it (1.9 Å) are not searched: on this map the job cannot list the "
                  "stated 1.40 Å screw, and it reads the grooves instead.",
        "helical": "Stated rise 1.40 Å and twist +22.035 degrees. The first two refinements run at 1.71 and 0.91 Å per "
                   "pixel. The two CTF refinements fit the magnification (fit_mag is left on), so after them a rise of "
                   "1.39 to 1.40 Å is as expected: on this entry the helical guide records 1.400 Å becoming 1.393 Å "
                   "with a 0.4 % magnification change.",
    },
}
# what the deposited map step opens, per dataset
DEPOSITED = {"betagal": "7770", "t20s": "6287", "hiv": "4015", "tmv": "55006"}
ROUTES = {"spa": STEPS, "sta": STEPS_STA, "helical": STEPS_HELICAL}


def mode_of(dataset: str = "", mode: str = "") -> str:
    """The route's mode: a tutorial dataset's kind, else the given one, else single particles."""
    if dataset:
        from .tutorial import dataset as _ds
        return _ds(dataset).kind
    return mode if mode in MODES else "spa"


def steps_for(dataset: str = "", mode: str = "") -> list[dict]:
    """The lessons for a tutorial's dataset, or for an ordinary project ("": no measured numbers, no tutorial-only steps),
    of the route `mode` (the dataset's kind for a tutorial)."""
    out = []
    for s in ROUTES[mode_of(dataset, mode)]:
        if s.get("tutorial_only") and not dataset:
            continue
        d = {k: v for k, v in s.items() if k not in ("try_", "tutorial_only")}
        tr = s.get("try_")
        if tr:
            d["try"] = dict(tr)
            if tr.get("deposited"):
                d["try"]["form"] = dict(type="ImportMap", params=dict(emdb_id=DEPOSITED.get(dataset, "")))
        if dataset and s["id"] in MEASURED.get(dataset, {}):
            d["measured"] = MEASURED[dataset][s["id"]]
        if dataset and s["id"] in STATED.get(dataset, {}):
            d["stated"] = STATED[dataset][s["id"]]
        out.append(d)
    return out


def load(root: str) -> dict:
    try:
        with open(os.path.join(root, FILE), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    return {"on": False, "step": "", "tried": [], "folded": False, "dataset": "", "mode": "", **d}


def save(root: str, values: dict) -> dict:
    d = {**load(root), **values}
    tmp = os.path.join(root, f"{FILE}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    pathmap.replace(tmp, os.path.join(root, FILE))
    return d
