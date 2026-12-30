# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The view spec of the standalone 3D view (web/view.html + view.js, GET /view; render.py drives it headless): one JSON
object that says what is shown (maps by job or project path, an atomic model) and how (level, look, lighting, model
style, camera, background). `normalize` checks a spec and fills the defaults; `help_text` lists the keys. Pure Python
(no numpy / torch): the MCP server, the CLI, the dashboard and the page's resolver share it.

A spec is a plain dict; every key is optional:

    {"maps": ["48"], "level": {"sigma": 3}, "style": "paper", "lighting": "soft", "background": "white",
     "camera": {"axis": "z", "turn_deg": [0, 30, 0], "zoom": 1.2}}
    {"model": "54", "surface": "solid", "color_by": "chain", "map_by_model": True, "camera": {"residue": "A:161"}}

The page's window.celerisView.camera() returns the "camera" part of the view as it stands (quat, dist, pan, center), so a
view posed by hand is reproduced exactly by giving it back.

A Studio scene (studio.py, web/studio.html) is a spec with `objects` instead of maps / model: several models and maps,
each shown or hidden, with its own style and colours, plus per-selection styles (reps), labels, distances, an interface
and the renderer's settings (graphics):

    {"objects": [{"model": {"path": "models/7a4m.cif"}, "style": "cartoon", "color_by": "chain"},
                 {"map": {"job": "48"}, "visible": false, "level": {"sigma": 4}}],
     "reps": [{"select": "A:30-40", "style": "sticks"}], "labels": [{"select": "A:35"}],
     "interface": {"object": 0, "a": "A", "b": "B"}, "graphics": {"raytrace": "progressive", "rtSamples": 128}}"""
from __future__ import annotations

import difflib
import json
import math
import re

STYLES = ("default", "clay", "paper", "depth", "localres")             # web/volume.js STYLES
PALETTES = ("Ice", "Gold", "Mint", "Coral", "Lilac", "Studio", "Navy on white", "Sand on cream")   # volume.js PALETTES
LIGHTING = ("simple", "soft", "full")
SURFACES = ("solid", "transparent", "mesh")
MODEL_MODES = ("ribbon", "sticks", "trace", "off")                     # web/modelview.js set({mode})
COLOR_BY = ("chain", "element", "q", "cc", "b")
MATERIALS = ("standard", "matte", "soft", "full", "flat")              # modelview.js MATERIALS
LOOKS = ("bright", "coot", "cootchain", "dim_rim")                                  # modelview.js LOOKS
BACKGROUNDS = ("shown", "white", "transparent")
AXES = ("z", "y", "x", "side")                                          # volume.js view(axis)
SIZES = (96, 160, 256, 384)                                             # load size (voxels across the particle's cube)
CUTS = ("surface", "cut", "section")
RAMP_NAMES = ("rdylbu", "turbo", "rainbow", "redwhiteblue", "viridis", "magma", "cyanmaroon", "greys")   # volume.js CMAPS
COLORMAPS = RAMP_NAMES + tuple(n + "_r" for n in RAMP_NAMES)             # (_r: reversed)
# a Studio map's colouring (MAP_OWN): one colour, a second volume (local resolution, another map), the model's colours,
# and (studio-maps, web/studiomaps.js) the distance from a centre / an axis, the height along an axis, the models'
# Coulombic potential at the surface (studio_maps.potential_field)
MAP_COLOR_BY = ("single", "localres", "model", "map", "radial", "cylindrical", "height", "electrostatic")
MAP_GEOM_BY = ("radial", "cylindrical", "height")
MAP_AXES = ("x", "y", "z")
SEGMENT_MAX_REGIONS = 1000
# Studio lights (version 4; volume.js RAY_GLSL rtLight*): a list over the key light (the dome) and the rig's fill / rim
LIGHT_KINDS = ("sun", "point", "spot", "area")
AREA_SHAPES = ("rect", "disk")
MAX_LIGHTS = 8
FOG_FADES = ("background", "desaturate", "transparent")
COMPARE = ("together", "tiles")
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
IFACE_CONTEXT = ("keep", "fade", "grey", "hide", "cartoon")    # (fade / grey: read as coloring.fade select interface)
IFACE_FADE = (0.62, 1.0)          # the interface's rest faded toward the background / greyed: coloring.fade amounts
IFACE_LABEL_FORMATS = ("res3", "res1", "chain-num-res", "res3-chain", "chain-res1")   # = studioiflabels.js FORMATS
IFACE_LABEL_KEY = re.compile(r"^[A-Za-z0-9]{1,4}:-?\d+[A-Za-z]?:[A-Za-z0-9]{1,5}(@[A-Za-z0-9'\"*]{1,4})?$")
MAX_IFACE_EDITS = 500
RT_QUALITY = ("preview", "figure", "poster")                          # volume.js RT_QUALITY
RT_LIGHTS = ("studio", "soft", "sun", "key_dome")                      # volume.js RT_LIGHTS
RT_TONES = ("filmic", "exponential", "agx", "neutral")
RT_ENVS = ("dome", "studio", "sunset", "cool", "overcast", "dark")      # volume.js RT_ENVS: the environment's gradients
RT_FLOORS = ("off", "catcher", "floor")
RT_CLOUDS = ("off", "surface", "alone")                                # volume.js rtCloud: the map's density as a cloud
RT_HAZES = ("off", "on")                                               # volume.js rtHaze: a haze with light shafts
RT_SPECKS = ("off", "on")                                              # volume.js rtSpecks: tiny glowing / reflecting specks
RT_SPECK_UNITS = ("A", "px")                                           # rtSpeckUnit: their size in A or in pixels of the view
RT_SPECK_SPREADS = ("haze", "shell")                                   # rtSpeckSpread: where they float
RT_MATERIALS = {"soft_satin": (0.55, 0.04), "matte": (1.0, 0.0), "satin": (0.5, 0.04), "glossy": (0.25, 0.08)}
PROJECTIONS = ("perspective", "orthographic")
# the path tracer's options in a spec (raytrace: {...}) -> volume.js setGraphics keys, with their ranges
RT_KEYS = {"samples": ("rtSamples", 1, 16384), "bounces": ("rtBounces", 1, 2), "denoise": ("rtDenoise", 0.0, 1.0),
           "ao_radius_a": ("rtAoRadius", 0.0, 500.0), "ao_strength": ("rtAoStrength", 0.0, 1.0),
           "roughness": ("rtRoughness", 0.04, 1.0), "reflectivity": ("rtReflectivity", 0.0, 1.0),
           "light_size": ("rtLightSize", 0.0, 0.5), "environment": ("rtEnvironment", 0.0, 2.0),
           "cloud_density": ("rtCloudDensity", 0.0, 10.0), "cloud_lo": ("rtCloudLo", 0.0, 2.0),
           "cloud_hi": ("rtCloudHi", 0.05, 4.0), "cloud_anisotropy": ("rtCloudG", -0.9, 0.9),
           "haze_density": ("rtHazeDensity", 0.0, 4.0), "haze_anisotropy": ("rtHazeG", -0.9, 0.9),
           "speck_amount": ("rtSpeckAmount", 0.0, 4.0), "speck_size": ("rtSpeckSize", 0.1, 40.0),
           "speck_glow": ("rtSpeckGlow", 0.0, 1.0), "speck_brightness": ("rtSpeckBright", 0.0, 20.0),
           "speck_seed": ("rtSpeckSeed", 0, 99999), "speck_light": ("rtSpeckLight", 0.0, 50.0)}
RT_CHOICES = {"quality": ("rtQuality", RT_QUALITY), "lights": ("rtLights", RT_LIGHTS), "tone": ("rtTone", RT_TONES),
              "cloud": ("rtCloud", RT_CLOUDS), "haze": ("rtHaze", RT_HAZES), "specks": ("rtSpecks", RT_SPECKS),
              "speck_unit": ("rtSpeckUnit", RT_SPECK_UNITS), "speck_spread": ("rtSpeckSpread", RT_SPECK_SPREADS)}
RT_COLORS = {"cloud_color": "rtCloudColor", "haze_color": "rtHazeColor",   # '#rrggbb' (cloud: '' = the map's own;
             "speck_color": "rtSpeckColor"}                                 #  specks: '' = the light's)
RT_SAMPLES = {"preview": 32, "figure": 128, "poster": 1024}
# viewer graphics a spec may set (graphics: {...}): volume.js GRAPHICS_DEFAULTS keys and their ranges / choices
GRAPHICS = {"ao": (0, 2), "radius": (0.25, 3), "shadow": (0, 1), "softness": (0.25, 3), "azimuth": (-180, 180),
            "elevation": (5, 85), "ambient": (0.25, 2), "key": (0, 2), "specular": (0, 2), "outlineWidth": (0.5, 4),
            "outlineSensitivity": (0.002, 0.05), "outlineTint": (0, 1), "dof": (0, 1), "focus": (-1, 1), "focusRange": (0.02, 1), "focusA": (-1000, 1000), "focusRangeA": (0, 200), "blur": (0, 12),
            "fog": (0, 1), "fogStart": (-1, 1), "exposure": (-2, 2), "contrast": (0.5, 2), "saturation": (0, 2),
            "fov": (5, 100), "rtRoughness": (0.04, 1), "rtReflectivity": (0, 1), "rtLightSize": (0, 0.5),
            "rtEnvironment": (0, 2), "rtDenoise": (0, 1), "rtAoRadius": (0, 500), "rtAoStrength": (0, 1),
            "rtSamples": (1, 16384), "rtBounces": (1, 2), "rtFill": (0, 4), "rtRim": (0, 4),
            "rtFloorY": (-3, 0), "bloom": (0, 1), "rtEnvStrength": (0, 4),
            "rtCloudDensity": (0, 10), "rtCloudLo": (0, 2), "rtCloudHi": (0.05, 4), "rtCloudG": (-0.9, 0.9),
            "rtHazeDensity": (0, 4), "rtHazeG": (-0.9, 0.9),
            "rtSpeckAmount": (0, 4), "rtSpeckSize": (0.1, 40), "rtSpeckGlow": (0, 1), "rtSpeckBright": (0, 20),
            "rtSpeckSeed": (0, 99999), "rtSpeckLight": (0, 50)}
GRAPHICS_CHOICES = {"quality": ("auto", "fast", "high", "ultra"), "projection": PROJECTIONS, "rtQuality": ("custom",) + RT_QUALITY,
                    "rtLights": RT_LIGHTS, "rtTone": RT_TONES, "raytrace": ("off", "progressive"), "outlineColor": None,
                    "rtQmc": (True, False), "rtEnv": RT_ENVS, "rtFloor": RT_FLOORS, "bgGradient": None,
                    "meshLayers": ("all", "front"),     # (meshLayers: a mesh's front layer only)
                    "rtCloud": RT_CLOUDS, "rtHaze": RT_HAZES, "rtCloudColor": None, "rtHazeColor": None,
                    "rtSpecks": RT_SPECKS, "rtSpeckUnit": RT_SPECK_UNITS, "rtSpeckSpread": RT_SPECK_SPREADS,
                    "rtSpeckColor": None}
# the volumetric media's settings (version 6): a spec of an older version had none - they are dropped, so it draws as before
VOLUMETRIC_KEYS = ("rtCloud", "rtCloudDensity", "rtCloudLo", "rtCloudHi", "rtCloudColor", "rtCloudG", "rtHaze",
                   "rtHazeDensity", "rtHazeColor", "rtHazeG")
# the specks' settings (version 11): an older spec had none - dropped, so it draws as before
SPECK_KEYS = ("rtSpecks", "rtSpeckAmount", "rtSpeckSize", "rtSpeckUnit", "rtSpeckGlow", "rtSpeckBright", "rtSpeckColor",
              "rtSpeckSpread", "rtSpeckSeed", "rtSpeckLight")
PDB_ID = re.compile(r"[0-9][A-Za-z0-9]{3}|[Pp][Dd][Bb]_[A-Za-z0-9]{8}")      # (fullmatch) modelval.is_pdb_id's rule
AF_ID = re.compile(r"AF-[A-Za-z0-9]{6,10}-F\d+", re.I)
MAX_OBJECTS = 32                    # a Studio scene's models and maps
# a Studio placement object (a PlaceMolecules job, studio.py resolve / web/studioscene.js placement): its colouring, the
# type palettes, the tomogram's display and the copies kept (a type's copies by their distance to the membranes)
PLACE_COLOR_BY = ("type", "class", "score", "depth", "membrane", "orientation", "half", "localres")
PLACE_PALETTES = ("job", "cellular", "illustrative", "goodsell", "pastel", "okabe_ito", "tol_bright", "ibm", "muted", "vivid", "studio")
PLACE_TOMO = ("off", "slice", "slab")
PLACE_SHOW = ("all", "bound", "free")      # a type's copies: all, those within bound_a of a membrane, the others
PLACE_KEY = re.compile(r"^[\w.+-]{1,60}$")  # a type's / segmentation's key (placemol.py: t<N>, s<N>)
# Studio scenes (studio.py, web/studioscene.js)
OBJECT_STYLES = ("cartoon", "sticks", "ball", "spheres", "surface")               # a model object's representation
REP_STYLES = ("cartoon", "sticks", "ball", "spheres", "hidden", "keep", "surface", "snfg",
              "snfg_sticks")   # a selection's (reps; keep: a colour alone; surface: the model's molecular surface over it;
#                               snfg: sugars as 3D-SNFG symbols, linked by sticks; snfg_sticks: symbols in the sugars' sticks)
# a layer's displays over its style (version 12; ChimeraX show / hide): cartoon, atoms, surface - each true / false
LAYER_SHOWS = ("cartoon", "atoms", "surface")
ATOM_STYLES = ("sticks", "ball", "spheres")
# the residue schemes of the colour model (studio_colour.py RES_SCHEMES, web/studiocolour.js): residue type, Clustal X's
# colours, by name, the partner chain in contact, burial, distance from atoms (color_from), from the centre, alternating
RES_SCHEMES = ("restype", "clustal", "resname", "contact", "burial", "distance", "depth", "alternate")
OBJECT_COLORS = ("chain", "element", "ss", "b", "q", "cc", "hydrophobicity", "entity", "single", "coulombic",
                 "conservation", "attribute", "rainbow", "rainbow_model", "copy") + RES_SCHEMES   # rainbow: N -> C per chain; _model: over the model; attribute: studio_attr.py (version 10)
# the nucleotides' styles (web/modelgeom.js nucleicGeometry; studioscene.js nucleotideStyles): slab (a rounded box - or
# shape ring, the base's rings - over each base, a tube from the backbone), fill (sticks, the rings filled), ladder (a rung
# per base pair, a stub for an unpaired base), stubs, sticks (the sugar's and base's atoms), off (the backbone tube alone);
# classic (the scene default of a spec before version 9: its look then - sticks, the Illustrative preset's rungs)
NUC_STYLES = ("slab", "fill", "ladder", "stubs", "sticks", "off")
NUC_SHAPES = ("box", "ring")
CARTOON_STYLES = ("modern", "flat_band", "tube")                              # web/modelgeom.js CARTOON_MODERN, CARTOON (flat_band)
NUC_COLORS = ("model", "base")                                         # or '#rrggbb'
PART_COLORS = ("chain", "entity", "ss", "b", "q", "cc", "hydrophobicity", "coulombic", "rainbow", "rainbow_model") + RES_SCHEMES  # a layer's scheme (reps color_by; studiocmd PART_SCHEMES)
SURFACE_KINDS = ("gaussian", "ses")                                    # studio.py molecular_surface
LEGEND_PLACES = ("bottom-right", "bottom-left", "top-right", "top-left")
COLOR_RAMPS = ("current", "legacy")                                    # studioscene.js RAMPS / the ramps of before
ALIGNMENT_NAME = re.compile(r"^[\w][\w .-]{0,79}$")                   # studio.py NAME (studio/alignments/<name>.fasta)
CHAIN_COLORS = ("studio", "pastel", "goodsell", "muted", "okabe_ito", "vivid", "tol_bright", "ibm", "illustrative", "viridis",
                "cividis", "tol_light", "tol_vibrant", "named", "primary", "greys", "cellular", "magma",
                "plasma")                                              # studioscene.js SCHEMES, SEQ; studiocolour.js PALETTES, SEQ
# renamed choices: a saved scene, a script or a command with the old name reads as the new one (studioscene.js
# PRESET_ALIASES and the JS tables keep the same pairs)
CHOICE_ALIASES = {LOOKS: {"classic": "dim_rim"}, RT_LIGHTS: {"classic": "key_dome"}, tuple(RT_MATERIALS): {"classic": "soft_satin"},
                  CARTOON_STYLES: {"classic": "flat_band"}, CHAIN_COLORS: {"classic": "named"}}
PRESET_ALIASES = {"studio": "soft_outline", "cartoon": "flat_outline", "soft_studio": "satin_grey", "figure": "manuscript_traced"}
# the spec's version, one migration for every old spec (normalize):
#   none / 1 - saved by older versions (the Studio's Render tab): material / look set to the soft / bright model it was
#              drawn with, whatever its preset's name;
#   2        - leaves material / look unset (a Studio scene: its preset's);
#   3        - the current colour ramps of B-factor, Q, CC and
#              hydrophobicity and the colour key; a spec of version 1 or 2 keeps the ramps it was drawn with
#              (color_ramps legacy) and no key (legend false) unless it says otherwise.
#   4        - a map object's own settings (MAP_OWN), lights,
#              depth_fog, focus_fog and the effects in graphics (rtEnv, rtFloor, bloom, bgGradient ...). Each is off
#              unless given, so a spec of version 1 - 3 draws as before: nothing to migrate.
#   5        - a depth fog without a colour fades to the background as drawn (older: flat, kept).
#   6        - the path tracer's volumetric media in graphics / raytrace (VOLUMETRIC_KEYS:
#              the map's density as a cloud, a haze with light shafts). Off unless given; an older spec's are dropped
#              (none could be given before), so it draws as before.
#   7        - placement objects (a PlaceMolecules job: its types, segmentations, slab, tomogram;
#              PLACEMENT_KEYS). An older spec has none: nothing to migrate. A placement's defaults are those of version 7.
#   8        - annotations: markers, dots, arrows, pointers, axes, planes, centroids and
#              measurements (ANNOTATION_KINDS). An older spec has none - any given are dropped, so it draws as before.
#   9        - nucleotides drawn as slabs over the tube by default (nucleotide_style,
#              objects[i].nucleotides, layers nucleotides). A spec of version 1 - 8 with objects keeps the look it was drawn
#              with: nucleotide_style classic unless given.
#   10       - a model object's transform, colour / size by attribute (color_by attribute,
#              attribute, palette, size_by), the scene's comparisons and attributes (studio_align.py, studio_attr.py).
#              None of them unless given: an older spec draws as before, nothing to migrate.
#   11       - the path tracer's specks in graphics / raytrace (SPECK_KEYS: tiny glowing or
#              reflecting specks about the scene). Off unless given; an older spec's are dropped, so it draws as before.
#   12       - layered display (ChimeraX's model): a layer's cartoon, atoms and surface are
#              independent (LAYER_SHOWS); a sticks / ball / spheres layer shows the atoms and keeps the cartoon, whose
#              residues leave their backbone to it. Older: such a layer replaced the cartoon (cut at the residues, their
#              full backbone in sticks) - migrated to the same style with cartoon false; an interface's residues
#              likewise (interface full_residues true), so an older scene draws as before.
#   13       - the modern cartoon by default (cartoon_style, objects[i].cartoon.style:
#              web/modelgeom.js CARTOON_MODERN). A spec of version 1 - 12 with objects keeps the look it was drawn with:
#              cartoon_style flat_band unless given.
#   14       - the glowing specks light the scene (graphics rtSpeckLight, raytrace speck_light:
#              x their glow, 10 by default). A spec of version 11 - 13 with specks keeps the look it was drawn with:
#              rtSpeckLight 0 unless given (none could be).
#   15       - a model's copies: assembly (a biological assembly generated from the file's
#              operators), symmetry (a point-group / helical expansion about a centre), mates (crystal symmetry mates,
#              symexp), cell (the unit cell's edges); color_by copy; the cartoon's look tube (cartoon.style tube, radius:
#              a uniform tube through the C-alphas / phosphates, no helices, strands or arrows). None of them unless
#              given: an older spec draws as before, nothing to migrate.
#   16       - clip planes: clip {mode: planes, front_a, back_a} - a front (near) and a
#              back (far) plane of the view, each on (A from the centre of rotation along the view, negative toward the
#              viewer) or off (absent / None), as ChimeraX's clip near / far. A slab {mode: slab, depth_a, thick_a} of any
#              version is read as the two planes it is (front_a = -depth_a - thick_a / 2, back_a = -depth_a + thick_a /
#              2: the same picture); section unchanged.
# New scenes - the Studio's page, a script that wants a preset's own model - say 16
SPEC_VERSION = 16
MAX_STATES = 100_000                    # objects[i].state (Studio: a multi-model file's state; studio.state_of clamps it)
SPECK_LIGHT_SINCE = 14                                                 # (the version whose glowing specks light the scene)
LAYERED_SINCE = 12                                                     # (the version whose atom styles keep the cartoon)
NUC_SINCE = 9                                                          # (the version that draws nucleotides as slabs)
CARTOON_SINCE = 13                                                     # (the version that draws the modern cartoon)
# Studio annotations (version 8; web/studioannot.js draws and measures them): kind -> its own keys besides id, kind, color,
# visible; a place is {xyz: [x, y, z] (A)} | {atom: '[#N/]A:161:NZ'} | {select, atoms: all | ca | residue} | {ref: an id}
ANNOTATION_KINDS = {
    "marker": ("at", "radius"), "centroid": ("at", "radius"),
    "dots": ("select", "points", "atoms", "radius"), "arrow": ("from", "to", "radius", "head", "text"),
    "pointer": ("at", "text", "length", "radius"),
    "axis": ("select", "atoms", "style", "radius", "extend", "toward", "reverse"),
    "plane": ("select", "atoms", "radius", "thickness", "toward", "reverse"),
    "distance": ("a", "b"), "angle": ("a", "b", "c"), "dihedral": ("a", "b", "c", "d"),
}
ANNOTATION_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")
MAX_ANNOTATIONS, MAX_DOT_POINTS = 200, 5000
EXPORT_KEYS = {"width": (16, 8192), "height": (16, 8192), "dpi": (72, 2400), "samples": (1, 16384)}   # render.MAX_SIDE
# a selection (web/studiosel.js, the Studio's one grammar): chains, ranges, atoms (@), and / or / not, parentheses,
# comparisons (b > 50), saved selections ($name, $"a name"); the text is read by the page, never here. < compares, it
# never opens a tag: < before a letter, / ! or ? is refused
SELECT = re.compile(r"^(?![\s\S]*<[A-Za-z/!?])[\w\s,:#/'*.+~@()&|<>=!$\"?-]{0,400}$")
SELECT_LONG = re.compile(r"^(?![\s\S]*<[A-Za-z/!?])[\w\s,:#/'*.+~@()&|<>=!$\"?-]{1,4000}$")    # a named selection
# the selection now: as long as the atoms' text of a large selection (runs of residues in many chains)
SELECTION_MAX = 200000
SELECT_NOW = re.compile(r"^(?![\s\S]*<[A-Za-z/!?])[\w\s,:#/'*.+~@()&|<>=!$\"?-]{1,%d}$" % SELECTION_MAX)
ATOM = re.compile(r"^(?:#\d+/)?[A-Za-z0-9]{1,4}:-?\d+[A-Za-z]?:[\w'*\"]{1,6}$")    # [#object/]chain:number:atom

# a placement object's settings (version 7; each only when given): key -> help
PLACEMENT_KEYS = {
    "tomogram": "the tomogram (tilt series) shown: its name (default: the job's saved one, else its first)",
    "color_by": "the copies' colours: " + ", ".join(PLACE_COLOR_BY) + " (type: each type's colour, the default)",
    "palette": "the types' colours in their order (a type's own color wins): " + ", ".join(PLACE_PALETTES) + " (job: "
               "the job's own, the default)",
    "types": "per type key (as the job names them: t1, t2 ...): {visible, color, opacity 0 .. 1, outline true | false, "
             "level (map units; default the job's), smooth_a (A: the surface of the map low-passed to this resolution, "
             "a smooth illustration; 0 the map as it is), show: all | bound | free (the copies within bound_a of a "
             "membrane, or the others), bound_color (the membrane-bound copies' colour)}",
    "segments": "per segmentation key (s1 ...): {visible, color, opacity 0 .. 1, by_label true | false (a colour per "
                "membrane piece), outline true | false, smooth (rounds of Taubin smoothing of the surface, 0 .. 200: "
                "smooth membranes; 0 as segmented)}",
    "bound_a": "a copy within this distance of a membrane (A, its centre to the membrane's surface) is membrane-bound "
               "(1 .. 1000; default 1.2 x the type's radius)",
    "tomo": "the tomogram's display {mode: off | slice | slab, axis: z | y | x, pos 0 .. 1, thick_a, slab_a, contrast "
            "[lo, hi] 0 .. 1, invert, alpha 0 .. 1} (default off: no greys)",
    "slab": "a slab of the scene {axis: z | y | x, normal [x, y, z] (any direction, the tomogram's axes; over axis), "
            "pos -1 .. 1 (its centre along the axis, as a share of the tomogram's half extent), thick_a (A), caps "
            "true | false}: the copies whose centre lies in it, the membranes cut at its faces (closed by caps), or null",
    "detail": "the surfaces' level of detail over what the view needs: 0.5 .. 4 (default 1; figures: 2)",
    "box": "true: the tomogram's box edges (default false)",
}
# key: (default, help). The defaults are what the dashboard's viewer shows; None = chosen when the data are known
KEYS = {
    "maps": ([], "maps to show: job references ('48', '048_refine3d_x', '25:2' = class 2 of job 25) or project paths "
                 "('jobs/.../j048_map.mrc'), or dicts {job | path, which, cls, level, color}; which: map (default), "
                 "nomask, sharpened, sharpened_masked, localres_filtered, sharpened_local, half1, half2 or a map file's plain name. "
                 "Several maps are shown together (up to 8, each in its colour); 'map' is an alias for one"),
    "model": (None, "an atomic model: a job holding one (FitModel, RefineModel, ModelValidate, ModelMorph ...) or "
                    "{job} / {path: model file in the project (.pdb / .cif), map: the map it sits in}. Without maps "
                    "the model's own map is shown (the map its trace was made on)"),
    "level": ("default", "map threshold: 'default' (the map's clean level; with a model the report's contour), a "
                         "number (map units), {'sigma': k} or '3sigma' (the map file's mean + k x its standard deviation - "
                         "the whole map; ChimeraX's sdLevel) or {'rms': k} / '2rms' (k x the file's root-mean-square "
                         "value about zero; ChimeraX's rmsLevel)"),
    "style": ("default", "the viewer's look: " + ", ".join(STYLES) + " (localres needs a local-resolution map)"),
    "palette": (None, "map / background colour pair over the style: " + ", ".join(PALETTES)),
    "colors": ({}, "{'base': '#rrggbb' (map surface), 'bg': '#rrggbb' (background)} over the style / palette"),
    "map_colors": ([], "several maps: one '#rrggbb' per map"),
    "compare": ("together", "several maps: together (one scene) or tiles (side by side, turned together)"),
    "lighting": (None, "simple, soft (ambient occlusion) or full (soft + shadows); default: the style's"),
    "outlines": (None, "true / false: silhouette edges; default: the style's"),
    "surface": (None, "solid, transparent or mesh; default: solid for maps, transparent with a model"),
    "transparency": (None, "with a model and surface transparent: 0 .. 0.9 (default 0.7)"),
    "dust": (True, "hide small isolated pieces at the clean level"),
    "smooth": ("auto", "'auto' (the server decides: rough maps smoothed by one voxel), true or false"),
    "size": (256, "load size, voxels across the particle's cube: 96, 160, 256 or 384"),
    "localres": (False, "colour the surface by local resolution (when the job has a local-resolution map)"),
    "localres_range": (None, "[finest, coarsest] A of the local-resolution colours (default: from the surface)"),
    "colormap": ("rdylbu", "local-resolution colours: rdylbu or turbo"),
    "colour_scale": (True, "the saved picture of maps / a model (not a Studio scene: its key is 'legend') gets the colour "
                           "scale of a numeric colouring - local resolution, the model's Q / CC / B - as a bar with "
                           "values and unit, in a free corner or a band added below the picture; false: none"),
    "mask": (False, "show the job's solvent mask as a see-through shell"),
    "cut": (None, "{'mode': surface | cut | section, 'depth': -1 (back) .. 1 (front)}"),
    "model_mode": ("ribbon", "model style: " + ", ".join(MODEL_MODES)),
    "color_by": ("chain", "model colours: " + ", ".join(COLOR_BY) + " (q / cc / b: per-residue values of the job's report)"),
    "material": (None, "model material: " + ", ".join(MATERIALS) + " (default soft; a Studio scene: its preset's)"),
    "look": (None, "model look: " + ", ".join(LOOKS) + " (default bright; a Studio scene: its preset's)"),
    "ligands": (True, "show ligands"),
    "waters": (False, "show waters"),
    "fog": (None, "depth cue 0 .. 1 (model scenes; default 1)"),
    "map_by_model": (False, "colour the map by the model (the colour of the nearest atom within a radius): true, false "
                            "or {'radius': A}"),
    "camera": ({}, "{'quat': [x, y, z, w] (as camera() returns), 'axis': z | y | x | side, 'turn_deg': [about x, y, z "
                   "of the view, applied after], 'dist': camera distance (box units), 'zoom': factor over the framed "
                   "view, 'pan': [x, y], 'center': [x, y, z] (box units about the box centre), 'residue': 'A:161' "
                   "(centre on it; with a model), 'span_a': view height about that residue (A)}"),
    "background": ("shown", "background of the image: shown (the style's / colours'), white or transparent"),
    "raytrace": (False, "path tracing: false, true (= 'figure'), a quality - preview (32 samples), figure (128, denoised), "
                        "poster (1024) - or {'quality', 'samples': 1 .. 16384, 'lights': studio | soft | sun | key_dome, "
                        "'material': soft_satin | matte | satin | glossy, 'tone': filmic | exponential, 'denoise': 0 .. 1, "
                        "'bounces': 1 | 2, 'ao_radius_a': A (0 unlimited), 'ao_strength': 0 .. 1, 'roughness', "
                        "'reflectivity', 'light_size', 'environment', 'qmc': true | false, 'look': 'classic' (the "
                        "tracer's first estimator: key_dome lights, exponential tone, no denoiser), 'cloud': off | surface | alone (the map's density as a scattering cloud "
                        "about its surface, or alone), 'cloud_density' (optical depth of 10 A at the top of the range), "
                        "'cloud_lo' / 'cloud_hi' (the range: fractions of the contour level), 'cloud_color' ('' the "
                        "map's), 'cloud_anisotropy', 'haze': off | on (a haze lit by the lights: light shafts), "
                        "'haze_density' (optical depth across the particle), 'haze_color', 'haze_anisotropy', "
                        "'specks': off | on (tiny specks about the scene that glow or reflect the lights), "
                        "'speck_amount' (0 .. 4), 'speck_size' (their diameter), 'speck_unit': A | px, 'speck_glow' "
                        "(the glowing share), 'speck_brightness', 'speck_color' ('' the light's), 'speck_spread': "
                        "haze | shell, 'speck_seed'}"),
    "graphics": ({}, "viewer graphics over the look (volume.js setGraphics keys): " + ", ".join(sorted(GRAPHICS))
                     + ", quality, projection, outlineColor, rtLights, rtTone, rtQuality, rtQmc"),
    "objects": ([], "a Studio scene (studio.py): models, maps and placements, each {model | map | placement: a job, {job}, {path}, {pdb} (a fetched "
                    "PDB / AlphaFold DB model in models/) or {emdb} (a fetched EMDB map in studio/fetched/), name, "
                    "visible, and for a model style (" + ", ".join(OBJECT_STYLES) + "), color_by (" +
                    ", ".join(OBJECT_COLORS) + "), color, transparency, color_range [low, high] (the ramp's ends: B-factor, Q, CC, "
                    "hydrophobicity, coulombic in kT/e, conservation 0 .. 1), alignment (conservation: a saved "
                    "alignment's name, studio/alignments/), state (a multi-model file's state shown: 1-based, or 'all' "
                    "overlaid; absent = 1); for a map level, surface, color, transparency, "
                    "zone {select, radius} and its own settings (color_by, color_map, color_range, colormap, "
                    "model_radius, dust, smooth, size, cut, mask, sharpen, lowpass, box, color_center, color_axis, model_select, blur, segment: MAP_OWN); for either "
                    "nucleotides {style, shape, color, thickness} (as a nucleotides layer's, for the whole model), "
                    "roughness (0.04 .. 1) and reflectivity (0 .. 1): its "
                    "finish when path traced (default: the scene's)}. The first visible map is drawn as set and the "
                    "others as meshes over it; without one, the visible models' molecular surface. A placement (a "
                    "PlaceMolecules job: its molecules at their poses in a tomogram) is drawn alone: " + ", ".join(PLACEMENT_KEYS)),
    "reps": ([], "Studio: layers - styles and colours of selections over their objects', later ones over earlier "
                 "[{select: 'A:30-40' | 'A' | 'ligands' | 'A:ATP' | 'glycans' | 'peptides' | 'ions' | 'within 5 of A:ATP' "
                 "(comma-separated), style: " + ", ".join(REP_STYLES) + ", cartoon / atoms / surface: true | false "
                 "(shown or hidden over the style, each apart - ChimeraX's show / hide; a layer of them alone needs no "
                 "style), color, object, name (the layer's), transparency (a surface layer's, 0 .. 0.95)}]; sticks, "
                 "ball and spheres show the atoms and keep the cartoon (a residue on it: its side chain, tethered)"),
    "nucleotide_style": (None, "Studio: the nucleotides' style for the whole scene: " + ", ".join(NUC_STYLES) + " or classic "
                               "(default: slab, or the preset's - Illustrative: ladder; classic, as a spec of before "
                               "version 9 is drawn: sticks, the Illustrative preset's rungs); a model's own "
                               "(objects[i].nucleotides) and the layers (nucleotides) go over it"),
    "cartoon_style": (None, "Studio: the cartoon's look for the whole scene: " + " or ".join(CARTOON_STYLES) + " (default "
                            "modern; flat_band, as a spec of before version 13 is drawn; classic is read as flat_band); a model's own "
                            "(objects[i].cartoon.style) goes over it"),
    "nucleotides": ([], "Studio: nucleotide layers over their models', later ones over earlier [{select, object, style: "
                        + ", ".join(NUC_STYLES) + ", shape: box | ring (a slab's: a rounded box or the base's own rings), "
                        "color: base | model | '#rrggbb' (base: A, C, G, U / T each its colour), thickness (a slab's, A, "
                        "0.2 .. 3)}]; each key only where given"),
    "labels": ([], "Studio: labels [{select (a residue: its name and number; a chain: its id), text, color, object}]"),
    "distances": ([], "Studio: distances [{a: '[#object/]A:161:NZ', b: 'B:22:OD1'}] drawn dashed with their length"),
    "interface": (None, "Studio: an interface of a model object {object, a, b (molecules: a chain id or a ligand "
                        "'[ATP]A:401'; joined chains 'H+L'), groups (chains joined into one side each: [['H', 'L'], ['A', 'B', 'C']]), residues (sticks, default true), bonds (H-bonds / salt bridges dashed, default "
                        "true), lengths (each bond's length written on it, default true), labels (its residues "
                        "labelled: {on, which: bonded | all | bsa, min_bsa (A^2), format: " + ", ".join(IFACE_LABEL_FORMATS)
                        + " (Arg256, R256, B 256 ARG, Arg256 (B), B:R256), sides: both | 1 | 2, atoms (the bonded atoms "
                        "too), color: chain | side | '#rrggbb', size (px), bold, box, leaders, edits: {'B:256:ARG' | "
                        "'B:256:ARG@NZ': {text, dx, dy (view px from the atom), hidden, color, size, bold, box}}}), context "
                        "(the rest of the model: fade | grey | hide | cartoon), side_colors (['#rrggbb', '#rrggbb'])}"),
    "distance_labels": (True, "Studio: lengths written on distances and bonds (false: the dashed lines alone); labels "
                              "that would overlap are left out (shown under the pointer)"),
    "graphics": ({}, "the renderer's settings over the look (volume.js graphicsSettings: raytrace 'progressive', "
                     "rtSamples, rtBounces, ao, shadow, exposure ...); unknown names are passed on and ignored by an "
                     "older viewer"),
    "molecular_surface": (None, "Studio: the models' molecular surface {kind: gaussian (a smooth Gaussian surface, "
                                "the default) | ses (the solvent excluded surface of a probe ball), probe: radius A "
                                "0.5 .. 3 (ses; default 1.4), per_chain: true (each chain its own surface) | false, "
                                "spacing: the grid's spacing in A, 0.3 .. 2 (finer: more detail; default: about 1 A, "
                                "from the models' size)}"),
    "legend": ("bottom-right", "Studio: the colour key of colourings with a range (B-factor, Q-score, CC, "
                               "hydrophobicity, Coulombic potential, conservation) drawn on the picture: bottom-right, "
                               "bottom-left, top-right, top-left, or false (none); a spec of version 1 or 2: none "
                               "unless given"),
    "color_ramps": ("current", "Studio: the colour ramps of B-factor, Q-score, CC and hydrophobicity: current, or "
                               "legacy (those of scenes saved before version 3, which keep them)"),
    "render_mode": (None, "a preset of the viewer's looks (volume.js RENDER_MODES: simple, high, crisp, manuscript, "
                          "fancy, ...) or a Studio preset (studioscene.js STUDIO_MODES: crisp - a new Studio scene's -, "
                          "soft_outline, flat_outline, illustrative, matte, publication, satin_grey, dark, glossy, volumetric, "
                          "cellular - placed molecules as a cellular landscape -, manuscript_traced; the old names studio, "
                          "cartoon, soft_studio and figure are read as soft_outline, flat_outline, satin_grey and "
                          "manuscript_traced); the scene's own settings "
                          "(lighting, outlines, material, look, "
                          "fog, chain_colors, colors, graphics) go over it"),
    "lights": ([], "Studio (path traced; the interactive view shows them as a fast approximation): lights over the key "
                   "light (graphics azimuth / elevation) and the rig's fill and rim, at most 8, each {kind: sun | point | "
                   "spot | area, on (default true), name, color '#rrggbb' or temperature (K, 1000 .. 12000), intensity "
                   "(0 .. 20: 1 = as bright where it points as the default key light), sun: azimuth, elevation (degrees, "
                   "as the key's), angle (its disc's radius, degrees 0 .. 20: soft shadows); point / spot / area: "
                   "position [x, y, z] and target [x, y, z] (A, the models' coordinates; intensity holds at the target), "
                   "radius (A, a ball's: soft shadows), spot: cone (degrees 1 .. 90) and blend (0 .. 1, the edge's "
                   "softness), area: shape rect | disk and size [w, h] (A)}"),
    "roving": (None, "Studio, with a model: detail about the view's centre - the residues with an atom within radius A "
                     "(3 .. 20, default 8) of the centre of rotation drawn as style (sticks, ball or spheres; default "
                     "sticks), followed as the centre moves; map: true shows the map only within that radius"),
    "selections": ({}, "Studio: named selections {name: selection text} (names: letters, digits, space, '.', '-', "
                       "'_'; at most 40 characters, 50 of them), chosen again in the Selection tab or with select NAME"),
    "selection": ("", "Studio: the selection now, as a selection text (#1/A:30-40, /A:161@NZ, /A and helix; at most "
                      "200000 characters; empty: nothing selected) - saved with the scene and undone like any change"),
    "clip": (None, "Studio, with a model: clip planes of the view {mode: planes, front_a, back_a} - only what lies "
                   "behind the front plane and in front of the back plane is drawn, picked and path traced; each plane A "
                   "from the centre of rotation along the view (negative toward the viewer), absent / None = off; or "
                   "{mode: section (the map's plane in greys, the model cut on it), depth_a (the plane, A from the centre "
                   "of rotation, positive toward the viewer), thick_a (A)}. A slab {mode: slab, depth_a (its middle, "
                   "positive toward the viewer), thick_a} is read as its two planes"),
    "depth_fog": (None, "Studio: fog by depth {start, end (where it starts and is complete; unit fraction: -1 .. 1 of "
                        "the drawn scene's radius about the centre of rotation, negative toward the viewer; unit a: A), "
                        "unit (fraction | a), density (0 .. 1, how much it hides at the end), falloff (linear | smooth "
                        "| exp), color ('#rrggbb'; default the background as drawn - a gradient's colour at that height), flat "
                        "(true: the flat background colour, as before version 5)}"),
    "focus_fog": (None, "Studio: fog by distance from a focus, so a site stays sharp and its surroundings fade "
                        "{select (residues, e.g. an interface's 'A:30-40, B:20-40') and object, or center [x, y, z] "
                        "(A), radius (A, sharp within), softness (A, the fade's width), strength (0 .. 1), fade: "
                        "background | desaturate (greyed and lightened) | transparent (an image's alpha), color ('#rrggbb'; "
                        "default the background)}"),
    "chain_colors": (None, "Studio: the colours of chains and models: " + ", ".join(CHAIN_COLORS) + " (default: the "
                           "preset's, else studio)"),
    "coloring": (None, "Studio: the colour model's scene settings (studio_colour.py; web/studiocolour.js) {elements "
                       "{table: studio | cpk | jmol | soft, carbon: model | element | '#rrggbb', colors {N: '#rrggbb', "
                       "...}}, waters {show: layers | all | none | near, near (a selection), within (A), style: spheres | "
                       "ball | dots | sticks, size (a factor), color}, ions {size: default | ionic | vdw | ball, color}, "
                       "residue_colors {ARG: '#rrggbb', ...} (color_by resname), order: reverse | shuffle:<seed> (the "
                       "palette's), fade {select (what keeps its colours; interface: the chosen interface's residues), amount 0 .. 1, "
                       "to: background | grey | white | desaturate (greyed and lightened)}}; "
                       "a model's own palette: objects[i].chain_colors / palette_order; a layer's carbon, adjust {op: "
                       "lighten | darken | desaturate | saturate, amount}, color_from (color_by distance)"),
    "themes": ({}, "Studio: colour themes saved with the scene {name: {chain_colors, coloring, models [each model's "
                   "scheme], layers [colour layers]}} (theme save / apply)"),
    "export": ({}, "Studio: the picture an export makes {width, height (px), dpi (written into the PNG), samples (path "
                   "traced), fit (the drawn models framed for the picture's shape), background (shown, white or "
                   "transparent; default: the look's), trace (true: path traced whatever the look)}; celeris render uses them when "
                   "not given"),
    "annotations": ([], "Studio (version 8): shapes and measurements defined by selections, so they follow the models "
                        "[{id (a letter, then letters, digits, _; at most 16), kind: " + ", ".join(ANNOTATION_KINDS) + ", "
                        "color '#rrggbb', visible, and per kind: marker / centroid {at, radius A}, dots {select, "
                        "atoms ca | residue | all, radius} or {points [[x, y, z], ...]}, arrow {from, to, radius (the shaft's), "
                        "head (its length, A), text (a label at its tail)}, pointer {at, text, length A}, axis {select, atoms "
                        "ca | all (the least-squares line through them), style rod | arrow, radius, extend A, toward (a "
                        "place: the direction's sign), reverse}, plane {select, atoms, radius (0: fitted), thickness, "
                        "toward, reverse}, distance {a, b}, angle {a, b, c} (the angle at b) or {a, b} (two axes / planes), "
                        "dihedral {a, b, c, d}}]; a place: {xyz: [x, y, z] A} | {atom: 'A:161:NZ'} | {select: 'H, L', atoms} "
                        "(the centre) | {ref: an annotation's id} (an axis or plane as itself for distances and angles)"),
    "comparisons": ([], "Studio: alignments of models [{ref, mob (object numbers, 0-based), ref_chains, mob_chains "
                        "('A' | 'A:10-150'), mode (auto, sequence, structure, flexible), receptor, ligand (DockQ), "
                        "antibody, antigen (CDR RMSD, epitope)}] (studio_align.py: the metrics, per-residue deviation "
                        "and lDDT; the mobile's move is its own transform)"),
    "attributes": ([], "Studio: per-residue values from files [{name, object (0-based; null: each row's model, else "
                       "every model), rows [[object | null, chain, residue, value]]}] (studio_attr.parse makes them)"),
    "analysis": ([], "Studio: analyses of selections, computed again whenever the scene is drawn (studio_analysis.py: "
                     "check_analysis) [{id, kind hbonds | contacts | clashes | sasa | buried | volume, a (a selection's "
                     "text; '' every atom), b (a second selection, 'rest' everything else; none: within a), color, "
                     "visible, salt, lengths, labels, reveal, overlap, allowance, probe, points, sum, spacing}]"),
    "sequence_view": (None, "Studio: the sequence viewer's alignment (studio_seq.py) {objects (0-based models; none: "
                            "every model), chains, by sequence | structure, file (an alignment's name or a project "
                            "path)}; null: the plain sequence strip"),
    "morph": (None, "Studio: a morph between conformations (web/studiomorph.js; no SPEC_VERSION: absent = none) {models "
                    "[object numbers, 0-based, in order: the first moves], chains [per model null | [chain ids]], method "
                    "corkscrew | linear, same (residues by chain and number), core (the share of C-alphas fitted, 0 - 1), "
                    "align (superposed on the one before), position 0 - 1 (0: the first model, 1: the last), maps [map "
                    "objects crossfaded alongside], states [per model null | a state of a multi-model file: one model "
                    "twice at two states]}"),
    "views": ({}, "Studio: views saved under names {name: {rotation [qx, qy, qz, qw], center [x, y, z] A, shift [x, y] A, "
                  "distance A}} (view name NAME; view NAME frames 60 moves to one)"),
    "movie": (None, "Studio: a movie's script and settings (web/studiomovie.js) {script [command lines], fps, width, height, "
                    "quality high | medium | low | lossless, samples, trace, denoise temporal | off, supersample, start (the "
                    "scene it starts from: a spec without a movie)}"),
    "version": (None, f"the spec's version ({SPEC_VERSION}; written by normalize). Without one a spec is version 1 "
                      "and keeps the soft / bright model it was drawn with (material / look); give 2 for a Studio "
                      "preset's own"),
}
CAMERA_KEYS = ("quat", "axis", "turn_deg", "dist", "zoom", "pan", "center", "residue", "span_a", "fov_deg", "projection")
ALIASES = {"map": "maps", "colour_by": "color_by", "colours": "colors", "map_colours": "map_colors",
           "light": "lighting", "mode": "model_mode", "bg": "background", "threshold": "level", "color_scale": "colour_scale"}


def _suggest(k, keys) -> str:
    m = difflib.get_close_matches(k, list(keys), n=1)
    return f" (did you mean {m[0]!r}?)" if m else ""


def _choice(v, choices, key, errs):
    if v is None:
        return None
    s = str(v).strip().lower()
    s = CHOICE_ALIASES.get(tuple(choices), {}).get(s, s)
    for c in choices:
        if str(c).lower() == s:
            return c
    errs.append(f"{key}: {v!r} is not one of {', '.join(map(str, choices))}{_suggest(s, [str(c) for c in choices])}")
    return None


def _num(v, key, errs, lo=None, hi=None):
    try:
        x = float(v)
    except (TypeError, ValueError):
        errs.append(f"{key}: {v!r} is not a number")
        return None
    if not math.isfinite(x):
        errs.append(f"{key}: {v!r} is not a finite number")
        return None
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        errs.append(f"{key}: {v} is outside {lo} .. {hi}")
        return None
    return x


def _vec(v, n, key, errs):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        errs.append(f"{key}: {n} numbers expected, got {v!r}")
        return None
    out = [_num(x, key, errs) for x in v]
    return None if any(x is None for x in out) else out


def level_of(v, key="level", errs=None):
    """'default' | number | {'sigma': k} (also '3sigma', '3 σ', 'sigma 3': the map file's mean + k sd) | {'rms': k} (also
    '2rms': k x the file's rms about zero) -> 'default', a float, {'sigma': k} or {'rms': k}."""
    errs = [] if errs is None else errs
    if v is None or (isinstance(v, str) and v.strip().lower() in ("default", "auto", "")):
        return "default"
    if isinstance(v, bool):
        errs.append(f"{key}: {v!r} is not a level")
        return "default"
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        if len(v) != 1 or next(iter(v)) not in ("sigma", "rms"):
            errs.append(f"{key}: a dict level is {{'sigma': k}} or {{'rms': k}}, got {v!r}")
            return "default"
        u = next(iter(v))
        k = _num(v[u], key, errs, 0.0 if u == "rms" else None)       # (k sd from the mean: below it too)
        return {u: k} if k is not None else "default"
    s = str(v).strip().lower()
    m = re.fullmatch(r"(?:sigma\s*)?([-+0-9.eE]+)\s*(sigma|σ|sd|rmsd|rms)?", s)
    if m and m.group(2) == "rms":
        k = _num(m.group(1), key, errs, 0.0)
        return {"rms": k} if k is not None else "default"
    if m and (m.group(2) or s.startswith("sigma")):
        k = _num(m.group(1), key, errs)
        return {"sigma": k} if k is not None else "default"
    if m:
        return float(m.group(1))
    errs.append(f"{key}: {v!r} is not a level ('default', a number, {{'sigma': k}} or {{'rms': k}})")
    return "default"


def _map_entry(v, i, errs):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return {"job": str(int(v))}
    if isinstance(v, str):
        s = v.strip()
        if s.lower().endswith((".mrc", ".map", ".mrcs", ".ccp4")) or "/" in s:
            return {"path": s}
        return {"job": s}
    if isinstance(v, dict):
        bad = set(v) - {"job", "path", "which", "cls", "level", "color", "colour"}
        if bad:
            errs.append(f"maps[{i}]: unknown keys {sorted(bad)}")
        if not (v.get("job") not in (None, "") or v.get("path")):
            errs.append(f"maps[{i}]: needs 'job' or 'path'")
            return None
        out = {k: v[k] for k in ("job", "path", "which", "cls") if v.get(k) not in (None, "")}
        if "job" in out:
            out["job"] = str(out["job"])
        if "cls" in out:
            try:
                out["cls"] = int(out["cls"])
            except (TypeError, ValueError):
                errs.append(f"maps[{i}].cls: {v['cls']!r} is not a class number")
                out.pop("cls")
        if "level" in v:
            out["level"] = level_of(v["level"], f"maps[{i}].level", errs)
        c = v.get("color", v.get("colour"))
        if c:
            if HEX.match(str(c)):
                out["color"] = str(c).lower()
            else:
                errs.append(f"maps[{i}].color: {c!r} is not '#rrggbb'")
        return out
    errs.append(f"maps[{i}]: {v!r} is not a job reference, a path or a dict")
    return None


def _model_entry(v, errs):
    if v in (None, "", False):
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return {"job": str(int(v))}
    if isinstance(v, str):
        s = v.strip()
        if s.lower().endswith((".pdb", ".cif", ".ent", ".mmcif")) or "/" in s:
            return {"path": s}
        return {"job": s}
    if isinstance(v, dict):
        bad = set(v) - {"job", "path", "map"}
        if bad:
            errs.append(f"model: unknown keys {sorted(bad)}")
        if not (v.get("job") not in (None, "") or v.get("path")):
            errs.append("model: needs 'job' or 'path'")
            return None
        out = {k: str(v[k]) for k in ("job", "path", "map") if v.get(k) not in (None, "")}
        return out
    errs.append(f"model: {v!r} is not a job reference, a path or a dict")
    return None


def normalize(spec=None, strict: bool = True) -> dict:
    """The spec checked and completed: every key of KEYS present, values in canonical form (lists of map dicts, the
    level as 'default' / float / {'sigma': k}, choices lower-case). A JSON string is parsed. strict: unknown keys and
    bad values raise ValueError listing every problem (else they are dropped and listed under '_problems')."""
    if spec is None:
        spec = {}
    if isinstance(spec, str):
        try:
            spec = json.loads(spec) if spec.strip() else {}
        except ValueError as e:
            raise ValueError(f"the view spec is not JSON: {e}")
    if not isinstance(spec, dict):
        raise ValueError(f"the view spec is a JSON object (dict), not {type(spec).__name__}")
    errs: list[str] = []
    src = {}
    studio_v = None                                  # (a scene saved with the older studio_version key)
    for k, v in spec.items():
        k2 = ALIASES.get(k, k)
        if k2.startswith("_"):
            continue
        if k2 == "studio_version":
            studio_v = v
            continue
        if k2 not in KEYS:
            errs.append(f"unknown key {k!r}{_suggest(k, KEYS)}")
            continue
        src[k2] = v
    out = {k: (d.copy() if isinstance(d, (dict, list)) else d) for k, (d, _) in KEYS.items()}
    maps = src.get("maps", [])
    if not isinstance(maps, (list, tuple)):
        maps = [maps]
    out["maps"] = [m for m in (_map_entry(v, i, errs) for i, v in enumerate(maps)) if m]
    if len(out["maps"]) > 8:
        errs.append(f"maps: at most 8 maps at once, got {len(out['maps'])}")
    out["model"] = _model_entry(src.get("model"), errs)
    objs = src.get("objects") or []
    if not isinstance(objs, (list, tuple)):
        errs.append(f"objects: a list expected, got {objs!r}")
        objs = []
    if len(objs) > MAX_OBJECTS:
        errs.append(f"objects: at most {MAX_OBJECTS} models and maps in a scene, got {len(objs)}")
        objs = objs[:MAX_OBJECTS]
    out["objects"] = [o for o in (_object(v, i, errs) for i, v in enumerate(objs)) if o]
    if out["objects"] and (out["maps"] or out["model"]):
        errs.append("give 'objects' (a Studio scene) or 'maps' / 'model', not both")
    if not out["maps"] and not out["model"] and not out["objects"]:
        errs.append("nothing to show: give 'maps' and / or 'model' (or a Studio scene's 'objects')")
    ver = src.get("version")
    if ver is not None and (isinstance(ver, bool) or not isinstance(ver, int) or not 1 <= ver <= SPEC_VERSION):
        errs.append(f"version: 1 .. {SPEC_VERSION}, got {ver!r}")
        ver = None
    if (ver or 1) < 2:
        # saved before version 2: material / look were filled with soft / bright (the presets' own were never used)
        src.setdefault("material", "soft")
        src.setdefault("look", "bright")
        src["material"] = src["material"] or "soft"
        src["look"] = src["look"] or "bright"
    if studio_v is not None:
        # studio_version (read, never written): a scene saved with the colour key before the one version - 1: the old
        # ramps and no key (as below), 2: the current ramps and the key; its model is the soft / bright it was drawn with
        if isinstance(studio_v, bool) or studio_v not in (1, 2):
            errs.append(f"studio_version: 1 or 2, got {studio_v!r}")
        elif studio_v == 2 and (ver or 1) < 3:
            src.setdefault("color_ramps", "current")
            src.setdefault("legend", "bottom-right")
    if (ver or 1) < 3:
        # saved before version 3: the ramps it was drawn with and no colour key (unless the spec gives them)
        src.setdefault("color_ramps", "legacy")
        src.setdefault("legend", False)
    if (ver or 1) < 5 and isinstance(src.get("depth_fog"), dict) and not src["depth_fog"].get("color", src["depth_fog"].get("colour")):
        # saved before version 5: a depth fog without a colour faded to the flat background colour (since: to the
        # background as drawn, a gradient's colour at that height) - kept as it was
        src["depth_fog"] = dict(src["depth_fog"], flat=True)
    def drop(keys):                              # (graphics' names, and the raytrace layer's own: haze, speck_amount ...)
        gone = set(keys) | {n for n, v in {**RT_KEYS, **RT_CHOICES}.items() if v[0] in keys} \
            | {n for n, g in RT_COLORS.items() if g in keys}
        for k in ("graphics", "raytrace"):
            if isinstance(src.get(k), dict) and set(src[k]) & gone:
                src[k] = {a: b for a, b in src[k].items() if a not in gone}
    if (ver or 1) < 6:
        # saved before version 6: no volumetric media (the path tracer drew none) - off, whatever a hand-made spec says
        drop(VOLUMETRIC_KEYS)
    if (ver or 1) < 8:
        # saved before version 8: no annotations (none could be drawn) - dropped, so it draws as before
        src.pop("annotations", None)
    if (ver or 1) < NUC_SINCE and out["objects"] and src.get("nucleotide_style") is None:
        # saved before version 9: nucleotides as they were drawn (sticks beside the tube, a preset's rungs)
        src["nucleotide_style"] = "classic"
    if (ver or 1) < 11:
        # saved before version 11: no specks (the path tracer drew none)
        drop(SPECK_KEYS)
    if (ver or 1) < SPECK_LIGHT_SINCE:
        # saved before version 14: the specks lit nothing - their light off (a key of its own cannot have been given)
        drop(("rtSpeckLight",))
        if any(isinstance(src.get(k), dict) and "on" in (src[k].get("rtSpecks"), src[k].get("specks")) for k in ("graphics", "raytrace")):
            src["graphics"] = dict(src.get("graphics") or {}, rtSpeckLight=0)
    if (ver or 1) < CARTOON_SINCE and out["objects"] and src.get("cartoon_style") is None:
        # saved before version 13: the cartoon as it was drawn (the flat bands)
        src["cartoon_style"] = "flat_band"
    f = src.get("interface")
    if isinstance(f, dict) and str(f.get("context") or "").lower() in ("fade", "grey", "gray"):
        # (one fade: the interface's faded / greyed rest is the colour fade of everything but its residues -
        # coloring.fade {select: interface}, `fade interface`, the Colours tab's - not a fade of its own; any spec's
        # context fade | grey becomes it, drawn as before; a scene's own fade of something else is kept instead)
        col = src.get("coloring") if isinstance(src.get("coloring"), dict) else {}
        if not col.get("fade"):
            fade = str(f["context"]).lower() == "fade"
            src["coloring"] = dict(col, fade=dict(select="interface", amount=IFACE_FADE[0] if fade else IFACE_FADE[1],
                                                  to="background" if fade else "desaturate"))
        src["interface"] = {k: v for k, v in f.items() if k != "context"}
    out["version"] = SPEC_VERSION
    _studio_keys(src, out, errs, ver)
    from .studio_align import check_comparisons               # (version 10)
    from .studio_attr import check_attributes
    from .studio_analysis import check_analysis               # (additive keys: absent = none)
    from .studio_seq import check_view
    for k, f in (("comparisons", check_comparisons), ("attributes", check_attributes), ("analysis", check_analysis),
                 ("sequence_view", check_view)):
        if src.get(k) not in (None, []):
            out[k] = f(src[k], len(out["objects"]), errs)
    if "level" in src:
        out["level"] = level_of(src["level"], "level", errs)
    for k, ch in (("style", STYLES), ("lighting", LIGHTING), ("surface", SURFACES), ("model_mode", MODEL_MODES),
                  ("color_by", COLOR_BY), ("material", MATERIALS), ("look", LOOKS), ("background", BACKGROUNDS),
                  ("compare", COMPARE), ("colormap", COLORMAPS)):
        if src.get(k) is not None:
            c = _choice(src[k], ch, k, errs)
            if c is not None:
                out[k] = c
    if src.get("palette") is not None:
        out["palette"] = _choice(src["palette"], PALETTES, "palette", errs)
    if src.get("colors"):
        c = src["colors"]
        if not isinstance(c, dict) or set(c) - {"base", "bg"}:
            errs.append(f"colors: {{'base': '#rrggbb', 'bg': '#rrggbb'}} expected, got {c!r}")
        else:
            for k, v in c.items():
                if v and not HEX.match(str(v)):
                    errs.append(f"colors.{k}: {v!r} is not '#rrggbb'")
            out["colors"] = {k: str(v).lower() for k, v in c.items() if v and HEX.match(str(v))}
    mc = src.get("map_colors") or []
    if not isinstance(mc, (list, tuple)) or any(not HEX.match(str(x)) for x in mc):
        errs.append(f"map_colors: a list of '#rrggbb' expected, got {mc!r}")
    else:
        out["map_colors"] = [str(x).lower() for x in mc]
    for k in ("outlines", "dust", "localres", "mask", "ligands", "waters", "distance_labels", "colour_scale"):
        if k in src and src[k] is not None:
            if not isinstance(src[k], bool):
                errs.append(f"{k}: true or false, got {src[k]!r}")
            else:
                out[k] = src[k]
    if "smooth" in src:
        v = src["smooth"]
        if v in ("auto", None) or isinstance(v, bool):
            out["smooth"] = "auto" if v is None else v
        else:
            errs.append(f"smooth: 'auto', true or false, got {v!r}")
    if "size" in src:
        s = _num(src["size"], "size", errs)
        if s is not None:
            if int(s) not in SIZES:
                errs.append(f"size: one of {', '.join(map(str, SIZES))}, got {src['size']!r}")
            else:
                out["size"] = int(s)
    if src.get("transparency") is not None:
        out["transparency"] = _num(src["transparency"], "transparency", errs, 0.0, 0.9)
    if src.get("fog") is not None:
        out["fog"] = _num(src["fog"], "fog", errs, 0.0, 1.0)
    if src.get("localres_range") is not None:
        out["localres_range"] = _vec(src["localres_range"], 2, "localres_range", errs)
    if src.get("cut") is not None:
        c = src["cut"]
        if isinstance(c, str):
            c = {"mode": c}
        if not isinstance(c, dict) or set(c) - {"mode", "depth"}:
            errs.append(f"cut: {{'mode': ..., 'depth': ...}} expected, got {c!r}")
        else:
            mode = _choice(c.get("mode", "cut"), CUTS, "cut.mode", errs) or "surface"
            depth = _num(c.get("depth", 0.0), "cut.depth", errs, -1.0, 1.0)
            out["cut"] = {"mode": mode, "depth": depth if depth is not None else 0.0}
    mbm = src.get("map_by_model", False)
    if isinstance(mbm, bool):
        out["map_by_model"] = {"on": True, "radius": 4.0} if mbm else False
    elif isinstance(mbm, dict) and not set(mbm) - {"on", "radius"}:
        r = _num(mbm.get("radius", 4.0), "map_by_model.radius", errs, 0.5, 30.0)
        out["map_by_model"] = {"on": bool(mbm.get("on", True)), "radius": r if r is not None else 4.0}
        if not out["map_by_model"]["on"]:
            out["map_by_model"] = False
    else:
        errs.append(f"map_by_model: true, false or {{'radius': A}}, got {mbm!r}")
    cam = src.get("camera") or {}
    if not isinstance(cam, dict):
        errs.append(f"camera: a dict expected, got {cam!r}")
        cam = {}
    c2 = {}
    for k, v in cam.items():
        if k not in CAMERA_KEYS:
            errs.append(f"camera: unknown key {k!r}{_suggest(k, CAMERA_KEYS)}")
            continue
        if v is None:
            continue
        if k == "quat":
            q = _vec(v, 4, "camera.quat", errs)
            if q is not None:
                n = sum(x * x for x in q) ** 0.5
                if n < 1e-9:
                    errs.append("camera.quat: a zero quaternion")
                else:
                    c2[k] = [x / n for x in q]
        elif k == "axis":
            a = _choice(v, AXES, "camera.axis", errs)
            if a:
                c2[k] = a
        elif k == "turn_deg":
            t = _vec(v, 3, "camera.turn_deg", errs)
            if t is not None:
                c2[k] = t
        elif k in ("dist", "zoom", "span_a"):
            x = _num(v, f"camera.{k}", errs, 1e-3)
            if x is not None:
                c2[k] = x
        elif k == "pan":
            p = _vec(v, 2, "camera.pan", errs)
            if p is not None:
                c2[k] = p
        elif k == "center":
            p = _vec(v, 3, "camera.center", errs)
            if p is not None:
                c2[k] = p
        elif k == "fov_deg":
            x = _num(v, "camera.fov_deg", errs, 5.0, 100.0)
            if x is not None:
                c2[k] = x
        elif k == "projection":
            pr = _choice(v, PROJECTIONS, "camera.projection", errs)
            if pr:
                c2[k] = pr
        elif k == "residue":
            s = str(v).strip()
            if not re.fullmatch(r"(?:[A-Za-z0-9]+[\s:])?-?\d+[A-Za-z]?(?::\w+)?", s):
                errs.append(f"camera.residue: {v!r} is not 'chain:number' (A:161)")
            else:
                c2[k] = s
    if "quat" in c2 and "axis" in c2:
        errs.append("camera: give quat or axis, not both")
    if "residue" in c2 and not out["model"] and not out["objects"]:
        errs.append("camera.residue: needs a model")
    out["camera"] = c2
    if src.get("raytrace") not in (None, False):
        out["raytrace"] = raytrace_of(src["raytrace"], errs)
    if src.get("graphics"):
        out["graphics"] = graphics_of(src["graphics"], errs)
    if errs and strict:
        raise ValueError("view spec: " + "; ".join(errs))
    if errs:
        out["_problems"] = errs
    return out


def raytrace_of(v, errs=None) -> dict | bool:
    """A spec's raytrace value -> False or a dict of volume.js setGraphics keys (raytrace 'progressive', rtSamples, ...)."""
    errs = [] if errs is None else errs
    if v in (None, False, "off", "none"):
        return False
    if v is True:
        v = {"quality": "figure"}
    if isinstance(v, str):
        v = {"quality": v}
    if not isinstance(v, dict):
        errs.append(f"raytrace: true, false, a quality or a dict, got {v!r}")
        return False
    if "raytrace" in v:                              # already in setGraphics keys (a normalised spec, normalised again)
        g = graphics_of(v, errs)
        return dict(g, raytrace="progressive") if g.get("raytrace", "progressive") == "progressive" else False
    allowed = set(RT_KEYS) | set(RT_CHOICES) | set(RT_COLORS) | {"material", "qmc", "look"}
    out = {"raytrace": "progressive"}
    for k, x in v.items():
        if k not in allowed:
            errs.append(f"raytrace: unknown key {k!r}{_suggest(k, allowed)}")
    if v.get("look") is not None:
        if str(v["look"]).lower() != "classic":
            errs.append(f"raytrace.look: only 'classic', got {v['look']!r}")
        else:
            out.update(rtLights="key_dome", rtTone="exponential", rtQmc=False, rtDenoise=0.0, rtRoughness=0.55, rtReflectivity=0.04)
    for k, (g, ch) in RT_CHOICES.items():
        if v.get(k) is not None:
            c = _choice(v[k], ch, f"raytrace.{k}", errs)
            if c:
                out[g] = c
    if out.get("rtQuality"):
        out["rtSamples"] = RT_SAMPLES[out["rtQuality"]]
    if v.get("material") is not None:
        m = _choice(v["material"], tuple(RT_MATERIALS), "raytrace.material", errs)
        if m:
            out["rtRoughness"], out["rtReflectivity"] = RT_MATERIALS[m]
    for k, (g, lo, hi) in RT_KEYS.items():
        if v.get(k) is not None:
            x = _num(v[k], f"raytrace.{k}", errs, lo, hi)
            if x is not None:
                out[g] = int(round(x)) if g in ("rtSamples", "rtBounces", "rtSpeckSeed") else x
    for k, g in RT_COLORS.items():
        if k in v:
            c = graphics_of({g: v[k]}, errs)
            if g in c:
                out[g] = c[g]
    if "qmc" in v:
        if not isinstance(v["qmc"], bool):
            errs.append(f"raytrace.qmc: true or false, got {v['qmc']!r}")
        else:
            out["rtQmc"] = v["qmc"]
    out.setdefault("rtSamples", 128 if "rtQuality" not in out else out["rtSamples"])
    return out


def graphics_of(v, errs=None) -> dict:
    """A spec's graphics dict, checked against the viewer's keys and ranges (volume.js graphicsSettings)."""
    errs = [] if errs is None else errs
    if not isinstance(v, dict):
        errs.append(f"graphics: a dict expected, got {v!r}")
        return {}
    out = {}
    for k, x in v.items():
        if k in GRAPHICS:
            lo, hi = GRAPHICS[k]
            y = _num(x, f"graphics.{k}", errs, lo, hi)
            if y is not None:
                out[k] = int(round(y)) if k in ("rtSamples", "rtBounces", "rtSpeckSeed") else y
        elif k == "bgGradient":                    # the background's colour at the bottom ('' none)
            if x in ("", None) or HEX.match(str(x)):
                out[k] = str(x or "").lower()
            else:
                errs.append(f"graphics.bgGradient: {x!r} is not '#rrggbb' or ''")
        elif k == "outlineColor":
            if HEX.match(str(x)):
                out[k] = str(x).lower()
            else:
                errs.append(f"graphics.outlineColor: {x!r} is not '#rrggbb'")
        elif k in ("rtCloudColor", "rtHazeColor", "rtSpeckColor"):     # (the cloud's '' = the map's own colour, the
            own = k != "rtHazeColor"                                     #  specks' the light's)
            if (own and x in ("", None)) or HEX.match(str(x)):
                out[k] = str(x or "").lower()
            else:
                errs.append(f"graphics.{k}: {x!r} is not '#rrggbb'" + (" or ''" if own else ""))
        elif k in GRAPHICS_CHOICES:
            ch = GRAPHICS_CHOICES[k]
            if k == "rtQmc":
                if isinstance(x, bool):
                    out[k] = x
                else:
                    errs.append(f"graphics.rtQmc: true or false, got {x!r}")
            else:
                c = _choice(x, ch, f"graphics.{k}", errs)
                if c:
                    out[k] = c
        else:
            errs.append(f"graphics: unknown key {k!r}{_suggest(k, list(GRAPHICS) + list(GRAPHICS_CHOICES))}")
    return out
def _source(v, kind, where, errs):
    """A Studio object's model / map: a job reference, a project path, {job | path | pdb | emdb (+ which, cls)}."""
    if isinstance(v, dict) and (v.get("pdb") or v.get("emdb")):
        k = "pdb" if v.get("pdb") else "emdb"
        bad = set(v) - {"pdb", "emdb"}
        if bad or (k == "pdb") != (kind == "model"):
            errs.append(f"{where}: {kind} source {v!r}: pdb for a model, emdb for a map")
            return None
        s = str(v[k]).strip()
        if not (re.fullmatch(r"(?:EMD-)?\d{3,6}", s, re.I) if k == "emdb" else (PDB_ID.fullmatch(s) or AF_ID.fullmatch(s))):
            errs.append(f"{where}: {s!r} is not a{'n EMDB' if k == 'emdb' else ' PDB / AlphaFold DB'} id")
            return None
        return {k: s.upper().replace("EMD-", "") if k == "emdb" else s.upper()}
    e = []
    out = (_map_entry(v, 0, e) if kind == "map" else _model_entry(v, e))
    for x in e:
        errs.append(f"{where}: " + x.replace("maps[0]", kind).replace("model: ", ""))
    if out:
        out.pop("level", None)
        out.pop("color", None)
    return out


def _object(v, i, errs):
    where = f"objects[{i}]"
    if isinstance(v, dict) and v.get("type") in ("model", "map", "placement") and "source" in v:     # (normalize's own form)
        v = {(k if k != "source" else v["type"]): x for k, x in v.items() if k != "type"}
    if isinstance(v, dict) and "placement" in v and "model" not in v and "map" not in v:
        return _placement(v, where, errs)
    if not isinstance(v, dict) or ("model" in v) == ("map" in v):
        errs.append(f"{where}: {{'model': ...}} or {{'map': ...}} (or {{'placement': ...}}) expected, got {v!r}")
        return None
    kind = "model" if "model" in v else "map"
    keys = {"model", "map", "name", "visible", "color", "colour", "transparency", "roughness", "reflectivity", "group"}
    keys |= {"style", "color_by", "colour_by", "color_range", "colour_range", "alignment", "cartoon", "ss", "nucleotides",
             "transform", "attribute", "palette", "size_by", "chain_colors", "palette_order", "color_from",
             "assembly", "symmetry", "mates", "cell", "state"} if kind == "model" \
        else {"level", "surface", "zone"} | set(MAP_OWN)
    bad = set(v) - keys
    if bad:
        errs.append(f"{where}: unknown keys {sorted(bad)}{_suggest(sorted(bad)[0], keys)}")
    src = _source(v[kind], kind, where, errs)
    if not src:
        return None
    o = {"type": kind, "source": src, "name": str(v.get("name") or "")[:120], "visible": True, "color": None,
         "transparency": None}
    if "visible" in v:
        if not isinstance(v["visible"], bool):
            errs.append(f"{where}.visible: true or false, got {v['visible']!r}")
        else:
            o["visible"] = v["visible"]
    if v.get("group") not in (None, ""):                 # (the model list's group: a name; absent = none)
        if not isinstance(v["group"], str):
            errs.append(f"{where}.group: a name, got {v['group']!r}")
        elif " ".join(v["group"].split())[:60]:
            o["group"] = " ".join(v["group"].split())[:60]
    c = v.get("color", v.get("colour"))
    if c:
        if HEX.match(str(c)):
            o["color"] = str(c).lower()
        else:
            errs.append(f"{where}.color: {c!r} is not '#rrggbb'")
    if v.get("transparency") is not None:
        o["transparency"] = _num(v["transparency"], f"{where}.transparency", errs, 0.0, 0.95)
    for k, lo, hi in (("roughness", 0.04, 1.0), ("reflectivity", 0.0, 1.0)):      # (only when set: older scenes unchanged)
        if v.get(k) is not None:
            x = _num(v[k], f"{where}.{k}", errs, lo, hi)
            if x is not None:
                o[k] = x
    if kind == "model":
        o["style"] = _choice(v.get("style") or "cartoon", OBJECT_STYLES, f"{where}.style", errs) or "cartoon"
        o["color_by"] = _choice(v.get("color_by", v.get("colour_by")) or "chain", OBJECT_COLORS, f"{where}.color_by",
                                errs) or "chain"
        cr = v.get("color_range", v.get("colour_range"))
        if cr is not None:
            r = _vec(cr, 2, f"{where}.color_range", errs)
            if r is not None:
                if r[0] == r[1]:
                    errs.append(f"{where}.color_range: the two ends are equal ({r[0]})")
                else:
                    o["color_range"] = r
        a = v.get("alignment")
        if a not in (None, ""):
            if not ALIGNMENT_NAME.match(str(a)) or ".." in str(a):
                errs.append(f"{where}.alignment: {a!r} is not an alignment's name")
            else:
                o["alignment"] = str(a)
        if o["color_by"] == "conservation" and not o.get("alignment"):
            errs.append(f"{where}: color_by conservation needs an alignment (a saved alignment's name)")
        _cartoon(v, o, where, errs)
        if v.get("nucleotides") not in (None, {}):
            d = _nucleotide(v["nucleotides"], f"{where}.nucleotides", errs, set())
            if d:
                o["nucleotides"] = d
        from .studio_attr import check_object                 # (version 10: transform, attribute, palette, size_by)
        check_object(v, o, where, errs)
        from . import studio_colour                            # (studio-colours: a model's own palette, color_from)
        studio_colour.check_object(v, o, where, errs)
        from .studio_symmetry import check_object as check_copies     # (version 15: assembly, symmetry, mates, cell)
        check_copies(v, o, where, errs)
        st = v.get("state")                     # (a multi-model file's shown state, 1-based, or 'all'; absent = 1: no version)
        if st is not None:
            if st == "all" or (isinstance(st, int) and not isinstance(st, bool) and 1 <= st <= MAX_STATES):
                if st != 1:
                    o["state"] = st
            else:
                errs.append(f"{where}.state: a state 1 - {MAX_STATES} or 'all', got {st!r}")
    else:
        o["level"] = level_of(v.get("level"), f"{where}.level", errs)
        o["surface"] = _choice(v.get("surface") or "solid", SURFACES, f"{where}.surface", errs) or "solid"
        z = v.get("zone")
        o["zone"] = None
        if z:
            if not isinstance(z, dict) or set(z) - {"select", "radius", "object"} or not z.get("select"):
                errs.append(f"{where}.zone: {{'select': ..., 'radius': A}} expected, got {z!r}")
            else:
                sel = _select(z["select"], f"{where}.zone.select", errs)
                r = _num(z.get("radius", 3.0), f"{where}.zone.radius", errs, 0.5, 30.0)
                if sel is not None and r is not None:
                    o["zone"] = {"select": sel, "radius": r}
                    if z.get("object") is not None:
                        o["zone"]["object"] = _index(z["object"], f"{where}.zone.object", errs)
        _map_own(v, o, where, errs)
    return o


def _bool(v, where, errs):
    if not isinstance(v, bool):
        errs.append(f"{where}: true or false, got {v!r}")
        return None
    return v


def _iface_labels(v, errs):
    """interface.labels (KEYS 'interface'; web/studioiflabels.js DEFAULTS): the labels' look for all and each label's
    edits by its key ('B:256:ARG', an atom 'B:256:ARG@NZ'); every key given is kept, the rest are the defaults."""
    w = "interface.labels"
    allowed = {"on", "which", "min_bsa", "format", "sides", "atoms", "color", "size", "bold", "box", "leaders", "edits"}
    if not isinstance(v, dict) or set(v) - allowed:
        errs.append(f"{w}: {{{', '.join(sorted(allowed))}}} expected, got {v!r}")
        return None
    o = {"on": True, "which": "bonded", "min_bsa": 20.0, "format": "res3", "sides": "both", "atoms": False, "color": "chain",
         "size": 11.0, "bold": True, "box": False, "leaders": True, "edits": {}}
    for b in ("on", "atoms", "bold", "box", "leaders"):
        if b in v and _bool(v[b], f"{w}.{b}", errs) is not None:
            o[b] = v[b]
    for k, ch in (("which", ("bonded", "all", "bsa")), ("format", IFACE_LABEL_FORMATS), ("sides", ("both", "1", "2"))):
        if v.get(k) is not None:
            o[k] = _choice(v[k], ch, f"{w}.{k}", errs) or o[k]
    for k, lo, hi in (("min_bsa", 0.0, 1000.0), ("size", 6.0, 72.0)):
        if v.get(k) is not None:
            x = _num(v[k], f"{w}.{k}", errs, lo, hi)
            if x is not None:
                o[k] = x
    if v.get("color") is not None:
        c = str(v["color"]).lower()
        if c in ("chain", "side") or HEX.match(c):
            o["color"] = c
        else:
            errs.append(f"{w}.color: chain, side or '#rrggbb', got {v['color']!r}")
    ed = v.get("edits") or {}
    if not isinstance(ed, dict) or len(ed) > MAX_IFACE_EDITS:
        errs.append(f"{w}.edits: {{label key: {{text, dx, dy, hidden, color, size, bold, box}}}} (at most {MAX_IFACE_EDITS}), got {type(ed).__name__}")
        ed = {}
    for key, e in ed.items():
        wk = f"{w}.edits[{key!r}]"
        if not IFACE_LABEL_KEY.match(str(key)):
            errs.append(f"{wk}: not a label key (a residue 'B:256:ARG' or an atom 'B:256:ARG@NZ')")
            continue
        if not isinstance(e, dict) or set(e) - {"text", "dx", "dy", "hidden", "color", "size", "bold", "box"}:
            errs.append(f"{wk}: {{text, dx, dy, hidden, color, size, bold, box}} expected, got {e!r}")
            continue
        x = {}
        if e.get("text") is not None:
            if not isinstance(e["text"], str) or len(e["text"]) > 60:
                errs.append(f"{wk}.text: words of at most 60 characters, got {e['text']!r}")
            else:
                x["text"] = e["text"]
        if ("dx" in e) != ("dy" in e):
            errs.append(f"{wk}: dx and dy go together (the label's offset from its atom, view pixels)")
        elif "dx" in e:
            a, b = _num(e["dx"], f"{wk}.dx", errs, -2000, 2000), _num(e["dy"], f"{wk}.dy", errs, -2000, 2000)
            if a is not None and b is not None:
                x["dx"], x["dy"] = round(a, 1), round(b, 1)
        for b in ("hidden", "bold", "box"):
            if b in e and _bool(e[b], f"{wk}.{b}", errs) is not None:
                x[b] = e[b]
        if e.get("color") is not None:
            if HEX.match(str(e["color"])):
                x["color"] = str(e["color"]).lower()
            else:
                errs.append(f"{wk}.color: {e['color']!r} is not '#rrggbb'")
        if e.get("size") is not None:
            s_ = _num(e["size"], f"{wk}.size", errs, 6.0, 72.0)
            if s_ is not None:
                x["size"] = s_
        if x:
            o["edits"][str(key)] = x
    return o


def _placement(v, where, errs):
    """A placement object (a PlaceMolecules job): {placement: job, name, visible} and PLACEMENT_KEYS, each kept only
    when given (studioscene.js fills the rest from the job)."""
    bad = set(v) - {"placement", "name", "visible"} - set(PLACEMENT_KEYS)
    if bad:
        errs.append(f"{where}: unknown keys {sorted(bad)}{_suggest(sorted(bad)[0], list(PLACEMENT_KEYS))}")
    src = v["placement"]
    if isinstance(src, (int, float)) and not isinstance(src, bool):
        src = {"job": str(int(src))}
    elif isinstance(src, str) and src.strip():
        src = {"job": src.strip()}
    if not (isinstance(src, dict) and set(src) == {"job"} and str(src["job"]).strip()):
        errs.append(f"{where}.placement: a PlaceMolecules job ('31', '031_placemolecules_x' or {{'job': ...}}), got {v['placement']!r}")
        return None
    o = {"type": "placement", "source": {"job": str(src["job"]).strip()}, "name": str(v.get("name") or "")[:120],
         "visible": True}
    if "visible" in v and _bool(v["visible"], f"{where}.visible", errs) is not None:
        o["visible"] = v["visible"]
    if v.get("tomogram") not in (None, ""):
        t = str(v["tomogram"])
        if not PLACE_KEY.match(t) and not re.fullmatch(r"[\w .+-]{1,120}", t):
            errs.append(f"{where}.tomogram: {t!r} is not a tilt series' name")
        else:
            o["tomogram"] = t
    for k, ch in (("color_by", PLACE_COLOR_BY), ("palette", PLACE_PALETTES)):
        if v.get(k) is not None:
            c = _choice(v[k], ch, f"{where}.{k}", errs)
            if c:
                o[k] = c
    if v.get("bound_a") is not None:
        x = _num(v["bound_a"], f"{where}.bound_a", errs, 1.0, 1000.0)
        if x is not None:
            o["bound_a"] = x
    if v.get("detail") is not None:
        x = _num(v["detail"], f"{where}.detail", errs, 0.5, 4.0)
        if x is not None:
            o["detail"] = x
    if v.get("box") is not None and _bool(v["box"], f"{where}.box", errs) is not None:
        o["box"] = v["box"]

    def per_key(name, fields):
        d = v.get(name)
        if d in (None, {}):
            return
        if not isinstance(d, dict) or len(d) > 64:
            errs.append(f"{where}.{name}: {{key: {{...}}}} (at most 64) expected, got {d!r:.80}")
            return
        out = {}
        for key, e in d.items():
            w = f"{where}.{name}.{key}"
            if not PLACE_KEY.match(str(key)):
                errs.append(f"{w}: {key!r} is not a key")
                continue
            if not isinstance(e, dict):
                errs.append(f"{w}: a dict expected, got {e!r}")
                continue
            e = {("color" if a == "colour" else "bound_color" if a == "bound_colour" else a): b for a, b in e.items()}
            unknown = set(e) - set(fields)
            if unknown:
                errs.append(f"{w}: unknown keys {sorted(unknown)}{_suggest(sorted(unknown)[0], list(fields))}")
            q = {}
            for f, kind in fields.items():
                if e.get(f) is None:
                    continue
                x = e[f]
                if kind == "bool":
                    if _bool(x, f"{w}.{f}", errs) is not None:
                        q[f] = x
                elif kind == "color":
                    if HEX.match(str(x)):
                        q[f] = str(x).lower()
                    else:
                        errs.append(f"{w}.{f}: {x!r} is not '#rrggbb'")
                elif isinstance(kind, tuple) and isinstance(kind[0], str):
                    c = _choice(x, kind, f"{w}.{f}", errs)
                    if c:
                        q[f] = c
                else:
                    y = _num(x, f"{w}.{f}", errs, *kind)
                    if y is not None:
                        q[f] = y
            if f"level" in q and q["level"] == 0:
                errs.append(f"{w}.level: 0 is not a level (leave it out for the job's)")
                q.pop("level")
            if q:
                out[str(key)] = q
        if out:
            o[name] = out
    per_key("types", {"visible": "bool", "color": "color", "opacity": (0.0, 1.0), "outline": "bool",
                      "level": (-1e30, 1e30), "smooth_a": (0.0, 200.0), "show": PLACE_SHOW, "bound_color": "color"})
    per_key("segments", {"visible": "bool", "color": "color", "opacity": (0.0, 1.0), "by_label": "bool", "outline": "bool",
                         "smooth": (0.0, 200.0)})
    for e in (o.get("segments") or {}).values():                        # (smoothing rounds: whole numbers)
        if "smooth" in e:
            e["smooth"] = int(round(e["smooth"]))
    t = v.get("tomo")
    if t not in (None, {}):
        if not isinstance(t, dict) or set(t) - {"mode", "axis", "pos", "thick_a", "slab_a", "contrast", "invert", "alpha"}:
            errs.append(f"{where}.tomo: {{mode, axis, pos, thick_a, slab_a, contrast, invert, alpha}} expected, got {t!r:.80}")
        else:
            q = {}
            if t.get("mode") is not None:
                q["mode"] = _choice(t["mode"], PLACE_TOMO, f"{where}.tomo.mode", errs)
            if t.get("axis") is not None:
                q["axis"] = _choice(t["axis"], ("z", "y", "x"), f"{where}.tomo.axis", errs)
            for f, lo, hi in (("pos", 0.0, 1.0), ("thick_a", 0.0, 2000.0), ("slab_a", 1.0, 1e5), ("alpha", 0.0, 1.0)):
                if t.get(f) is not None:
                    q[f] = _num(t[f], f"{where}.tomo.{f}", errs, lo, hi)
            if t.get("contrast") is not None:
                c = _vec(t["contrast"], 2, f"{where}.tomo.contrast", errs)
                if c is not None and not (0 <= c[0] < c[1] <= 1):
                    errs.append(f"{where}.tomo.contrast: 0 <= lo < hi <= 1, got {c}")
                    c = None
                q["contrast"] = c
            if t.get("invert") is not None:
                q["invert"] = _bool(t["invert"], f"{where}.tomo.invert", errs)
            q = {a: b for a, b in q.items() if b is not None}
            if q:
                o["tomo"] = q
    if "slab" in v:
        s = v["slab"]
        if s in (None, False, {}):
            o["slab"] = None
        elif not isinstance(s, dict) or set(s) - {"axis", "normal", "pos", "thick_a", "caps"}:
            errs.append(f"{where}.slab: {{axis, normal, pos, thick_a, caps}} or null expected, got {s!r:.80}")
        else:
            q = {"axis": "z", "pos": 0.0, "thick_a": 400.0, "caps": True}
            if s.get("axis") is not None:
                q["axis"] = _choice(s["axis"], ("z", "y", "x"), f"{where}.slab.axis", errs) or "z"
            if s.get("normal") is not None:
                n = _vec(s["normal"], 3, f"{where}.slab.normal", errs)
                ln = math.sqrt(sum(x * x for x in n)) if n else 0.0
                if n is not None and ln < 1e-6:
                    errs.append(f"{where}.slab.normal: a direction, not [0, 0, 0]")
                elif n is not None:
                    q["normal"] = [round(x / ln, 6) for x in n]
            for f, lo, hi in (("pos", -1.0, 1.0), ("thick_a", 1.0, 1e5)):
                if s.get(f) is not None:
                    x = _num(s[f], f"{where}.slab.{f}", errs, lo, hi)
                    if x is not None:
                        q[f] = x
            if s.get("caps") is not None and _bool(s["caps"], f"{where}.slab.caps", errs) is not None:
                q["caps"] = s["caps"]
            o["slab"] = q
    return o


# a Studio model's cartoon (web/modelgeom.js CARTOON (flat_band), CARTOON_MODERN; only what is given is kept - a scene without
# it draws with its style's defaults): sizes in A (full widths; the defaults here are flat_band's), the cross-section of
# helices and strands, helices as ribbons or tubes, the strands' arrows. The modern style's own: bevel (a rect's corner
# radius, A), bar_scale (a barbell's bar, x thickness), smooth (strands straightened, 0 .. 1), colors (sharp: each residue
# its own; blend: C-alpha to C-alpha), quality (rings per residue and points per ring: auto by size, or MODERN_QUALITY)
CARTOON = {"width": (2.3, 0.2, 8.0), "thickness": (0.44, 0.1, 4.0), "coil": (0.48, 0.1, 4.0), "nucleic": (1.4, 0.2, 6.0),
           "arrow_width": (4.0, 0.5, 10.0), "tube": (4.0, 1.0, 10.0), "bevel": (0.3, 0.0, 2.0), "bar_scale": (0.5, 0.1, 1.0),
           "smooth": (1.0, 0.0, 1.0), "radius": (0.8, 0.05, 4.0)}          # radius: the tube look's (version 15)
CARTOON_CHOICES = {"style": CARTOON_STYLES, "xsection": ("stadium", "oval", "rect", "barbell"), "helix": ("ribbon", "tube"),
                   "colors": ("sharp", "blend"), "quality": ("auto", "low", "medium", "high", "max")}
SS_TYPES = ("coil", "helix", "strand")
ROVING_STYLES = ("sticks", "ball", "spheres")    # roving: the style of the residues about the view's centre          # (modelgeom.secondary's 0, 1, 2)


def _cartoon(v, o, where, errs):
    """A model's cartoon {width, thickness, coil, nucleic, arrow_width, tube (A), xsection, helix, arrows} and its
    secondary structure set by hand, ss [{select, type: coil | helix | strand}] (later items over earlier ones; the rest
    as computed), into o."""
    c = v.get("cartoon")
    if c not in (None, {}):
        if not isinstance(c, dict):
            errs.append(f"{where}.cartoon: {{width, thickness, ...}} expected, got {c!r}")
        else:
            bad = set(c) - set(CARTOON) - set(CARTOON_CHOICES) - {"arrows"}
            if bad:
                errs.append(f"{where}.cartoon: unknown keys {sorted(bad)}")
            out = {}
            for k, (_, lo, hi) in CARTOON.items():
                if c.get(k) is not None:
                    x = _num(c[k], f"{where}.cartoon.{k}", errs, lo, hi)
                    if x is not None:
                        out[k] = x
            for k, opts in CARTOON_CHOICES.items():
                if c.get(k) is not None:
                    x = _choice(c[k], opts, f"{where}.cartoon.{k}", errs)
                    if x:
                        out[k] = x
            if c.get("arrows") is not None:
                if not isinstance(c["arrows"], bool):
                    errs.append(f"{where}.cartoon.arrows: true or false, got {c['arrows']!r}")
                else:
                    out["arrows"] = c["arrows"]
            if out:
                o["cartoon"] = out
    ss = v.get("ss")
    if ss not in (None, []):
        if not isinstance(ss, list) or len(ss) > 200:
            errs.append(f"{where}.ss: a list of at most 200 {{select, type}} expected, got {ss!r:.80}")
        else:
            out = []
            for k, e in enumerate(ss):
                w = f"{where}.ss[{k}]"
                if not isinstance(e, dict) or set(e) - {"select", "type"} or not e.get("select"):
                    errs.append(f"{w}: {{'select': ..., 'type': coil | helix | strand}} expected, got {e!r}")
                    continue
                sel, t = _select(e["select"], f"{w}.select", errs), _choice(e.get("type"), SS_TYPES, f"{w}.type", errs)
                if sel and t:
                    out.append({"select": sel, "type": t})
            if out:
                o["ss"] = out


# a Studio map's own settings (version 4; each only when given - a scene without them draws as before): key -> help
MAP_OWN = {
    "color_by": "single (its colour, the default), localres (its job's local-resolution map), model (the colour of the "
                "nearest atom within model_radius) or map (the values of another map, color_map, on the surface)",
    "colour_by": "alias of color_by",
    "color_map": "color_by map: the map whose values colour the surface (a source as for a map object)",
    "color_range": "[low, high] of the colours (localres: A; map: its values); default: from the surface",
    "colour_range": "alias of color_range",
    "colormap": "rdylbu or turbo (localres / map colours)",
    "model_radius": "color_by model: how far from an atom its colour reaches (A, 1 .. 20; default 5)",
    "dust": "hide small isolated pieces at the clean level (default: the scene's dust, true)",
    "smooth": "'auto', true or false: a Gaussian of one shown voxel, for the view only (default: the scene's)",
    "size": "load size, voxels across the particle's cube: 96, 160, 256 or 384 (default: the scene's, 256)",
    "cut": "{'mode': surface | cut | section, 'depth': -1 (back) .. 1 (front)} (the drawn map)",
    "mask": "true: the job's solvent mask as a see-through shell (the drawn map)",
    "sharpen": "display only: B in A^2 applied to the shown map (negative sharpens, positive blurs; -1000 .. 1000); the "
               "map file is not changed, an export's record says it",
    "lowpass": "display only: low-pass filter of the shown map at this resolution (A, 1 .. 100); an export's record says it",
    "box": "true: the outline of the map's box",
    # (new keys only - an older scene has none and draws as before)
    "color_center": "color_by radial / cylindrical / height: the centre - 'map' (its box's centre, the default), "
                    "'models' (the models' atoms' centre), a selection's atoms ('#1', '/A') or [x, y, z] A",
    "color_axis": "color_by cylindrical / height: the axis - x, y, z (the default) or [x, y, z]",
    "model_select": "color_by model: only these atoms colour the surface (a zone: 'color zone #1'); default every atom",
    "blur": "display only: a Gaussian of this width (sigma, A, 0.1 .. 20) applied to the shown map (= B 8 pi^2 sigma^2)",
    "segment": "{'level': the map level it was made at, 'regions': n (0: by the density's own peaks), 'hidden': [region "
               "numbers], 'smooth': A (a Gaussian first, 0 .. 20)}: a watershed segmentation of the drawn map (studio_maps.segment)",
}


def _map_own(v, o, where, errs):
    """The map settings of MAP_OWN that v gives, checked, into o."""
    cb = v.get("color_by", v.get("colour_by"))
    if cb is not None:
        c = _choice(cb, MAP_COLOR_BY, f"{where}.color_by", errs)
        if c and c != "single":
            o["color_by"] = c
    if v.get("color_map") not in (None, ""):
        src = _source(v["color_map"], "map", f"{where}.color_map", errs)
        if src:
            o["color_map"] = src
    if o.get("color_by") == "map" and not o.get("color_map"):
        errs.append(f"{where}: color_by map needs color_map (the map whose values colour the surface)")
    cr = v.get("color_range", v.get("colour_range"))
    if cr is not None:
        r = _vec(cr, 2, f"{where}.color_range", errs)
        if r is not None:
            if r[0] == r[1]:
                errs.append(f"{where}.color_range: the two ends are equal ({r[0]})")
            else:
                o["color_range"] = r
    if v.get("colormap") is not None:
        c = _choice(v["colormap"], COLORMAPS, f"{where}.colormap", errs)
        if c:
            o["colormap"] = c
    if v.get("model_radius") is not None:
        x = _num(v["model_radius"], f"{where}.model_radius", errs, 1.0, 20.0)
        if x is not None:
            o["model_radius"] = x
    for k in ("dust", "mask", "box"):
        if v.get(k) is not None:
            if not isinstance(v[k], bool):
                errs.append(f"{where}.{k}: true or false, got {v[k]!r}")
            else:
                o[k] = v[k]
    if "smooth" in v and v["smooth"] is not None:
        x = v["smooth"]
        if x == "auto" or isinstance(x, bool):
            o["smooth"] = x
        else:
            errs.append(f"{where}.smooth: 'auto', true or false, got {x!r}")
    if v.get("size") is not None:
        s = _num(v["size"], f"{where}.size", errs)
        if s is not None:
            if int(s) not in SIZES:
                errs.append(f"{where}.size: one of {', '.join(map(str, SIZES))}, got {v['size']!r}")
            else:
                o["size"] = int(s)
    c = v.get("cut")
    if c is not None:
        if isinstance(c, str):
            c = {"mode": c}
        if not isinstance(c, dict) or set(c) - {"mode", "depth"}:
            errs.append(f"{where}.cut: {{'mode': surface | cut | section, 'depth': -1 .. 1}} expected, got {c!r}")
        else:
            mode = _choice(c.get("mode", "cut"), CUTS, f"{where}.cut.mode", errs)
            depth = _num(c.get("depth", 0.0), f"{where}.cut.depth", errs, -1.0, 1.0)
            if mode and depth is not None and mode != "surface":
                o["cut"] = {"mode": mode, "depth": depth}
    if v.get("sharpen") not in (None, 0):
        x = _num(v["sharpen"], f"{where}.sharpen", errs, -1000.0, 1000.0)
        if x:
            o["sharpen"] = x
    if v.get("lowpass") not in (None, 0):
        x = _num(v["lowpass"], f"{where}.lowpass", errs, 1.0, 100.0)
        if x is not None:
            o["lowpass"] = x
    _map_more(v, o, where, errs)


def _map_more(v, o, where, errs):
    """The studio-maps keys of MAP_OWN (color_center, color_axis, model_select, blur, segment), checked, into o."""
    c = v.get("color_center")
    if c is not None:
        if isinstance(c, str):
            t = c.strip()
            if t.lower() in ("map", "models"):
                o["color_center"] = t.lower()
            elif _select(t, f"{where}.color_center", errs):
                o["color_center"] = t
        else:
            x = _vec(c, 3, f"{where}.color_center", errs)
            if x is not None:
                o["color_center"] = x
    a = v.get("color_axis")
    if a is not None:
        if isinstance(a, str):
            t = a.strip().lower()
            if t in MAP_AXES:
                o["color_axis"] = t
            else:
                errs.append(f"{where}.color_axis: x, y, z or [x, y, z], got {a!r}")
        else:
            x = _vec(a, 3, f"{where}.color_axis", errs)
            if x is not None:
                if not any(x):
                    errs.append(f"{where}.color_axis: a direction, not [0, 0, 0]")
                else:
                    o["color_axis"] = x
    if v.get("model_select") not in (None, ""):
        t = _select(v["model_select"], f"{where}.model_select", errs)
        if t:
            o["model_select"] = t
    if v.get("blur") not in (None, 0):
        x = _num(v["blur"], f"{where}.blur", errs, 0.1, 20.0)
        if x is not None:
            o["blur"] = x
    g = v.get("segment")
    if g not in (None, False):
        if not isinstance(g, dict) or set(g) - {"level", "regions", "hidden", "smooth"} or "level" not in g:
            errs.append(f"{where}.segment: {{'level': x, 'regions': n, 'hidden': [k, ...], 'smooth': A}} expected, "
                        f"got {g!r:.120}")
        else:
            out = {}
            x = _num(g["level"], f"{where}.segment.level", errs)
            if x is not None:
                out["level"] = x
            n = _num(g.get("regions", 0), f"{where}.segment.regions", errs, 0, SEGMENT_MAX_REGIONS)
            if n is not None and int(n) == n:
                if n:
                    out["regions"] = int(n)
            elif n is not None:
                errs.append(f"{where}.segment.regions: a whole number, got {g.get('regions')!r}")
            sm = _num(g.get("smooth", 0), f"{where}.segment.smooth", errs, 0, 20)
            if sm:
                out["smooth"] = sm
            h = g.get("hidden") or []
            if not isinstance(h, list) or not all(isinstance(k, int) and not isinstance(k, bool) and k > 0 for k in h):
                errs.append(f"{where}.segment.hidden: region numbers (1, 2, ...), got {h!r:.80}")
            elif h:
                out["hidden"] = sorted(set(h))[:SEGMENT_MAX_REGIONS]
            if "level" in out:
                o["segment"] = out


CLIP_MIN_GAP = 1.0                                     # (A: the front plane at least this far in front of the back one)


def clip_of(c, errs):
    """A spec's clip -> {mode: planes, front_a, back_a} | {mode: section, depth_a, thick_a} | None (off). A slab (any
    version; web/studiocmd.js `clip slab` writes its planes) is read as its two planes - the same picture: kept
    depth_a - thick_a / 2 <= dot(p - centre, toward the viewer) <= depth_a + thick_a / 2."""
    if not isinstance(c, dict) or set(c) - {"mode", "depth_a", "thick_a", "front_a", "back_a"}:
        errs.append(f"clip: {{'mode': planes, 'front_a': A | None, 'back_a': A | None}} or {{'mode': slab | section, "
                    f"'depth_a': A, 'thick_a': A}} expected, got {c!r}")
        return None
    mode = _choice(c.get("mode") or ("planes" if {"front_a", "back_a"} & set(c) else "slab"), ("planes", "slab", "section"),
                   "clip.mode", errs)
    if mode is None:
        return None
    if mode == "planes":
        if {"depth_a", "thick_a"} & set(c):
            errs.append(f"clip: planes take front_a / back_a, not depth_a / thick_a, got {c!r}")
            return None
        o = {"mode": "planes"}
        for k in ("front_a", "back_a"):
            v = c.get(k)
            off = v is None or v is False or (isinstance(v, str) and v.lower() == "off")    # (0 is a plane at the centre)
            o[k] = None if off else _num(v, f"clip.{k}", errs, -10000.0, 10000.0)
            if not off and o[k] is None:
                return None
        if o["front_a"] is None and o["back_a"] is None:
            return None                                  # (both off: no clip)
        if o["front_a"] is not None and o["back_a"] is not None and o["back_a"] - o["front_a"] < CLIP_MIN_GAP - 1e-9:
            errs.append(f"clip: the front plane ({o['front_a']} A) must lie at least {CLIP_MIN_GAP:g} A in front of the "
                        f"back plane ({o['back_a']} A)")
            return None
        return o
    if {"front_a", "back_a"} & set(c):
        errs.append(f"clip: a {mode} takes depth_a / thick_a, not front_a / back_a, got {c!r}")
        return None
    d = _num(c.get("depth_a", 0.0), "clip.depth_a", errs, -5000.0, 5000.0)
    t = _num(c.get("thick_a", 20.0), "clip.thick_a", errs, 1.0, 5000.0)
    if d is None or t is None:
        return None
    if mode == "section":
        return {"mode": "section", "depth_a": d, "thick_a": t}
    # (a slab: its planes; rounded to 1e-6 A so 0.1 + 0.2 kinds of sums print as typed)
    return {"mode": "planes", "front_a": round(-d - t / 2, 6) + 0.0, "back_a": round(-d + t / 2, 6) + 0.0}


def _lights_fog(src, out, errs):
    """lights, depth_fog, focus_fog, clip, selections, roving (KEYS) into out."""
    out["lights"], out["depth_fog"], out["focus_fog"], out["clip"], out["selections"] = [], None, None, None, {}
    cur = str(src.get("selection") or "").strip()
    if cur and not SELECT_NOW.match(cur):
        errs.append(f"selection: {cur[:60]!r} is not a selection text")
        cur = ""
    out["selection"] = cur
    out["roving"] = None
    rv = src.get("roving")
    if rv not in (None, False, {}):
        if rv is True:
            rv = {}
        if not isinstance(rv, dict) or set(rv) - {"radius", "style", "map"}:
            errs.append(f"roving: {{'radius': A, 'style': sticks | ball | spheres, 'map': bool}} expected, got {rv!r}")
        else:
            o = {"radius": 8.0, "style": "sticks", "map": False}
            if rv.get("radius") is not None:
                x = _num(rv["radius"], "roving.radius", errs, 3.0, 20.0)
                if x is not None:
                    o["radius"] = x
            if rv.get("style") is not None:
                o["style"] = _choice(rv["style"], ROVING_STYLES, "roving.style", errs) or "sticks"
            if rv.get("map") is not None:
                if not isinstance(rv["map"], bool):
                    errs.append(f"roving.map: true or false, got {rv['map']!r}")
                else:
                    o["map"] = rv["map"]
            out["roving"] = o
    ns = src.get("selections") or {}
    if not isinstance(ns, dict):
        errs.append(f"selections: {{name: selection text}} expected, got {ns!r}")
        ns = {}
    if len(ns) > 50:
        errs.append(f"selections: at most 50, got {len(ns)}")
    for name, text in list(ns.items())[:50]:
        if not re.fullmatch(r"[\w][\w .-]{0,39}", str(name)):
            errs.append(f"selections: {name!r} is not a name (letters, digits, space, '.', '-', '_'; 40 characters)")
            continue
        t = str(text if text is not None else "").strip()           # (a saved selection may be long: 4000 characters)
        sel = t if t and SELECT_LONG.match(t) else None
        if not sel:
            errs.append(f"selections[{name!r}]: {text!r} is not a selection")
        if sel:
            out["selections"][str(name)] = sel
    c = src.get("clip")
    if c not in (None, False, {}, "off"):
        out["clip"] = clip_of(c, errs)
    L = src.get("lights") or []
    if not isinstance(L, (list, tuple)):
        errs.append(f"lights: a list expected, got {L!r}")
        L = []
    if len(L) > MAX_LIGHTS:
        errs.append(f"lights: at most {MAX_LIGHTS}, got {len(L)}")
        L = L[:MAX_LIGHTS]
    for i, e in enumerate(L):
        x = _light(e, f"lights[{i}]", errs)
        if x:
            out["lights"].append(x)
    f = src.get("depth_fog")
    if f not in (None, False, {}):
        where = "depth_fog"
        allowed = {"start", "end", "unit", "density", "falloff", "color", "colour", "flat"}
        if not isinstance(f, dict) or set(f) - allowed:
            errs.append(f"{where}: {{{', '.join(sorted(allowed - {'colour'}))}}} expected, got {f!r}")
        else:
            unit = _choice(f.get("unit") or "fraction", ("fraction", "a"), f"{where}.unit", errs) or "fraction"
            lim = (-1.0, 1.0) if unit == "fraction" else (-5000.0, 5000.0)
            o = {"unit": unit,
                 "start": _num(f.get("start", -0.5 if unit == "fraction" else -20.0), f"{where}.start", errs, *lim),
                 "end": _num(f.get("end", 0.5 if unit == "fraction" else 20.0), f"{where}.end", errs, *lim),
                 "density": _num(f.get("density", 0.85), f"{where}.density", errs, 0.0, 1.0),
                 "falloff": _choice(f.get("falloff") or "smooth", ("linear", "smooth", "exp"), f"{where}.falloff", errs)}
            c = f.get("color", f.get("colour"))
            if c:
                if HEX.match(str(c)):
                    o["color"] = str(c).lower()
                else:
                    errs.append(f"{where}.color: {c!r} is not '#rrggbb'")
            if f.get("flat") is not None:
                if not isinstance(f["flat"], bool):
                    errs.append(f"{where}.flat: true or false, got {f['flat']!r}")
                elif f["flat"] and not o.get("color"):
                    o["flat"] = True
            if None not in o.values():
                if o["end"] <= o["start"]:
                    errs.append(f"{where}: end ({o['end']}) must be past start ({o['start']})")
                else:
                    out["depth_fog"] = o
    f = src.get("focus_fog")
    if f not in (None, False, {}):
        where = "focus_fog"
        allowed = {"select", "object", "center", "radius", "softness", "strength", "fade", "color", "colour"}
        if not isinstance(f, dict) or set(f) - allowed:
            errs.append(f"{where}: {{{', '.join(sorted(allowed - {'colour'}))}}} expected, got {f!r}")
        elif not f.get("select") and f.get("center") is None:
            errs.append(f"{where}: give select (residues) or center [x, y, z] (A)")
        else:
            o = {"radius": _num(f.get("radius", 12.0), f"{where}.radius", errs, 0.0, 1000.0),
                 "softness": _num(f.get("softness", 10.0), f"{where}.softness", errs, 0.5, 1000.0),
                 "strength": _num(f.get("strength", 0.85), f"{where}.strength", errs, 0.0, 1.0),
                 "fade": _choice(f.get("fade") or "background", FOG_FADES, f"{where}.fade", errs)}
            if f.get("select"):
                o["select"] = _select(f["select"], f"{where}.select", errs)
                if f.get("object") is not None:
                    o["object"] = _index(f["object"], f"{where}.object", errs)
            else:
                o["center"] = _vec(f["center"], 3, f"{where}.center", errs)
            c = f.get("color", f.get("colour"))
            if c:
                if HEX.match(str(c)):
                    o["color"] = str(c).lower()
                else:
                    errs.append(f"{where}.color: {c!r} is not '#rrggbb'")
            if None not in o.values():
                out["focus_fog"] = o


def _light(e, where, errs):
    """One light of lights (KEYS), checked; None when it is not one."""
    common = {"kind", "on", "name", "color", "colour", "temperature", "intensity"}
    own = {"sun": {"azimuth", "elevation", "angle"}, "point": {"position", "target", "radius"},
           "spot": {"position", "target", "radius", "cone", "blend"}, "area": {"position", "target", "shape", "size"}}
    if not isinstance(e, dict) or e.get("kind") not in LIGHT_KINDS:
        errs.append(f"{where}: {{'kind': {' | '.join(LIGHT_KINDS)}, ...}} expected, got {e!r}")
        return None
    k = e["kind"]
    bad = set(e) - common - own[k]
    if bad:
        errs.append(f"{where}: unknown keys for a {k} light {sorted(bad)}{_suggest(sorted(bad)[0], common | own[k])}")
        return None
    o = {"kind": k, "on": True, "intensity": 1.0}
    if e.get("on") is not None:
        if not isinstance(e["on"], bool):
            errs.append(f"{where}.on: true or false, got {e['on']!r}")
        else:
            o["on"] = e["on"]
    if e.get("name"):
        o["name"] = str(e["name"])[:40]
    c = e.get("color", e.get("colour"))
    if c:
        if HEX.match(str(c)):
            o["color"] = str(c).lower()
        else:
            errs.append(f"{where}.color: {c!r} is not '#rrggbb'")
    if e.get("temperature") is not None:
        t = _num(e["temperature"], f"{where}.temperature", errs, 1000.0, 12000.0)
        if t is not None:
            o["temperature"] = t
    if e.get("intensity") is not None:
        x = _num(e["intensity"], f"{where}.intensity", errs, 0.0, 20.0)
        if x is not None:
            o["intensity"] = x
    if k == "sun":
        for key, d, lo, hi in (("azimuth", -60.0, -180.0, 180.0), ("elevation", 30.0, -90.0, 90.0), ("angle", 3.0, 0.0, 20.0)):
            x = _num(e.get(key, d), f"{where}.{key}", errs, lo, hi)
            o[key] = d if x is None else x
        return o
    for key in ("position", "target"):
        if e.get(key) is None:
            errs.append(f"{where}: a {k} light needs {key} [x, y, z] (A)")
            return None
        x = _vec(e[key], 3, f"{where}.{key}", errs)
        if x is None:
            return None
        o[key] = x
    if o["position"] == o["target"]:
        errs.append(f"{where}: position and target are the same point")
        return None
    if k in ("point", "spot"):
        x = _num(e.get("radius", 2.0), f"{where}.radius", errs, 0.0, 200.0)
        o["radius"] = 2.0 if x is None else x
    if k == "spot":
        for key, d, lo, hi in (("cone", 30.0, 1.0, 90.0), ("blend", 0.3, 0.0, 1.0)):
            x = _num(e.get(key, d), f"{where}.{key}", errs, lo, hi)
            o[key] = d if x is None else x
    if k == "area":
        o["shape"] = _choice(e.get("shape") or "rect", AREA_SHAPES, f"{where}.shape", errs) or "rect"
        sz = e.get("size", [20.0, 20.0])
        if isinstance(sz, (int, float)) and not isinstance(sz, bool):
            sz = [sz, sz]
        x = _vec(sz, 2, f"{where}.size", errs)
        if x is not None and min(x) > 0 and max(x) <= 2000:
            o["size"] = x
        else:
            if x is not None:                       # (_vec named a value that is not 2 numbers)
                errs.append(f"{where}.size: [w, h] in A (0 .. 2000) expected, got {sz!r}")
            o["size"] = [20.0, 20.0]
    return o


def _nucleotide(v, where, errs, extra):
    """A nucleotides setting {style, shape, color, thickness} (+ extra keys a layer has): only what is given, checked."""
    allowed = {"style", "shape", "color", "colour", "thickness"} | extra
    if not isinstance(v, dict) or set(v) - allowed:
        errs.append(f"{where}: {{{', '.join(sorted(allowed - {'colour'}))}}} expected, got {v!r}")
        return None
    o = {}
    if v.get("style") is not None:
        x = _choice(v["style"], NUC_STYLES, f"{where}.style", errs)
        if x:
            o["style"] = x
    if v.get("shape") is not None:
        x = _choice(v["shape"], NUC_SHAPES, f"{where}.shape", errs)
        if x:
            o["shape"] = x
    c = v.get("color", v.get("colour"))
    if c is not None:
        if str(c).lower() in NUC_COLORS:
            o["color"] = str(c).lower()
        elif HEX.match(str(c)):
            o["color"] = str(c).lower()
        else:
            errs.append(f"{where}.color: base, model or '#rrggbb', got {c!r}")
    if v.get("thickness") is not None:
        x = _num(v["thickness"], f"{where}.thickness", errs, 0.2, 3.0)
        if x is not None:
            o["thickness"] = x
    return o


def _select(v, where, errs):
    s = str(v if v is not None else "").strip()
    if not s or not SELECT.match(s):
        errs.append(f"{where}: {v!r} is not a selection (e.g. 'A', 'A:30-40', 'A:161, B:22', 'ligands', 'A:ATP')")
        return None
    return s


def _index(v, where, errs):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or v < 0:
        errs.append(f"{where}: an object index (0, 1, ...) expected, got {v!r}")
        return None
    return int(v)


def _list_of(src, key, errs, item):
    v = src.get(key) or []
    if not isinstance(v, (list, tuple)):
        errs.append(f"{key}: a list expected, got {v!r}")
        return []
    if len(v) > 500:
        errs.append(f"{key}: at most 500 entries")
        return []
    return [x for x in (item(e, f"{key}[{i}]") for i, e in enumerate(v)) if x]


MORPH_METHODS = ("corkscrew", "linear")                               # web/studiomorph.js METHODS
VIEW_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,39}$")              # (studiomovie.js view name)
MAX_VIEWS, MAX_SCRIPT = 64, 5000
MOVIE_QUALITY = ("high", "medium", "low", "lossless")


def _morph(v, errs, n_objects: int):
    """A Studio morph (KEYS morph) checked; None: none."""
    if v is None:
        return None
    allowed = {"models", "chains", "method", "same", "core", "align", "position", "maps", "states"}
    if not isinstance(v, dict) or set(v) - allowed or "models" not in v:
        errs.append(f"morph: {{{', '.join(sorted(allowed))}}} with models expected, got {v!r}")
        return None
    sts = v.get("states")                   # (per model its state - a multi-model file's - or None: the shown one)
    if sts is not None and (not isinstance(sts, (list, tuple)) or len(sts) != len(v.get("models") or [])
                            or not all(x is None or (isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= MAX_STATES) for x in sts)):
        errs.append(f"morph.states: per model null or a state number 1 - {MAX_STATES}, got {sts!r}")
        sts = None

    def objects(x, what, states=None):
        if not isinstance(x, (list, tuple)) or len(x) < 2 or not all(isinstance(k, int) and not isinstance(k, bool) for k in x):
            errs.append(f"morph.{what}: two object numbers or more (0-based), got {x!r}")
            return None
        each = list(zip(x, states)) if states else list(x)       # (one object twice: at two of its states)
        if len(set(each)) != len(each) or any(k < 0 or (n_objects and k >= n_objects) for k in x):
            errs.append(f"morph.{what}: each object (or object and state) once, 0 - {max(0, n_objects - 1)}, got {list(x)!r}")
            return None
        return list(x)
    o = {"models": objects(v["models"], "models", sts)}
    if o["models"] is None:
        return None
    if sts is not None and any(x is not None for x in sts):
        o["states"] = list(sts)
    if v.get("chains") is not None:
        ch = v["chains"]
        if (not isinstance(ch, (list, tuple)) or len(ch) != len(o["models"])
                or not all(c is None or (isinstance(c, (list, tuple)) and c and all(isinstance(x, str) and re.match(r"^[A-Za-z0-9]{1,4}$", x) for x in c)) for c in ch)):
            errs.append(f"morph.chains: per model null or a list of chain ids, got {ch!r}")
        else:
            o["chains"] = [list(c) if c else None for c in ch]
    m = str(v.get("method") or "corkscrew").lower()
    if m not in MORPH_METHODS:
        errs.append(f"morph.method: {' or '.join(MORPH_METHODS)}, got {v.get('method')!r}")
    o["method"] = m
    for k in ("same", "align"):
        if v.get(k) is not None:
            if not isinstance(v[k], bool):
                errs.append(f"morph.{k}: true or false, got {v[k]!r}")
            else:
                o[k] = v[k]
    for k, lo, hi in (("core", 1e-3, 1.0), ("position", 0.0, 1.0)):
        if v.get(k) is not None:
            x = v[k]
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not lo <= x <= hi:
                errs.append(f"morph.{k}: a number {lo:g} - {hi:g}, got {x!r}")
            else:
                o[k] = float(x)
    o.setdefault("position", 0.0)
    if v.get("maps") is not None:
        mp = objects(v["maps"], "maps")
        if mp is not None:
            o["maps"] = mp
    return o


def _camera_rec(c, where, errs):
    """{rotation, center, shift, distance} (studio.js viewState: A) checked."""
    if not isinstance(c, dict) or set(c) - {"rotation", "center", "shift", "distance"} or "rotation" not in c or "distance" not in c:
        errs.append(f"{where}: {{rotation, center, shift, distance}} expected, got {c!r}")
        return None
    def nums(x, n):
        return isinstance(x, (list, tuple)) and len(x) == n and all(isinstance(y, (int, float)) and not isinstance(y, bool) and math.isfinite(y) for y in x)
    q, ctr, sh, d = c.get("rotation"), c.get("center", [0, 0, 0]), c.get("shift", [0, 0]), c.get("distance")
    if not nums(q, 4) or not 0.5 < math.sqrt(sum(x * x for x in q)) < 1.5 or not nums(ctr, 3) or not nums(sh, 2) \
            or isinstance(d, bool) or not isinstance(d, (int, float)) or not 0 < d < 1e7:
        errs.append(f"{where}: rotation (a unit quaternion), center [x, y, z], shift [x, y], distance > 0 expected, got {c!r}")
        return None
    n = math.sqrt(sum(x * x for x in q))
    return {"rotation": [float(x) / n for x in q], "center": [float(x) for x in ctr], "shift": [float(x) for x in sh], "distance": float(d)}


def _views(v, errs) -> dict:
    if v in (None, {}):
        return {}
    if not isinstance(v, dict) or len(v) > MAX_VIEWS:
        errs.append(f"views: {{name: camera}} with at most {MAX_VIEWS} names expected, got {v!r}"[:300])
        return {}
    out = {}
    for name, c in v.items():
        if not isinstance(name, str) or not VIEW_NAME.match(name):
            errs.append(f"views: {name!r} is not a name (a letter, then letters, digits, _ . -)")
            continue
        cam = _camera_rec(c, f"views.{name}", errs)
        if cam:
            out[name] = cam
    return out


def _movie(v, errs):
    """A Studio movie (KEYS movie): its script, settings and the scene it starts from (normalised, without a movie)."""
    if v is None:
        return None
    allowed = {"script", "fps", "width", "height", "quality", "samples", "trace", "denoise", "supersample", "start", "name"}
    if not isinstance(v, dict) or set(v) - allowed:
        errs.append(f"movie: {{{', '.join(sorted(allowed))}}} expected, got {str(v)[:200]}")
        return None
    sc = v.get("script") or []
    if not isinstance(sc, (list, tuple)) or len(sc) > MAX_SCRIPT or not all(isinstance(x, str) and len(x) <= 2000 for x in sc):
        errs.append(f"movie.script: a list of at most {MAX_SCRIPT} command lines, got {str(sc)[:200]}")
        return None
    o = {"script": [x.strip() for x in sc if x.strip()]}
    for k, lo, hi in (("fps", 1, 120), ("width", 16, 7680), ("height", 16, 4320), ("samples", 1, 16384), ("supersample", 1, 4)):
        if v.get(k) is not None:
            x = v[k]
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not lo <= x <= hi or (k != "fps" and int(x) != x):
                errs.append(f"movie.{k}: {lo} - {hi}, got {x!r}")
            else:
                o[k] = x if k == "fps" else int(x)
    if v.get("quality") is not None:
        o["quality"] = _choice(v["quality"], MOVIE_QUALITY, "movie.quality", errs)
    if v.get("denoise") is not None:
        o["denoise"] = _choice(v["denoise"], ("temporal", "off"), "movie.denoise", errs)
    if v.get("trace") is not None:
        if not isinstance(v["trace"], bool):
            errs.append(f"movie.trace: true or false, got {v['trace']!r}")
        else:
            o["trace"] = v["trace"]
    if v.get("name") is not None:
        if not isinstance(v["name"], str) or not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$", v["name"]):
            errs.append(f"movie.name: letters, digits, _ . -, got {v['name']!r}")
        else:
            o["name"] = v["name"]
    st = v.get("start")
    if st is not None:
        if not isinstance(st, dict) or not st.get("objects"):
            errs.append("movie.start: a Studio scene (a spec with objects) expected")
        else:
            try:
                o["start"] = normalize(dict(st, movie=None))
            except ValueError as e:
                errs.append(f"movie.start: {e}")
    return o


def _annotations(v, errs) -> list:
    """The Studio's annotations (KEYS annotations, ANNOTATION_KINDS) checked: ids unique, every reference to one of
    them, numbers in range. Absent: []."""
    if v in (None, []):
        return []
    if not isinstance(v, (list, tuple)):
        errs.append(f"annotations: a list expected, got {v!r}")
        return []
    if len(v) > MAX_ANNOTATIONS:
        errs.append(f"annotations: at most {MAX_ANNOTATIONS}, got {len(v)}")
        return []
    nums = {"radius": (0.0, 500.0), "head": (0.0, 50.0), "length": (1.0, 500.0),
            "thickness": (0.05, 10.0), "extend": (-100.0, 500.0)}

    def point(p, where):
        try:
            x = [float(c) for c in p]
        except (TypeError, ValueError):
            x = []
        if len(x) != 3 or not all(math.isfinite(c) and abs(c) <= 1e6 for c in x):
            errs.append(f"{where}: [x, y, z] (A) expected, got {p!r}")
            return None
        return x

    def place(p, where):
        if not isinstance(p, dict) or len(set(p) & {"xyz", "atom", "select", "ref"}) != 1 \
                or set(p) - {"xyz", "atom", "select", "ref", "atoms"} or ("atoms" in p and "select" not in p):
            errs.append(f"{where}: one of {{xyz: [x, y, z]}}, {{atom: 'A:161:NZ'}}, {{select: 'H, L', atoms}}, {{ref: id}} "
                        f"expected, got {p!r}")
            return None
        if "xyz" in p:
            x = point(p["xyz"], f"{where}.xyz")
            return None if x is None else {"xyz": x}
        if "atom" in p:
            if not ATOM.match(str(p["atom"]).strip()):
                errs.append(f"{where}.atom: {p['atom']!r} is not an atom ('[#object/]chain:number:atom', e.g. 'A:161:NZ')")
                return None
            return {"atom": str(p["atom"]).strip()}
        if "ref" in p:
            if not ANNOTATION_ID.match(str(p["ref"])):
                errs.append(f"{where}.ref: {p['ref']!r} is not an annotation's id")
                return None
            return {"ref": str(p["ref"])}
        s = _select(p["select"], f"{where}.select", errs)
        if s is None:
            return None
        o = {"select": s}
        if p.get("atoms") not in (None, "all"):
            a = _choice(p["atoms"], ("ca", "residue"), f"{where}.atoms", errs)
            if a is None:
                return None
            o["atoms"] = a
        return o

    out, seen, places = [], set(), []
    for i, e in enumerate(v):
        where = f"annotations[{i}]"
        if not isinstance(e, dict) or e.get("kind") not in ANNOTATION_KINDS:
            errs.append(f"{where}: {{id, kind: {' | '.join(ANNOTATION_KINDS)}, ...}} expected, got {e!r}")
            continue
        kind = e["kind"]
        own = set(ANNOTATION_KINDS[kind])
        extra = set(e) - own - {"id", "kind", "color", "colour", "visible"}
        if extra:
            errs.append(f"{where}: {kind} has no {', '.join(sorted(extra))} (its keys: {', '.join(sorted(own))})")
            continue
        aid = str(e.get("id", ""))
        if not ANNOTATION_ID.match(aid) or aid in seen:
            errs.append(f"{where}.id: {e.get('id')!r} is {'taken' if aid in seen else 'not an id (a letter, then letters, digits, _)'}")
            continue
        seen.add(aid)
        o, ok = {"id": aid, "kind": kind}, True
        c = e.get("color", e.get("colour"))
        if c:
            if not HEX.match(str(c)):
                errs.append(f"{where}.color: {c!r} is not '#rrggbb'")
                ok = False
            else:
                o["color"] = str(c).lower()
        if "visible" in e and e["visible"] is not None:
            if not isinstance(e["visible"], bool):
                errs.append(f"{where}.visible: true or false, got {e['visible']!r}")
                ok = False
            elif not e["visible"]:
                o["visible"] = False
        for k in ("at", "from", "to", "toward", "a", "b", "c", "d"):
            if k in own and e.get(k) is not None:
                p = place(e[k], f"{where}.{k}")
                if p is None:
                    ok = False
                else:
                    o[k] = p
                    if "ref" in p:
                        places.append((where, k, p["ref"], aid))
        need = {"marker": ("at",), "centroid": ("at",), "arrow": ("from", "to"), "pointer": ("at",), "distance": ("a", "b"),
                "angle": ("a", "b"), "dihedral": ("a", "b", "c", "d")}.get(kind, ())
        for k in need:
            if k not in o and ok:
                errs.append(f"{where}: a {kind} needs {k}")
                ok = False
        if kind in ("dots", "axis", "plane"):
            if kind == "dots" and e.get("points") is not None:
                pts = e["points"]
                if not isinstance(pts, (list, tuple)) or not 1 <= len(pts) <= MAX_DOT_POINTS or "select" in e:
                    errs.append(f"{where}.points: 1 .. {MAX_DOT_POINTS} points [[x, y, z], ...] (or a selection, not both)")
                    ok = False
                else:
                    P = [point(q, f"{where}.points") for q in pts]
                    ok = ok and all(q is not None for q in P)
                    o["points"] = P
            else:
                s = _select(e.get("select") or "all", f"{where}.select", errs)
                if s is None:
                    ok = False
                else:
                    o["select"] = s
            if e.get("atoms") is not None:
                a = _choice(e["atoms"], ("ca", "residue", "all") if kind == "dots" else ("ca", "all"), f"{where}.atoms", errs)
                if a is None:
                    ok = False
                else:
                    o["atoms"] = a
        if kind == "axis" and e.get("style") is not None:
            st = _choice(e["style"], ("rod", "arrow"), f"{where}.style", errs)
            if st is None:
                ok = False
            else:
                o["style"] = st
        if "reverse" in own and e.get("reverse") is not None:
            if not isinstance(e["reverse"], bool):
                errs.append(f"{where}.reverse: true or false, got {e['reverse']!r}")
                ok = False
            elif e["reverse"]:
                o["reverse"] = True
        for k, (lo, hi) in nums.items():
            if k in own and e.get(k) is not None:
                x = _num(e[k], f"{where}.{k}", errs, lo, hi)
                if x is None:
                    ok = False
                else:
                    o[k] = x
        if "text" in own and e.get("text") is not None:
            o["text"] = str(e["text"])[:80]
        if kind == "pointer" and not o.get("text") and ok:
            errs.append(f"{where}: a pointer needs its text")
            ok = False
        if ok:
            out.append(o)
    ids = {o["id"] for o in out}
    for where, k, ref, aid in places:
        if ref == aid or ref not in seen:
            errs.append(f"{where}.{k}: {ref!r} is {'itself' if ref == aid else 'not an annotation of the scene'}")
    while True:                                  # (dropped with what they refer to, down a chain of references)
        bad = {aid for _, _, ref, aid in places if ref not in ids and aid in ids}
        if not bad:
            return out
        out = [o for o in out if o["id"] not in bad]
        ids -= bad


def _studio_keys(src, out, errs, ver=None):
    """reps, labels, distances, interface, graphics, render_mode, chain_colors, export (Studio scenes; see KEYS).
    ver: the spec's own version (None: unversioned, the oldest)."""
    layered_old = (ver or 1) < LAYERED_SINCE   # (before the layered display: atom styles replaced the cartoon)
    def entry(e, where, allowed, required):
        if not isinstance(e, dict) or set(e) - allowed or any(k not in e for k in required):
            errs.append(f"{where}: {{{', '.join(sorted(allowed))}}} expected, got {e!r}")
            return None
        o = {}
        if "object" in e and e["object"] is not None:
            k = _index(e["object"], f"{where}.object", errs)
            if k is None:
                return None
            o["object"] = k
        c = e.get("color", e.get("colour"))
        if c:
            if not HEX.match(str(c)):
                errs.append(f"{where}.color: {c!r} is not '#rrggbb'")
                return None
            o["color"] = str(c).lower()
        return o

    def rep(e, where):
        from . import studio_colour
        o = entry(e, where, {"select", "style", "color", "colour", "object", "name", "transparency", "color_by", "surface_color"} | set(LAYER_SHOWS)
                  | set(studio_colour.REP_KEYS), ("select",))
        if o is None:
            return None
        shows = {}
        for k in LAYER_SHOWS:
            if e.get(k) is not None:
                if not isinstance(e[k], bool):
                    errs.append(f"{where}.{k}: true or false, got {e[k]!r}")
                else:
                    shows[k] = e[k]
        sel = _select(e["select"], f"{where}.select", errs)
        st = _choice(e["style"], REP_STYLES, f"{where}.style", errs) if e.get("style") else None if shows else "sticks"
        if layered_old and st in ATOM_STYLES and "cartoon" not in shows:
            shows["cartoon"] = False          # (before version 12 the atoms replaced the cartoon: drawn as before)
        o.update(shows)
        if st is None and not shows:
            return None
        if e.get("name"):                          # a layer's name (the Selection tab's list)
            o["name"] = str(e["name"]).strip()[:60]
        if e.get("color_by"):                     # a layer's colour scheme (studiocmd color /B byhydrophobicity)
            by = _choice(e["color_by"], PART_COLORS, f"{where}.color_by", errs)
            if by is None:
                return None
            o["color_by"] = by
        if e.get("surface_color"):                # the surface alone in this colour (studio-surf; the cartoon keeps its own)
            if not HEX.match(str(e["surface_color"])):
                errs.append(f"{where}.surface_color: {e['surface_color']!r} is not '#rrggbb'")
            else:
                o["surface_color"] = str(e["surface_color"]).lower()
        if e.get("transparency") is not None:     # a surface layer's (or a chain's own layer: its surface)
            x = _num(e["transparency"], f"{where}.transparency", errs, 0.0, 0.95)
            if x is not None:
                o["transparency"] = x
        studio_colour.check_rep(e, o, where, errs)   # (carbons, lighten / darken ..., color_from, color_range)
        if not sel:
            return None
        return dict(o, select=sel, style=st) if st else dict(o, select=sel)

    def label(e, where):
        o = entry(e, where, {"select", "text", "color", "colour", "object"}, ("select",))
        if o is None:
            return None
        sel = _select(e["select"], f"{where}.select", errs)
        if sel is None:
            return None
        o["select"] = sel
        if e.get("text"):
            o["text"] = str(e["text"])[:80]
        return o

    def dist(e, where):
        if not isinstance(e, dict) or set(e) - {"a", "b", "color", "colour"} or not e.get("a") or not e.get("b"):
            errs.append(f"{where}: {{'a': 'A:161:NZ', 'b': 'B:22:OD1'}} expected, got {e!r}")
            return None
        for k in ("a", "b"):
            if not ATOM.match(str(e[k]).strip()):
                errs.append(f"{where}.{k}: {e[k]!r} is not an atom ('[#object/]chain:number:atom', e.g. 'A:161:NZ')")
                return None
        o = entry(dict((k, v) for k, v in e.items() if k in ("color", "colour")), where, {"color", "colour"}, ())
        return None if o is None else dict(o, a=str(e["a"]).strip(), b=str(e["b"]).strip())

    def nuc(e, where):
        if not isinstance(e, dict) or not e.get("select"):
            errs.append(f"{where}: {{select, style, shape, color, thickness, object}} expected, got {e!r}")
            return None
        o = _nucleotide(e, where, errs, {"select", "object"})
        sel = _select(e["select"], f"{where}.select", errs)
        if o is None or sel is None:
            return None
        if e.get("object") is not None:
            k = _index(e["object"], f"{where}.object", errs)
            if k is None:
                return None
            o["object"] = k
        if not set(o) - {"object"}:
            errs.append(f"{where}: give a style, shape, color or thickness")
            return None
        return dict(o, select=sel)

    out["reps"] = _list_of(src, "reps", errs, rep)
    out["annotations"] = _annotations(src.get("annotations"), errs)
    out["morph"] = _morph(src.get("morph"), errs, len(src.get("objects") or []))
    out["views"] = _views(src.get("views"), errs)
    out["movie"] = _movie(src.get("movie"), errs)
    out["nucleotides"] = _list_of(src, "nucleotides", errs, nuc)
    ns = src.get("nucleotide_style")
    out["nucleotide_style"] = None
    if ns is not None:
        out["nucleotide_style"] = _choice(ns, NUC_STYLES + ("classic",), "nucleotide_style", errs)
    cs = src.get("cartoon_style")
    out["cartoon_style"] = None
    if cs is not None:
        out["cartoon_style"] = _choice(cs, CARTOON_STYLES, "cartoon_style", errs)
    out["labels"] = _list_of(src, "labels", errs, label)
    out["distances"] = _list_of(src, "distances", errs, dist)
    f = src.get("interface")
    out["interface"] = None
    if f:
        if not isinstance(f, dict) or set(f) - {"object", "a", "b", "residues", "bonds", "lengths", "full_residues", "groups", "labels", "context",
                                                "side_colors"} or not f.get("a") or not f.get("b"):
            errs.append(f"interface: {{'object': 0, 'a': 'A', 'b': 'B'}} expected, got {f!r}")
        else:
            k = _index(f.get("object", 0), "interface.object", errs)
            o = {"object": k, "a": str(f["a"]).strip()[:40], "b": str(f["b"]).strip()[:40],
                 "residues": True, "bonds": True, "lengths": True}
            if layered_old:
                o["full_residues"] = True     # (before version 12: the residues in sticks, the cartoon cut at them)
            if f.get("groups"):                     # chains joined into one side each (interfaces.groups_of)
                try:
                    from .interfaces import groups_of
                    gs = groups_of(f["groups"])
                    if gs:
                        o["groups"] = gs
                except (ValueError, TypeError, AttributeError) as e:
                    errs.append(f"interface.groups: {e} (e.g. [['H', 'L'], ['A', 'B', 'C']] or 'H+L, A+B+C')")
            for b in ("residues", "bonds", "lengths", "full_residues"):
                if b in f:
                    if not isinstance(f[b], bool):
                        errs.append(f"interface.{b}: true or false, got {f[b]!r}")
                    else:
                        o[b] = f[b]
            if f.get("labels") not in (None, {}, False):
                lab = _iface_labels(f["labels"], errs)
                if lab is not None:
                    o["labels"] = lab
            if f.get("context") not in (None, "keep"):
                c = _choice(f["context"], IFACE_CONTEXT[1:], "interface.context", errs)
                if c:
                    o["context"] = c
            if f.get("side_colors"):
                sc = f["side_colors"]
                if not isinstance(sc, (list, tuple)) or len(sc) != 2 or not all(HEX.match(str(x)) for x in sc):
                    errs.append(f"interface.side_colors: two colours ['#rrggbb', '#rrggbb'] (side 1, side 2), got {sc!r}")
                else:
                    o["side_colors"] = [str(x).lower() for x in sc]
            if k is not None:
                out["interface"] = o
    g = src.get("graphics") or {}
    if not isinstance(g, dict):
        errs.append(f"graphics: a dict expected, got {g!r}")
        g = {}
    out["graphics"] = {}
    for k, v in g.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,40}", str(k)) or not isinstance(v, (int, float, str, bool)) \
                or (isinstance(v, str) and len(v) > 40) or (isinstance(v, float) and v != v):
            errs.append(f"graphics.{k}: {v!r} is not a renderer setting (a name and a number, word or true / false)")
            continue
        out["graphics"][str(k)] = v
    ms = src.get("molecular_surface")
    out["molecular_surface"] = None
    if ms not in (None, {}, False):
        if not isinstance(ms, dict) or set(ms) - {"kind", "probe", "per_chain", "spacing"}:
            errs.append(f"molecular_surface: {{'kind': gaussian | ses, 'probe': A, 'per_chain': bool, 'spacing': A}} "
                        f"expected, got {ms!r}")
        else:
            o = {"kind": "gaussian", "probe": 1.4, "per_chain": False}
            if ms.get("kind") is not None:
                o["kind"] = _choice(ms["kind"], SURFACE_KINDS, "molecular_surface.kind", errs) or "gaussian"
            if ms.get("probe") is not None:
                x = _num(ms["probe"], "molecular_surface.probe", errs, 0.5, 3.0)
                if x is not None:
                    o["probe"] = x
            if ms.get("per_chain") is not None:
                if not isinstance(ms["per_chain"], bool):
                    errs.append(f"molecular_surface.per_chain: true or false, got {ms['per_chain']!r}")
                else:
                    o["per_chain"] = ms["per_chain"]
            if ms.get("spacing") not in (None, "auto"):    # (the grid's spacing, A; absent: chosen by the model's size)
                x = _num(ms["spacing"], "molecular_surface.spacing", errs, 0.3, 2.0)
                if x is not None:
                    o["spacing"] = x
            if o != {"kind": "gaussian", "probe": 1.4, "per_chain": False}:
                out["molecular_surface"] = o
    if "legend" in src:
        lg = src["legend"]
        if lg is True or lg is None:
            out["legend"] = "bottom-right"
        elif lg is False or (isinstance(lg, str) and lg.lower() in ("false", "off", "none")):
            out["legend"] = False
        else:
            out["legend"] = _choice(lg, LEGEND_PLACES, "legend", errs) or "bottom-right"
    cr = src.get("color_ramps")
    out["color_ramps"] = "current"
    if cr is not None:
        out["color_ramps"] = _choice(cr, COLOR_RAMPS, "color_ramps", errs) or "current"
    _lights_fog(src, out, errs)
    cc = src.get("chain_colors")
    out["chain_colors"] = None
    if cc is not None:
        out["chain_colors"] = _choice(cc, CHAIN_COLORS, "chain_colors", errs)
    from . import studio_colour                    # (studio-colours: the colour model's scene settings and themes)
    out["coloring"] = studio_colour.check_coloring(src.get("coloring"), errs)
    out["themes"] = studio_colour.check_themes(src.get("themes"), errs)
    ex = src.get("export") or {}
    out["export"] = {}
    if not isinstance(ex, dict):
        errs.append(f"export: a dict expected, got {ex!r}")
        ex = {}
    for k, x in ex.items():
        if k == "background":
            c = _choice(x, BACKGROUNDS, "export.background", errs)
            if c:
                out["export"]["background"] = c
        elif k in ("fit", "trace"):                  # (trace: path trace the export whatever the look)
            if not isinstance(x, bool):
                errs.append(f"export.{k}: true or false, got {x!r}")
            elif k == "fit" or x:
                out["export"][k] = x
        elif k in EXPORT_KEYS:
            y = _num(x, f"export.{k}", errs, *EXPORT_KEYS[k])
            if y is not None:
                out["export"][k] = int(round(y))
        else:
            errs.append(f"export: unknown key {k!r}{_suggest(k, list(EXPORT_KEYS) + ['fit', 'background', 'trace'])}")
    rm = src.get("render_mode")
    out["render_mode"] = None
    if rm is not None:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", str(rm)):
            errs.append(f"render_mode: {rm!r} is not a preset name")
        else:
            out["render_mode"] = PRESET_ALIASES.get(str(rm), str(rm))
    nobj = len(out["objects"])
    for key in ("reps", "labels", "nucleotides"):
        for e in out[key]:
            if e.get("object") is not None and e["object"] >= max(nobj, 1):
                errs.append(f"{key}: object {e['object']} is not in the scene ({nobj} objects)")
    if out["interface"] and (not nobj or out["interface"]["object"] >= nobj
                             or out["objects"][out["interface"]["object"]]["type"] != "model"):
        errs.append(f"interface: object {out['interface']['object']} is not a model of the scene")
    if (out["reps"] or out["labels"] or out["distances"] or out["interface"] or out["chain_colors"] or out["export"]
            or out["lights"] or out["depth_fog"] or out["focus_fog"] or out["clip"] or out["selections"]
            or out["roving"] or out["annotations"] or out["nucleotides"] or out["nucleotide_style"]) \
            and not out["objects"]:
        errs.append("reps, labels, distances, interface, chain_colors, export, lights, depth_fog, focus_fog, clip, "
                    "nucleotides, nucleotide_style, selections, roving and annotations belong to a Studio scene ('objects')")
    elif (out["coloring"] or out["themes"]) and not out["objects"]:
        errs.append("coloring and themes belong to a Studio scene ('objects')")
    elif out["cartoon_style"] and not out["objects"]:
        errs.append("cartoon_style belongs to a Studio scene ('objects')")
    if out["roving"] and out["objects"] and not any(o and o["type"] == "model" for o in out["objects"]):
        # (nothing to rove: a scene whose model was closed keeps no roving - dropped, not refused: a map opened into it
        # failed with 'roving: the scene has no model' until Studio was restarted)
        out["roving"] = None


def help_text() -> str:
    """Every key with its default and meaning (the MCP tool view_spec_help, `celeris render --help-spec`)."""
    lines = ["View spec keys (JSON object; every key optional; render.py / GET /view):"]
    for k, (d, h) in KEYS.items():
        lines.append(f"  {k} (default {json.dumps(d)}): {h}")
    lines.append("Aliases: " + ", ".join(f"{a} -> {b}" for a, b in ALIASES.items()))
    lines.append("Render options (not in the spec): width, height (output pixels), scale (device pixels per CSS pixel; "
                 "line widths and labels follow the CSS size); samples / rt_quality (path tracing, over the spec's raytrace)")
    return "\n".join(lines)
