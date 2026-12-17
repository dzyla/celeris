# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Job types as data. The registry (jobs.registry()) holds one JobSpec per particle job type; every front end works
from it, so a new job type is one entry plus its settings dataclass and its make / run functions:

    rerun, the dashboard's "New job" form, MCP job_types / new_job, the job list's key numbers, JOBS.md

Settings dataclasses document each field with a trailing comment (`name: type = default   # help`, continued on
the following comment-only lines); schema() reads those comments, so the help in the forms is the code's own.

Versions: a settings class may declare VERSION (ClassVar[int], default 1) and a classmethod migrate(params,
from_version) -> params (or migrate_job(job, params, from_version), when the upgrade needs the job's record). A job
stores settings_version with its parameters (params_of); settings_of upgrades an older job's parameters before
building the settings, then ignores unknown keys and gives missing ones their
defaults - adding a field needs no migration, renaming or changing a field's meaning does. A classmethod renamed(values)
-> values also lets coerce take the old names in new settings (CtfRefine's fit_beam_tilt / fit_even).
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import logging
import math
import re
import typing
from dataclasses import dataclass


INPUT_KINDS = ("job", "particles", "poses", "map", "mask", "helix", "tilts")   # helix: a chosen helical symmetry
# (helindexjob); tilts: a tilt series (TomoReconstruct: any job holding one)


@dataclass(frozen=True)
class Input:
    """One input of a job type (docs/job-inputs.md). kind says what the job takes from it:
        job        exactly the job types listed in `types`
        particles  particle images with their alignments: any job that holds particles or poses (an Extract,
                   Select, Polish ... or a Refine3D, HeteroRefine, Class3D ...); an alignment job resolves to its
                   particle images plus its poses (jobinputs.resolve_particles)
        poses      the job whose orientations and shifts are used (an override of a particles input's own poses)
        map        a job with a map; "job:class" names one class map of a job with classes
        mask       a MaskCreate job
        tilts      a tilt series: any job holding "tilts" (TomoImport, TomoMotionCtf, TomoAlign, TomoCtfRefine,
                   TomoPolish)
    For particles / map / mask inputs `types` adds job types to those that hold that kind (filled in by
    jobs.registry() from every JobSpec's `holds`), `exclude` takes some out; exact=True keeps `types` as given.
    require: kinds the input's job must also hold (CtfRefine / Polish: poses and a map). many: a list of
    references (several maps). setting: the value is the settings field of this name (a list for many), not a
    make() argument - e.g. HeteroRefine's references, kept where older jobs stored them. classes: "job:class"
    references are accepted (None: when the settings have a field that takes them - classes / cls /
    reference_class); special: other values accepted in the list (e.g. "decoy")."""
    name: str                       # parameter name in the job's params and make()'s position
    types: tuple = ()               # job types accepted (kind inputs: added to the jobs holding that kind)
    optional: bool = False
    doc: str = ""
    kind: str = "job"               # job / particles / poses / map / mask / helix / tilts
    many: bool = False              # a list of references
    setting: bool = False           # stored as the settings field of the same name, not a make() argument
    exclude: tuple = ()             # job types not accepted (kind inputs)
    require: tuple = ()             # kinds the job must also hold
    exact: bool = False             # types as given, not widened by kind
    classes: bool | None = None     # "job:class" accepted (None: decided from the settings fields)
    special: tuple = ()             # other accepted values (many inputs: e.g. "decoy")
    also: tuple = ()                # job types taken though they do not hold `require`, when jobinputs.refinement_behind
                                    # finds a refinement behind them (CtfRefine: earlier particle corrections)
    min_count: int | None = None    # connections required (default: 0 for optional inputs, otherwise 1)
    max_count: int | None = None    # default: unlimited for many/joinable inputs, otherwise exactly one
    allow_repeats: bool = False     # repeated references have meaning (e.g. one starting map for several classes)
    files: bool = False             # a many map input: .mrc / .map paths accepted beside jobs (PlaceMolecules maps)
    no_default: bool = False        # an optional input the form leaves empty (it would preselect the newest job:
                                    # PlaceMolecules' micrographs / tomograms narrow or change what it shows)
    why: str = ""                   # an exact input: why its types are what they are (in the refusal of another job:
                                    # jobinputs.input_refusal)
    any_particles: bool = False     # a job input that also takes every job holding particle images or poses, as a
                                    # particles input does (jobinputs.fill adds their types; input_refusal checks them
                                    # as a particles input), but stored as the job chosen, not resolved to its images
                                    # and poses jobs: InitialModel's class2d reads that job's own particles (a
                                    # refinement of one class holds that class only) and its 2D classes when it has any


@dataclass(frozen=True)
class JobSpec:
    type: str
    title: str                      # one line: what the job does
    settings: type                  # dataclass of its parameters
    inputs: tuple                   # Input, in the order make() takes them
    make: typing.Callable           # make(project, *inputs, settings, label) -> Job
    run: typing.Callable            # run(project, job, log=) -> summary
    key: typing.Callable = None     # summary -> the job's key numbers (one short line)
    figures: tuple = ()             # its main figures, most telling first (reports show these)
    holds: tuple | None = None      # what its result holds for other jobs' inputs: "images" (particle images),
                                    # "poses", "map", "classes", "mask", "picks", "micrographs", ... (None: the
                                    # defaults of jobinputs.HOLDS); a new job type declares it here
    particles_from: str = "particles"   # the parameter naming the job its particles come from (an alignment job's
                                    # images are found by following it)


def make_inputs(spec: JobSpec) -> tuple:
    """The inputs that are make()'s positional arguments (not those stored as settings)."""
    return tuple(i for i in spec.inputs if not i.setting)


def input_refs(spec: JobSpec, params: dict) -> list:
    """make()'s input arguments of a made job (rerun, a form filled from it) from its params: each input's stored
    reference, except an InitialModel made from a Select, whose class2d is the Select's Class2D and select the Select
    (its input, so the new job takes the Select's classes and particles again), a TomoExtract made from a Select of
    tilt-stack particles (picks = the picks behind it, select = the Select: the Select again), and a TomoPick /
    TomoHandPick made on a Denoise / TomoDewedge job, whose tomograms is that job's TomoReconstruct (tomograms_input:
    the job chosen), and a ClassAverages, whose class2d is stored as select / classes_job (2D) or poses_from (3D
    views; its class is in the settings' classes)."""
    out = [params.get(i.name) for i in make_inputs(spec)]
    if spec.type == "CtfRefine" and params.get("input_job"):      # made from a particle job, not the refinement behind it
        out = [params["input_job"] if i.name == "refine" else v for i, v in zip(make_inputs(spec), out)]
    if spec.type == "InitialModel" and params.get("select"):
        out = [params["select"] if i.name == "class2d" else v for i, v in zip(make_inputs(spec), out)]
    if spec.type == "TomoExtract" and params.get("select"):     # made from a Select (or Class2D) of tilt-stack
        out = [params["select"] if i.name == "picks" else v     # particles: picks = the picks behind it, select = it
               for i, v in zip(make_inputs(spec), out)]
    if spec.type == "ClassAverages" and params.get("class2d") in (None, "", 0):
        ref = params.get("select") or params.get("classes_job") or params.get("poses_from")
        out = [ref if i.name == "class2d" else v for i, v in zip(make_inputs(spec), out)]
    from .pickjobs import PICK_JOB_TYPES
    if spec.type in PICK_JOB_TYPES and params.get("tomograms_input"):       # made on a Denoise /
        out = [params["tomograms_input"] if i.name == "tomograms" else v      # TomoDewedge job (tomograms = its
               for i, v in zip(make_inputs(spec), out)]                         # TomoReconstruct): that job again
    return out


def input_classes(spec: JobSpec, inp: Input) -> bool:
    """Whether an input takes "job:class" references: as declared, else when the settings have a field for them."""
    if inp.classes is not None:
        return bool(inp.classes)
    names = {f.name for f in dataclasses.fields(spec.settings)}
    if inp.kind == "particles":
        return "classes" in names or "cls" in names
    if inp.kind == "poses":
        return "classes" in names
    if inp.kind == "map":                     # (TemplateMatch's template: its own field template_class)
        if inp.many or f"{inp.name}_class" in names:
            return True
        if inp.name == "reference":           # its own field (VolumeTools' cls is its map's class, not the reference's)
            return "reference_class" in names
        main = next((i for i in spec.inputs if i.kind == "map" and not i.many), None)
        return "cls" in names and main is not None and main.name == inp.name
    return False


def describe_input(spec: JobSpec, i: Input) -> dict:
    from .jobinputs import joinable                 # several particle jobs joined into one (the chooser's tick boxes)
    return dict(name=i.name, types=list(i.types), optional=i.optional, doc=i.doc, kind=i.kind, many=i.many,
                setting=i.setting, classes=input_classes(spec, i), special=list(i.special),
                require=list(i.require), join=joinable(spec, i), **input_limits(spec, i),
                auto_from_particles=i.kind == "poses" and any(p.kind == "particles" for p in spec.inputs),
                no_default=i.no_default, any_particles=bool(getattr(i, "any_particles", False)))


def input_limits(spec: JobSpec, i: Input) -> dict:
    """Connection limits shared by the dashboard and job creation; None means no fixed maximum."""
    from .jobinputs import joinable
    return dict(min_count=i.min_count if i.min_count is not None else (0 if i.optional else 1),
                max_count=i.max_count if i.max_count is not None else (None if i.many or joinable(spec, i) else 1),
                allow_repeats=i.allow_repeats)


def version_of(cls) -> int:
    return int(getattr(cls, "VERSION", 1))


def params_of(s) -> dict:
    """A settings object as the parameters a job stores (with its settings version)."""
    return dict(dataclasses.asdict(s), settings_version=version_of(type(s)))


# setting values that were removed: {setting: {old value: (the value an older job runs with, the note)}} - a job that
# stored one reads the replacement (settings_of) and says so in its summary (retired_note); a new job is refused
RETIRED_VALUES = {
    "regulariser": {"sampling": ("fixed", "regulariser \"sampling\" (a Wiener term measured from both halves' voxels) "
                                          "was removed: this job's half maps are solved with the fixed regulariser")},
}


def _retired_values(params: dict) -> dict:
    """{setting: removed value} a job's parameters hold - stored as such, or carried by a rerun (retired_from)."""
    out = {k: str(v).strip().lower() for k, v in (params.get("retired_from") or {}).items()}
    for k, vals in RETIRED_VALUES.items():
        v = str(params.get(k, "")).strip().lower()
        if k in params and v in vals:
            out[k] = v
    return out


def retired_note(job) -> str | None:
    """The summary note of a job that stored a removed setting value (RETIRED_VALUES) - or a rerun of one, which
    carries it (retired_carry) - else None."""
    params = getattr(job, "params", None) or {}
    notes = [RETIRED_VALUES[k][v][1] for k, v in _retired_values(params).items()
             if v in RETIRED_VALUES.get(k, {})]
    return "; ".join(notes) or None


def retired_carry(params: dict) -> dict:
    """The parameters a rerun of a job adds so it says, as the job did, that it runs a removed value's replacement
    (update_params keyword arguments; empty when nothing was removed)."""
    r = _retired_values(params or {})
    return {"retired_from": r} if r else {}


def settings_of(job, cls):
    """A job's settings from its stored parameters: upgraded if they are from an older settings version, unknown
    keys ignored, missing ones at their defaults, lists back to the tuples the dataclass declares."""
    params = dict(job.params)
    v = int(params.get("settings_version", 1))
    if v < version_of(cls) and hasattr(cls, "migrate_job"):     # (an upgrade that reads the job's record, its runs)
        params = cls.migrate_job(job, params, v)
    elif v < version_of(cls) and hasattr(cls, "migrate"):
        params = cls.migrate(params, v)
    for k, vals in RETIRED_VALUES.items():          # (a removed value: what the job runs with now)
        old = str(params.get(k, "")).strip().lower()
        if k in params and old in vals:
            params[k] = vals[old][0]
    out = {}
    for f in dataclasses.fields(cls):
        k = f.name
        if k in params:
            val = params[k]
            out[k] = tuple(val) if isinstance(val, list) and isinstance(f.default, tuple) else val
    return cls(**out)


def settings_as_stored(job, cls):
    """settings_of, except a setting the class lists in STORED_ONLY ({name: word}) that the job does not store: that
    word, not today's default (a job made before the setting existed ran something its default no longer means -
    Modes3D method). What a rerun, an edit, the forms and the citations read; a job's own run reads settings_of."""
    s = settings_of(job, cls)
    miss = {k: w for k, w in (getattr(cls, "STORED_ONLY", None) or {}).items() if k not in (job.params or {})}
    return dataclasses.replace(s, **miss) if miss else s


_FIELD = re.compile(r"^\s+(\w+)\s*:\s*([^=#]+?)\s*(?:=\s*(.*?))?\s*(?:#\s?(.*))?$")
_MORE = re.compile(r"^\s+#\s?(.*)$")


_HELP: dict = {}
_FALLBACK_SAID: set = set()      # classes whose help was read by the indentation rule (said once: _read_own_help)


def _help(cls) -> dict:
    """Field -> its trailing comment (with the comment-only lines that follow it). Kept per class: reading and parsing
    the source took ~0.5 s of every /api/project/jobtypes call (each page load asks for it)."""
    if cls not in _HELP:
        _HELP[cls] = _read_help(cls)
    return dict(_HELP[cls])


def _read_help(cls) -> dict:
    """The comments of the class's own fields and of those it inherits from dataclass bases (a subclass's comment
    wins): AmyloidInitialModelSettings(AmyloidSettings) keeps most of its fields on the base."""
    out = {}
    for base in reversed(cls.__mro__[1:]):
        if dataclasses.is_dataclass(base) and base is not object:
            out.update(_read_own_help(base))
    out.update(_read_own_help(cls))
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in out.items() if k in names}


def _field_lines(src: list) -> set | None:
    """Indices into `src` (the class's source lines) of the lines where the class body declares an annotated name.
    Read by `ast`, so neither a docstring line that starts like a declaration ("anneal_policy: without annealing ...",
    a method's or the class's own docstring) nor a docstring line indented less than the body changes which lines
    are fields (an earlier reader guessed the body's indentation from field-looking lines: tests/test_registry.py)."""
    # a class defined inside a function or class is indented: parsed as the body of an "if" (dedenting would fail
    # when its docstring has a line at column 0)
    head = 1 if src and src[0][:1].isspace() else 0
    # None: not parsed - str.splitlines() also splits at a form feed or another line separator inside a string
    # literal, and the lines joined again are not the class's source; _read_own_help then keeps the indentation rule
    try:
        tree = ast.parse("if 1:\n" * head + "\n".join(src))
    except (SyntaxError, ValueError):
        return None
    node = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)), None)
    if node is None:
        return None
    return {n.lineno - 1 - head for n in node.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}


def _settings_source(cls) -> list:
    """Locate a unique top-level settings class without parsing its entire job module."""
    if cls.__qualname__ == cls.__name__ and (module := inspect.getmodule(cls)) is not None:
        # Require the live module binding. Dynamic, nested or repeated definitions
        # go through inspect's full class lookup. Decorators contain no fields.
        if vars(module).get(cls.__name__) is cls:
            source = inspect.getsource(module)
            pattern = rf"^class[ \t]+{re.escape(cls.__name__)}\b"
            matches = list(re.finditer(pattern, source, re.MULTILINE))
            if len(matches) == 1:
                lines = source[matches[0].start():].splitlines(keepends=True)
                return "".join(inspect.getblock(lines)).splitlines()
    return inspect.getsource(cls).splitlines()


def _read_own_help(cls) -> dict:
    try:
        src = _settings_source(cls)
    except (OSError, TypeError):
        return {}
    out, last = {}, None
    names = {f.name for f in dataclasses.fields(cls)}
    fields = _field_lines(src)
    if fields is None:                               # (the earlier rule: the body's indentation = the smallest one of
        ind = {i: len(x) - len(x.lstrip()) for i, x in enumerate(src[1:], 1)      # the field-like lines)
               if (m := _FIELD.match(x)) and m.group(1) in names}
        body = min(ind.values(), default=None)
        fields = {i for i, n in ind.items() if n == body}
        key = f"{cls.__module__}.{cls.__qualname__}"
        if key not in _FALLBACK_SAID:
            _FALLBACK_SAID.add(key)
            logging.getLogger(__name__).warning(
                "settings help of %s: its source does not parse line by line (a form feed or line separator in a "
                "literal?); fields read by their indentation", key)
    for i, line in enumerate(src):
        m = _FIELD.match(line)
        if m and i in fields and m.group(1) in names:
            last = m.group(1)
            out[last] = (m.group(4) or "").strip()
            continue
        m2 = _MORE.match(line)
        if m2 and last is not None:
            out[last] = (out[last] + " " + m2.group(1).strip()).strip()
        else:
            last = None
    return out


def _kind(f, default) -> str:
    t = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", str(f.type))
    t = re.sub(r"\s*\|\s*None$|^Optional\[(.*)\]$", r"\1", t.strip())    # float | None: a float that may be empty
    if isinstance(default, bool) or t == "bool":
        return "bool"
    if isinstance(default, int) or t == "int":
        return "int"
    if isinstance(default, float) or t == "float":
        return "float"
    if isinstance(default, (tuple, list)) or t.startswith(("tuple", "list")):
        return "list"
    return "str"


TEXT_LIST_RE = re.compile(r"^(tuple|list)\[\s*str\s*(,\s*\.\.\.\s*)?\]$")


def text_list(f) -> bool:
    """A list setting of names (tilt series, micrographs, tags, file patterns): declared tuple[str, ...] (or list[str]).
    Its items stay text as given - "00258" is a series name, not the number 258 (coerce made it 258 and
    exclude_series then matched no series: every one was processed)."""
    t = f.type if isinstance(f.type, str) else str(f.type).replace("typing.", "")
    return bool(TEXT_LIST_RE.match(t.strip()))


def schema(cls) -> list[dict]:
    """The settings dataclass as form fields: name, kind (int / float / bool / str / list), default, help."""
    hp = _help(cls)
    un = dict(getattr(cls, "UNSUPPORTED", None) or {})
    out = []
    for f in dataclasses.fields(cls):
        name = f.name
        if f.default is not dataclasses.MISSING:
            d = f.default
        elif f.default_factory is not dataclasses.MISSING:
            d = f.default_factory()
        else:
            d = None
        out.append(dict(name=name, kind=_kind(f, d), default=list(d) if isinstance(d, tuple) else d,
                        help=hp.get(name, "")))
        if text_list(f):            # a list of names: a form keeps "00258" as written (workflows.js readField)
            out[-1]["items"] = "str"
        if name in un:              # a shared setting this job type cannot run with (refinecore.py): forms leave it out
            out[-1]["unsupported"] = un[name]
    return out


TRUE_WORDS = ("1", "true", "yes", "on", "y", "t")
FALSE_WORDS = ("0", "false", "no", "off", "n", "f", "none")
# settings that are physical sizes, counts or fractions, by name across every job type: the lowest value (0 stays
# allowed - many defaults use it for "automatic" - except for POSITIVE names and required fields). A value outside them only failed when the job ran (kV 0: division by
# zero in the CTF; pixel size -1: an argmax over an empty axis; n_classes 0 / -3, diameter -50) or ran wrongly.
LOWEST = dict(apix=0.0, kv=0.0, cs_mm=0.0, dose_total=0.0, bin=0.0, n_classes=1, diameter_a=0.0, particle_a=0.0,
              max_res_a=0.0, sgd_shift_a=0.0, box_px=0, raw_box=0, amp_contrast=0.0, defocus_min_a=0.0,
              defocus_max_a=0.0,
              # counts and sizes of the refinements: no run has a meaning for a negative one (n_iter -5 ran no
              # iteration, soft_max -1 as 1, wiener -1 as off - each silently)
              n_iter=0, n_local=0, soft_max=0, wiener=0.0, local_reg_window=0.0, global_res_a=0.0)
# the highest values, and why a larger one is a unit mistake: the CTF of a voltage in V (300000), a Cs in um (2700) or
# an amplitude contrast in percent (7) has no relation to the data - amplitude contrast 1 or more failed in every CTF
# (atan(q0 / sqrt(1 - q0^2))), kV and Cs ran with every Thon ring in the wrong place
HIGHEST = dict(amp_contrast=1.0, kv=3000.0, cs_mm=20.0)
HIGHEST_OPEN = ("amp_contrast",)                     # below, not at, the highest value
UNITS = dict(kv="kV (300, not 300000)", cs_mm="mm (2.7, not 2700 um)", amp_contrast="a fraction (0.07, not 7 %)")
POSITIVE = ("kv", "n_classes", "defocus_min_a", "defocus_max_a")       # never 0 (a defocus search from 0: log(0))
SYM_FIELDS = ("sym", "symmetry", "helical_sym", "sym_expand", "relax_from", "local_sym", "relax_to", "relax_sym")
SYM_RE = re.compile(r"(C[1-9]\d*|D[1-9]\d*|T|O|I[1-4]?)")



def _step_min(v):
    from .refinecore import parse_step_min
    return parse_step_min(v)


# text settings that hold "auto" or a number: the parser (refused with the setting's name, a number kept as a float)
AUTO_OR_NUMBER = dict(min_step_deg=_step_min)


def symmetry_value(name: str, v: str, default) -> str:
    """A point group as the 3D code reads it (abinitio.symmetry_ops: Cn, Dn, T, O, I, I1 - I4), upper case without
    spaces ("c 2" -> "C2"); empty = the field's default (C1 where that is the default: "" raised an IndexError in
    symmetry_ops after the particles had loaded). "auto" / "" only where they are the default."""
    t = re.sub(r"\s+", "", str(v)).upper()
    if not t:
        return default if isinstance(default, str) else "C1"
    if isinstance(default, str) and t == default.upper() and not SYM_RE.fullmatch(t):
        return default                                   # the field's own word ("auto")
    if not SYM_RE.fullmatch(t):
        raise ValueError(f"{name}: {v!r} is not a point group - write Cn, Dn (n = 1, 2, ...), T, O or I "
                         "(C1 = no symmetry)")
    return t


POINT_GROUP_STATED = ("the point group about the helical axis is not searched: state it in point_group "
                      "(C1 = none, C2, C3, ...; Dn for a 2-fold across the axis)")


def stated_point_group(v, name: str = "point_group") -> str:
    """The user's point group about the helical axis as written in a settings field (Cn or Dn, upper case; empty: C1).
    A word that asks for a search of the group ("search", "auto") is refused: symmetry is stated, never detected."""
    pg = re.sub(r"\s+", "", str(v if v is not None else "")).upper()
    if not pg:
        return "C1"
    if pg in ("SEARCH", "AUTO"):
        raise ValueError(f"{name}: {POINT_GROUP_STATED}")
    m = re.fullmatch(r"([CD])(\d+)", pg)
    if not m or int(m.group(2)) < 1:
        raise ValueError(f"{name}: {v!r} is not a point group about a helical axis - write Cn or Dn (C1 = none)")
    return f"{m.group(1)}{int(m.group(2))}"


def _number(name: str, v, kind: str, default):
    """A form / API value as int or float, with the setting's name in the error; NaN refused, infinity only where it
    is the default, a fraction refused for a whole number ("3.7 classes"), a switch's value (true / false from JSON
    or Python) refused: float(True) is 1.0, so n_iter true made a refinement of one iteration."""
    if isinstance(v, bool) or type(v).__name__ in ("bool_", "bool"):      # (numpy's too)
        raise ValueError(f"{name}: {bool(v)!r} is not a number")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: {v!r} is not a number") from None
    if math.isnan(x) or (math.isinf(x) and not (isinstance(default, float) and math.isinf(default))):
        raise ValueError(f"{name}: {v!r} is not a finite number")
    if kind == "int":
        if not math.isinf(x) and x != int(x):
            raise ValueError(f"{name}: {v!r} must be a whole number")
        return int(x)
    return x


def gpus_value(v) -> None:
    """Refuse a gpus value the queue cannot place (it failed the job when its turn came): GPU numbers ("0,2"), auto,
    all, any:n, or cpu / none for a job that can run without a GPU."""
    from .gpu import named
    t = str(v or "").replace(" ", "").lower()
    if t in ("cpu", "none"):
        return
    try:
        g = named(t)
    except ValueError:
        g = [-1]
    if g is not None and (not g or min(g) < 0):
        raise ValueError(f"gpus: {v!r} - GPU numbers as nvidia-smi lists them (0 or 0,2), auto, all or any:2")


def _in_range(name: str, x, default, required: bool):
    lo, hi = LOWEST.get(name), HIGHEST.get(name)
    if lo is not None and x < lo:
        raise ValueError(f"{name}: {x:g} - it cannot be negative" if lo == 0 else
                         f"{name}: {x:g} - it must be at least {lo:g}")
    if x == 0 and (name in POSITIVE or (name in LOWEST and required)):      # (a required one has no "0 = automatic")
        raise ValueError(f"{name}: 0 is not possible here - give the real value")
    if hi is not None and (x > hi or (x == hi and name in HIGHEST_OPEN)):
        unit = f" (in {UNITS[name]})" if name in UNITS else ""
        raise ValueError(f"{name}: {x:g} - it must be {'below' if name in HIGHEST_OPEN else 'at most'} {hi:g}{unit}")


def refuse(why: str) -> None:
    """A settings refusal (ValueError): a combination or value the run would ignore or fail on late."""
    raise ValueError(why)


_CHOICES: dict = {}
_BOUNDS: dict = {}


def _gate_value(fields: dict, dflt: dict, values, setting: str) -> str:
    """The value a WHEN gate reads: the controlling setting's, its default when empty ("" = auto, as the readers read
    it: Refine3D mask "" is the automatic mask)."""
    v = values.get(setting) if isinstance(values, dict) else getattr(values, setting, None)
    if v is None or (isinstance(v, str) and not v.strip()):
        v = dflt.get(setting, "")
    return str(v).strip().lower()


def when_reset(job_type: str, cls, values: dict, keep=()) -> dict:
    """Settings copied from another job (a Live stage's template, a job remade on new inputs): those uimeta.WHEN gates
    off back at their defaults - they did nothing in that job, so the copy runs the same and is not refused - and the
    settings the type does not support. Never a setting naming a job (its input comparisons need it) nor one in keep
    (values given now: judged, not reset)."""
    from . import uimeta
    from .jobinputs import reference_keys
    fields = uimeta.TYPES.get(job_type, {}).get("fields") or {}
    refs = reference_keys(job_type)                  # (a setting naming a job: an input, never reset)
    dflt = {f.name: f.default for f in dataclasses.fields(cls)}
    out = dict(values)
    for k in dict(getattr(cls, "UNSUPPORTED", None) or {}):    # (never had an effect there: the default, not refused)
        if k in out and k in dflt:
            out[k] = list(dflt[k]) if isinstance(dflt[k], tuple) else dflt[k]
    for k, e in fields.items():
        w = e.get("when")
        if not w or k not in out or k in keep or k in refs or k not in dflt:
            continue
        if _gate_value(fields, dflt, out, w["setting"]) not in [str(x).lower() for x in w["values"]]:
            out[k] = list(dflt[k]) if isinstance(dflt[k], tuple) else dflt[k]
    return out


def when_refusal(job_type: str, s) -> str | None:
    """A setting given a non-default value where it does nothing: uimeta.WHEN says it acts only when another setting has
    one of some values (TomoPick's learned-only settings, LocalRefine mask_tighten with a dynamic mask). The refusal,
    or None. Checked when a job is made (jobs.new_job, tomojobs.new_job) and its settings changed (scheduler: after
    when_reset of the values not given)."""
    from . import uimeta
    from .jobinputs import reference_keys
    fields = uimeta.TYPES.get(job_type, {}).get("fields") or {}
    refs = reference_keys(job_type)
    dflt = {f.name: f.default for f in dataclasses.fields(type(s))} if dataclasses.is_dataclass(s) else {}
    no_job = lambda x: x in (None, "", 0, "0", "none") or (isinstance(x, (list, tuple)) and not x)
    for k, e in fields.items():
        w = e.get("when")
        if not w or not hasattr(s, k):               # (a setting naming a job too: never reset, but refused here)
            continue
        a, d = getattr(s, k), dflt.get(k, getattr(s, k))
        if (list(a) == list(d)) if isinstance(a, (list, tuple)) and isinstance(d, (list, tuple)) else a == d:
            continue                                 # ([] from a form, () the default)
        if k in refs and no_job(a) and no_job(d):
            continue                                 # (no job, however written)
        v = _gate_value(fields, dflt, s, w["setting"])
        if v not in [str(x).lower() for x in w["values"]]:
            fix = f"clear it (it names job {a})" if k in refs else f"leave it at its default ({dflt.get(k)!r})"
            return (f"{k}: only with {w['setting']} {' / '.join(map(str, w['values']))} (with {w['setting']} {v} it does "
                    f"nothing) - {fix}")
    return None


def bounds_of(cls) -> dict:
    """{field: (lo, hi, lo_open, hi_open)} of the number settings of settings class cls whose form gives a range
    (uimeta `bounds`, e.g. a share in [0, 1), the spectra's padding 0 / 1 / 2), when every job type the class serves
    gives one (the narrowest). Values outside are refused by coerce, not only those below the lowest minimums:
    else a quantile of 1.5 or a padding of 7 fails (or runs wrongly) inside the run."""
    if cls in _BOUNDS:
        return _BOUNDS[cls]
    from . import uimeta
    from .jobs import registry
    from .moviejobs import movie_registry
    names = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
    out, open_ = {}, set()
    for t, sp in {**movie_registry(), **registry()}.items():
        if sp.settings is not cls:
            continue
        fields = uimeta.TYPES.get(t, {}).get("fields") or {}
        for k in names:
            b = (fields.get(k) or {}).get("bounds")
            if not b:
                open_.add(k)
                continue
            lo, hi, lo_o, hi_o = (list(b) + [False, False])[:4]
            if k in out:                              # (several types: the narrowest)
                plo, phi, plo_o, phi_o = out[k]
                lo, lo_o = (lo, lo_o) if plo is None or (lo is not None and lo > plo) else (plo, plo_o)
                hi, hi_o = (hi, hi_o) if phi is None or (hi is not None and hi < phi) else (phi, phi_o)
            out[k] = (lo, hi, bool(lo_o), bool(hi_o))
    out = {k: v for k, v in out.items() if k not in open_}
    _BOUNDS[cls] = out
    return out


def _bounded(cls, name: str, x, default):
    b = bounds_of(cls).get(name)
    if b is None or x == default:
        return
    lo, hi, lo_o, hi_o = b
    bad = (lo is not None and (x < lo or (lo_o and x == lo))) or (hi is not None and (x > hi or (hi_o and x == hi)))
    if bad:
        if hi is None:
            rng = f"{'more than' if lo_o else 'at least'} {lo:g}"
        elif lo is None:
            rng = f"{'less than' if hi_o else 'at most'} {hi:g}"
        else:
            rng = f"in {'(' if lo_o else '['}{lo:g}, {hi:g}{')' if hi_o else ']'}"
        raise ValueError(f"{name}: {x:g} - it must be {rng}")


def fixed_choices(cls) -> dict:
    """{field: (allowed values, canonical spelling by lower-case word)} of the text settings of settings class cls whose
    form offers a fixed set (uimeta `choices`, not `free`), over every job type the class serves; `accepts` adds words
    the code still takes without offering them (a switch's old true / false). Empty for a class no type registers."""
    if cls in _CHOICES:
        return _CHOICES[cls]
    from . import uimeta
    from .jobs import registry
    from .moviejobs import movie_registry
    out, open_ = {}, set()
    names = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
    for t, sp in {**movie_registry(), **registry()}.items():
        if sp.settings is not cls:
            continue
        fields = uimeta.TYPES.get(t, {}).get("fields") or {}
        for k in names:
            e = fields.get(k) or {}
            if not e.get("choices") or e.get("free"):
                open_.add(k)                    # another type serving the class takes any word: not checked
                continue
            vals = [c[0] for c in e["choices"]] + list(e.get("accepts") or ())
            allowed, canon = out.get(k, (set(), {}))
            for v in vals:
                allowed.add(str(v))
                canon.setdefault(str(v).strip().lower(), v if isinstance(v, str) else None)
            for w, c in (e.get("means") or {}).items():     # a word stored as the choice it means (uimeta.MEANS)
                allowed.add(str(w))
                canon[str(w).strip().lower()] = c
            out[k] = (allowed, canon)
    out = {k: v for k, v in out.items() if k not in open_}
    _CHOICES[cls] = out
    return out


def _choice(cls, name: str, v: str, default):
    """A text setting with fixed choices: the value as offered (a word in another case or with spaces: its offered
    spelling), its default, or refused with the choices named. Without it each job would read an
    unknown word its own way (a typo runs another branch, or fails hours into the run)."""
    ch = fixed_choices(cls).get(name)
    if ch is None or v == default:
        return v
    w = v.strip().lower()
    if isinstance(ch[1].get(w), str):               # the offered spelling, or the choice the word means (uimeta.MEANS:
        return ch[1][w]                             # TomoMotionCtf flip_y "" / " " is no)
    if v in ch[0]:
        return v
    if not w and isinstance(default, str):          # empty: the field's own default (auto) - as the readers read it
        return default
    if isinstance(default, str) and w == default.strip().lower():
        return default
    offered = [x for x in sorted(ch[0]) if x != ""]
    raise ValueError(f"{name}: {v!r} is not one of the choices ({', '.join(offered)})")


def coerce(cls, values: dict) -> dict:
    """Form values (strings from a page, JSON from an agent) to the types of the settings fields; unknown names are
    an error (a typo must not be silently dropped), and so are values no job could run with: a word that is not
    yes / no for a switch, a number that is not one (NaN, "12abc"), a fraction for a whole number, a negative size or
    count (LOWEST), a symmetry that is not a point group (symmetry_value). The error names the setting."""
    sch = {f["name"]: f for f in schema(cls)}
    kinds = {k: f["kind"] for k, f in sch.items()}
    if hasattr(cls, "renamed"):         # a setting renamed or split in a newer version (CtfRefine fit_beam_tilt): its new
        values = cls.renamed(dict(values))      # names (scripts, RefineChain options, MCP calls written before)
    bad = [k for k in values if k not in kinds]
    if bad:
        raise ValueError(f"unknown settings for {cls.__name__}: {bad} (known: {sorted(kinds)})")
    required = {f.name for f in dataclasses.fields(cls)
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
    out = {}
    for k, v in values.items():
        kind = kinds[k]
        if v is None or (isinstance(v, str) and not v.strip() and kind != "str"):     # an empty form field
            if k in required:
                raise ValueError(f"{k} is required")
            if sch[k]["default"] is None:
                out[k] = None
            continue                                                                    # its default
        if kind == "bool":
            if isinstance(v, bool):
                out[k] = v
            else:
                w = str(v).strip().lower()
                if w not in TRUE_WORDS + FALSE_WORDS:
                    raise ValueError(f"{k}: {v!r} is not yes or no")
                out[k] = w in TRUE_WORDS
        elif kind in ("int", "float"):
            out[k] = _number(k, v, kind, sch[k]["default"])
            _in_range(k, out[k], sch[k]["default"], k in required)
            _bounded(cls, k, out[k], sch[k]["default"])
        elif kind == "list":
            if isinstance(v, str):
                v = [x.strip() for x in v.replace(";", ",").split(",") if x.strip()]
            elif isinstance(v, (bool, dict)):
                raise ValueError(f"{k}: {v!r} is not a list")
            elif not isinstance(v, (list, tuple)):      # one number from JSON (classes=3): a list of one, as "3"
                v = [v]                                 # (it was a TypeError without the setting's name)
            d = sch[k]["default"]
            floats = bool(d) and all(isinstance(x, float) for x in d)       # (a float list: MembraneSegment scales)
            if k in fixed_choices(cls):         # a list of fixed words (Extract export): each one checked, as a word
                out[k] = tuple(_choice(cls, k, str(x).strip(), None) for x in v)   # ("123" was made 123 and passed)
            elif sch[k].get("items") == "str":  # a list of names (exclude_series "00258"): text as written, never a number
                if any(isinstance(x, (bool, float, list, tuple, dict)) for x in v):
                    raise ValueError(f"{k}: {list(v)!r} - names are expected (text, e.g. TS_01 or 00258)")
                out[k] = tuple(str(x).strip() for x in v if str(x).strip())
            else:
                out[k] = tuple(_number(k, x, "float", 0.0) if floats and isinstance(x, str) else
                               int(x) if isinstance(x, str) and re.fullmatch(r"-?\d+", x) else x for x in v)
        elif k == "symmetry" and cls.__name__ == "StructorSettings":
            from .structor_sym import check_setting
            out[k] = check_setting(v)
        elif k == "symmetry" and cls.__name__ == "RefineModelSettings" and str(v).strip().lower() == "map":
            out[k] = "map"                          # (the map job's symmetry and screw: modelrefine.ncs_options)
        elif k == "point_group":                    # the helical symmetry jobs' group about the axis
            out[k] = stated_point_group(v, k)
        elif k in SYM_FIELDS:
            out[k] = symmetry_value(k, v, sch[k]["default"])
        elif k in AUTO_OR_NUMBER:                   # "auto" or a number (stored as a number)
            out[k] = AUTO_OR_NUMBER[k](v)
        else:
            if isinstance(v, (list, tuple, dict)):      # (it was stored as its repr: gpus "[0, 2]" failed when placed)
                if isinstance(v, dict) or any(isinstance(x, (list, tuple, dict)) for x in v):
                    raise ValueError(f"{k}: {v!r} - one text value is expected, not a list")
                v = ",".join(str(x) for x in v)         # numbers as a list (gpus [0, 2], a point [120, 120, 96]): the
                                                        # comma-separated text the other front ends store
            out[k] = _choice(cls, k, str(v), sch[k]["default"])
            if k == "gpus":
                gpus_value(out[k])
    for k in out:                       # a shared setting this job type does not run with: only its default passes
        why = sch[k].get("unsupported")
        d = sch[k]["default"]
        if why and out[k] != (tuple(d) if isinstance(d, list) else d):
            raise ValueError(f"{k}: {cls.__name__.removesuffix('Settings')} cannot use this setting ({why})")
    return out


def describe(spec: JobSpec) -> dict:
    """The job type for a form or an agent: inputs (with the job types they accept) and settings."""
    return dict(type=spec.type, title=spec.title, version=version_of(spec.settings),
                inputs=[describe_input(spec, i) for i in spec.inputs],
                settings=schema(spec.settings), figures=list(spec.figures), holds=list(spec.holds or ()))


# key numbers of the movie jobs (not in the registry: they run through pipeline.run)
def _n(v, d=0):
    if v is None or v == "":
        return ""
    try:
        return f"{float(v):,.{d}f}"
    except (TypeError, ValueError):
        return str(v)


def warn_mark(s: dict) -> str:
    """" · ⚠" when the summary holds a warning; notes (diagnostics.NOTE: a check that could not decide) do not count."""
    from .notes import is_note
    return " · ⚠" if any(not is_note(w) for w in s.get("warnings") or []) else ""


MOVIE_KEYS = {
    "Import": lambda s: f"{_n(s.get('movies'))} movies",
    "MotionCtf": lambda s: f"{_n(s.get('micrographs'))} mics",
    "Pick": lambda s: f"{_n(s.get('picks'))} picks",
    "ManualPick": lambda s: (f"{_n(s.get('picks'))} picks · {_n(s.get('reviewed'))} reviewed"
                             if s.get("picks") is not None else "picking by hand"),
    "Extract": lambda s: f"{_n(s.get('particles'))} ptcls · {s.get('box', '')} px",
    "Select": lambda s: f"{_n(s.get('particles'))} kept"
                        + (f" · {_n(s.get('rejected'))} rej" if s.get("rejected") is not None else ""),
}


def key_of(job_type: str, summary: dict, registry: dict | None = None) -> str:
    """The job's key numbers, as the job list and JOBS.md show them."""
    s = summary or {}
    if s.get("error"):
        return "failed: " + str(s["error"])[:80]
    if not s:                    # queued, nothing to show yet (not "of  mics", " ptcls ·  px")
        return ""
    if registry is None:
        from .jobs import registry as _r
        registry = _r()
    spec = registry.get(job_type)
    fn = spec.key if spec is not None and spec.key else MOVIE_KEYS.get(job_type)
    if fn is None:
        return ""
    try:
        return fn(s)
    except Exception:            # a summary from an older version: no key numbers rather than no job list
        return ""
