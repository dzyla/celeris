# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What each job holds (HOLDS, Cached, the registry's holds), the one input rule (input_refusal: chooser, make and Next)
and references (parse_ref, images_of, poses_of, the drawn particle sets, resolve_particles), with the small readers the
other parts share (class lists, a card's resolution / geometry, filaments, a selection's origin).
Moved from jobinputs.py; celeris.jobinputs re-exports every name.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import threading

import numpy as np

from .jobrules import HELIX_TYPES, TOMO_PARTICLE_JOBS
from .project import Job, Project, class_table, has_classes


# what each job type's result holds for other jobs' inputs (a JobSpec's holds= overrides this). "map": a 3D map that
# every input of kind map accepts (map_paths finds its files for any such type, voltools.job_maps reads them);
# "halves": its two unfiltered half maps too (what Sharpen / DensityModify need); "mask": a mask.mrc for mask inputs
HOLDS = {
    "Import": ("movies",), "MotionCtf": ("micrographs",), "Curate": ("micrographs",), "Starred": ("micrographs",),
    "Pick": ("picks",), "ManualPick": ("picks",), "DeepPick": ("picks",), "ReviewPicks": ("picks",), "MergePicks": ("picks",), "FilamentPick": ("picks",), "FilamentNet": ("picks",),
    "TemplateMatch": ("picks", "poses", "map"),   # picks with their 3D poses; map.mrc = the template
    "Extract": ("images",), "Polish": ("images",), "CtfRefine": ("images",), "Subtract": ("images", "poses"),
    "SubParticles": ("images", "poses", "map", "halves"),   # sub-particles at their poses + their reconstruction (holds())
    "Select": ("images",),              # + the poses of the classification it selects from (holds())
    "ParticleSets": ("images",),        # + the poses it kept (params poses: holds())
    "ImportParticles": ("poses",),      # 3D poses imported with the particles (if the file had them)
    "ImportMicrographs": (),            # its micrographs are the MotionCtf job it made (params micrographs_job)
    "ExportPicks": (),                  # files for RELION / cryoSPARC
    "ImportPicks": ("picks",),          # another program's particle locations on the project's micrographs
    "Class2D": ("classes2d",),
    "InitialModel": ("poses", "map", "halves"),   # + classes with several models
    "Refine3D": ("poses", "map", "halves", "helix"), "LocalRefine": ("poses", "map", "halves"),
    "HeteroRefine": ("poses", "map", "halves", "classes"), "Class3D": ("poses", "map", "halves", "classes"),
    "ModeMaps": ("poses", "map", "halves", "classes"),
    "StatePathway": ("poses", "map", "halves", "classes"),   # the states' cores (cls) and their reconstructions
    "SymExpand": ("poses",), "Modes3D": ("modes",),
    "Reconstruct": ("poses", "map", "halves"),   # the poses it used (with their half sets), its map and half maps
    "Sieve": ("poses", "map", "halves"),   # the kept particles' poses (half sets), the kept round's map and half maps
    "ParticleCurve": (),                # a measurement: nothing another job takes as an input
    "AttributeGains": (),               # a measurement of a chain of refinements: nothing another job takes as an input
    "BestMicrographs": ("micrographs",),   # the best n micrographs (data/jNNN_set.json; curate.accepted asks it)
    "MicrographSubset": ("micrographs",),  # a set made from sets, statistics, picks, a draw (data/jNNN_set.json)
    "RebalanceViews": (),               # its output is the Select job it makes
    "DownloadEMPIAR": (),               # files on disk: an Import takes their folder (a setting, not a job input)
    "ClassAverages": (),                # class averages: Pick's templates read them (pipeline._templates)
    "Sharpen": ("map", "halves"),       # its sharpened map; the half maps of the job it sharpened
    "DensityModify": ("map", "halves"),  # map.mrc (modified, sharpened), the modified half maps
    "VolumeTools": ("map", "halves", "poses"),   # half maps when its input had them, poses when move_poses wrote them (holds())
    "MultiBody": ("map", "halves"),     # the composite map and its halves
    "ImportMap": ("map", "halves", "mask", "model"),   # half maps / mask / model only when given (holds(); model: pdb_id)
    "HelicalSymmetry": ("map", "helix"),   # map: only when it searched a map (map.mrc); helix: once chosen, or with a
                                        # map search its best family (helsymjob.py)
    "HelicalSearch": ("map", "helix"),  # helix: a helical symmetry (its best family, or the one chosen on its page)
    "HelicalIndex": ("helix",),         # helix only once the user chose one on its page (helindexjob.chosen_of)
    "HelicalScan": ("helix",),          # the same: only once the user chose one of its candidates (helscanjob.py)
    "ModelMap": ("map",),               # a map computed from an atomic model
    "Projections": ("templates",),      # 2D projections of a map (Pick templates: pipeline.pick_templates)
    "SymmetryHint": (),                 # a suggestion only: nothing another job takes as an input (the user types the group)
    "SimulateParticles": (),            # its particles are the ImportParticles job it makes (summary import_job)
    "Interfaces": (),                   # a model's interfaces (tables, its own surface map for the page): no input of others
    "LigandRestraints": (),             # restraint dictionaries: RefineModel's `ligand_job` input names the job (exact type), Exemplar lists them
    "LigandReport": (),                 # evidence per bound ligand (tables, pocket boxes for the page): no input of others
    "PlaceMolecules": (),               # a scene of maps at their poses (meshes, exports for other programs): no input of others
    "UnexplainedDensity": (),           # blobs the model does not explain (difference maps, tables): no input of others
    "FitModel": ("model",),             # an atomic model placed in a map (fitted.cif)
    "ModelFromSequence": ("model",),    # a model built from sequences: predicted domains placed in a map (fitted.cif)
    "Structor": ("model",),             # a model built from the map alone, traced by networks (fitted.cif + its stages)
    "RefineModel": ("model",),          # an atomic model refined against a map (fitted.cif)
    "MaskCreate": ("mask",),
    "TomoImport": ("tilts",), "TomoMotionCtf": ("tilts",), "TomoAlign": ("tilts",), "TomoReconstruct": ("tomograms",),
}
# jobs that write the mask they refined / sharpened with (mask.mrc, Sharpen's sharpen_mask.mrc): their masks are
# reusable by every mask input and setting, held when the file is there (a finished job) - MaskCreate is not the only
# source of a mask
MASK_WRITERS = ("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel", "Reconstruct", "Sieve", "MultiBody",
                "Sharpen", "DensityModify", "TomoRefine3D", "TomoReconstructParticle", "SubParticles", "TomoClass3D",
                "SubtomoRefine")
MASK_FILES = ("mask.mrc", "sharpen_mask.mrc")
OPTIONAL_HOLDS = {"VolumeTools": ("halves", "poses"), "ImportMap": ("halves", "mask", "model"),
                  **{t: ("mask",) for t in MASK_WRITERS},
                  "SubParticles": ("map", "halves", "mask"),
                  "HelicalIndex": ("helix",), "HelicalSearch": ("helix",), "HelicalScan": ("helix",),
                  "HelicalSymmetry": ("map", "helix"),
                  "Refine3D": ("mask", "helix"), "DownloadCZPortal": ("picks",)}
# (held by some jobs of the type only. SubParticles: with reconstruct, its localized reconstruction; HelicalIndex /
# HelicalSearch / HelicalScan: helix once finished and, for HelicalIndex / HelicalScan, a symmetry chosen on its page;
# Refine3D: helix once a helical refinement that refined its rise and twist has finished - helindexjob.refined_of;
# DownloadCZPortal: picks when it wrote a picks table - none with annotations none, without a tomogram, or for runs
# without point annotations)
KIND_ONLY = {"mask": ("mask",), "helix": ("helix",)}     # inputs of this kind take only the jobs that hold it themselves (not every job
# of a type that may: an ImportMap given no mask)
# jobs whose particles / poses are decided when they run (their poses job, their Select): a job made on one before it
# has finished was made without its poses - a Refine3D queued on it searched from scratch with new half sets - so it is
# refused until then (refuse and wait, rather than guess)
AFTER_RUN = ("ParticleSets", "RebalanceViews", "Sieve")
PARTICLES_FROM = {"InitialModel": "class2d", "ModeMaps": "modes3d", "Class2D": "particles"}
KIND_HOLDS = {"particles": ("images", "poses"), "poses": ("poses",), "map": ("map",), "mask": ("mask",),
              "helix": ("helix",), "tilts": ("tilts",)}
NAME_KINDS = {"particles": "particles", "poses": "poses", "map": "map", "reference": "map", "mask": "mask"}


# job types an input leaves out although they hold what its kind takes, and why: the chooser does not list them
# (JobSpec Input exclude), and a reference to one is refused with this reason (input_refusal), not a list of types
_EXPANDED_SHARED = ("its rows are symmetry copies that share each particle's image (rows (uid, copy))")
REFUSED = {
    ("Modes3D", "TemplateMatch"): "TemplateMatch poses carry a defocus per pick that only Reconstruct / Refine3D "
                                  "apply: reconstruct or refine its picks first and take that job's poses",
    ("HeteroRefine", "SymExpand"): f"{_EXPANDED_SHARED}, and HeteroRefine sorts whole particles among its maps: "
                                   f"classify the copies with Class3D (or refine a region of them with LocalRefine)",
    ("Class2D", "SymExpand"): "2D classification uses no 3D poses, so a symmetry expansion adds nothing: take its "
                              "particles job",
    ("ParticleSets", "SymExpand"): f"{_EXPANDED_SHARED}; a join or split is per particle: take the refinement it "
                                   f"expanded, and expand the result again",
    ("SubParticles", "SymExpand"): "SubParticles expands the poses itself (each copy of the part cut from its "
                                   "particle): take the refinement the SymExpand job expanded",
}


_TM_REFINE = ("TemplateMatch's map is the template, not half maps reconstructed from these particles: extract its "
              "picks, reconstruct them at its poses (Reconstruct) and give that job")
_SUB_REFINE = ("SubParticles cuts new boxes at a refinement's poses: refine the sub-particles (Refine3D / LocalRefine) "
               "and give that refinement, or give the refinement of the whole particles it cut from")
_STATE_REFINE = ("StatePathway's states are a split of a latent job's particles: give the refinement behind it, or "
                 "refine one state's particles (a Select of it) and give that refinement")
_VT_REFINE = ("a VolumeTools job moved poses with its map, it made no half maps from these particles: reconstruct "
              "them at its poses (Reconstruct, with it as the poses) and give that job")
for _t in ("CtfRefine", "Polish", "Sieve"):
    REFUSED.update({(_t, "TemplateMatch"): _TM_REFINE, (_t, "SubParticles"): _SUB_REFINE,
                    (_t, "StatePathway"): _STATE_REFINE, (_t, "VolumeTools"): _VT_REFINE})
_LATENT_REFINE = ("its classes are reconstructions at the consensus poses of a split along modes of variation: give "
                  "the consensus refinement (its poses and half maps), or refine one class's particles first")
for _t in ("CtfRefine", "Polish", "Sieve"):
    REFUSED[(_t, "ModeMaps")] = _LATENT_REFINE
REFUSED[("PlaceMolecules", "InitialModel")] = ("ab initio poses are coarse and its map is a start: refine the particles "
                                              "(Refine3D) and give that job")
REFUSED[("InitialModel", "TemplateMatch")] = ("it holds picks at their poses, no particle images: extract its picks "
                                              "(Extract) and choose that Extract job")
REFUSED[("ReviewPicks", "TemplateMatch")] = ("template-matching picks carry poses and depths that a review by hand "
                                             "does not keep: change its threshold on its own page instead")


# job types whose particles input takes a TemplateMatch job itself - its poses at its picks and each pick's own
# defocus (depth), no particle images (PlaceMolecules draws them); every other particles input wants an Extract of them
PICK_POSES_TAKEN = ("PlaceMolecules",)


POSE_TYPES_ALL = tuple(t for t, h in HOLDS.items() if "poses" in h)
# a job type whose poses input takes only the jobs it can use, and why the others are not (their poses come without
# the map / half maps it works from)
REFUSED_POSES = {
    "Subtract": "Subtract removes the poses' own map outside (or inside) the mask, so it needs the job whose map and "
                "half maps go with them (a Refine3D, HeteroRefine, Class3D, LocalRefine, InitialModel, Reconstruct or "
                "Sieve job, or a SymExpand of one); a Subtract job's own poses only to revert to the original "
                "particles",
    "SymExpand": "SymExpand expands poses together with the map and half maps that go with them (a Refine3D, "
                 "HeteroRefine, Class3D, LocalRefine, InitialModel, Reconstruct or Sieve job)",
    "MultiBody": "MultiBody refines bodies from consensus poses with their half sets and map (a Refine3D, "
                 "LocalRefine, HeteroRefine, Class3D, InitialModel, Reconstruct or Sieve job)",
    "SubParticles": "SubParticles cuts symmetry copies from whole particles at a refinement's poses and symmetry",
}


def refused(job_type: str, j) -> str | None:
    """Why job type job_type leaves j (a Job, or a job type) out of its inputs, if it does."""
    t = getattr(j, "type", j)
    return REFUSED.get((job_type, t)) or (REFUSED_POSES.get(job_type) if t in POSE_TYPES_ALL else None)


class Cached:
    """A project seen through one catalog read: job(), summary_of(), lineage() and ancestor() from memory (the
    dashboard lists ~200 jobs as candidates; a catalog query and a summary.json read per lookup took seconds on a
    network disk). Everything else goes to the project."""

    def __init__(self, project: Project, summaries: dict | None = None, rows=None):
        if isinstance(project, Cached):          # the same catalog read (rows: a newer one)
            if rows is None:
                rows, summaries = project.rows, {**project._s, **(summaries or {})}
            project = project._p
        self._p, self._s = project, dict(summaries or {})
        rows = project.jobs() if rows is None else rows
        self.rows = rows
        # each row made a Job (its params and inputs parsed) when first looked up: a page's request looks up a few
        # jobs, and parsing every row's JSON was half of a job click's time at 1,500 jobs
        self._cols = {c: rows[c].tolist() for c in ("id", "type", "name", "label", "params", "inputs", "status")}
        self._at = {int(i): k for k, i in enumerate(self._cols["id"])}
        self._name_at = {n: k for k, n in enumerate(self._cols["name"])}
        self._made: dict[int, Job] = {}

    def __getattr__(self, k):
        return getattr(self._p, k)

    def _row_job(self, k: int) -> Job:
        j = self._made.get(k)
        if j is None:
            c = self._cols
            j = self._made[k] = Job(int(c["id"][k]), c["type"][k], c["name"][k], c["label"][k], json.loads(c["params"][k]),
                                    json.loads(c["inputs"][k]), c["status"][k], self._p.root)
        return j

    def job(self, ref) -> Job:
        if isinstance(ref, Job):
            ref = ref.id
        if isinstance(ref, (int, np.integer)) or isinstance(ref, str) and ref.isdigit():
            k = self._at.get(int(ref))
        else:
            k = self._name_at.get(os.path.basename(str(ref).rstrip("/")))
        return self._row_job(k) if k is not None else self._p.job(ref)

    def jobs(self, *a, **kw):
        return self.rows if not a and not kw else self._p.jobs(*a, **kw)

    def summary_of(self, ref) -> dict:
        j = self.job(ref)
        if j.id not in self._s:
            # (Project's, the job from this read: forwarded, every summary was one more catalog query)
            self._s[j.id] = Project.summary_of(self, j) if j.status == "finished" else {}
        return self._s[j.id]

    def lineage(self, ref) -> list[str]:
        out, todo = [], [self.job(ref).id]
        while todo:
            j = self.job(todo.pop(0))
            if j.name not in out:
                out.append(j.name)
                todo += j.inputs
        return out

    def ancestor(self, ref, type):
        # Project's own (the particles' chain first, then breadth-first), its lookups from this read
        return Project.ancestor(self, ref, type)

    def _along_particles(self, ref, types):
        return Project._along_particles(self, ref, types)

    def _from_extraction(self, ex, types):
        return Project._from_extraction(self, ex, types)

    def aligned_particles(self, ref) -> Job:
        # Project's own, its job / ancestor lookups from this read (forwarded to the project it was one catalog query
        # per lookup: the Extract picks chooser asks it of every alignment job - 5.7 s for 162 jobs on HDD1)
        return Project.aligned_particles(self, ref)


# ------------------------------------------------------------------------------------------------ the registry
def with_holds(s):
    """A spec with its holds (HOLDS default when it declares none) and particles_from."""
    import dataclasses
    if s.holds is not None:
        return s
    return dataclasses.replace(s, holds=HOLDS.get(s.type, ()),
                               particles_from=PARTICLES_FROM.get(s.type, s.particles_from))


def fill(specs: list, others: list = ()) -> list:
    """The registry's specs with their holds (HOLDS defaults) and the job types of their kind inputs (every type
    holding that kind, plus the input's own types, less its exclude). others: specs of other registries (the movie
    jobs) whose holds count too."""
    import dataclasses
    out = [with_holds(s) for s in specs]
    held = {t: set(h) for t, h in HOLDS.items()}
    held.update({s.type: set(with_holds(s).holds or ()) for s in others})
    held.update({s.type: set(s.holds or ()) for s in out})
    res = []
    for s in out:
        ins = []
        for i in s.inputs:
            if i.kind == "job" and i.name in NAME_KINDS:
                # an input declared without a kind (a spec written before kinds): its kind from its name; a particles
                # input also takes the alignment jobs (resolved to their images + poses), the others keep their types
                k = NAME_KINDS[i.name]
                if k == "particles":
                    extra = tuple(x for x, h in held.items() if "poses" in h and "images" not in h and x not in i.types
                                  and x != "SymExpand")
                    i = dataclasses.replace(i, kind=k, types=tuple(i.types) + extra, exact=True)
                else:
                    i = dataclasses.replace(i, kind=k, exact=True)
            if i.kind == "job" and getattr(i, "any_particles", False):
                # a job input taking any particles job, kept as itself (InitialModel's class2d): every type holding
                # particle images or poses, except picks with poses (TemplateMatch: no images - extract them first)
                t = [x for x in held if held[x] & {"images", "poses"} and "picks" not in held[x]]
                t = [x for x in dict.fromkeys(tuple(i.types) + tuple(t)) if x not in i.exclude]
                i = dataclasses.replace(i, types=tuple(t))
            if i.kind in KIND_HOLDS and not i.exact:
                want = KIND_HOLDS[i.kind]
                t = [x for x in held if (held[x] & set(want) or (i.kind == "mask" and x in MASK_WRITERS))
                     and set(i.require) <= held[x]]       # a mask: also the jobs that wrote the mask they used
                t = [x for x in dict.fromkeys(tuple(i.types) + tuple(t) + tuple(i.also)) if x not in i.exclude]
                i = dataclasses.replace(i, types=tuple(t))
            ins.append(i)
        res.append(dataclasses.replace(s, inputs=tuple(ins)))
    return res


_reg_scope = threading.local()                  # one_registry: the registry built once for a whole request


def _reg():
    kept = getattr(_reg_scope, "reg", None)
    if kept is not None:
        return kept
    from .jobs import registry
    from .moviejobs import movie_registry
    return {**movie_registry(), **registry()}


@contextlib.contextmanager
def one_registry():
    """Inside: _reg() builds the registry once and hands every caller in this thread the same table (a build is a few
    ms; a chooser that asked it per job - the particles chooser's frame checks, Pick's template list - took seconds
    on a few hundred jobs). Outside nothing is kept, so a changed registry (tests) is read at the next call."""
    if getattr(_reg_scope, "reg", None) is not None:
        yield
        return
    _reg_scope.reg = _reg()
    try:
        yield
    finally:
        _reg_scope.reg = None


def type_holds(t: str, reg: dict | None = None) -> tuple:
    sp = (reg or _reg()).get(t)
    h = tuple(sp.holds) if sp is not None and sp.holds is not None else HOLDS.get(t, ())
    return h + ("mask",) if t in MASK_WRITERS and "mask" not in h else h


def holds(project: Project, job: Job, reg: dict | None = None, _seen: frozenset = frozenset()) -> set:
    """What this job holds (its type's holds, plus: a Select of a classification with poses holds those poses, an
    InitialModel with several models holds classes). _seen: the Selects passed (a source chain that loops holds
    nothing more)."""
    reg = reg or _reg()
    h = set(type_holds(job.type, reg))
    if job.type == "Select" and job.params.get("source") not in (None, "") and job.id not in _seen:
        try:                                    # (the source's own holds: a StatePathway that wrote no poses has none)
            if "poses" in holds(project, project.job(job.params["source"]), reg, _seen | {job.id}):
                h.add("poses")
        except KeyError:
            pass
    if job.type == "ParticleSets" and job.params.get("poses") not in (None, "", 0):    # the poses it kept
        h.add("poses")
    if job.type == "Polish" and polish_poses(project, job):
        h.add("poses")
    if job.type == "InitialModel" and has_classes(job):
        h.add("classes")
    if job.type == "StatePathway" and not pathway_poses(job):
        h.discard("poses")
    for x in OPTIONAL_HOLDS.get(job.type, ()):
        if x in h and not _optional_held(job, x):
            h.discard(x)
    return h


def polish_poses(project: Project, job: Job) -> bool:
    """Whether a Polish job holds poses of its own: with warp (and joint_rounds) its particle table has rot / tilt / psi
    and shifts from its extraction's centres (joint_rounds: the poses it refined), so a Reconstruct can take it as its
    poses (jobs.pose_particles, _posed_particles: shift 0 at its own centres). A finished job by its table, an
    unfinished one by its settings. Its default poses as a particles input stay the refinement's (poses_of)."""
    if job.status == "finished":
        return _table_has_poses(job)
    return str((job.params or {}).get("warp", False)).lower() in ("true", "1", "yes")


def pathway_poses(job: Job) -> bool:
    """Whether a StatePathway job holds poses: it writes them (rot / tilt / psi, shifts, half sets in its particle
    table) only when it loaded the particles - to reconstruct the states, or for a posterior pass of the coordinates
    (decided when it runs: noise auto / posterior without stored posterior sds). A finished job by its table; an
    unfinished one by `reconstruct` (a posterior pass alone is not known before the run: not held, so a job queued on it
    is refused rather than made on poses that may not come). Before, every StatePathway held poses by its type: a Select
    of a pose-free one took "poses" from it and a Refine3D / Reconstruct was made on poses it never wrote."""
    if job.status == "finished":
        return _table_has_poses(job)
    return str((job.params or {}).get("reconstruct", True)).lower() not in ("false", "0", "no")


def _table_has_poses(job: Job) -> bool:
    """Whether a finished job's particle table has pose columns (rot)."""
    ix = os.path.join(job.path, "particles", "index.json")
    try:
        st = os.stat(ix)
    except OSError:
        return False
    key = (ix, st.st_mtime_ns, st.st_size)          # (holds() runs per candidate on every page: the index read once
    if key not in _POSE_TABLES:                     # per version of the file, no catalog lookup)
        try:
            with open(ix, encoding="utf-8") as f:
                _POSE_TABLES[key] = "rot" in (json.load(f).get("columns") or {})
        except (OSError, ValueError):
            return False
        if len(_POSE_TABLES) > 512:
            _POSE_TABLES.pop(next(iter(_POSE_TABLES)))
    return _POSE_TABLES[key]


_POSE_TABLES: dict = {}
_POLISH_POSES = _POSE_TABLES                # (its old name)


_held_memo: dict = {}                   # (root, job id, status, what, folder mtimes) -> (monotonic time, answer)
HELD_MEMO_S = 20.0


def _optional_held(job: Job, what: str) -> bool:
    """Whether a job of a type that may hold half maps / a mask holds them (_optional_held_now). A finished job's
    answer (its files) is kept HELD_MEMO_S: the New job form's choosers asked every job's files at each call (157-233
    file checks per chooser on a 66-job project, 0.3-0.45 s on a network drive), four choosers at once."""
    if job.status != "finished" or what == "helix":     # (settings: cheap; a helix: the user's choice, at once)
        return _optional_held_now(job, what)
    import time
    # the folders its answer reads: the job's (job.json - params, poses_from -, flat files of older jobs, picks/) and
    # the result folder of the kind (Job.find: maps/ for maps, halves and masks, models/ for a model) - a file added or
    # removed there changes that folder's time
    sub = {"map": "maps", "halves": "maps", "mask": "maps", "model": "models"}.get(what)
    stamp = []
    for d in (job.path, os.path.join(job.path, sub) if sub else None):
        if d:
            try:
                stamp.append(os.stat(d).st_mtime_ns)
            except OSError:
                stamp.append(None)
    key = (job.root, job.id, job.status, what, tuple(stamp))
    now = time.monotonic()
    hit = _held_memo.get(key)
    if hit and now - hit[0] < HELD_MEMO_S:
        return hit[1]
    got = _optional_held_now(job, what)
    if len(_held_memo) > 20000:
        _held_memo.clear()
    _held_memo[key] = (now, got)
    return got


def _optional_held_now(job: Job, what: str) -> bool:
    """Whether a job of a type that may hold half maps / a mask holds them: a finished job by its files, an unfinished
    one by its settings (VolumeTools: not known before it ran - yes). Poses (VolumeTools move_poses): the poses it
    wrote (params poses_from), or that it will move them."""
    if what == "helix":                     # a helical symmetry: only a finished job's chosen one (helindexjob)
        from .helindexjob import chosen_of
        return chosen_of(job) is not None
    if job.type == "HelicalSymmetry" and what == "map":   # the symmetrised map of a map search
        if job.status == "finished":
            return bool(job.find("map.mrc"))
        p = job.params or {}
        return bool(p.get("map") not in (None, "", 0) or p.get("map_path")) and \
            str(p.get("map_search", True)).lower() not in ("false", "0", "no")
    if what == "poses":
        p = job.params or {}
        return bool(p.get("poses_from")) if job.status == "finished" else bool(p.get("move_poses"))
    if what == "picks":                     # (a portal download: points placed in a fetched tomogram)
        if job.status == "finished":
            return os.path.isdir(os.path.join(job.path, "picks"))
        p = job.params or {}
        return bool(p.get("tomogram", True)) and str(p.get("annotations", "all")).strip().lower() not in ("", "none")
    if what == "model":                     # (an ImportMap given a PDB entry: its model.cif)
        if job.status == "finished":
            from .modelval import model_file
            return model_file(job) is not None
        return bool((job.params or {}).get("pdb_id"))
    if job.type == "SubParticles" and what in ("map", "halves", "mask"):   # its reconstruction, made when asked
        if job.status == "finished":
            return bool(job.find({"map": "map.mrc", "halves": "half1_unfil.mrc", "mask": "mask.mrc"}[what]))
        return bool((job.params or {}).get("reconstruct", True))
    if job.status == "finished":
        if what == "halves":
            return bool(job.find("half1_unfil.mrc") and job.find("half2_unfil.mrc"))
        return any(job.find(n) for n in MASK_FILES)
    p = job.params or {}
    if job.type == "ImportMap":
        return bool(p.get("half1") or p.get("emdb_id") or p.get("pdb_id")) if what == "halves" else bool(p.get("mask"))
    if what == "mask":
        return job.type in MASK_WRITERS     # a refinement writes the mask it used (auto / static / given)
    return bool(p.get("halves", True))


def need(project: Project, ref, kinds=("map",), who: str = "") -> Job:
    """The job ref names, checked to hold all of kinds (a make() function's check of its map / mask input; the same
    rule as the inputs: what the job holds, not a list of types). Raises ValueError."""
    j = project.job(parse_ref(ref)[0])
    miss = [k for k in kinds if k not in holds(project, j)]
    if miss:
        what = {"map": "map", "halves": "half maps", "mask": "mask"}
        raise ValueError(f"{who + ': ' if who else ''}{j.name} holds no {' / '.join(what.get(k, k) for k in miss)}")
    return j


# ------------------------------------------------------------------------------------------------ one rule
# input_refusal is the one rule of the chooser (candidates: a job it refuses is not listed) and of make (apply /
# _many_ref raise it): why an input of a job type cannot take a job, in words, with what to choose instead. The job
# type must be one of the input's types; a kind input (particles / poses / map / mask / helix, not exact) also needs
# the job itself to hold that kind (an ImportMap given no mask, a VolumeTools job that moved no poses, a SubParticles
# job made without its reconstruction hold less than their type may); a particles input needs particle images it can
# reach and, where the job has a poses input, poses that input takes. docs/job-inputs.md "Connection audit";
# scripts/job_connections_audit.py checks every connection of the registry against it.
HOLD_WORDS = {"images": "particle images", "poses": "3D poses", "map": "a map", "halves": "half maps",
              "mask": "a mask", "classes": "classes", "classes2d": "2D classes", "picks": "picks",
              "micrographs": "micrographs", "movies": "movies", "model": "an atomic model", "tilts": "tilt series",
              "tomograms": "tomograms", "stacks": "tilt-stack particles", "subvolumes": "3D subtomograms", "templates": "2D templates", "helix": "a chosen helical symmetry",
              "modes": "modes of variation"}
KIND_WORDS = {"particles": "particles (particle images, or an alignment of them: a refinement, a classification, "
                           "a selection)",
              "poses": "3D poses (a refinement, a 3D classification, an ab initio map, imported poses)",
              "map": "a map", "mask": "a mask (a MaskCreate job, or a job that wrote the mask it used)",
              "helix": "a chosen helical symmetry (a Helical symmetry job once one is chosen on its page, or with a map search "
                       "its best family; an older HelicalSearch, HelicalIndex or HelicalScan job; or a helical Refine3D "
                       "that refined its rise and twist)",
              "tilts": "a tilt series (TomoImport, TomoMotionCtf, TomoAlign, or a TomoCtfRefine / TomoPolish "
                       "correction of one)"}
# subtomogram particles where a single-particle 3D job is asked for them: valid science, not supported here (a port of
# the job's image model to tomo_refine.TomoSet: several tilt images per particle, each with its own rotation and
# premultiplied CTF x dose weight - not an adapter on the particle loader)
SELECTION_TYPES = ("Select", "ParticleSets")
TOMO_3D = TOMO_PARTICLE_JOBS
TOMO_PORT = ("{j} holds subtomogram particles (tilt stacks: several tilt images per particle, each with its own "
             "rotation and premultiplied CTF x dose weight); {t} works on single-particle images, one image and one "
             "pose per particle. Taking them needs a port of its image model to tilt stacks (not done): TomoRefine3D, "
             "TomoReconstructParticle and TomoClass3D take them")

# 3D subtomogram averaging (sta3d_job.py): poses of cubes cut from tomograms, each with its missing wedge
SUBTOMO_3D = ("SubtomoRefine",)
SUBTOMO_PORT = ("{j} holds the poses of 3D subtomograms (cubes cut from tomograms, each with its missing wedge); {t} "
                "works on single-particle images. Its refined picks go to Extract tilt stacks (TomoExtract) or Crop "
                "subtomograms (TomoCropSubvolumes)")


def _no(x: str) -> str:
    """A holding after "holds no": "map", "half maps", "atomic model"."""
    w = HOLD_WORDS.get(x, x)
    return w[2:] if w.startswith("a ") else w[3:] if w.startswith("an ") else w


def holds_text(h) -> str:
    """What a job holds, in words ("particle images, 3D poses"; "nothing another job takes as an input")."""
    w = [HOLD_WORDS[x] for x in HOLD_WORDS if x in h]
    return ", ".join(w) if w else "nothing another job takes as an input"


def _lacks(project: Project, j: Job, what: str) -> str:
    """Why a job of a type that may hold `what` does not (its own state), or ""."""
    p = j.params or {}
    if j.type == "VolumeTools" and what in ("poses", "images"):
        return " (it moved no poses: move_poses off, or an operation that moves none)"
    if j.type == "SubParticles" and what in ("map", "halves", "mask"):
        return " (made without its reconstruction: reconstruct off)"
    if j.type == "ImportMap" and what in ("halves", "mask", "model"):
        return f" (imported without {dict(halves='half maps', mask='a mask', model='a PDB entry (pdb_id)')[what]})"
    if j.type in ("Subtract", "SymExpand") and what in ("map", "halves", "mask") and p.get("poses") not in (None, "", 0):
        try:
            from .jobs import map_job
            return f": its map is the one of {map_job(project, j).name}, choose that job"
        except (KeyError, ValueError):
            return ""
    if j.type == "HelicalSymmetry" and what == "map":
        return ": it searched no map (segments only, or map_search off)" if j.status == "finished" else \
            ": it is made without a map search"
    if j.type in HELIX_TYPES and what == "helix":
        return f": choose a symmetry on {j.name}'s page first" if j.status == "finished" else ": not finished yet"
    if j.type == "Refine3D" and what == "helix":
        return (": it did not refine a helical symmetry (helical_search off, or not helical)" if j.status == "finished"
                else ": not finished yet")
    if what == "poses" and j.type in ("Extract", "Select", "Class2D", "CtfRefine", "Polish", "ParticleSets",
                                      "ImportParticles"):
        return " (no 3D alignment: give a refinement of these particles, or refine them in 3D first)"
    if what == "mask" and j.type in MASK_WRITERS:
        return " (no mask.mrc in its folder)"
    return ""


def _check_traces(project, j):
    from .filament import is_filament_job
    if not is_filament_job(j):
        return (f"{j.name} holds no traced filaments (a Pick job with a filament width, a FilamentNet or FilamentPick "
                f"job)")


def _check_segments(project, j):
    if j.status != "finished":
        return None
    from . import helspectra as hs
    if not hs.is_filament(project, j) and not _filaments(project, j):
        return f"{j.name} holds no filament segments (no psi priors from a filament picking)"


def _check_chain_end(project, j):
    from .gainattr import refine_problem
    return refine_problem(project, j)


def _check_chain_start(project, j):
    from .gainattr import start_problem
    return start_problem(project, j)


def _check_tomo_export(project, j):
    """ExportParticles of tomography particles: stacks RELION 5 would misread are refused (tomo_extract.relion_refusal)."""
    if j.type not in ("TomoExtract", "TomoRefine3D", "TomoReconstructParticle"):
        return None
    from .tomo_extract import relion_refusal
    from .tomo_refine import extraction_of
    try:
        return relion_refusal(extraction_of(project, j)) or None
    except (ValueError, KeyError):
        return None


def _check_placed(project, j):
    from .placemol import _pose_job
    try:
        _pose_job(project, j)
    except ValueError as e:
        return str(e).split(": ", 1)[-1]


def _check_frames(project, j):
    if j.type == "ModeMaps":
        kind = (project.summary_of(j) if j.status == "finished" else {}).get("kind") or j.params.get("kind")
        if kind == "clusters":
            return f"{j.name} is a clusters job: clusters have no order along a motion - use a path, a series or bins"


def _check_class2d_source(project, j):
    if j.type == "Select":
        src = selection_origin(project, j)
        if src is not None and src.type not in ("Class2D", "ClassAverages"):
            return (f"{j.name} selects from {src.name}, a {src.type}: give a 2D classification of filament segments "
                    f"(or a Select of one)")


def _check_select_source(project, j):
    if j.type not in ("Class2D", "MapScore") and not has_classes(j):
        return f"{j.name} has no classes to choose from"


def _check_alignment(project, j):
    from .pipeline import ALIGN_TYPES
    if j.type in ALIGN_TYPES:
        try:
            project.aligned_particles(j)
        except (ValueError, KeyError) as e:
            return f"{e}: re-centring needs a 2D / 3D alignment of particles extracted from these picks"


def _check_tilt_link(project, j) -> str | None:
    """TomoExtract cuts Dynamo picks (an import, or a SubtomoRefine of its subtomograms) from tilt images only when the
    import linked their tomograms to a tilt-series set (tomo_extract.link_refusal)."""
    from .tomo_extract import link_refusal
    return link_refusal(project, j)


# what a job of an input's type holds that depends on how it was made (a filament width, a kind of ModeMaps): the
# chooser and make ask the same question (input_refusal)
def _check_tomogram_copy(project: Project, j: Job) -> str | None:
    """A Denoise / TomoDewedge job as a tomograms input: one of a Reconstruct tomograms job (tomo_pick.tomogram_source),
    not of micrographs."""
    if j.type not in ("Denoise", "TomoDewedge"):
        return None
    from .tomo_pick import tomogram_source
    try:
        tomogram_source(project, j)
    except (ValueError, KeyError) as e:
        return str(e)
    return None


def _check_portal_picks(project: Project, j: Job) -> str | None:
    """A CryoET Data Portal download as a picks input: only one that placed points in a fetched tomogram holds picks
    (annotations none, no tomogram, or runs without point annotations: tomograms.json alone)."""
    if j.type != "DownloadCZPortal" or _optional_held(j, "picks"):
        return None
    return (f"{j.name} holds no picks (no point annotation was placed in a fetched tomogram: annotations none, "
            "tomogram off, or runs without point annotations): download the annotated objects (annotations) with "
            "their tomograms")


def _check_particle_rows(project, j):
    """A ModeMaps series or path holds maps along a motion, no particle rows (modes.py writes them for clusters and
    bins only): nothing to read as particles."""
    if j.type == "ModeMaps":
        kind = (project.summary_of(j) if j.status == "finished" else {}).get("kind") or j.params.get("kind")
        if kind in ("series", "path"):
            return (f"{j.name} is a {kind} of maps along a motion: it holds no particles - choose its particles' job, "
                    f"or a ModeMaps of clusters or bins (a class of it)")


def _expanded(v) -> bool:
    """A sym_expand setting that expands (not C1 / empty / off)."""
    return str(v or "").strip().upper() not in ("", "C1", "NONE", "FALSE", "0")


_REPEATS: dict = {}          # (file, inode, mtime, size) -> _uid_repeats' answer: the input chooser asks it for every
#                             candidate made on one job (a Subtract and each Select of it), never twice per file state


def _uid_repeats(project, q) -> bool:
    """Whether a finished job holds several symmetry copies of one particle: a uid more than once among its (uid, copy)
    rows - a Select's chosen copies (copies.npz: jobs.selected_copies), else its table's rows when it has a `copy`
    column. Copies one per particle (a class of an expanded classification keeping one copy of each) are not.
    A Subtract says it in its summary (particles = uids, images / rows = rows written; a revert writes rows); other
    jobs' rows are read once per state of their file (_REPEATS)."""
    if q.type == "Subtract":
        s = project.summary_of(q)
        n = max(int(s.get("images") or 0), int(s.get("rows") or 0))
        if s.get("particles") and n:
            return n > int(s["particles"])
    sel = q.find("copies.npz") if q.type == "Select" else None
    t = None if sel else project.table(q, "particles")
    if t is not None and "copy" not in t.columns:
        return False
    f = sel or os.path.join(t.path, "index.json")
    try:
        st = os.stat(f)
        key = (os.path.abspath(f), st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    v = _REPEATS.get(key) if key is not None else None
    if v is not None:
        return v
    if sel:
        from .jobs import selected_copies
        u = selected_copies(project, q)[0]
    else:
        u = np.asarray(t.read(["uid"])["uid"], np.int64)
    out = bool(len(u) > len(np.unique(u)))
    if key is not None:
        if len(_REPEATS) > 512:
            _REPEATS.clear()
        _REPEATS[key] = out
    return out


def _rows_are_copies(project, q, depth: int = 0) -> bool:
    """Whether the rows of job q are (uid, copy) symmetry copies, several of one particle: a finished job by its rows
    (_uid_repeats); one still to run by what it is made of (a SymExpand, sym_expand set, or the poses it takes are
    copies)."""
    if q is None or depth > 12:
        return False
    if q.status == "finished":
        return _uid_repeats(project, q)
    if q.type == "SymExpand" or _expanded(q.params.get("sym_expand")):
        return True
    nxt = q.params.get("poses")
    if nxt in (None, "", 0, "none") or q.type not in ("Subtract", "LocalRefine", "Refine3D", "Class3D",
                                                      "HeteroRefine", "Reconstruct", "Sieve", "Select"):
        return False
    return _rows_are_copies(project, project.job(parse_ref(nxt)[0]), depth + 1)


def _subtract_copies(project, ex) -> bool:
    """A Subtract whose images are one per symmetry copy of each particle (its own sym_expand, or poses that are
    copies: subtracted per copy; a revert keeping every copy, copies "all"). A finished one by its rows: a uid more
    than once (a copy column alone may hold one copy per particle)."""
    if ex.status == "finished":
        return _uid_repeats(project, ex)
    if _expanded(ex.params.get("sym_expand")):
        return True
    from .subtract import reverted
    if reverted(ex) and str(ex.params.get("copies") or "best") != "all":
        return False
    q = ex.params.get("poses")
    return q not in (None, "", 0, "none") and _rows_are_copies(project, project.job(parse_ref(q)[0]))


def _check_one_image(project, j):
    """InitialModel: an input whose IMAGES are copies of each particle (a symmetry-expanded Subtract - its own
    sym_expand or subtracted per copy at expanded poses -, SubParticles) is refused: an ab initio map needs each
    particle once, as one image in one half set. Rows that are copies of poses of one image (a SymExpand, a
    refinement / classification of its copies, a Select of them) are taken: the ab initio reads each particle's one
    image once (particle_source, by uid). A Subtract still to run is judged by what it is made of, and again when the
    InitialModel runs (jobs_initial). ModeMaps series / path: no particle rows."""
    why = _check_particle_rows(project, j)
    if why:
        return why
    from .project import PARTICLE_JOBS
    try:
        im = images_of(project, j)
        ex = im if im.type in PARTICLE_JOBS else project.ancestor(im, PARTICLE_JOBS)
        if ex is None:
            return None
        whose = j.name + (f"'s images ({ex.name})" if ex.id != j.id else "")
        if ex.type == "SubParticles":
            return (f"{whose} {'are' if ex.id != j.id else 'holds'} sub-particles, several images cut from each "
                    f"particle: ab initio needs one image per particle - use the particles they were cut from (the "
                    f"refinement or extraction behind {ex.name})")
        if ex.type == "Subtract" and _subtract_copies(project, ex):
            from .subtract import reverted
            if reverted(ex):
                return (f"{whose} {'are' if ex.id != j.id else 'holds'} a reverted particle subtraction keeping every "
                        f"symmetry copy (copies all), the original image of each particle once per copy: ab initio "
                        f"needs one image per particle - use the particles it was made from, or a revert keeping one "
                        f"copy (copies best)")
            return (f"{whose} {'are' if ex.id != j.id else 'holds'} symmetry-expanded subtractions, one subtracted "
                    f"image per symmetry copy of each particle: ab initio needs one image per particle - use the "
                    f"particles they were made from, or a Subtract without expansion")
    except (ValueError, KeyError, OSError):
        return None
    return None


# Half maps that are not independent reconstructions travel with the files: a DensityModify job's modified halves
# share what the prior made alike in both, and a map job that only moves or filters them (VolumeTools keeping the
# halves, also several in a row) hands the same halves on under another job type. Sharpen and DensityModify refuse a
# DensityModify job by its type; through a VolumeTools job between them they took the modified halves as raw ones - the
# Sharpen job then reported the modified halves' own FSC as its resolution, and a second DensityModify "cross-validated"
# against a half that already carries the prior (a phantom at 3.20 A: 2.67 A after one pass, 2.29 A after
# DensityModify -> VolumeTools invert x 2 -> DensityModify; tests/test_denmod.py).
from .jobrules import HALVES_MIXED, HALVES_SOURCE, INDEPENDENT_HALVES_INPUTS, MODIFIED_HALVES_JOBS  # noqa: E402


def modified_halves_source(project: Project, j: Job):
    """The DensityModify job whose modified half maps job j's half maps are (j itself, or the job a chain of
    VolumeTools / Sharpen jobs took them from; a VolumeTools arithmetic also adds its reference's halves); None when
    its half maps come from no DensityModify job."""
    seen, todo = set(), [j]
    while todo:
        j = todo.pop()
        if j is None or j.id in seen:
            continue
        seen.add(j.id)
        if j.type in MODIFIED_HALVES_JOBS:
            return j
        keys = HALVES_SOURCE.get(j.type, ())
        mixed = HALVES_MIXED.get(j.type)
        if mixed and str((j.params or {}).get(mixed[0]) or "") == mixed[1]:
            keys = keys + (mixed[2],)
        for k in keys:
            ref = (j.params or {}).get(k)
            if ref in (None, "", 0):
                continue
            try:
                todo.append(project.job(parse_ref(ref)[0]))
            except (KeyError, ValueError, OSError):
                pass
    return None


def modified_halves_refusal(project: Project, j: Job) -> str | None:
    """Why job j's half maps cannot be taken as two independent half maps (Sharpen's refine, DensityModify's maps),
    or None."""
    try:
        d = modified_halves_source(project, j)
    except Exception:                               # noqa: BLE001 - a lookup gone wrong refuses nothing
        return None
    if d is None:
        return None
    via = "" if d.id == j.id else f" (through {j.name})"
    return (f"{j.name}'s half maps are {d.name}'s density-modified halves{via}: they are not independent "
            f"reconstructions, so an FSC between them is not a resolution - use the half maps {d.name} was made from")


from .jobrules import TOMOGRAM_COPY_READERS  # noqa: E402

STATE_CHECKS = {("FilamentPick", "traces"): _check_traces,
                ("InitialModel", "class2d"): _check_one_image, ("DeepPick", "positives"): _check_particle_rows, ("HelicalIndex", "segments"): _check_segments,
                ("HelicalSymmetry", "segments"): _check_segments,
                ("PlaceMolecules", "particles"): _check_placed, ("ModelMorph", "frames"): _check_frames,
                ("AmyloidInitialModel", "class2d"): _check_class2d_source, ("Select", "source"): _check_select_source,
                ("Extract", "picks"): _check_alignment, ("HelicalScan", "segments"): _check_segments,
                ("AttributeGains", "refine"): _check_chain_end, ("AttributeGains", "start"): _check_chain_start,
                ("TomoExtract", "picks"): _check_tilt_link, **{(t, "tomograms"): _check_tomogram_copy for t in TOMOGRAM_COPY_READERS}, ("ExportParticles", "particles"): _check_tomo_export,
                ("TomoCropSubvolumes", "picks"): _check_portal_picks, ("TomoExportDynamo", "picks"): _check_portal_picks,
                **{k_: modified_halves_refusal for k_ in INDEPENDENT_HALVES_INPUTS}}


def _a(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def _instead(j: Job, h) -> str:
    """What to choose instead of a job holding the wrong kind (2D classes for particles: a selection of them)."""
    if "classes2d" in h:
        return f": choose a Select of {j.name}'s classes (its class gallery), or the particles it classified"
    if "picks" in h:
        return f": extract its picks (Extract) and choose that Extract job"
    return ""


# job types that read tilt-stack particles through tomo_refine.TomoSet.load, which needs CTF-premultiplied stacks
PREMULTIPLIED_READERS = ("TomoRefine3D", "TomoReconstructParticle", "TomoClass3D", "TomoCtfRefine", "TomoPolish",
                         "Modes3D")


def _premultiply_refusal(project: Project, t: str, i, j: Job) -> str | None:
    """A 3D tomography job on a TomoExtract made with premultiply_ctf off: TomoSet.load refused it at run, after the
    job had queued. Refused at the chooser / make now (2D classification of such stacks is fine: tomo_class2d)."""
    if t not in PREMULTIPLIED_READERS or i.kind not in ("particles", "poses", "job") \
            or i.name == "reference" \
            or j.type not in TOMO_3D + ("Select", "Class2D"):
        return None
    try:
        from .tomo_refine import extraction_of
        ej = extraction_of(project, j)
    except Exception:                               # noqa: BLE001 - not tilt-stack particles: other rules decide
        return None
    if ej is None or ej.type != "TomoExtract" or (ej.params or {}).get("premultiply_ctf", True):
        return None
    return (f"{ej.name}'s stacks are not CTF-premultiplied (premultiply_ctf off): the 3D jobs need premultiplied "
            "stacks - extract again with premultiply_ctf on (2D classification takes these)")


def input_refusal(project: Project, spec, i, j: Job, reg: dict | None = None) -> str | None:
    """Why input i of job type spec cannot take job j, in words with what to choose instead; None: it can. A class of
    j ("job:class") is checked by the caller."""
    reg = reg or _reg()
    t = spec.type
    keep_job = getattr(i, "any_particles", False)
    if keep_job:                                    # checked as a particles input (stored as the job chosen: apply)
        import dataclasses
        i = dataclasses.replace(i, kind="particles")
    from .tomo_class2d import TOMO_PARTICLE_JOBS
    from .tomo_class2d import refusal as tomo_refusal
    why = tomo_refusal(project, t, j)               # tomography particles only where tilt stacks are understood
    if why:
        return f"{t}: {why}"
    why = _premultiply_refusal(project, t, i, j)
    if why:
        return f"{t}: {why}"
    if j.type in SUBTOMO_3D and i.kind in ("particles", "poses"):     # (it holds poses: every poses input lists it)
        return f"{t}: " + SUBTOMO_PORT.format(j=j.name, t=t)
    from .tomo_class2d import TOMO_LATENT_JOBS, TOMO_OK, is_tomo
    if j.type in TOMO_LATENT_JOBS and i.kind in ("particles", "poses") and t not in TOMO_OK + ("Select",) \
            and is_tomo(project, j):                # classes / poses along the modes of subtomogram particles
        return (f"{t}: " + TOMO_PORT.format(j=j.name, t=t)
                + f" (or a Select of {j.name}'s classes, which they take)")
    why = REFUSED.get((t, j.type)) or (REFUSED_POSES.get(t) if j.type not in i.types and j.type in POSE_TYPES_ALL
                                       and i.kind in ("particles", "poses") else None)
    if why:                                         # left out on purpose, with the reason
        return f"{t} cannot take {j.name} as {i.name}: {why}"
    chk = STATE_CHECKS.get((t, i.name))
    why = chk(project, j) if chk is not None and j.type in i.types else None
    if why:
        return f"{t}: {why}"
    if j.type not in i.types:
        h = holds(project, j, reg)
        if i.kind == "poses" and j.type in SELECTION_TYPES and "poses" in h:
            try:
                q = poses_of(project, j, reg)
            except (ValueError, KeyError):
                q = None
            return (f"{t} cannot take {j.name} as {i.name}: it is a selection of particles, not an alignment - choose "
                    f"it as the particles (its poses come with it)" + (f", or give {q.name} as the poses"
                                                                       if q is not None else ""))
        if j.type in TOMO_3D and i.kind in ("particles", "poses"):
            return f"{t}: " + TOMO_PORT.format(j=j.name, t=t)
        want = KIND_HOLDS.get(i.kind, ())
        if i.kind in KIND_WORDS and not (h & set(want)):
            return f"{t}: {i.name} takes {KIND_WORDS[i.kind]}; {j.name} holds {holds_text(h)}" + _instead(j, h)
        miss = [x for x in i.require if x not in h]
        if miss:
            return (f"{t}: {i.name} takes a job holding {' and '.join(HOLD_WORDS.get(x, x) for x in i.require)}; "
                    f"{j.name} holds no {_no(miss[0])}{_lacks(project, j, miss[0])}")
        took = "/".join(i.types) if len(i.types) <= 7 else ", ".join(i.types[:7]) + " ..."
        return (f"{t}: {i.name} takes {took} jobs" + (f" ({i.why})" if getattr(i, "why", "") else "")
                + f"; {j.name} is {_a(j.type)} job" + (f" holding {holds_text(h)}" if i.kind != "job" else ""))
    if j.type in AFTER_RUN and i.kind in ("particles", "poses") and j.status != "finished" and not keep_job:
        # (an input kept as the job chosen reads its rows when it runs, its poses never: it may wait for it)
        return (f"{j.name} has not finished: which particles and poses it holds is known only then. Make the {t} job "
                f"once it has finished")
    h = holds(project, j, reg)
    if keep_job and "classes" in h and not h & {"images", "poses"} and j.type not in TOMO_PARTICLE_JOBS:
        # classes of particles with no poses written (a StatePathway of coordinates alone): an input kept as the job
        # (InitialModel) reads only their uids and their images
        try:
            images_of(project, j, reg)
        except (ValueError, KeyError) as e:
            return f"{t}: {e}"
        return None
    behind = lambda: j.type in i.also and refinement_behind(project, j, reg) is not None    # noqa: E731
    # a particles input that names a classification among its types (ExportParticles, MapScore: a Class2D) takes its
    # 2D classes' particles; tilt-stack particles are checked by tomo_class2d
    took2d = i.kind == "particles" and "classes2d" in h
    if i.kind in KIND_HOLDS and not (i.kind in ("particles", "poses") and j.type in TOMO_PARTICLE_JOBS) and not took2d:
        want = KIND_HOLDS[i.kind]       # (an exact input: only where its type may hold the kind - by this job's state)
        if not (h & set(want)) and not behind() and (not i.exact or set(type_holds(j.type, reg)) & set(want)):
            w = next((x for x in want if x in type_holds(j.type, reg)), want[0])
            return f"{t}: {j.name} holds no {_no(w)}{_lacks(project, j, w)} ({i.name})"
    for x in tuple(i.require) + KIND_ONLY.get(i.kind, ()):
        if x not in h and not behind():
            return f"{t}: {j.name} holds no {_no(x)}{_lacks(project, j, x)} ({i.name})"
    if i.kind == "particles" and not i.require and j.type not in TOMO_PARTICLE_JOBS and h & {"images", "poses"}:
        if j.type == "TemplateMatch" and t in PICK_POSES_TAKEN:
            return None                             # its poses at its picks, each pick's own defocus: no images needed
        if j.type == "TemplateMatch":
            return (f"{t} cannot take {j.name} as {i.name}: it holds picks at their poses, no particle images - "
                    f"extract its picks (Extract), then choose that Extract job (and {j.name} as its poses, where "
                    f"{t} takes poses)")
        try:
            q = poses_of(project, j, reg)
            images_of(project, j, reg)
        except (ValueError, KeyError) as e:
            return f"{t}: {e}"
        pin = next((x for x in spec.inputs if x.kind == "poses"), None)
        if pin is not None and q is not None and q.id == j.id and q.type not in pin.types:
            r = input_refusal(project, spec, pin, q, reg)
            return f"{t} cannot take the poses of {j.name}" + (": " + r.split("; ", 1)[0].split(": ", 1)[-1]
                                                                if r else "")
    return None


# ------------------------------------------------------------------------------------------------ references
# parameters that make functions store as references to another job without an Input or a job_types setting for them
# (an Extract's micrographs beside its picks input, the job behind a selection, the source of a copy, ...):
# reference_keys counts them for every type
LEGACY_REFERENCE_KEYS = ("micrographs", "picks", "movies", "input_job", "select", "extract", "tomograms_input", "tomogram_job", "denoise_job",
                         "network_source", "micrographs_job", "import_job", "from_micrographs", "source_job",
                         "poses_from", "classes_job", "rethreshold_of", "retrain_of", "refit_from", "ctf_from",
                         "subset_of", "latent_of", "helical_from", "motion_job", "rejected_of", "aligned_to",
                         "best_of", "made_by")
# settings that name a job by its number in free text (no Input, no job_types on the form), by job type
REFERENCE_SETTINGS = {
    "Class2D": ("poses_from",),                      # (the alignment job chosen as its particles: poses_lineage)
    "TomoPick": ("surface", "positives", "negatives", "network", "membranes", "filament_left_out"),
    "HeteroRefine": ("focus_mask",),                 # (a MaskCreate job or a path)
    "Sharpen": ("local_model",),                     # (a job holding a model, or a .pdb / .cif path)
    "Reconstruct": ("omit_model",),                  # (a fitted model job, a PDB id or a path)
    "TomoClass3D": ("mask",),                        # (tomo_refine.mask_input: an input of the job)
    "TomoRefine3D": ("mask",),
    "FitModel": ("region",),
    "ModelFromSequence": ("region",),
    "MultiBody": ("body_masks",),
    "VolumeTools": ("local_masks",),
}
_REF_KEYS: dict = {}


def reference_keys(job_type: str) -> frozenset:
    """The parameters of a job of this type that name other jobs: its JobSpec inputs, its settings the form draws as a
    job choice (uimeta job_types), REFERENCE_SETTINGS and LEGACY_REFERENCE_KEYS. Only these give a dependent's role on the job page
    (dependents_as): any other number that happens to equal a job id is a value, not a reference - a DensityModify's
    smooth_shells 2 or components 3, an Extract's gate_defaults 2, every job's fsc_leakage 1 read as roles before."""
    if job_type in _REF_KEYS:
        return _REF_KEYS[job_type]
    from . import uimeta
    from .jobs import registry
    from .moviejobs import movie_registry
    sp = {**movie_registry(), **registry()}.get(job_type)
    keys = set(LEGACY_REFERENCE_KEYS)
    if sp is not None:
        keys |= {i.name for i in sp.inputs}
    keys |= {k for k, e in (uimeta.TYPES.get(job_type, {}).get("fields") or {}).items() if e.get("job_types")}
    keys |= set(REFERENCE_SETTINGS.get(job_type, ()))
    _REF_KEYS[job_type] = frozenset(keys)
    return _REF_KEYS[job_type]


def names_job(value, job_id: int) -> list:
    """The classes of job job_id that a stored input / setting value names: [0] for the whole job, [k] for class k
    ("25:2"); several refs ("12, 15", lists) each count; [] when it does not name it. Bools never name a job."""
    if isinstance(value, bool) or value is None:
        return []
    vals = value if isinstance(value, (list, tuple)) else re.split(r"[\s,;]+", value) if isinstance(value, str) else [value]
    out = []
    for v in vals:
        if isinstance(v, bool) or v in ("", None):
            continue
        if isinstance(v, float) and not v.is_integer():
            continue
        try:
            jr, k = parse_ref(int(v) if isinstance(v, float) else v)
        except (TypeError, ValueError):
            continue
        if jr == job_id or (isinstance(jr, str) and jr.split("_")[0].isdigit() and int(jr.split("_")[0]) == job_id):
            out.append(int(k))
    return out


def parse_ref(ref) -> tuple:
    """A job reference -> (job reference, class): 12, "12", "012_refine3d_x", Job, "25:2" (class 2 of job 25)."""
    if isinstance(ref, Job):
        return ref.id, 0
    if isinstance(ref, (int, np.integer)):
        return int(ref), 0
    s = str(ref).strip()
    m = re.fullmatch(r"(\d+)(?:_\w*)?:(\d+)", s)
    if m:
        k = int(m.group(2))
        if k == 0:
            raise ValueError(f"{s!r}: class numbers start at 1 (no class 0): give the job alone for all of its particles")
        return int(m.group(1)), k
    m = re.fullmatch(r"(\d+(?:_[^\s:/\\]*)?):(.*)", s)     # a job name with other characters (a label "run-3.1"), or
    if m:                                                   # a class that is no whole number from 1: never the whole job
        if not re.fullmatch(r"\d+", m.group(2).strip()) or int(m.group(2)) == 0:
            raise ValueError(f"{s!r}: the class after ':' must be a whole number from 1")
        head = m.group(1)
        return (int(head) if head.isdigit() else head), int(m.group(2))
    return (int(s) if s.isdigit() else s), 0


def subset_ref(project: Project, ref):
    """A "job:k" reference to subset k of a ParticleSets job split into subsets -> that subset's own job (its number);
    any other reference as it is."""
    jr, k = parse_ref(ref)
    if not k:
        return ref
    try:
        j = project.job(jr)
    except KeyError:
        return ref
    if j.type != "ParticleSets":
        return ref
    subs = j.params.get("subsets") or []
    if not 1 <= k <= len(subs):
        raise ValueError(f"{j.name} has no subset {k}" + (f" (it has {len(subs)})" if subs else
                                                          " (it is not split into subsets, or has not run yet)"))
    return int(subs[k - 1])


def ref_list(v) -> list:
    """A many input's value as a list of strings ("12", "25:2", "decoy"): a list, or text with commas / spaces."""
    if v in (None, "", 0):
        return []
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [x for x in re.split(r"[\s,;]+", str(v)) if x]


def images_of(project: Project, job: Job, reg: dict | None = None, _seen=None) -> Job:
    """The job holding the particle images an alignment job worked on (its particles input, followed to a job that
    holds images: an Extract, Select, Polish, CtfRefine or Subtract); an image job itself. An InitialModel made on a
    Select of 2D classes (stored class2d = the Class2D, select = the Select): that Select - its particles, not the
    whole extraction the Class2D classified."""
    reg = reg or _reg()
    seen = _seen or set()
    j = job
    while "images" not in type_holds(j.type, reg):
        if j.id in seen:
            break
        seen.add(j.id)
        sp = reg.get(j.type)
        key = sp.particles_from if sp is not None else PARTICLES_FROM.get(j.type, "particles")
        if j.type == "InitialModel" and j.params.get("select") not in (None, "", 0):
            key = "select"
        nxt = j.params.get(key)
        if nxt in (None, "", 0):
            raise ValueError(f"{j.name} holds no particles")
        if isinstance(nxt, (list, tuple)):              # (a job over several particle sets: PlaceMolecules)
            raise ValueError(f"{j.name} is made from several particle sets")
        j = project.job(nxt)
    return j


def _own_poses(project: Project, job: Job, reg: dict, _seen: frozenset = frozenset()) -> Job | None:
    """The poses a particle job holds itself or names directly: an alignment job itself; a Subtract job (its own); a
    Select of a job with poses (that job); a Polish / CtfRefine job (the refinement it was made from); a ParticleSets
    job (the poses it kept); an ImportParticles job when it holds imported 3D poses; else None."""
    h = type_holds(job.type, reg)
    if job.type == "ImportParticles":
        try:
            return job if "rot" in project.table(job, "particles").columns else None
        except (OSError, ValueError, KeyError):
            return None
    if "poses" in h:
        if "poses" in OPTIONAL_HOLDS.get(job.type, ()) and not _optional_held(job, "poses"):
            return None                         # (a VolumeTools job that moved no poses)
        if job.type == "StatePathway" and not pathway_poses(job):
            return None                         # (states of coordinates alone: no particles loaded, no poses written)
        return job
    if job.type == "Select" and job.params.get("source") not in (None, ""):
        if job.id in _seen:
            return None
        src = project.job(job.params["source"])
        if "poses" not in holds(project, src, reg):
            return None
        if src.type in SELECTION_TYPES:          # a selection of a selection: the job whose table has the poses (a
            return _own_poses(project, src, reg, _seen | {job.id})      # Select's own table holds uids only)
        return src
    if job.type in ("Polish", "CtfRefine") and job.params.get("refine") not in (None, ""):
        return project.job(job.params["refine"])
    if job.type == "ParticleSets" and job.params.get("poses") not in (None, "", 0):    # the poses it kept
        q = project.job(job.params["poses"])
        return _own_poses(project, q, reg, _seen | {job.id}) if q.type in SELECTION_TYPES and job.id not in _seen else q
    return None


POSES_FROM = "poses_from"       # a Class2D's setting: the alignment job chosen as its particles (jobinputs.apply)
POSES_INHERITED = "poses_inherited_from"    # a ParticleSets' parameter: the 3D poses found upstream of every input - a
# default start as for its inputs, never the set's own `poses` (the start-map and export guards still apply)


def _upstream(project: Project, job: Job) -> list | None:
    """The jobs a particle job's particles came from, for the walk to their 3D poses (poses_lineage's table), nearest
    first; several: alternatives tried in turn (an Extract) or - a list inside the list - sets that must agree (a
    ParticleSets join). None: this job type does not pass 3D poses through."""
    p = job.params or {}
    ok = lambda v: v not in (None, "", 0, "0")                           # noqa: E731
    if job.type == "Select":
        return [p["source"]] if ok(p.get("source")) else []
    if job.type == "Class2D":
        return [p[k] for k in (POSES_FROM, "particles") if ok(p.get(k))]
    if job.type == "Extract":
        if p.get("joined") or p.get("imported"):     # images written by a join of several sets, or imported: no one
            return None                              # history
        return [p[k] for k in ("recenter", "select") if ok(p.get(k))] + ([p["picks"]] if ok(p.get("picks")) else [])
    if job.type == "ParticleSets":                  # (the poses found upstream of its inputs when it ran, then its
        refs = [r for r in ref_list(p.get("particles")) if ok(r)]         # inputs as they are now)
        return ([p[POSES_INHERITED]] if ok(p.get(POSES_INHERITED)) else []) + ([refs] if refs else [])
    return None


def poses_lineage(project: Project, job: Job, reg: dict | None = None) -> tuple[Job | None, list, str]:
    """The 3D poses that go with a particle job: (the job holding them or None, the jobs passed on the way to it -
    nearest first, empty when the job holds or names them itself -, why none were found).

    3D poses belong to a particle by its uid, and every job that reads them (jobs._posed_particles) joins them to the
    particles it is given by uid and takes each shift from the two box centres (aligned centre - centre in the images
    used), so a job that only chooses, classifies in 2D or cuts the same particles again leaves them valid. The walk
    goes upstream through such jobs to the NEAREST job with 3D poses; 2D poses (a Class2D's in-plane angle and shift)
    never stand in for them.

    | job                              | 3D poses                                                                 |
    |----------------------------------|--------------------------------------------------------------------------|
    | alignment job (Refine3D, LocalRefine, Class3D, HeteroRefine, InitialModel, Reconstruct, TemplateMatch, SymExpand, Subtract, SubParticles, ...) | its own: the walk ends here |
    | ImportParticles                  | its own when imported with 3D poses, else none (ends)                    |
    | Polish / CtfRefine               | the refinement they were made from (`refine`); ends                      |
    | Select                           | its source's when the source has them, else passed through to the source |
    | ParticleSets                     | the poses it kept (`poses`); else passed through when every input leads to the same poses job, none when they differ |
    | Class2D                          | passed through: the alignment job chosen as its particles (`poses_from`), then its particles job |
    | Extract                          | passed through, uids kept, centres compared at the join: the alignment it was re-centred on (`recenter`; a Class2D there is walked through), then its selection (`select`), then its picks when they are a TemplateMatch job's (poses at the picks) |
    | Extract written by a join / an import, tomography particles, any other job | none (the walk stops) |

    A job that changes what an image holds or which rows there are (Subtract, SymExpand, SubParticles) holds poses of
    its own, so the walk never passes it. Where several poses jobs are reachable (poses_candidates), the nearest one
    that has a pose for every particle of the job is taken (_covering); partial coverage is said on the card and in
    the run log, the particles without a pose are left out."""
    c, why = poses_candidates(project, job, reg)
    if not c:
        return None, [], why
    if not c[0][1]:                              # (held or named by the job itself)
        return c[0][0], [], ""
    ok = poses_ranked(project, job, reg, c)
    if ok:
        return ok[0][0], ok[0][1], ""
    q = c[0][0]
    n, tot = poses_coverage(project, job, q) or (0, 0)
    return None, [], (f"{q.type} {q.id:03d}, where its particles came from, has 3D poses for {n:,} of its {tot:,} "
                      f"particles only: they are used when it is given as the poses input")


def poses_candidates(project: Project, job: Job, reg: dict | None = None) -> tuple[list, str]:
    """Every job with 3D poses reachable upstream of a particle job by poses_lineage's table, nearest first: ([(poses
    job, path)], why none). One entry (path empty) when the job holds or names its poses itself; several where an
    Extract or a Class2D has more than one way up (re-centred on a refinement, picks of a TemplateMatch job).
    Each job is walked once per catalog read (memo on a Cached project, else per call): shared ancestry - an
    extraction re-centred on a Class2D and on a selection of it, level after level - is not walked again."""
    reg = reg or _reg()
    from .tomo_class2d import TOMO_PARTICLE_JOBS
    memo = {}
    if isinstance(project, Cached):              # kept for one catalog read: a write through this project (a job
        tok = _catalog_token(project)            # made, parameters set) starts it anew
        if vars(project).get("_poses_memo_at") != tok:
            vars(project)["_poses_memo"], vars(project)["_poses_memo_at"] = {}, tok
        memo = vars(project)["_poses_memo"]
    whys = []

    def cands(j, stack):
        if j.id in memo:
            return memo[j.id]
        if j.id in stack or j.type in TOMO_PARTICLE_JOBS or j.type in TOMO_3D:
            return []
        stack = stack | {j.id}
        q = _own_poses(project, j, reg)
        if q is not None:
            res = [(q, [j] if q.id != j.id else [])]
        elif j.type == "TemplateMatch":          # (an unfinished one: picks at their poses once it has run)
            res = [(j, [])]
        else:
            res, have = [], set()
            for nxt in _upstream(project, j) or ():
                if isinstance(nxt, list):        # a join: every set to the same poses job
                    found = []
                    for r in nxt:
                        try:
                            n_ = project.job(parse_ref(subset_ref(project, r))[0])
                            f = cands(n_, stack)
                        except (KeyError, ValueError):
                            f = []
                            n_ = None
                        ok_ = poses_ranked(project, n_, reg, f) if f and n_ is not None else []
                        found.append(ok_[0] if ok_ else None)   # (each set's own choice: what the join compares)
                    if all(f is not None for f in found) and len({f[0].id for f in found}) == 1:
                        new = [found[0]]
                    else:
                        new = []
                        if any(f is not None for f in found):
                            names = sorted({f"{f[0].type} {f[0].id:03d}" for f in found if f is not None})
                            whys.append(f"the particle sets joined in {j.name} " + (
                                "have 3D poses from different jobs (" + ", ".join(names) + ")" if len(names) > 1
                                else "do not all have 3D poses"))
                else:
                    try:
                        n = project.job(parse_ref(nxt)[0])
                    except (KeyError, ValueError):
                        continue
                    if j.type == "Extract" and nxt == (j.params or {}).get("picks") and n.type != "TemplateMatch":
                        continue                 # (picks without poses: a picker's history is not these particles')
                    new = cands(n, stack)
                for q2, tail in new:
                    if q2.id not in have:
                        have.add(q2.id)
                        res.append((q2, [j] + tail))
        memo[j.id] = res
        return res

    out = cands(job, frozenset())
    if out and _own_poses(project, job, reg) is not None:
        out = [(out[0][0], [])]                  # (held or named by the job itself: no way to say)
    return out, ("" if out else (whys[0] if whys else ""))


_UID_CACHE: dict = {}


def _table_uids(project: Project, job: Job) -> np.ndarray | None:
    """The sorted uids of a job's particle table (a Select: its chosen ones), None when it has none yet. Kept per
    version of the table's index (a card per candidate asks for the same tables)."""
    ix = os.path.join(job.path, "particles", "index.json")
    try:
        st = os.stat(ix)
    except OSError:
        return None
    key = (ix, st.st_mtime_ns, st.st_size)
    if key not in _UID_CACHE:
        if len(_UID_CACHE) > 64:
            _UID_CACHE.clear()
        _UID_CACHE[key] = _uids(project, job)
    return _UID_CACHE[key]


def poses_classes(project: Project, job: Job, q: Job) -> tuple:
    """The classes (1-based) of poses job q that the particles of a particle job belong to, traced by uid through
    whatever lies between them (a selection of 2D classes of the particles of one ab initio model is still that
    model's particles). () when it cannot be traced: a table not there yet, no class column, no particle found."""
    a = _table_uids(project, job)
    if a is None or not len(a):
        return ()
    try:
        t = project.table(q, "particles")
        if "cls" not in t.columns:
            return ()
        d = t.read(["uid", "cls"])
    except (OSError, ValueError, KeyError):
        return ()
    m = np.isin(np.asarray(d["uid"], np.int64), a)
    if not m.any():
        return ()
    return tuple(int(k) + 1 for k in np.unique(np.asarray(d["cls"])[m]) if int(k) >= 0)


def poses_coverage(project: Project, job: Job, q: Job) -> tuple[int, int] | None:
    """(particles of a particle job that have a pose in poses job q, its particles), None when either table is not
    there yet (a job still to run)."""
    a, b = _table_uids(project, job), _table_uids(project, q)
    if a is None or b is None:
        return None
    return int(np.isin(a, b, assume_unique=True).sum()), len(a)


POSES_COVER_MIN = 0.9      # the share of a job's particles that must have a pose in a poses job found upstream for it
# to be the default (a refinement leaves a few particles out: duplicates, the worst-fitting share). Under it the job
# is made without poses unless the poses input names them: a default that drops most of the particles is no default.


def poses_ranked(project: Project, job: Job, reg: dict | None = None, c: list | None = None) -> list:
    """The poses jobs found upstream of a particle job that can be its default, best first: [(poses job, path)].
    First those with a pose for every particle (nearest first), then those whose tables are not there yet (a chain
    made ahead of its runs: nearest first), then those covering at least POSES_COVER_MIN of the particles (most
    first). One covering less is not in the list. A job that holds or names its poses itself: that one."""
    if c is None:
        c = poses_candidates(project, job, reg)[0]
    if not c or not c[0][1]:
        return list(c[:1])
    full, unknown, part = [], [], []
    for q, path in c:
        cov = poses_coverage(project, job, q)
        if cov is None or not cov[1]:
            unknown.append((q, path))
        elif cov[0] == cov[1]:
            full.append((q, path))
        elif cov[0] >= POSES_COVER_MIN * cov[1]:
            part.append((cov[0], q, path))
    part.sort(key=lambda x: -x[0])
    return full + unknown + [(q, path) for _, q, path in part]


def _catalog_token(project) -> tuple:
    """What changes when the catalog is written: its file and its write-ahead log."""
    import time
    out = [id(getattr(project, "rows", None))]
    try:
        for f in (project.db_path, str(project.db_path) + "-wal"):
            try:
                st = os.stat(f)
                out += [st.st_mtime_ns, st.st_size]
            except OSError:
                out.append(None)
    except AttributeError:
        out.append(time.monotonic_ns())
    return tuple(out)


def poses_of(project: Project, job: Job, reg: dict | None = None) -> Job | None:
    """The job whose 3D poses go with a particle job (the one rule of every job, chooser and Next step): the job
    itself, the job it names, or the nearest job upstream that has them, found through jobs that leave 3D poses valid
    (2D classifications and selections of them, subsets, extractions of the same particles: the table in
    poses_lineage). None: no 3D poses anywhere upstream."""
    return poses_lineage(project, job, reg)[0]


def poses_inherited(project: Project, job: Job, reg: dict | None = None) -> list:
    """The jobs between a particle job and the 3D poses found for it upstream (nearest first: the job itself, ...),
    empty when it holds or names its poses itself or has none: such poses are a default start, never the job's own
    alignment (jobinputs.apply leaves them out when another reference map was given; the form's cards name the way)."""
    q, path, _ = poses_lineage(project, job, reg)
    return path if q is not None else []


def poses_via_text(path: list) -> str:
    """ " via Select 093, Class2D 092" for the jobs passed (the chosen job itself left out)."""
    via = [j for j in path[1:]]
    return (" via " + ", ".join(f"{j.type} {j.id:03d}" for j in via)) if via else ""


def no_poses_text(project: Project, job: Job, reg: dict | None = None) -> str:
    """Why a particle job has no 3D poses, for a refusal: nothing upstream holds any, or a join of sets that differ."""
    q, _, why = poses_lineage(project, job, reg)
    if q is not None:
        return ""
    if why:
        return f"{job.name} has none of its own, and {why}"
    return f"{job.name} has none, and no job its particles came from has any (2D class poses are not 3D poses)"


DRAW_FIXED = ("Select", "ParticleSets")     # particle jobs whose set never changes once made (an extraction may grow)


def ab_drew(project: Project, job: Job) -> bool:
    """Whether an InitialModel drew its particles at random from a larger input (start "particles": at most
    max_particles, jobs._initial_model_from_particles) - or may still: not finished yet. A finished one whose input was
    not larger (summary particles_input) did not."""
    if job.type != "InitialModel" or str(job.params.get("start") or "").lower() != "particles":
        return False
    from .jobs import InitialModelSettings, settings_of
    cap = int(settings_of(job, InitialModelSettings).max_particles or 0)
    if cap <= 0:
        return False
    return job.status != "finished" or int(project.summary_of(job).get("particles_input") or 0) > cap


def _im_class_filter(project: Project, job: Job) -> bool:
    """An InitialModel on a Class2D job (or a job with 3D classes) with classes chosen in its own settings (no Select
    holds just those)."""
    if job.params.get("select") not in (None, "", 0) or not job.params.get("classes") \
            or job.params.get("class2d") in (None, "", 0):
        return False
    c = project.job(job.params["class2d"])
    return c.type == "Class2D" or has_classes(c)


def _drawn_fixed(project: Project, job: Job, reg: dict | None = None) -> Job | None:
    """The fixed particle set (DRAW_FIXED) that is exactly an InitialModel's input, when there is one: its Select, or
    the selection / join it (or its whole Class2D) was given. None for an alignment job given as the input (a
    refinement's particles: its own table, maybe fewer than the selection behind it)."""
    if _im_class_filter(project, job):
        return None
    if job.type == "InitialModel" and job.params.get("select") in (None, "", 0) \
            and job.params.get("class2d") not in (None, "", 0):
        c = project.job(job.params["class2d"])
        if c.type != "Class2D" and "images" not in type_holds(c.type, reg):
            return None
    try:
        j = images_of(project, job, reg)
    except (ValueError, KeyError):
        return None
    return j if j.type in DRAW_FIXED else None


def drawn_uids(project: Project, job: Job, reg: dict | None = None) -> np.ndarray | None:
    """Every particle uid of the input an InitialModel drew from (ab_drew): as its run recorded them
    (jobs.INPUT_UIDS), else its fixed particle set's, else its Class2D's table (in the classes chosen in its settings);
    None: not known yet (an extraction given directly, which may grow, before the job ran)."""
    from .jobs import input_uids_of
    u = input_uids_of(job)
    if u is not None:
        return u
    j = _drawn_fixed(project, job, reg)
    if j is not None:
        return _uids(project, j)
    if job.params.get("class2d") in (None, "", 0):
        return None
    c = project.job(job.params["class2d"])
    if job.params.get("select") in (None, "", 0) and c.status == "finished" and (
            c.type == "Class2D" or has_classes(c) or "images" not in type_holds(c.type, reg)):
        # a finished classification or alignment job: its own particles in the classes chosen (not the larger image job
        # behind it: a refinement queued on the InitialModel before it ran would take the other classes too)
        from .jobs_initial import input_particle_uids
        return input_particle_uids(project, c, _class_list(job.params.get("classes")))
    return None


def _whole_job(project: Project, v) -> int | None:
    """The job id a particles parameter names when it names one whole job (no class, not a list), else None."""
    if v in (None, "", 0) or isinstance(v, (list, tuple)):
        return None
    try:
        j, k = parse_ref(v)
        return None if k else project.job(j).id
    except (TypeError, ValueError, KeyError):
        return None


def whole_class2d_of(project: Project, q: Job, c: Job, im: Job) -> bool:
    """Whether InitialModel q's input c is a Class2D of the whole images job im with no classes chosen in q: it holds
    every particle of im, not a subset, so it counts as im itself (jobinputs_apply._pending_model_input,
    model_input_scope)."""
    return c.type == "Class2D" and not q.params.get("select") and not _class_list(q.params.get("classes")) \
        and _whole_job(project, c.params.get("particles")) == im.id


def model_input_scope(project: Project, pj: Job, qj: Job | None, reg: dict | None = None) -> np.ndarray | None:
    """search_new at a finished InitialModel's poses (jobs_refine3d._with_unposed) with the model's own images job as
    the particles: the uids the model was given (its record, jobs.INPUT_UIDS), so the particles a refinement or
    classification behind the model left out never join. Only for a model that ran from particles AND was given a
    subset of that images job: a capped draw (ab_drew), or an input other than the images job (a refinement, the
    classes of a classification; a whole Class2D of the images job with no classes chosen counts as the images job:
    whole_class2d_of, as _pending_model_input). This is how a refinement made while the model or its input was still
    queued is bound (make_drawn could not make the Select of a set not known yet; apply turns search_new on). None: no
    limit, as before - other poses or particles, a model from 2D classes, an uncapped model on the images job itself
    (later particles of a growing extraction join), or no record. A model whose summary lacks INPUT_RECORD ran on an earlier
    version (INPUT_UIDS written only when it drew, the same file): no limit, as that version did. Its whole input,
    not the model's table: an uncapped model's own duplicate removal (or a micrograph made again) leaves some of the
    input out of its table, and search_new takes them back as particles without a pose (a refinement made after the
    model ran, search_new off, does not)."""
    if qj is None or pj is None or qj.type != "InitialModel" or qj.status != "finished":
        return None
    from .jobs import INPUT_RECORD, input_uids_of
    if not project.summary_of(qj).get(INPUT_RECORD):
        return None
    u = input_uids_of(qj)
    if u is None:
        return None
    try:
        im = images_of(project, qj, reg)
        if im.id != pj.id:
            return None
        c = project.job(qj.params.get("select") or qj.params["class2d"])
        if (c.id == im.id or whole_class2d_of(project, qj, c, im)) and not ab_drew(project, qj):
            return None
    except (ValueError, KeyError, OSError):
        return None
    return np.asarray(u, np.int64)


def drawn_from(project: Project, job: Job, reg: dict | None = None) -> Job | None:
    """The particle job holding exactly the input an InitialModel drew from (ab_drew): its fixed particle set, or the
    Select made for it (params drawn_for: drawn_select). A refinement given it with the InitialModel's poses takes every
    particle, the drawn ones from their poses, the rest searching all orientations first (search_new: jobinputs.apply
    sets it unless given). None: no draw, or no such job yet."""
    if not ab_drew(project, job):
        return None
    j = _drawn_fixed(project, job, reg)
    if j is not None:
        return j
    rows = project.rows if hasattr(project, "rows") else project.jobs()
    want = None
    for r in rows[(rows["type"] == "Select") & (rows["status"] == "finished")].itertuples():
        if json.loads(r.params).get("drawn_for") == job.id:
            if want is None:
                want = drawn_uids(project, job, reg)
            sel = project.job(int(r.id))
            u = _uids(project, sel)
            if want is not None and u is not None and np.array_equal(u, np.unique(want)):
                return sel                          # (one made for an earlier run of it as itself: other particles)
    return None


def drawn_select(project: Project, job: Job, reg: dict | None = None) -> tuple[Job | None, bool]:
    """drawn_from, or a Select of drawn_uids made now (from the extraction / selection the input's images are in;
    params drawn_for) when the input is not a fixed set: an unfiltered Class2D's extraction may have grown since, a
    Class2D's chosen classes are in no job. Returns (job or None, made here)."""
    j = drawn_from(project, job, reg)
    if j is not None or not ab_drew(project, job):
        return j, False
    u = drawn_uids(project, job, reg)
    if u is None or not len(u):
        return None, False
    c = project.job(job.params["class2d"])
    src = images_of(project, c, reg)
    # (no lineage edge to the InitialModel: the Select holds its own particles, and must not keep it from being
    # deleted; params drawn_for is the link, checked against its particles when reused)
    sel = project.select(src, u, f"input_of_{job.id:03d}", note=f"the {len(u):,} particles {job.name} drew "
                         "max_particles from at random")
    project.update_params(sel, drawn_for=job.id)
    return project.job(sel.id), True


def make_drawn(project: Project, spec, inputs: dict, settings: dict, reg: dict | None = None,
               plan: dict | None = None) -> tuple[dict, list]:
    """jobs.new_job's step after make_join: a job with search_new (Refine3D, HeteroRefine) given an InitialModel that
    drew max_particles at random as its particles (poses its own or not given) takes the particles of its whole input
    instead (drawn_select: the fixed set, or a Select made for it) at the InitialModel's poses - unless search_new is
    given off. Returns (inputs, jobs made here: undo_join removes them when the job cannot be made). plan (a dict,
    check_job): nothing made; a Select that new_job would make is described in it instead."""
    reg = reg or _reg()
    if "search_new" not in _fields(spec) or not _truthy(settings.get("search_new", True)) \
            or not _truthy(settings.get("global_search", True)):     # (HeteroRefine: newcomers get poses only there)
        return inputs, []
    pin = next((i for i in spec.inputs if i.kind == "particles" and not i.many and not i.setting), None)
    qin = next((i for i in spec.inputs if i.kind == "poses"), None)
    v = (inputs or {}).get(pin.name) if pin is not None else None
    if v in (None, "", 0) or qin is None or join_list(v) is not None:
        return inputs, []
    jr, k = parse_ref(v)
    if k:
        return inputs, []
    try:
        j = project.job(jr)
    except KeyError:
        return inputs, []
    q = inputs.get(qin.name)
    if not ab_drew(project, j) or q not in (None, "", 0) and project.job(parse_ref(q)[0]).id != j.id:
        return inputs, []
    if plan is not None:                            # (check_job: nothing written - what new_job would take)
        sel = drawn_from(project, j, reg)
        if sel is None:
            u = drawn_uids(project, j, reg)
            if u is not None and len(u):
                plan.update(particles=int(len(u)), of=j.name, select="made with the job")
            return inputs, []
        made = False
    else:
        sel, made = drawn_select(project, j, reg)
    if sel is None or sel.id == images_of(project, j, reg).id:
        return inputs, []                           # (its own fixed set: apply resolves it as it is)
    ins = dict(inputs)
    ins[pin.name], ins[qin.name] = sel.id, j.id
    if "reference" in {i.name for i in spec.inputs} and ins.get("reference") in (None, "", 0):
        ins["reference"] = j.id
    return ins, [sel.id] if made else []


def refinement_behind(project: Project, job: Job, reg: dict | None = None) -> tuple[Job, int] | None:
    """The refinement whose poses and half maps go with a particle job, and its class (0: none): a CtfRefine's / Polish's
    own, a Select's of such a job or of a refinement (of a job with classes: one chosen class, the half maps are per
    class). None: no such refinement (an Extract has no poses; Class2D shifts belong to no map)."""
    reg = reg or _reg()
    j = job
    for _ in range(12):
        if j.type in ("CtfRefine", "Polish"):
            if j.params.get("refine") in (None, "", 0):
                return None
            jr, k = parse_ref(j.params["refine"])
            return project.job(jr), int(k or j.params.get("cls") or 0)
        if j.type == "ParticleSets":               # the poses it kept (one job's: a join of its particles, a subset)
            if j.params.get("poses") in (None, "", 0):
                return None
            src = project.job(j.params["poses"])
            if not {"poses", "map"} <= holds(project, src, reg):
                return None
            ks = j.params.get("poses_classes") or []
            return (src, 0) if not has_classes(src) else (src, int(ks[0])) if len(ks) == 1 else None
        if j.type != "Select" or j.params.get("source") in (None, ""):
            return None
        src = project.job(j.params["source"])
        if {"poses", "map"} <= holds(project, src, reg):
            if not has_classes(src):
                return src, 0
            ks = j.params.get("classes") or []
            return (src, int(ks[0])) if len(ks) == 1 else None
        j = src
    return None


def resolve_particles(project: Project, ref, reg: dict | None = None) -> dict:
    """A particles input's reference -> dict(job (chosen), images, poses (or None), classes (1-based tuple))."""
    reg = reg or _reg()
    jref, cls = parse_ref(subset_ref(project, ref))
    job = project.job(jref)
    from .tomo_class2d import TOMO_PARTICLE_JOBS, TOMO_SELECTION_JOBS, is_tomo
    if job.type in TOMO_PARTICLE_JOBS or (job.type in TOMO_SELECTION_JOBS and is_tomo(project, job)):
        # tilt-stack particles (Class2D: tomo_class2d.TomoSource; Modes3D: tomo_modes - its poses the tomo job's)
        return dict(job=job, images=job, poses=None, classes=(cls,) if cls else ())
    if cls and not has_classes(job):
        raise ValueError(f"{job.name} has no classes (asked for class {cls})")
    if "images" not in type_holds(job.type, reg) and "poses" not in type_holds(job.type, reg):
        raise ValueError(f"{job.name} holds no particles")
    if _empty(project, job):
        from .miclimits import no_particles_message
        raise ValueError(no_particles_message(project, job))
    return dict(job=job, images=images_of(project, job, reg), poses=poses_of(project, job, reg),
                classes=(cls,) if cls else ())


def join_list(v) -> list | None:
    """The references given for one input as a list of distinct strings in their order (a list, or text with commas
    / spaces: "12, 15"); None for a single reference (a number, "25:2", a Job)."""
    if isinstance(v, (list, tuple)):
        L = [str(x.id if isinstance(x, Job) else x).strip() for x in v]
    elif isinstance(v, str) and re.search(r"[,;\s]", v.strip()):
        L = re.split(r"[\s,;]+", v.strip())
    else:
        return None
    return list(dict.fromkeys(x for x in L if x not in ("", "0", "none", "None")))
def _fields(spec) -> set:
    import dataclasses
    return {f.name for f in dataclasses.fields(spec.settings)}


def _truthy(v) -> bool:
    """A form / API boolean: True, "true", "1", "yes", "on"."""
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on")


def _class_list(v) -> list[int]:
    """A class setting's value as 1-based numbers: a list / tuple, "1, 3", 2, "" / 0 / None (none)."""
    if v in (None, "", 0, "0"):
        return []
    if isinstance(v, (list, tuple)):
        vals = v
    else:
        vals = [x for x in re.split(r"[\s,;]+", str(v)) if x]
    out = []
    for x in vals:
        try:
            f = float(x)
        except (TypeError, ValueError):
            raise ValueError(f"class numbers: {v!r} is not a list of whole numbers") from None
        if not f.is_integer():                      # (1.5 read as class 1 before)
            raise ValueError(f"class numbers: {x!r} is not a whole number")
        out.append(int(f))
    return out
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def resolution(summ: dict, cls: int = 0) -> float | None:
    """A job's resolution (A): the solvent-masked one, else the plain one; a class's from the class table."""
    if cls:
        row = next((c for c in class_table(summ) if int(c.get("cls", -1)) == int(cls)), None)
        return _f((row or {}).get("resolution_solvent_mask_a") or (row or {}).get("resolution_a"))
    r = _f(summ.get("resolution_solvent_mask_a") or summ.get("resolution_a"))
    if r is None and class_table(summ):
        rs = [_f(c.get("resolution_solvent_mask_a") or c.get("resolution_a")) for c in class_table(summ)]
        rs = [x for x in rs if x]
        r = min(rs) if rs else None
    return r


def _geometry(project: Project, job: Job, summ: dict, reg) -> tuple:
    """(box px, pixel size A) of a job's particles or map, from its summary or its images job's parameters."""
    box, apix = summ.get("box"), _f(summ.get("apix"))
    if box and apix:
        return int(box), apix
    try:
        im = images_of(project, job, reg)
        e = im if im.type in ("Extract", "Polish", "CtfRefine", "Subtract", "SubParticles") else project.ancestor(
            im, ("Extract", "Polish", "CtfRefine", "Subtract", "SubParticles"))
        if e is not None:
            return int(e.params.get("box") or 0) or None, _f(e.params.get("out_apix"))
    except (ValueError, KeyError):
        pass
    return (int(box) if box else None), apix


def _ang(r):
    return f"{r:.2f} Å" if r else ""


def _empty(project, job) -> bool:
    """A finished job whose summary says it holds no particles (an Extract's count 0 or None: no particle table)."""
    if job.status != "finished":
        return False
    s = project.summary_of(job)
    return s.get("particles") == 0 or (job.type == "Extract" and "particles" in s and not s["particles"])


def _uids(project: Project, job: Job, cls: tuple = ()) -> np.ndarray | None:
    try:
        t = project.table(job, "particles")
        cols = ["uid"] + (["cls"] if cls and "cls" in t.columns else [])
        d = t.read(cols)
    except (OSError, ValueError, KeyError):
        return None
    u = np.asarray(d["uid"], np.int64)
    if cls and "cls" in d:
        u = u[np.isin(d["cls"], np.asarray(cls, int) - 1)]
    return np.unique(u)


def _filaments(project, j) -> bool:
    """Whether a job's particles are filament segments (traced by a Pick job with a filament width)."""
    try:
        pick = project.ancestor(j, ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "FilamentPick", "FilamentNet"))
    except Exception:                                   # noqa: BLE001
        return False
    return pick is not None and float(pick.params.get("filament_width_a") or 0) > 0


def selection_origin(project: Project, j):
    """The job a Select's particles were chosen from: its source, followed through Selects of Selects (a MapScore
    selection of a 2D selection is a 2D selection). None when the source is gone."""
    for _ in range(12):
        src = j.params.get("source")
        if src in (None, "", 0):
            return None
        try:
            j = project.job(src)
        except (KeyError, ValueError):
            return None
        if j.type != "Select":
            return j
    return None
