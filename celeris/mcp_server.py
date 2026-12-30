# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MCP server for celeris: fast GPU 2D classification with a person or an agent in the loop.

The server keeps one dataset loaded (spectra on the GPU), so every step after `load_particles` takes
seconds to a few minutes. Class decisions are never automatic: look at `show_classes`, then call
`select_good` (`suggest_good` only proposes).

Typical flow:
  load_particles -> classify (or isac) -> show_classes -> select_good -> [assign | deep2d] -> export

Projects (movies -> particles; docs/project-design.md): project_open -> import_movies -> process_movies (MotionCtf,
Pick, Extract jobs, in the background) -> job_status / job_report -> [rethreshold_picks | extract_particles] ->
load_particles(<project>/jobs/NNN_extract_...) -> classify -> select_good -> save_selection -> extract_particles(
select=...) at full size.  Every job is a folder jobs/NNN_<type>_<what it holds>; running a step again with other
settings makes a new job. Heavy data (micrographs, stacks) is in data/NNN: project_disk / purge_job / rebuild_job.
Every result of a job as data: job_data (files, tables, figures' series, checks ...), job_figure (a figure as a
picture and its data), micrograph_image (a micrograph with its picks).

Run:  celeris-mcp            (stdio transport; register it in your MCP client config)
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading

from mcp.server.mcpserver import Image, MCPServer

from .session import Session

def _version() -> str:
    """This installation's version for the client's server list (celeris.__version__; '' when it cannot be read)."""
    try:
        import celeris
        return str(celeris.__version__)
    except Exception:                            # noqa: BLE001 - a label, never a reason not to start
        return ""


server = MCPServer(
    name="celeris",
    version=_version(),                          # (without it the client's server list showed an empty version)
    instructions=(
        "Fast GPU 2D classification of cryo-EM particles (RELION .star, cryoSPARC .cs/.csg, or .mrcs). "
        "Load a dataset once, then classify / isac / show_classes / select_good / assign / export. "
        "Good/bad class decisions are made by you after looking at show_classes (suggest_good only proposes). "
        "Class numbers are 1-based and refer to the result they were shown for. "
        "From movies: project_open, import_movies, process_movies, job_status, job_report; an extract job folder "
        "is a valid load_particles path, and save_selection stores a 2D selection back in the project. "
        "Before processing a data set read agent_guide (also the resource celeris://docs/agent-guide); before "
        "choosing a job type call job_help(type): when to run it, when not to, what to read after it. "
        "Results as data (read numbers there, not off pictures): job_data (any result of a job: files, tables, "
        "figures' series, summary, checks, particles, micrographs, picks, FSC, classes, map), job_figure (a figure "
        "as a picture and its data), micrograph_image (a micrograph with its picks)."),
)
_session: Session | None = None
_lock = threading.Lock()  # one GPU job at a time


def _s() -> Session:
    if _session is None:
        raise RuntimeError("no dataset loaded: call load_particles first")
    return _session


def _js(d) -> str:
    return json.dumps(d, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


@server.tool()
def load_particles(path: str, diameter_a: float = 0.0, max_res_a: float = 6.0, gpus: str = "auto", subset: int = 0,
                   workdir: str = "", speed: str = "balanced", contrast: str = "auto") -> str:
    """Open particles (RELION .star, cryoSPARC .cs/.csg, or .mrc/.mrcs stack) and start streaming them to the GPU.
    path may be a Celeris Extract job folder (<project>/Extract/jobNNN).
    diameter_a: particle mask diameter in A (0: 200, or 1.25 x the particle size of an Extract job). max_res_a: finest resolution used. gpus: 'auto' or nvidia-smi
    indices like '0,2,3'. subset: random subset size for quick tests (0 = all). speed: fast|balanced (balanced = the 2D classification job's sampling).
    contrast: auto|invert|keep (protein must be white; auto decides from the particle average)."""
    global _session
    from .engine import speed_preset
    try:
        speed, preset, note = speed_preset(speed)      # "accurate": retired, the same as balanced (with a note)
    except ValueError as e:
        return _js(dict(error=str(e)))
    with _lock:
        if not workdir and os.path.isfile(os.path.join(path, "job.json")):    # a project job: keep 2D work in it
            workdir = os.path.join(os.path.abspath(path), "class2d")
        wd = workdir or os.path.join(os.path.dirname(os.path.abspath(path)), "celeris_session")
        if _session is not None:                       # the previous dataset: its loader stopped, its GPU memory freed
            _session.unload()
        _session = Session(wd, log=lambda *a: None)
        from . import gpulock
        gpulock.process_wait_s = 60.0                  # a tool call says what holds the GPUs instead of hanging
        try:
            info = _session.load(path, diameter=diameter_a or None, max_res=max_res_a, gpus=gpus, subset=subset,
                                 polarity=dict(auto=0, invert=-1, keep=1)[contrast], **preset)
        except gpulock.GpuBusy as e:
            return _js(dict(error=str(e)))
    return _js(dict(info, workdir=wd, **({"note": note} if note else {})))


@server.tool()
def release_gpus() -> str:
    """Unload the particles and give up this server's GPU slots on this machine (GPU locks: while particles are loaded,
    other jobs of the machine wait for that GPU; load_particles takes them again)."""
    with _lock:
        if _session is not None:
            _session.release_gpus()
    return _js(dict(released=True))


@server.tool()
def optimize_settings(n_classes: int = 50, subset: int = 20000, apply: bool = True) -> str:
    """Try a small grid of settings (optimize.DEFAULT_GRID: the alignment margin march_margin and solvent flattening;
    hard / soft pose is not tuned - the particle count decides it) on a random subset and keep the most reproducible
    one (two independent starts agree most). Applies the winner by default."""
    from .optimize import apply as apply_settings
    from .optimize import optimize
    with _lock:
        best, rows = optimize(_s().clf, n_classes, subset=subset, log=lambda *a: None)
        if apply:
            apply_settings(_s().clf, best)
    return _js(dict(best=best, applied=apply, trials=rows))


@server.tool()
def classify(name: str, n_classes: int = 50, seeds: int = 1, on: str = "all", search: dict | None = None) -> str:
    """2D classification into n_classes. seeds > 1 repeats it from independent starts so that per-particle
    P(good) and votes become available after select_good (more robust selection, seeds x the time).
    on: 'all' or a particle set of an earlier result, e.g. 'run1:good', 'run1:bad', 'run1:ambiguous'.
    search: alignment-search settings by name, as the Class2D job's (max_shift_a, max_trans_half, trans_div,
    max_offset_a, precenter_a, psi_step_min, psi_step_max, psi_factor, march_margin, hard_pose auto / on / off,
    trans_far_a, align both / rotation / shift / shift_membrane);
    they stay for later runs of this session."""
    from .jobs import HARD_POSE, SEARCH_KEYS, Class2DSettings, class2d_search
    from .jobspec import coerce
    bad = sorted(set(search or {}) - set(SEARCH_KEYS))
    if bad:
        return _js(dict(error=f"unknown search settings {bad} (known: {list(SEARCH_KEYS)})"))
    vals = coerce(Class2DSettings, search or {})
    class2d_search(Class2DSettings(**vals))                       # (refuses an impossible search)
    if "hard_pose" in vals:
        vals["hard_pose"] = HARD_POSE[vals["hard_pose"].strip().lower()]
    with _lock:
        return _js(_s().classify(name, K=n_classes, seeds=seeds, on=on, **vals))


@server.tool()
def isac(name: str, on: str = "all", seeds: int = 4, particles_per_class: int = 300, threshold: float = 0.6) -> str:
    """Stable groups after ISAC (Yang et al. 2012): repeated independent classifications; only groups whose members keep landing
    together are kept (high purity, partial coverage, ~seeds x generations classifications - slower).
    Particles that are never stable are left out (label -1)."""
    with _lock:
        return _js(_s().isac(name, on=on, seeds=seeds, particles_per_class=particles_per_class, threshold=threshold))


@server.tool()
def assign(name: str, refs: str, on: str = "all", seeds: int = 2) -> str:
    """Classify particles starting from every class/group average of result `refs` (+ free classes for views the
    references miss). The good/bad selection of `refs` carries over to the classes seeded from it."""
    with _lock:
        return _js(_s().assign(name, refs=refs, on=on, seeds=seeds))


@server.tool()
def show_classes(name: str) -> list:
    """Gallery of a result (sorted by size; tile = class number, particles, share, confidence; selected-good
    classes outlined in green) plus the per-class table."""
    s = _s()
    summ = s.summary(name)
    with open(summ["gallery"], "rb") as fh:
        png = fh.read()
    return [_js(summ), Image(data=png, format="png")]


@server.tool()
def suggest_good(name: str) -> str:
    """Automatic proposal of good classes (2-cluster split on confidence/resolution, dots excluded). NOT applied:
    review show_classes and call select_good."""
    return _js(dict(result=name, suggested_good=_s().suggest(name)))


@server.tool()
def select_good(name: str, classes: list[int]) -> str:
    """Mark classes (1-based numbers from show_classes) as good; every other class becomes bad."""
    return _js(_s().select(name, good=classes))


@server.tool()
def particle_sets(name: str, min_p: float = 0.5) -> str:
    """Counts of good / ambiguous / bad particles for a result with a selection, at P(good) >= min_p."""
    sets = _s().sets(name, min_p)
    return _js({k: int(len(v)) for k, v in sets.items()})


@server.tool()
def export(name: str, outdir: str, min_p: float = 0.5, fmt: str = "auto") -> str:
    """Write good / ambiguous / bad particle sets with their 2D alignments: .star (RELION input) or .cs/.csg
    (cryoSPARC input); fmt = auto | star | cs."""
    with _lock:
        return _js(_s().export(name, outdir, min_p=min_p, fmt=fmt))


@server.tool()
def status() -> str:
    """Loaded dataset, GPUs and stored results."""
    if _session is None or _session.clf is None:
        return _js(dict(loaded=False))
    s = _session
    return _js(dict(loaded=True, path=s.path, particles=s.clf.N, loaded_so_far=s.clf._n_loaded,
                    gpus=[str(d) for d in s.clf.devs], workdir=s.workdir,
                    results={k: dict(kind=r.kind, particles=int(len(r.idx)), classes=int(len(r.images)),
                                     selected=r.good is not None) for k, r in s.results.items()}))


# ----------------------------------------------------------------------------------------------- projects
_project = None
_bg: dict = {}            # (project root, job name) -> dict(thread, progress, error, project): a job name is unique
                          # in its project only - keyed by name alone, a job of another project replaced its record


def _bg_key(prj, name: str) -> tuple:
    return (os.path.realpath(prj.root), name)


def _p():
    if _project is None:
        raise RuntimeError("no project open: call project_open first")
    return _project


@server.tool()
def project_open(path: str) -> str:
    """Open (or create) a processing project directory. Returns its jobs with their key numbers."""
    global _project
    from .project import Project
    _project = Project(path)
    return _js(_project.summary())


@server.tool()
def import_movies(pattern: str, root: str = "", label: str = "") -> str:
    """Register movies matching a glob pattern (e.g. '/data/session1/**/*.tif') in a new Import job. root: the
    folder whose sub-directories are kept in output names (default: the movies' common parent)."""
    import glob
    paths = sorted(glob.glob(pattern, recursive=True))
    if not paths:
        raise ValueError(f"no files match {pattern}")
    job = _p().import_movies(paths, root=root, label=label)
    return _js(dict(job=job.name, movies=len(paths), first=paths[0]))


def _background(prj, jobs, movie_ids=None):
    """Run the movie pipeline on jobs of prj (the project the tool made them in - never _p() again here: tools run on
    worker threads, and a project_open between would file them under another project) on a background thread."""
    from .pipeline import finish, run
    key = jobs[-1].name
    st = _bg[_bg_key(prj, key)] = dict(done=0, of=None, error=None, jobs=[j.id for j in jobs], started=__import__("time").time(),
                         project=prj)

    def work():
        from .gpulock import chain, release_process_holds
        from .scheduler import own_hold
        try:
            with _lock:
                hold = own_hold(prj, jobs[0], log=lambda *a: None)     # the machine's GPU ledger, as other jobs
                try:
                    tok = getattr(hold, "token", None)
                    with chain(tok) if tok is not None else contextlib.nullcontext():
                        st["result"] = run(prj, jobs, movie_ids=movie_ids, log=lambda *a: None,
                                           progress=lambda n, of: st.update(done=n, of=of))
                finally:
                    if hold is not None:
                        release_process_holds(hold)
        except Exception as e:                       # visible through job_status
            st["error"] = repr(e)
            for j in jobs:
                finish(prj, j, "failed")
    st["thread"] = threading.Thread(target=work, daemon=True)
    st["thread"].start()
    return _bg_key(prj, key)                       # (its _bg key)


@server.tool()
def process_movies(movies_job: str, apix: float, dose_total: float, diameter_a: float, particle_a: float = 0.0,
                   bin: float = 1.0, gain: str = "", kv: float = 300.0, cs_mm: float = 2.7, amp_contrast: float = 0.1,
                   dark: bool = True, raw_box: int = 0, box_px: int = 0, dtype: str = "float16",
                   export: list[str] | None = None, figures: str = "sample", flip_y: bool = False,
                   region_filter: bool = False, phase_shift: str = "auto") -> str:
    """Motion correction + CTF, blob picking and extraction of an Import job's movies, as three new jobs
    (MotionCtf, Pick, Extract) run together in the background; poll job_status. apix: movie pixel size (bin 2 for
    super-resolution); dose_total e/A^2 over all frames; diameter_a: blob for picking; particle_a: longest particle
    dimension (default 1.3 x diameter) - the box is particle + CTF delocalisation unless raw_box is given;
    raw_box: the box cut from the micrograph (micrograph px); box_px: the box saved after Fourier cropping (px; the
    pixel size follows: micrograph's x raw_box / box_px; 0: no binning); export: ['relion', 'cryosparc'] to also write their files;
    figures: sample (drawn during the run: micrographs 1, 2, 5, 10, 20, 50, then every 100th, + the outliers at
    the end) | all | outliers (+ the first micrograph) | none | a number N (the first N micrographs as they are
    processed, + the outliers at the end) - any figure can be drawn later by job_report. flip_y: mirror frames in y
    (RELION's orientation of TIFF movies: its micrographs, coordinates and map hand). region_filter: the region
    network (regions.py) drops candidates on film / thick ice / edges / contamination (~2 ms per micrograph; the
    region map of each micrograph is stored with the Pick job for an overlay, pick column "region").
    phase_shift: the user states whether a phase plate was used - fit fits its shift on every micrograph, auto only
    where the movie's acquisition metadata state a plate, off never; a plate is never inferred from the images."""
    from .pipeline import (ExtractSettings, MotionSettings, PickSettings, extract_job, motion_job, pick_job)
    prj = _p()
    imp = prj.job(movies_job)
    mc = motion_job(prj, imp, MotionSettings(apix, dose_total, bin, gain, kv, cs_mm, amp_contrast, dtype=dtype,
                                             figures=figures, flip_y=flip_y, phase_shift=phase_shift))
    pj = pick_job(prj, mc, PickSettings(diameter_a, dark=dark, figures=figures, region_filter=region_filter))
    ej = extract_job(prj, pj, ExtractSettings(particle_a or 1.3 * diameter_a, raw_box=raw_box, box_px=box_px,
                                              dtype=dtype, dark=dark, export=tuple(export or ())))
    _background(prj, [mc, pj, ej])
    return _js(dict(jobs=[mc.name, pj.name, ej.name], box=ej.params["box"], particle_apix=ej.params["out_apix"],
                    note="running in the background: job_status"))


@server.tool()
def pick_particles(micrographs_job: str, diameter_a: float, templates: str = "", template_classes: list[int] | None = None,
                   threshold: float | None = None, curate: str = "", particle_a: float = 0.0, raw_box: int = 0,
                   box_px: int = 0, dark: bool | None = None, figures: str = "sample", label: str = "",
                   region_filter: bool = False, template_file: str = "") -> str:
    """Pick (and extract) the micrographs of a MotionCtf job again, in the background: a blob of diameter_a, or
    templates - a Class2D / Select job (class averages; template_classes: only these 1-based classes) or a
    Refine3D / InitialModel / HeteroRefine job (projections of its map); or template_file - an .mrcs of class averages
    (white protein, e.g. 2D of another collection of the same sample) or an .mrc map from outside the project. threshold: score (None: automatic, generous;
    template scores separate particles from background around 0.35-0.4 - check the pick figures). curate: a Curate
    job (new_job Curate) - only the micrographs it accepts are picked. region_filter: drop candidates on film /
    thick ice / edges / contamination (regions.py; the map of each micrograph is stored for an overlay, pick column
    "region"). particle_a etc.: the extraction, as in process_movies. dark: the particles are darker than the
    background (None: True, or on negative stain False - the stain defaults, stain.py, as every job made after a stain
    MotionCtf job starts from; the Extract job takes the Pick job's)."""
    from dataclasses import fields
    from .pipeline import ExtractSettings, PickSettings, extract_job, pick_job
    from .stain import defaults as stain_defaults
    prj = _p()
    mc = prj.job(micrographs_job)
    names = {f.name for f in fields(PickSettings)}
    kw = {k: v for k, v in stain_defaults(prj, "Pick", {"micrographs": mc.id})["settings"].items() if k in names}
    kw.pop("region_filter", None)                    # (the tool's own default, off, as before)
    if dark is not None:
        kw["dark"] = bool(dark)
    s = PickSettings(diameter_a, **{"dark": True, **kw}, threshold=threshold, figures=figures,
                     templates=prj.job(templates).id if templates else 0, template_classes=tuple(template_classes or ()),
                     curate=prj.job(curate).id if curate else 0, region_filter=region_filter, template_file=template_file)
    pj = pick_job(prj, mc, s, label=label)
    ekw = {k: v for k, v in stain_defaults(prj, "Extract", {"picks": pj.id})["settings"].items()
           if k in {f.name for f in fields(ExtractSettings)}}
    ej = extract_job(prj, pj, ExtractSettings(particle_a or 1.3 * diameter_a, raw_box=raw_box, box_px=box_px,
                                              dark="pick", **ekw))
    _background(prj, [pj, ej])
    return _js(dict(jobs=[pj.name, ej.name], box=ej.params["box"], particle_apix=ej.params["out_apix"],
                    note="running in the background: job_status"))


@server.tool()
def extract_particles(picks_job: str, particle_a: float, raw_box: int = 0, box_px: int = 0,
                      dtype: str = "float16", dark: bool | None = None, select: str = "",
                      export: list[str] | None = None,
                      label: str = "", recenter: str = "") -> str:
    """A new Extract job from a Pick job's kept picks (another box, binning or precision; micrographs are read
    from disk). Boxes in pixels: raw_box, cut from the micrograph (micrograph px; 0: automatic, the particle + its
    CTF spread), box_px, saved after Fourier cropping (0: raw_box, no binning). select: a Select job
    (save_selection) - extract only its particles. recenter: a 2D / 3D job that aligned particles of these picks -
    each particle cut at its aligned centre. dark: the particles are darker than the background (None: as the Pick
    job found them, the Extract setting's own default - a fixed True inverted the particles of a Pick made with
    dark False, negative stain, with no message). label: the descriptive part of the folder name (default: boxes,
    pixel size, precision, selection)."""
    from .pipeline import ExtractSettings, extract_job
    prj = _p()
    ej = extract_job(prj, prj.job(picks_job), ExtractSettings(particle_a, raw_box=raw_box, box_px=box_px,
                                                             dtype=dtype, dark="pick" if dark is None else bool(dark),
                                                             export=tuple(export or ()),
                                                             select=prj.job(select).id if select else 0,
                                                             recenter=prj.job(recenter).id if recenter else 0),
                     label=label)
    _background(prj, [ej])
    return _js(dict(job=ej.name, raw_box=ej.params.get("src_box"), box=ej.params["box"], particle_apix=ej.params["out_apix"],
                    box_a=ej.params["box_a_used"]))


def _background_job(job, fn, prj):
    """Run fn() (one particle job: Class2D, InitialModel, Refine3D, Polish) on a background thread, one GPU job at a
    time; progress and errors through job_status. prj: the project the tool made the job in (as _background)."""
    st = _bg[_bg_key(prj, job.name)] = dict(done=0, of=None, error=None, jobs=[job.id],
                                            started=__import__("time").time(), project=prj)

    def work():
        try:
            with _lock:
                st["result"] = fn()
        except Exception as e:
            st["error"] = repr(e)
            prj.set_status(job, "failed", dict(error=repr(e)))
    st["thread"] = threading.Thread(target=work, daemon=True)
    st["thread"].start()
    return job.name


@server.tool()
def job_types(job_type: str = "") -> str:
    """The job types this version can run. job_type "": every type in short - type, name, what it does, its inputs
    (and the job types each accepts), how many settings it has and `use_when` (job_help gives one type's guidance in
    full). job_type given (a type, e.g. "Refine3D", or its Python method name): that type in full - inputs, every
    setting with its kind, default, level and help, figures, what its result holds, and `when`. new_job makes any of
    them; the specific tools (classify_job, refine3d, ...) are shortcuts for the common settings."""
    from . import uimeta
    from .api import _registry, _spec_of
    from .jobguide import when
    from .jobspec import describe
    if str(job_type).strip():
        try:
            sp = _spec_of(job_type)
        except ValueError:
            return _js(dict(error=f"unknown job type {job_type!r}: job_types() lists them"))
        d = uimeta.annotate([describe(sp)])[0]       # the forms' help (the code's own comment is not sent: it holds
        for f in d["settings"]:                      # the evidence of a default, which is for the wiki and records)
            f.pop("code_help", None)
        return _js(dict(d, when=when(sp.type)))
    out = []
    for t, sp in _registry().items():                # (the movie jobs too: new_job makes them)
        d = describe(sp)
        w = when(t) or {}
        out.append(dict(type=t, name=uimeta.display_name(t), title=d["title"],
                        inputs=[dict(name=i["name"], types=i.get("types", []), optional=bool(i.get("optional")))
                                for i in d["inputs"]],
                        settings=len(d["settings"]), use_when=w.get("use_when", "")))
    return _jsc(out)


@server.tool()
def job_help(job_type: str) -> str:
    """When to run a job type and when not to, before choosing it: {type, name, maturity, hidden, hidden_settings ({setting:
    why}: research options left off the New job form because their record says they did not help), hidden_choices
    ({setting: {value: why}}: choices left off its list for the same reason), when: {use_when,
    skip_when, before (inputs and prerequisites), after (what to read in its result and the usual next step),
    pitfalls}, needs, typical, presets, guide}. Movie jobs (Import, MotionCtf, Pick, Extract ...) included. The
    decisions it names as the user's (symmetry, class choices) stay the user's. agent_guide has the procedure per
    pipeline."""
    from . import uimeta
    from .jobguide import when
    from .jobpresets import BUILTIN, when_of
    from .mdpage import guide_links
    if when(job_type) is None and job_type not in uimeta.TYPES:      # "refine3d", "motion_ctf", the plain name: the
        try:                                                         # type, as the Python API reads them
            from .api import _spec_of
            job_type = _spec_of(job_type).type if str(job_type).strip() else job_type
        except ValueError:
            pass
    w = when(job_type)
    if w is None and job_type not in uimeta.TYPES:
        return _js(dict(error=f"unknown job type {job_type!r}: job_types lists them"))
    m = uimeta.TYPES.get(job_type, {})
    lv, why = uimeta.maturity(job_type)
    return _js(dict(type=job_type, name=uimeta.display_name(job_type), maturity=lv, maturity_why=why,
                    hidden=uimeta.HIDDEN.get(job_type), hidden_settings=uimeta.HIDDEN_SETTINGS.get(job_type, {}),
                    hidden_choices=uimeta.HIDDEN_CHOICES.get(job_type, {}),
                    when=w, needs=m.get("needs", ""),
                    typical=m.get("typical", ""), presets=[dict(name=p["name"], when=when_of(p))
                                                            for p in BUILTIN if p["type"] == job_type],
                    **guide_links(job_type)))


def _agent_guide() -> str:
    from .jobguide import guide_text
    return guide_text()


@server.tool()
def agent_guide(section: str = "", offset: int = 0, limit: int = 20000) -> str:
    """docs/agent-guide.md, the instructions for an agent that processes a data set with Celeris: ground rules, the
    decision procedure per pipeline (single particle, negative stain, helical, tomography / subtomogram averaging,
    model building), what to read after each job, when to stop or ask the user, fair comparisons, reporting, and the
    per-job guidance. Read it before the first job. In pages: no section = the introduction and the table of contents
    (each section's id and length); section = an id or words of its title (a ## section with its ### parts, or one
    ### part, e.g. "particles" of the per-job guidance); offset / limit page through a long one (the text says where
    it continues). job_help(type) is one job type's guidance alone."""
    from .jobguide import guide_page
    return guide_page(section, offset, limit)


server.resource("celeris://docs/agent-guide", name="agent-guide", mime_type="text/markdown",
                description="Instructions for AI agents processing a data set with Celeris (docs/agent-guide.md, "
                            "~100k characters; the agent_guide tool gives it in sections).")(_agent_guide)


@server.tool()
def check_job(job_type: str, inputs: dict, settings: dict | None = None, preset: str = "") -> str:
    """Would new_job make this job? The same checks, nothing made: {ok, error (the refusal new_job would give),
    inputs as they resolve (the poses a particles input brings), settings (every value it would run with), join}.
    Call it before new_job when unsure of an input or a setting; input_candidates lists what an input can take."""
    from .jobs import check_job as _check
    prj = _p()
    try:
        if preset:
            from .jobpresets import apply
            inputs, settings, _ = apply(prj, job_type, preset, inputs, settings)
    except Exception as e:                          # noqa: BLE001
        return _js(dict(ok=False, error=str(e), type=job_type, inputs={}, settings={}, join={}))
    return _js(_check(prj, job_type, inputs, settings))


@server.tool()
def input_candidates(job_type: str, input: str) -> str:  # noqa: A002 - the input's name, as job_types lists it
    """The jobs of the open project that an input of a job type can take, newest first (the New job form's
    chooser): id, name, type, status, and what each holds (particles, box, pixel size, resolution, classes)."""
    from .jobinputs import candidates
    try:
        rows = candidates(_p(), job_type, input)
    except ValueError as e:
        return _js(dict(error=str(e)))
    return _js([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows])


@server.tool()
def next_jobs(job: str, limit: int = 6) -> str:
    """The usual next jobs after a job (the job page's Next button first): [{type, inputs, settings, why}]; pass
    one to new_job as it is (type "workflow": to apply_workflow with name = its workflow). A proposal, not a
    decision: symmetry and class choices stay the user's."""
    from .jobinputs import suggest_next
    try:
        return _js(suggest_next(_p(), job, None, limit))
    except Exception as e:                          # noqa: BLE001
        return _js(dict(error=str(e)))


def _slim(r, depth: int = 0):
    """An editor result for an agent: the model trace, coordinates and per-atom lists left out, long lists cut."""
    big = {"trace", "coords", "changed", "xyz", "queue", "geo", "atoms_xyz"}
    if isinstance(r, dict):
        return {k: _slim(v, depth + 1) for k, v in r.items() if k not in big}
    if isinstance(r, (list, tuple)):
        return [_slim(v, depth + 1) for v in list(r)[:50]]
    return r


@server.tool()
def model_edit(job: str, steps: list, save_label: str = "") -> str:
    """Edit the model of a finished Refine model / Fit model job as the Exemplar editor does, without the page
    (modeledit_api.ModelEditor). steps: [{"do": name, ...arguments}] run in order, each's result returned:
    problems {kind}, rotamer {residue, which}, pepflip / backrub {residue}, mutate {residue, to}, refine {residues,
    diameter_a}, swing {residue | residues, hinge, index} (a chain end turned about its anchor into its density),
    delete {residues}, relabel {residues | chains, chain / offset / start / occ / b}, register_scan
    {residues | chain}, shift_register {residues, shift}, fill_gap {residue, sequence}, build_here {residue | point,
    sequence, types, radius, step, max_residues} (Structor on the unbuilt density at a chain end / point, the chain
    continued step by step), missing_parts {sequence}, build_missing {sequence, which}, blobs, check_waters {level,
    delete}, find_waters {level, add}, undo, redo. Residues as "A:123" / "A123". Tools that refine are run to the end and accepted. save_label: the
    edited model saved as a new job (its name in the answer). Refused while the same job is open in the editor page
    (its editing process runs); the page does not open the job while these steps run."""
    from .modeledit_api import ModelEditor
    try:
        ed = ModelEditor(_p(), job)
    except Exception as e:                          # noqa: BLE001
        return _js(dict(error=str(e)))
    with ed:
        allowed = {"problems", "rotamer", "pepflip", "backrub", "mutate", "refine", "swing", "delete", "relabel", "register_scan",
                   "shift_register", "fill_gap", "build_here", "missing_parts", "build_missing", "blobs", "check_waters",
                   "find_waters", "undo", "redo"}
        out = []
        for st in steps or []:
            st = dict(st or {})
            name = st.pop("do", None)
            if name not in allowed:
                out.append(dict(do=name, error=f"unknown step: one of {', '.join(sorted(allowed))}"))
                break
            try:
                r = getattr(ed, name)(**st)
                out.append(dict(do=name, result=_slim(r[:30] if name == "blobs" else r)))
            except Exception as e:                      # noqa: BLE001 - reported, the steps after it not run
                out.append(dict(do=name, error=str(e)))
                break
        res = dict(steps=out)
        if save_label and not any("error" in x for x in out):
            try:
                res["saved_job"] = ed.save(save_label)
            except Exception as e:                      # noqa: BLE001
                res["save_error"] = str(e)
    return _js(res)


@server.tool()
def new_job(job_type: str, inputs: dict, settings: dict | None = None, label: str = "", lane: str | dict = "",
            resources: dict | None = None, preset: str = "", each: bool = False) -> str:
    """Make and run (in the background; job_status / job_report) a job of any type listed by job_types, e.g.
    new_job("Sharpen", {"refine": "14"}, {"mask": "auto", "local_res": true}). Settings not given take their
    defaults; unknown inputs or settings are an error. Symmetry is the user's choice, never guessed: sym not given
    starts with the symmetry of the refinement the inputs come from (said in the answer's symmetry; C1 after a
    SymExpand, none from a helical refinement). A particles
    input also takes a list of finished particle jobs with the same box and pixel size, e.g. {"particles": ["12", "15"]}:
    they are joined first (a ParticleSets job, each particle once; poses kept when all come from one job).
    lane: a compute lane's name (compute_lanes) to submit it to that cluster instead of running it here; resources:
    that job's own {queue, gpus, cpus, mem_gb, mem_per_cpu_gb, time, extra, hosts} over the lane's (job_status
    follows it). hosts: the
    nodes it may run on, any one of them (compute_lanes lists each lane's surveyed nodes and their GPUs), e.g.
    {"hosts": ["node07", "node08"]}; [] any node. lane may also be {"name": ..., <resources>}.
    preset: a settings preset of the job type by name (job_presets): its settings first, `settings` over them; what
    it could not use is in the answer's preset_notes.
    each=true with several classes for the particles input (e.g. {"particles": ["33:1", "33:2", "33:3"]}): one job per
    class instead of their join, each as if made alone (its class's particles, poses and map), all checked first and
    made all or none; they go into the project's queue (a dashboard on the project runs them)."""
    from .jobs import new_job as _new, registry
    prj = _p()
    notes = None
    if preset:
        from .jobpresets import apply
        inputs, settings, used = apply(prj, job_type, preset, inputs, settings)
        notes = used["notes"] + [f"left out: {x}" for x in used["problems"]]
    from .jobinputs import with_input_symmetry
    sym_note = ""
    try:                                             # sym not given: the refinement's the inputs come from (each:
        if not each:                                 # every job its own, jobeach.plan)
            settings, sym_note = with_input_symmetry(prj, job_type, inputs or {}, settings)
    except (KeyError, ValueError, TypeError):        # (inputs the job's own make refuses in its words below)
        pass
    if isinstance(lane, dict):                       # {"name": ..., "hosts": [...], ...}: the lane and its resources
        resources = {**{k: v for k, v in lane.items() if k != "name"}, **(resources or {})}
        lane = str(lane.get("name") or "")
    if each:
        from .jobeach import queue_each
        from . import audit
        on_lane = bool(lane and lane != "local")
        with audit.making(preset=preset):
            made = queue_each(prj, job_type, inputs, settings or {}, label,
                              lane=dict(resources or {}, name=lane) if on_lane else None)
        if on_lane:                                    # submitted now, as the single job on a lane below
            from .cluster import submit_ready
            submit_ready(prj)
        made = [prj.job(j.id) for j in made]
        return _js(dict(jobs=[j.name for j in made], status=made[0].status if made else "queued",
                        each=[dict(job=j.name, status=j.status, **(dict(lane=j.params.get("lane"),
                                                                        cluster_id=j.params.get("cluster_id"))
                                                                   if on_lane else {})) for j in made],
                        **({"preset_notes": notes} if notes is not None else {}), **({"symmetry": sym_note} if sym_note else {})))
    from .livesession import queue_user_job, running_live_extract
    on_lane = bool(lane and lane != "local")
    if on_lane or job_type == "Class2D" and running_live_extract(prj, inputs):
        from .cluster import submit_ready
        from . import audit
        with audit.making(preset=preset):
            j = queue_user_job(prj, job_type, inputs, settings or {}, label,
                                lane=dict(resources or {}, name=lane) if on_lane else None)
        if on_lane:
            submit_ready(prj)                              # now, if its inputs have finished (else at the next check)
        j = prj.job(j.id)
        return _js(dict(job=j.name, status=j.status, lane=j.params.get("lane"), cluster_id=j.params.get("cluster_id"),
                        **({"preset_notes": notes} if notes is not None else {}), **({"symmetry": sym_note} if sym_note else {})))
    from . import audit
    with audit.making(preset=preset):
        j = _new(prj, job_type, inputs, settings or {}, label)
    spec = registry().get(job_type)
    if spec is None:                                   # a movie job type (moviejobs.movie_registry: Import, MotionCtf,
        # Pick, Extract, ...): _new made it, but only jobs.registry() was looked in here - a KeyError after the job
        # was made, which then stayed "running" under this server's pid for ever. The queue's own runner knows them.
        if prj.job(j.id).status not in ("finished", "waiting"):        # (Import is done when made)
            from .scheduler import run_job
            _background_job(j, lambda: run_job(prj, j.id, log=lambda *a: None, auto_select=False), prj)
        j = prj.job(j.id)
        return _js(dict(job=j.name, params=j.params, **({"preset_notes": notes} if notes is not None else {}), **({"symmetry": sym_note} if sym_note else {})))

    def work():
        from .gpulock import release_process_holds
        from .scheduler import own_hold
        hold = own_hold(prj, j, log=lambda *a: None)     # the machine's GPU ledger: waits for its slots
        try:
            from .gpulock import chain
            tok = getattr(hold, "token", None)
            with chain(tok) if tok is not None else contextlib.nullcontext():
                spec.run(prj, j, log=lambda *a: None)
        finally:
            if hold is not None:
                release_process_holds(hold)
    _background_job(j, work, prj)
    return _js(dict(job=j.name, params=j.params, **({"preset_notes": notes} if notes is not None else {}), **({"symmetry": sym_note} if sym_note else {})))


@server.tool()
def empiar_entry(entry: str, folder: str = "", files: str = "", exclude: str = "", first_n: int = 0) -> str:
    """A public EMPIAR entry (e.g. "10204"), read from EBI: its title, image sets and what EMPIAR / the linked EMDB
    entry state (pixel size, voltage, Cs, total dose, detector; each value with its source - check them, never a
    symmetry or a particle size), plus one folder of its files (folder, "" = the top). With files (folders or patterns,
    comma-separated; exclude, first_n as download_empiar), what that selection comes to: files, movies, bytes."""
    from . import empiar as emp
    eid = emp.entry_id(entry)
    out = dict(info=emp.entry_info(eid), listing=emp.listing(eid, folder))
    if files or exclude or first_n:
        sp = lambda v: tuple(x.strip() for x in v.split(",") if x.strip())     # noqa: E731
        sel = emp.select(eid, sp(files), sp(exclude), int(first_n))
        out["selection"] = dict(files=len(sel["files"]), movies=sel["movies"], bytes=sel["bytes"],
                                approx=sel["approx"], first=[i.path for i in sel["files"][:30]])
    return _js(out)


@server.tool()
def download_empiar(entry: str, files: str = "", exclude: str = "", first_n: int = 0, dest: str = "",
                    method: str = "https", ascp: str = "", aspera_key: str = "", label: str = "") -> str:
    """Download files of a public EMPIAR entry into the open project (DownloadEMPIAR job, in a process of its own on
    the CPU: job_status follows it, stop_job / resume_job work). files: folders or patterns, comma-separated (empty:
    the whole entry - check its size with empiar_entry first); first_n: only the first N movies (with the gain and the
    small files); dest: empty = downloads/EMPIAR-<id> in the project. method https (default), ftp, or aspera with the
    user's own ascp program and key file (never fetched by Celeris). The free space is checked before anything is
    fetched. When it finishes, suggest_next gives the Import (movies folder). The dashboard's Motion & CTF form is
    filled with the pixel size, voltage, Cs and dose EMPIAR / EMDB state; new_job here does not fill them: give apix,
    kv, cs_mm and dose_total yourself (empiar_entry shows the deposited values)."""
    from . import scheduler
    prj = _p()
    st = dict(entry=entry, files=files, exclude=exclude, first_n=int(first_n), dest=dest, method=method,
              ascp=ascp, aspera_key=aspera_key)
    j = scheduler.queue_job(prj, "DownloadEMPIAR", {}, st, label)
    scheduler.start(prj, j.id, device="cpu")
    j = prj.job(j.id)
    return _js(dict(job=j.name, status=j.status, dest=j.params.get("dest_path"), params=j.params))


@server.tool()
def job_presets(job_type: str = "") -> str:
    """Settings presets (all types, or one): built-in ones (each value justified by a measurement in the code), the
    user's and this project's - name, scope, when (one line: what it is for), description, the settings it sets,
    settings it asks you to set yourself (ask), problems (what of a saved preset no longer applies), level
    ("experimental"). new_job(preset=name) uses one; "Default" (or none) is the job's defaults. A job type with no
    preset listed needs none: its defaults are the measured choice."""
    from .jobpresets import load
    prj = None
    try:
        prj = _p()
    except Exception:                                  # noqa: BLE001 - no project open: built-in and user presets
        pass
    return _js(load(job_type or None, prj))


@server.tool()
def citations(job_type: str = "", job: str = "", bibtex: bool = False) -> str:
    """The published methods, programs and data Celeris builds on, to cite in a paper: every reference (no arguments),
    those one job type rests on (job_type, e.g. 'Refine3D'; each with `when`: the setting that brings it in), or those a
    job of the open project used with its settings (job: its number or name). Each: key, short, text (full reference),
    doi, link, used_for. bibtex: BibTeX entries instead."""
    from . import citations as cit
    settings = None
    if job:
        j = _p().job(int(job) if str(job).isdigit() else job)
        job_type, settings = j.type, dict(j.params)
    try:
        refs = cit.citations(job_type or None, settings)
    except ValueError as e:
        return _js(dict(error=str(e)))
    if bibtex:
        return cit.bibtex([cit.REFS[r["key"]] for r in refs])
    return _js(refs)


@server.tool()
def issue_report(job: str) -> str:
    """A report of a job of the open project (usually a failed one) for a new issue on GitHub, as Markdown: title, the
    error and its traceback with the frame in Celeris code, the last run-log lines before it, the job's type, changed
    settings, inputs' types and GPUs, the Celeris version and install, Python / PyTorch / driver / GPUs / OS. Paths,
    user and host names, job labels, movie names, the sample record, e-mail / IP addresses and secrets are replaced
    (issuereport.py); the user should still read it before sending. job: its number or name."""
    from .issuereport import markdown
    prj = _p()
    return markdown(prj, int(job) if str(job).isdigit() else job)


@server.tool()
def job_share_report(job: str, format: str = "html", path: str = "", figures: bool = True, log: bool = False,
                     large: str = "", author: str = "", org: str = "") -> str:
    """A report of a job of the open project to share or file: cover (job, dates, machine, code version), key numbers,
    warnings, half-set record, lineage, settings (changed first, with help), results by what the job holds (micrograph
    statistics, picks, particles, 2D / 3D classes, map views, FSC set, local resolution, model validation, tilt series),
    its figures in the light theme, methods and references, files. job: a number or name, or several comma-separated
    (one combined report). format html (self-contained page; prints to a paged PDF), pdf (needs a headless Chromium),
    zip (share bundle with settings.json, preset.json, summary, figures, small result files; large: comma-separated
    paths or "all" to add maps / stacks) or json (the report's data). Returns the file written (default
    <project>/report/jobs/) or the reason a PDF could not be made."""
    from .jobreport import PdfUnavailable, export, large_files
    prj = _p()
    ids = [int(x) if x.strip().isdigit() else x.strip() for x in str(job).split(",") if x.strip()]
    try:
        out = export(prj, ids if len(ids) > 1 else ids[0], format, path, figures=figures, log=log, large=large,
                     author=author or None, org=org or None)
    except PdfUnavailable as e:
        return _js(dict(error=str(e)))
    big = [f for i in ids for f in large_files(prj, i)]
    return _js(dict(path=out, size=os.path.getsize(out),
                    large_not_included=[] if format != "zip" or large == "all" else
                    [dict(path=f["path"], size=f["size"]) for f in big if f["path"] not in large.split(",")][:40]))


@server.tool()
def save_preset(job_type: str, name: str, settings: dict, description: str = "", scope: str = "user") -> str:
    """Save a settings preset of a job type (the settings it sets; none naming a job). scope "user": every project of
    this user; "project": only the open one. Saving under an existing name of the user's replaces it. Only on the
    user's request: presets are the user's."""
    from .jobpresets import save
    prj = _p() if scope == "project" else None
    return _js(save(job_type, name, settings, description, scope=scope, project=prj))


@server.tool()
def star_micrograph(stem: str, on: bool = True, tags: list[str] | None = None, note: str = "") -> str:
    """Star a micrograph of the open project (its movie stem) - or take its star off (on=False) - with optional tags
    ("publication", "picking", "example" or the user's own) and a note. Stars belong to the project: every dashboard
    page with that micrograph shows them; new_job("Starred", {}) makes a micrograph set of them. Only on the user's
    request: stars are the user's choices."""
    from . import stars
    prj = _p()
    if not on:
        return _js(dict(unstarred=stars.unstar(prj, stem)))
    return _js(stars.star(prj, stem, tags=tags, note=note or None))


@server.tool()
def starred_micrographs(tags: list[str] | None = None) -> str:
    """The open project's starred micrographs (oldest first): stem, tags, note, the job whose page it was starred on,
    when (tags: only those with one of these; "untagged": those without)."""
    from . import stars
    return _js(stars.table(_p(), tags))


@server.tool()
def purge_plan(job: str, below: int = -1, outside: bool = False, n: int = 0, raw: bool = False) -> str:
    """The dry run of purging micrographs from a finished Best micrographs job: those with fewer than `below` good
    particles (-1: the job's purge_below) and, with outside, every one outside the best n (0: the job's set). Says how
    many micrographs, the good particles they hold, the files and bytes it would move, what it would refuse and why
    (raw: the raw movies too). Nothing moves."""
    from .bestmics import purge_plan as plan
    return _js(plan(_p(), job, None if below < 0 else below, outside, n or None, raw=raw))


@server.tool()
def purge_micrographs(job: str, confirm: int, below: int = -1, outside: bool = False, n: int = 0, raw: bool = False) -> str:
    """Move the files of the micrographs purge_plan names (same arguments) into a quarantine, Purged/<tag>/ with a
    manifest; nothing is deleted. confirm: the number of micrographs the user agreed to, exactly purge_plan's
    "micrographs" - otherwise nothing moves. Only on the user's explicit request, after showing them purge_plan."""
    from .bestmics import purge
    return _js(purge(_p(), job, confirm, None if below < 0 else below, outside, n or None, raw=raw))


@server.tool()
def restore_purge(tag: str) -> str:
    """Put a quarantine's files back where they were (storage.restore); its micrographs are no longer purged."""
    from .storage import restore
    return _js(restore(_p(), tag))


@server.tool()
def sample(component: str = "", kind: str = "") -> str:
    """The open project's sample (what the particles are; Project > Sample in the dashboard): identity, components
    (sequences, chains, copies, masses), ligands, the symmetry the user stated, size, references (PDB / EMDB / UniProt
    / AlphaFold / DOI) with derived mass and volume and the choices forms offer. component: one component only (by
    name, chain id or UniProt id). kind: only the choices of one kind (size, volume, symmetry, helix, pdb, emdb,
    alphafold, uniprot, chains, components). Use the symmetry only as the user stated it: never infer one."""
    from . import sample as sm
    s = sm.read(_p())
    if kind:
        return _js(sm.choices(s).get(kind, []))
    if component:
        c = sm.component_of(s, component)
        return _js(c if c is not None else s)
    return _js(dict(sample=s, derived=sm.derived(s)))


@server.tool()
def set_sample(fields: dict) -> str:
    """Change fields of the open project's sample, only with values the user gave: name, description, organism,
    expression_system, particle_type (soluble / membrane / filament / virus / in_situ), membrane_mimetic, notes,
    components (list of {name, chains, copies, kind, sequence, uniprot, longest_a}), ligands, symmetry (only as the
    user states it), helical_rise_a, helical_twist_deg, helical_sym, longest_a, diameter_a, pdb / emdb / uniprot /
    alphafold / doi (lists), collection. Lists replace the old ones."""
    from . import sample as sm
    s = sm.update(_p(), **fields)
    return _js(dict(sample=s, derived=sm.derived(s)))


@server.tool()
def particle_format(fmt: str = "") -> str:
    """The open project's particle-stack format: "mrcs" (MRC float16, the default), "int8" (Celeris's compact .npy,
    half the size) or "int8-zstd" (.i8z, about 2.6x smaller); maps measured equal. fmt given: set it, only when the user asks - it applies to jobs made from now
    on (Extract, Polish, CtfRefine corrected stacks, Subtract, SubParticles, ImportParticles copies, ParticleSets
    written stacks); jobs already made keep theirs; exports to RELION / cryoSPARC are MRC."""
    from . import particlestore as ps
    if fmt:
        ps.set_project_format(_p(), fmt)
    return _js(ps.state(_p()))


@server.tool()
def fetch_sample(pdb: str = "", uniprot: str = "", emdb: str = "", alphafold: str = "", apply: bool = True) -> str:
    """Fill the open project's sample from public records (RCSB PDB, UniProt, EMDB, AlphaFold DB; ids comma-separated)
    - a network call, only on the user's request. Empty fields are filled, components added, ids appended; the
    deposited symmetry is reported in ref_info, never copied into the sample's symmetry. apply False: only shown."""
    from . import sample as sm
    r = sm.fetch(_p(), pdb=pdb, uniprot=uniprot, emdb=emdb, alphafold=alphafold, apply=apply)
    return _js(dict(filled=r["filled"], errors=r["errors"], info=r["info"], derived=r["derived"], sample=r["sample"]))


@server.tool()
def sample_fasta(fasta: str, replace: bool = False, copies: int = 0) -> str:
    """Add a FASTA text (or a file path) to the open project's sample as components - each entry a component with its
    sequence; copies and chains from the headers ('copies=N', RCSB / UniProt headers), else `copies` (default 1);
    identical entries joined. replace: the FASTA's entries replace the components. Only with sequences the user gave."""
    import os as _os
    from . import sample as sm
    txt = fasta
    if "\n" not in txt and _os.path.isfile(_os.path.expanduser(txt)):
        with open(_os.path.expanduser(txt), encoding="utf-8") as f:
            txt = f.read()
    r = sm.add_fasta(_p(), txt, replace=replace, copies=copies)
    return _js(dict(added=r["added"], updated=r["updated"], derived=r["derived"], sample=r["sample"]))


@server.tool()
def find_structures(component: str, email: str = "", pdb: bool = False, apply: bool = True) -> str:
    """Structures for one sample component's sequence - a network call, only on the user's request: AlphaFold DB
    models (identical sequence by MD5, the component's UniProt id, the RCSB sequence search; EBI BLAST of the whole
    AlphaFold DB when the user gives their e-mail) and, with pdb, deposited chains; each hit with its identity and
    coverage, best first. apply: stored in the component (the best chosen when none was) for Model from sequence."""
    from .seqfind import search_component
    r = search_component(_p(), component, email=email, pdb=pdb, apply=apply)
    return _js(dict(hits=r["hits"], errors=r["errors"], steps=r["steps"], structure=(r["component"] or {}).get("structure")))


@server.tool()
def classify_job(particles_job: str, n_classes: int = 50, max_res_a: float = 0.0, diameter_a: float = 0.0,
                 seeds: int = 1, label: str = "", preserve_rare: bool = False, settings: dict | None = None) -> str:
    """A Class2D job on the particles of an Extract, Polish or Select job, in the background (job_status; then
    job_report shows the gallery). max_res_a 0: Nyquist of the particles but not finer than 6 A; diameter_a 0: mask
    1.25 x the extraction's particle size. preserve_rare: validate small classes before replacing them and retain
    extra class candidates; slower, for rare views / particle types. settings: any other Class2D settings by name
    (job_types lists them), e.g. the alignment search {"precenter_a": -1, "max_shift_a": 40, "max_trans_half": 8} for
    picks far off their particles' centres, or {"march_margin": 10, "hard_pose": "on"} to align past the classes'
    resolution estimate (rare views at high K), or {"init_refs": "119:10,9"} to start the first classes from another
    2D job's class averages (or an .mrcs file; init_hold_iter holds them); unknown names are an error."""
    from . import jobs
    from .jobspec import coerce
    prj = _p()
    given = coerce(jobs.Class2DSettings, settings or {})
    kw = dict(n_classes=n_classes, max_res_a=max_res_a, diameter_a=diameter_a, seeds=seeds, preserve_rare=preserve_rare)
    import inspect
    defaults = {k: v.default for k, v in inspect.signature(classify_job).parameters.items() if k in kw}
    clash = [k for k in kw if k in given and kw[k] != defaults[k] and kw[k] != given[k]]
    if clash:                       # (else the keyword's value would silently replace the one in settings)
        return _js(dict(error=f"{', '.join(clash)} given twice with different values (argument and settings)"))
    kw = {k: v for k, v in kw.items() if k not in given or v != defaults[k]}     # settings win over a default argument
    from .livesession import running_live_extract
    inputs = dict(particles=particles_job)
    if running_live_extract(prj, inputs):
        return new_job("Class2D", inputs, dict(given, **kw), label)
    c = jobs.class2d_job(prj, particles_job, jobs.Class2DSettings(**dict(given, **kw)), label)
    _background_job(c, lambda: jobs.run_class2d(prj, c, log=lambda *a: None), prj)
    return _js(dict(job=c.name))


@server.tool()
def select_classes(class2d_job: str, classes: list[int], label: str = "", note: str = "") -> str:
    """A Select job with the particles of these classes (1-based, as in the gallery) of a Class2D, HeteroRefine, Class3D
    or ModeMaps (bins / clusters along modes) job; the other particles are kept as its rejected set, with kept /
    rejected class stacks and a selection figure. The user decides which classes are good: a selection proposed by an
    agent must say so in its label or note."""
    from . import jobs
    prj = _p()
    sel = jobs.select_classes(prj, class2d_job, classes, label, note)
    return _js(dict(job=sel.name, **prj.summary_of(sel)))


@server.tool()
def initial_model(class2d_job: str, sym: str = "C1", classes: list[int] | None = None, n_models: int = 1,
                  label: str = "", start: str = "auto") -> str:
    """Ab initio 3D (InitialModel job) from a Class2D job's classes (1-based; default all) and their particles, or from
    any particle job alone from a random start, no 2D run, in the background: an Extract, a Select, a refinement, a 3D
    classification or one of its classes as "job:class" (its particles only; their poses are not used; symmetry copies
    of poses - a SymExpand and jobs on it - give each particle once). Not images that are copies of one particle
    (expanded Subtract, SubParticles), nor a class of a classification still to run.
    start: auto (the particles; the 2D classes for filament segments and for n_models > 1 with 2D classes), classes
    (the 2D classes; safer at very low signal-to-noise) or particles. sym: the user's choice (C1, Cn, Dn, T, O, I) -
    never guessed."""
    from . import jobs
    prj = _p()
    st = dict(sym=sym, n_models=n_models, start=start, **({"classes": list(classes)} if classes else {}))
    m = jobs.new_job(prj, "InitialModel", {"class2d": class2d_job}, st, label)   # (new_job: "job:class", any particles
    #                                                                              job, checks - as new_job / the form)
    _background_job(m, lambda: jobs.run_initial_model(prj, m, log=lambda *a: None), prj)
    return _js(dict(job=m.name))


@server.tool()
def refine3d(particles_job: str, poses_job: str, reference_job: str = "", sym: str = "C1", n_iter: int = 10,
             global_iters: int = 0, classes: list[int] | None = None, local_reg: bool | None = None, sharpen: bool = True,
             label: str = "") -> str:
    """A Refine3D job in the background: particles of an Extract / Polish / Select job (e.g. re-centred at full box),
    starting orientations from an InitialModel, Refine3D, HeteroRefine, Class3D or ModeMaps job (matched by uid),
    starting map from reference_job (default the poses job; for a HeteroRefine / Class3D / ModeMaps, the map of the
    particles' class). classes: with such a poses job, only the particles of these 1-based classes (the user's choice). global_iters: first
    iterations that also search all orientations. local_reg: local regularisation of the references (each region weighted by its own SNR, from each half alone); not given: the Refine3D default (on), as a dashboard or new_job Refine3D. sharpen: when it
    finishes, it sharpens its own half maps with its own mask (sharpened map, B-factor, corrected FSC, local
    resolution; in the job, no separate Sharpen job). Writes FSC
    (png + json/star/xml), angular distribution, progress per iteration and per-particle diagnostics."""
    from . import jobs
    prj = _p()
    r = jobs.refine3d_job(prj, particles_job, poses_job, reference_job or poses_job,
                          jobs.Refine3DSettings(sym=sym, n_iter=n_iter, global_iters=global_iters,
                                                classes=tuple(classes or ()), sharpen=sharpen,
                                                **({} if local_reg is None else {"local_reg": bool(local_reg)})), label)
    _background_job(r, lambda: jobs.run_refine3d(prj, r, log=lambda *a: None), prj)
    return _js(dict(job=r.name))


@server.tool()
def hetero_refine(particles_job: str, poses_job: str, references: list[str], sym: str = "C1", n_iter: int = 12,
                  res_start_a: float = 20.0, global_search: bool = True, label: str = "") -> str:
    """A HeteroRefine job (heterogeneous refinement / 3D classification with alignment) in the background: the
    particles are split among the reference maps, each class refined with its own poses, half maps and FSC.
    references: one per class, job numbers ("12"), "job:class" ("25:2" = model 2 of an InitialModel, "30:3" =
    class 3 of a HeteroRefine) or "decoy" (a junk class: the first map with its phases randomised beyond 30 A, so
    particles that fit no structure gather there - a decoy reference); the same map can be given several
    times.
    global_search: every class first searches all orientations (references in different frames). The user chooses
    the classes to keep: select_classes on the job, or refine3d with classes=[...]."""
    from . import jobs
    prj = _p()
    h = jobs.hetero_refine_job(prj, particles_job, poses_job,
                               jobs.HeteroRefineSettings(references=tuple(str(r) for r in references), sym=sym,
                                                         n_iter=n_iter, res_start_a=res_start_a,
                                                         global_search=global_search), label)
    _background_job(h, lambda: jobs.run_hetero_refine(prj, h, log=lambda *a: None), prj)
    return _js(dict(job=h.name))


@server.tool()
def polish(refine_job: str, label: str = "") -> str:
    """A Polish job in the background: per-particle motion tracks and per-frame weights from the movies against the
    Refine3D job's half maps; the result is a particle job (refine3d on it with that job's poses)."""
    from .polish import PolishSettings, polish_job, run_polish
    prj = _p()
    j = polish_job(prj, refine_job, PolishSettings(), label)
    _background_job(j, lambda: run_polish(prj, j, log=lambda *a: None), prj)
    return _js(dict(job=j.name))


@server.tool()
def sharpen(refine_job: str, b_factor: float = 0.0, resolution_a: float = 0.0, mask: str = "auto", cls: int = 0,
            local_res: bool = True, label: str = "", auto_b: bool = True, fit_method: str = "empirical",
            fit_to_a: float = 0.0, local_memory_mb: float = 512.0) -> list:
    """A Sharpen job (RELION PostProcess) on a Refine3D job's half maps (or class cls of a HeteroRefine / Class3D /
    ModeMaps): corrected masked FSC (phase randomisation), automatic Guinier B-factor (b_factor 0; RELION sign, negative sharpens), FSC
    weighting and low-pass at the resolution (resolution_a 0: from the corrected FSC). mask: "auto" (the
    input job's own mask - a refinement's, the one its resolution is reported in, as its own sharpening; an imported
    map's - else made from the half maps, with a warning), "halves" (made from the half maps: threshold above their noise, round soft edge), "refine"
    (the refinement's) or a .mrc path. local_res: local resolution map, a map filtered to it, and its figure.
    auto_b=False permits manual B=0. fit_method selects empirical masked-RMS or unmasked-mean fitting (as RELION's postprocessing fits);
    fit_to_a is independent of the display low-pass. local_memory_mb bounds local-resolution batch memory.
    Returns the summary (resolutions, B-factor, fit quality, mask checks, local resolution, warnings; fsc_dip when
    the mask is too tight for the mask correction, with the unmasked resolution) and figures."""
    from .sharpen import SharpenSettings, run_sharpen, sharpen_job
    prj = _p()
    j = sharpen_job(prj, refine_job, SharpenSettings(b_factor=b_factor, resolution_a=resolution_a, mask=mask, cls=cls,
                                                     local_res=local_res, auto_b=auto_b, fit_method=fit_method,
                                                     fit_to_a=fit_to_a, local_memory_mb=local_memory_mb), label)
    with _lock:
        summ = run_sharpen(prj, j, log=lambda *a: None)
    out = [_js(dict(job=j.name, **{k: v for k, v in summ.items() if k != "fsc_corrected"}))]
    for fn in ("postprocess.png", "localres.png"):
        path = j.find(fn)
        if path:
            with open(path, "rb") as fh:
                out.append(Image(data=fh.read(), format="png"))
    return out


@server.tool()
def particle_size_survey(micrographs_job: str, n_micrographs: int = 3,
                         diameters_a: list[float] | None = None) -> list:
    """Particle size of an unknown sample from the first micrographs of a MotionCtf job: one figure with the
    micrographs (phase-flipped, low-passed, 500 A bar, circles of the candidate diameters) and, per diameter, the
    best blob picks and their average with its radial profile. Choose the diameter whose gallery shows whole,
    separated particles; then pick with it."""
    from .plots_preprocess import size_survey
    prj = _p()
    mc = prj.job(micrographs_job)
    ids = prj.micrographs(mc)["movie_id"].tolist()[:n_micrographs]
    path = os.path.join(mc.path, "size_survey.png")
    with _lock:
        r = size_survey(path, prj, mc, ids, diameters_a=tuple(diameters_a or (80, 120, 160, 220, 300)))
    with open(path, "rb") as fh:
        return [_js(dict(figure=prj.rel(path), per_diameter=r)), Image(data=fh.read(), format="png")]


@server.tool()
def rethreshold_picks(picks_job: str, threshold: float | None = None, max_std: float = 2.0, max_mean: float = 3.0,
                      label: str = "") -> str:
    """A new Pick job keeping other candidates of the same picking (score >= threshold, None = automatic per
    micrograph; max_std / max_mean reject carbon edges and thick ice). Instant: nothing is picked again. To change the
    threshold of the job itself (also a running one) use set_pick_threshold."""
    from .pipeline import rethreshold
    j = rethreshold(_p(), _p().job(picks_job), threshold, max_std, max_mean, label)
    return _js(dict(job=j.name, **_p().summary_of(j)))


@server.tool()
def set_pick_threshold(picks_job: str, threshold: float | None = None, min_ice: float | None = None,
                       choice: str = "", undo: bool = False, rules: list | None = None, fdr: float | None = None,
                       threshold_by: str | None = None) -> str:
    """The threshold of a Pick / DeepPick / FilamentNet / TemplateMatch job changed on that job (pickthreshold.py):
    its stored candidates re-flagged at once, or - a running job - before its next micrograph. threshold None =
    automatic per micrograph; min_ice = lowest P(ice) of a kept pick (None: as it is, 0: none). A finished job whose
    picks a started job (an Extract) used answers needs_choice: call again with choice "here" (the same job; the
    Extract keeps its particles) or "new" (a new picking job). undo: back to the threshold before the last change.
    rules (None: as they are, []: none): ranges on the candidates' other values, e.g. ["log_p >= 8", "search_sd <= 1.1",
    "ice_a 0..800"] - a TemplateMatch job's: snr, log_p, search_mean, search_sd, cc, defocus_offset, ctf_fit_res,
    ctf_failed, ice_ring, ice_share, ice_a. A TemplateMatch job that searched decoys (decoy_share > 0):
    threshold_by "fdr" keeps the picks by snr at the false-discovery rate fdr (e.g. 0.05) measured against its decoys,
    "z" by the z threshold (None: as it is)."""
    from . import pickthreshold as pt
    prj = _p()
    j = prj.job(picks_job)
    d = pt.undo(prj, j, choice=choice or None) if undo else pt.set_threshold(prj, j, threshold, min_ice,
                                                                             choice=choice or None, rules=rules,
                                                                             fdr=fdr, threshold_by=threshold_by)
    return _js(d)


@server.tool()
def live_session() -> str:
    """The open project's Live session in brief: the collection's state (collecting / paused / finishing / over), each
    stage's state, job and what it waits for (a stall: the session waits for you), and the newest events."""
    from . import livesession
    st = livesession.status(_p())
    keep = ("stage", "name", "state", "job", "job_status", "why", "stall", "error", "done")
    return _js(dict(collection=st.get("collection"), stages=[{k: s.get(k) for k in keep} for s in st.get("stages") or []],
                    events=(st.get("events") or [])[:15]))


@server.tool()
def live_collection_finished(finished: bool = True) -> str:
    """Tell the open project's Live session that the collection is finished (the Live page's Collection finished):
    once the last movies are taken in, 2D runs its last round, the selection becomes final and ab initio and the
    refinement run on it, also below their particle minimum (min_final). finished False takes it back. A pause
    without new movies never ends the collection by itself before the import stage's end_after_s."""
    from . import livesession
    st = livesession.collection_finished(_p(), bool(finished))
    return _js(dict(collection=st.get("collection")))


@server.tool()
def job_status(job: str = "") -> str:
    """Progress of background jobs (or one), with each job's status and key numbers (jobs on cluster lanes: their
    cluster job id and queue state too). One job: also its review state - needs_review with one reason per check that
    says the result may be wrong (a warning), and held (with the project's review gate on - off by default - a queued
    job waiting until the user marks its input as checked)."""
    prj = _p()
    from .cluster import poll, submit_ready
    try:
        submit_ready(prj)                                # cluster-lane jobs whose inputs have finished since
        poll(prj, force=True)
    except Exception:                                    # noqa: BLE001 - the status must still come back
        pass
    out = {}
    here = _bg_key(prj, "")[0]                           # (the project identity the records are keyed by)
    for key, st in list(_bg.items()):
        sp = st.get("project")
        root = key[0] if isinstance(key, tuple) else (os.path.realpath(sp.root) if sp is not None else here)
        key = key[1] if isinstance(key, tuple) else key
        if root != here:
            continue                                     # a run of a project opened before: its job numbers are not
        if job and prj.job(job).id not in st["jobs"]:    # this project's (they named this one's jobs, or raised)
            continue
        out[key] = dict(running=st["thread"].is_alive(), movies_done=st["done"], of=st["of"], error=st["error"],
                        jobs={prj.job(d).name: dict(status=prj.job(d).status, **prj.summary_of(d)) for d in st["jobs"]},
                        seconds=round(__import__("time").time() - st["started"], 1))
    if job and not out:
        j = prj.job(job)
        from .review import state as review_state
        out[j.name] = dict(status=j.status, **prj.summary_of(j))
        out[j.name]["review"] = review_state(prj, j)     # needs_review, reasons, accepted, held (review.py)
        if j.params.get("cluster_id") or j.params.get("lane"):
            out[j.name].update(lane=(j.params.get("lane") or {}).get("name"), cluster_id=j.params.get("cluster_id"),
                               cluster_state=j.params.get("cluster_where") or j.params.get("cluster_state"))
    return _js(out or prj.summary())


@server.tool()
def compute_lanes() -> str:
    """Where jobs can run: "local" (this machine) and the cluster lanes configured for the user / the project
    (docs/clusters.md), each with its kind (slurm / lsf / pbs / sge / custom), default resources and, once surveyed,
    its nodes with their GPUs (nodes: {host: "4x RTX A5000 24 GB"}; new_job resources hosts). A project's lane
    whose commands the user has not approved says so (needs_approval): nothing runs there until the user approves them
    on the dashboard or with `celeris lanes approve` - this server cannot approve them."""
    from . import lanes
    prj = _p()
    out = {"local": dict(kind="local", **lanes.local_settings())}
    for n, ln in lanes.load(prj).items():
        out[n] = {k: ln[k] for k in ("kind", "queue", "account", "gpus", "cpus", "mem_gb", "mem_per_cpu_gb", "time", "scope",
                                 "hosts")}
        sv = lanes.survey_summary(ln)                    # the nodes a job may be kept to (resources hosts)
        if sv.get("node_list"):
            out[n]["nodes"] = {x["host"]: x["label"] + (" (down)" if x["down"] else "") for x in sv["node_list"]}
        if ln.get("approval"):
            out[n]["needs_approval"] = ln["approval"]["text"]
    return _js(out)


@server.tool()
def job_report(job: str, movies: list[str] | None = None, max_figures: int = 3) -> list:
    """A job's parameters, inputs and key numbers; for MotionCtf jobs per-micrograph statistics with outliers
    (> 4 MAD). For MotionCtf / Pick jobs also control figures: of the named movie stems (drawn now if needed,
    ~3 s each in a running server), else of the outliers and the first micrograph, at most max_figures."""
    import glob
    from .pipeline import draw_figure
    prj = _p()
    j = prj.job(job)
    rep = dict(job=j.name, status=j.status, inputs=[prj.job(i).name for i in j.inputs], params=j.params,
               summary=prj.summary_of(j))
    mc = prj.ancestor(j, "MotionCtf")
    if j.type == "MotionCtf":
        rep["micrographs"] = prj.micrograph_stats(j)
    out = [None]
    if j.type not in ("MotionCtf", "Pick"):                # the job's own figures
        figs = [j.find(f) for f in ("gallery.png", "kept.png", "rejected.png", "map_views.png", "fsc.png", "views.png",
                                    "postprocess.png", "polish.png", "reprojections.png") if j.find(f)][:max_figures]
        for f in figs:
            with open(f, "rb") as fh:
                out.append(Image(data=fh.read(), format="png"))
        rep["figures"] = [prj.rel(f) for f in figs]
    if j.type in ("MotionCtf", "Pick"):
        if movies:
            mi = prj.micrographs(mc)
            ids = mi["movie_id"][mi["stem"].isin(movies)].tolist()[:max_figures]
            from .preprocess import drop_kept_gains, kept_gains
            before = kept_gains()                    # (a job running in this process keeps its gain)
            try:
                figs = [draw_figure(prj, j, i) for i in ids]
            finally:                                 # (outside a job's run: the gain these figures put on the device)
                drop_kept_gains(but=before)
        else:
            figs = sorted(f for f in glob.glob(os.path.join(j.path, "figures", "movies", "*.png"))
                          + glob.glob(os.path.join(j.path, "figures", "*_*.png"))      # older jobs: flat
                          if ".light." not in f and "overview" not in f)[:max_figures]
        for f in figs:
            with open(f, "rb") as fh:
                out.append(Image(data=fh.read(), format="png"))
        rep["figures"] = [prj.rel(f) for f in figs]
    out[0] = _js(rep)
    return out


def _result(job: str):
    """The API's JobResult of a job of the open project (api.Project.from_store: the same catalog connection)."""
    from . import api
    return api.Project.from_store(_p()).job(int(job) if str(job).isdigit() else job)


def _png_preview(path: str, preview_px: int) -> bytes:
    """A PNG's bytes, reduced so its longer side is at most preview_px (0: as it is)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if preview_px <= 0:
        return raw
    import io
    from PIL import Image as PILImage
    im = PILImage.open(io.BytesIO(raw))
    if max(im.size) <= preview_px:
        return raw
    im.thumbnail((preview_px, preview_px))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


# what job_data names besides a job's files: the JobResult call each one is
_DATA_CALLS = {
    "summary": "the summary (key numbers, warnings, the half-set record ...)",
    "checks": "what the job page's Checks card says: half-set record, warnings, Nyquist and purged notes",
    "warnings": "the warnings (without notes)", "notes": "the notes: checks that could not decide (lower severity)",
    "validation": "the half-set record (or the job's validation_scope); status verified = half sets kept apart, not "
                  "a test of whether the map is right",
    "params": "everything the job stores", "settings": "its settings", "log": "its run log (key: none; offset in chars)",
    "outputs": "every result with how to read it", "particles": "one row per particle (images, CTF, poses ...)",
    "micrographs": "one row per micrograph (catalog)", "micrograph_values": "the micrograph panel's values per micrograph",
    "picks": "kept picks", "picks_all": "every pick candidate", "fsc": "FSC curves per shell (cls: a class)",
    "classes": "class table (2D: per-class particles, resolution and the predicted quality 0-1 with its reason; 3D: "
               "classes with resolution); 2D images: name classes.mrcs",
    "classes_by_quality": "a Class2D's class table sorted by predicted quality, highest first (an order to look at, "
                          "not a selection; classes_by_size / classes_by_resolution / classes_by_number likewise)",
    "map": "the map as (apix, data) (cls: a class; key 'data' pages its rows)",
}


def _jsc(d) -> str:
    """Compact JSON (the size bounds of job_data / job_figure count these characters)."""
    return json.dumps(d, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o))


def _job_value(r, name: str, cls: int):
    """The value job_data pages: a JobResult call (_DATA_CALLS), a table ("table:<name>"), a figure's data or a file."""
    from . import jobdata as jd
    c = cls or None
    if name == "summary":
        return r.summary
    if name == "checks":
        return r.checks()
    if name == "warnings":
        return r.warnings()
    if name == "notes":
        return r.notes()
    if name == "validation":
        return r.validation()
    if name in ("params", "settings"):
        return getattr(r, name)
    if name == "log":
        return r.log()
    if name == "outputs":
        return r.outputs().drop(columns="path")
    if name == "particles":
        return r.particles()
    if name == "micrographs":
        return r.micrographs()
    if name == "micrograph_values":
        return r.micrograph_values()
    if name in ("picks", "picks_all"):
        return r.picks(kept=name == "picks")
    if name == "fsc":
        f = r.fsc(cls=c)
        return dict(resolution_a=f.resolution_a, curves=f.curves)
    if name == "classes" or name.startswith("classes_by_"):
        k = r.classes(load=False, sort=name[len("classes_by_"):] if name != "classes" else None)
        return k.table if hasattr(k, "images") else k
    if name == "map":
        f = r._map_file("map", c)
        if os.path.getsize(f) > MCP_READ_BYTES:
            raise jd.Refused(f"the map holds {os.path.getsize(f) / 2**20:.0f} MB, above the {MCP_READ_BYTES >> 20} MB "
                             f"an MCP reply reads: the Python API's JobResult.map() reads it")
        return jd.as_data(r.map(cls=c))
    if name.startswith("figure:"):
        fd = jd.thin_figure(r.figure_data(name[len("figure:"):]))
        if isinstance(fd, dict) and fd.get("png"):       # (the picture by its place in the project, as job_figure:
            fd = dict(fd, png=_p().rel(fd["png"]))       # no reply names a path outside it)
        return fd
    return jd.as_data(r.read(name, max_bytes=MCP_READ_BYTES))


MCP_READ_BYTES = 256 << 20                               # a whole-file read for job_data (the server stays resident)
MCP_LIMIT, MCP_MAX_CHARS = 5000, 200_000                 # job_data's page: rows and characters at most
_VALUES: dict = {}                                       # the last few values job_data paged: a page is not a re-read
_VALUES_KEEP = 4


def _cached_value(r, name: str, cls: int):
    """_job_value, kept while the job's status and summary are unchanged (paging a 500k-particle table re-read it per
    page otherwise)."""
    sp = os.path.join(r.path, "summary.json")
    stamp = (r.status, os.path.getmtime(sp) if os.path.exists(sp) else 0.0)
    key = (r.project.root, r.id, name, cls)
    hit = _VALUES.get(key)
    if hit is not None and hit[0] == stamp and r.status == "finished":
        return hit[1]
    v = _job_value(r, name, cls)
    _VALUES.pop(key, None)
    _VALUES[key] = (stamp, v)
    while len(_VALUES) > _VALUES_KEEP:
        _VALUES.pop(next(iter(_VALUES)))
    return v


@server.tool()
def job_data(job: str, name: str = "", key: str = "", offset: int = 0, limit: int = 100, cls: int = 0,
             max_chars: int = 40000) -> str:
    """Any result of a project job as data, in pages of at most max_chars characters (no picture needed).
    name "" lists what there is: the job's outputs (files by plain name, sharded tables as "table:<name>", figures with
    data as "figure:<name>") and the calls below. name: a file of the job (fsc.json, views.json, report.json,
    residues.csv, micrographs.csv, optics.json, classes.mrcs, map.mrc, relion/tilt_series.star ...), "table:<name>",
    "figure:<name>" (its series as arrays), or one of summary, checks, warnings (without notes), notes (checks that
    could not decide: lower severity than warnings), validation, params, settings, log,
    outputs, particles, micrographs, micrograph_values, picks, picks_all, fsc, classes, classes_by_quality (or _size, _resolution, _number), map. cls: the class of a
    multi-class job (fsc, map). key: a path into the value, "/"-separated (dict keys, list indices, a table's
    column(s) "defocus_u,defocus_v", an npz array's name). Tables come as records offset..offset+limit, arrays as
    rows of (rows, last axis) with min / max / mean / std, lists as items, text as characters, a large dict as its keys
    described; next_offset is set while more remains. limit <= 5000, max_chars <= 200000; files above 256 MB are not
    read whole here (the Python API reads them). Only result names are read, never paths. Read-only."""
    from . import jobdata as jd
    r = _result(job)
    if not name:
        rows = r.outputs().drop(columns="path")
        figs = r.figure_names()
        return _jsc(dict(job=r.name, type=r.type, status=r.status, outputs=jd.plain_value(rows),
                        figures=[f"figure:{n}" for n in figs], calls=_DATA_CALLS, tables=[f"table:{t}" for t in r.tables()]))
    try:
        v = _cached_value(r, name, cls)
    except Exception as e:                               # noqa: BLE001 - say why, as data
        return _jsc(dict(job=r.name, name=name, error=f"{type(e).__name__}: {e}"))
    try:
        out = jd.page(v, key, offset, max(1, min(int(limit), MCP_LIMIT)),
                      max(2000, min(int(max_chars), MCP_MAX_CHARS)))
    except (KeyError, IndexError, ValueError) as e:
        return _jsc(dict(job=r.name, name=name, key=key, error=f"{type(e).__name__}: {e}"))
    return _jsc(dict(job=r.name, name=name, **out))


@server.tool()
def job_figure(job: str, figure: str = "", image: bool = True, data: bool = True, panel: int = -1,
               max_points: int = 1000, preview_px: int = 1200, max_chars: int = 60000) -> list:
    """A figure of a project job as a picture (PNG) and as data. figure "" lists the job's figures (name, title,
    whether it has data). figure: its plain name ("fsc", "fsc_directional", "postprocess", "localres", "views",
    "map_views", "class_history", "residue_scores", "ramachandran", "ctfrefine", "tomo_TS_01" ...; with or without
    .png). image: the PNG (longer side reduced to preview_px; 0: full size). data: its panels with axis labels and
    units and every series as x / y lists (each cut to max_points; thinned_from says how many there were), notes and
    legends; panel >= 0: that panel only. A resolution axis says its values are 1/Å with tick labels in Å."""
    from . import jobdata as jd
    r = _result(job)
    pngs, roots = {}, jd._roots(r._job)
    max_points = max(2, min(int(max_points), 20000))
    max_chars = max(2000, min(int(max_chars), MCP_MAX_CHARS))
    preview_px = max(0, min(int(preview_px), 4096))
    for p in r.figures():
        if not jd.inside(r._job, p, roots):              # (a link out of the project is not sent)
            continue
        n = os.path.basename(p)
        n = n[len(r._job.prefix):] if n.startswith(r._job.prefix) else n
        pngs.setdefault(n[:-4], p)
    with_data = set(r.figure_names())
    if not figure:
        figs = []
        for n in list(pngs) + [x for x in with_data if x not in pngs]:
            t = ""
            if n in with_data:
                try:
                    t = r.figure_data(n)["title"]
                except Exception:                        # noqa: BLE001 - a listing must not fail on one figure
                    t = ""
            figs.append(dict(name=n, title=t, data=n in with_data, picture=n in pngs))
        return [_jsc(dict(job=r.name, type=r.type, figures=figs))]
    stem = figure[:-4] if figure.endswith(".png") else figure[:-10] if figure.endswith(".plot.json") else figure
    if stem not in pngs and stem not in with_data:
        return [_jsc(dict(job=r.name, error=f"no figure {figure!r}", figures=sorted(set(pngs) | with_data)))]
    rep = dict(job=r.name, figure=stem, png=_p().rel(pngs[stem]) if stem in pngs else None)
    if data and stem in with_data:
        fd = r.figure_data(stem)
        if panel >= 0:
            fd = dict(fd, panels=[q for q in fd["panels"] if q["index"] == panel])
        pts = max(2, int(max_points))
        while True:                                      # fewer points until the reply fits
            d = jd.plain_value(jd.thin_figure(fd, pts))
            if len(json.dumps(d)) <= max_chars or pts <= 2:
                break
            pts = max(2, pts // 2)
        d.pop("png", None)
        rep["data"] = d
    elif data:
        rep["data"] = None
        rep["note"] = "this figure has no data file (plot.json): only its picture"
    out = [_jsc(rep)]
    if image and stem in pngs:
        out.append(Image(data=_png_preview(pngs[stem], preview_px), format="png"))
    return out


@server.tool()
def micrograph_image(job: str, stem: str = "", lowpass_a: float = 20.0, rejected: bool = False,
                     preview_px: int = 1024) -> list:
    """A micrograph of a job's MotionCtf chain as a picture, with the job's picks drawn on it (any picking job: Pick,
    DeepPick, TemplateMatch, FilamentNet, ManualPick, ReviewPicks ...; an Extract: its particles' centres; a MotionCtf /
    Curate job: the micrograph alone), plus its numbers: the micrograph panel's values for it (defocus, CTF fit, drift,
    ice, picks ...) and its picks as rows (x_a / y_a in Å from the corner, keep, score). stem "": the first micrograph.
    lowpass_a: low-pass of the picture; rejected: also the rejected candidates (red); kept ones are green."""
    from . import jobdata as jd
    r = _result(job)
    try:
        m = r.micrograph(stem or None, bin_to=max(256, int(preview_px)))
    except Exception as e:                               # noqa: BLE001 - say why, as data
        return [_jsc(dict(job=r.name, error=f"{type(e).__name__}: {e}"))]
    rep = dict(job=r.name, stem=m["stem"], apix_full=m["apix_full"], apix_picture=m["apix"],
               shape=list(m["image"].shape), diameter_a=m["diameter_a"])
    try:
        v = r.micrograph_values()
        row = v[v["stem"] == m["stem"]]
        rep["values"] = jd.plain_value(row.iloc[0].to_dict()) if len(row) else None
    except Exception:                                    # noqa: BLE001 - a picture without the panel's values
        rep["values"] = None
    pk = m["picks"]
    if pk is not None:
        rep["picks"] = dict(candidates=len(pk), kept=int(pk["keep"].astype(bool).sum()) if "keep" in pk else len(pk),
                            rows=jd.page(pk, limit=200, max_chars=20000))
    png = jd.micrograph_png(m["image"], m["apix"], pk, m["diameter_a"], lowpass_a, rejected, preview_px)
    return [_jsc(rep), Image(data=png, format="png")]


@server.tool()
def render_view(job: str = "", spec: dict | None = None, width: int = 1600, height: int = 0, out: str = "",
                preview_px: int = 1024, browser: str = "auto") -> list:
    """A PNG of the dashboard's 3D viewer (maps raymarched, an atomic model in the same scene) for a figure or to look
    at a result. job: a map job (Refine3D, Sharpen, Class3D:2 ...) or a model job (FitModel, RefineModel, ModelValidate)
    shown with its map; spec: the view spec (view_spec_help lists the keys: level, style, lighting, surface, model_mode,
    color_by, map_by_model, camera {axis, turn_deg, zoom, residue}, background ...); spec maps / model replace job.
    width / height: the PNG's pixels (up to 8192). out: where to write it (default: a temporary folder; never the
    project). Returns the path, the page's report (renderer, level, warnings, seconds) and the picture at preview_px
    (0: none). Headless Chromium: on a machine without a usable GPU it draws with its software renderer (slower)."""
    import tempfile
    import time
    from . import render as rd
    prj = _p()
    sp = dict(spec or {})
    if job and not any(k in sp for k in ("maps", "map", "model")):
        j = prj.job(job.split(":")[0])
        if j.find("model_trace.json"):
            sp["model"] = job
        else:
            sp["maps"] = [job]
    if not out:
        d = os.path.join(tempfile.gettempdir(), "celeris_renders")
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, f"{(job or 'view').replace(':', '_')}_{time.strftime('%Y%m%d_%H%M%S')}.png")
    info = {}
    try:
        path = rd.render(prj.root, sp, out=out, width=width, height=height or None, browser=browser, info=info)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        return [_js(dict(error=str(e)))]
    rep = {k: info.get(k) for k in ("path", "renderer", "seconds", "level", "warnings", "page_errors", "maps", "model")}
    res = [_js(rep)]
    if preview_px > 0:
        import io
        from PIL import Image as PILImage
        im = PILImage.open(path)
        im.thumbnail((preview_px, preview_px))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        res.append(Image(data=buf.getvalue(), format="png"))
    return res


@server.tool()
def place_molecules(particles: list, maps: list | None = None, tomograms: str = "", settings: dict | None = None,
                    label: str = "", micrographs: str = "") -> str:
    """Make and run a Place molecules job: each particle set's map drawn at every particle's pose in its tomogram, one
    3D scene (tomography: TomoRefine3D / TomoReconstructParticle / TomoClass3D - one type per class - jobs, "144:2" for
    one class). maps: one per set in the same order (a map job, "job:class" or a .mrc path; empty: each set's own);
    tomograms: a Reconstruct tomograms job (default: the particles' lineage's). settings: levels, colors, split_classes,
    kept_only, series (a number N: the N micrographs / tilt series with the most copies, default 20; names; "all"),
    max_per_unit, check, paste_volume, gpus ("cpu" default, "auto": a GPU) (job_types lists them). micrographs: single
    particles, a Curate / Starred / Best micrographs / Micrograph subset job whose micrographs
    alone are used. The answer is the job's name;
    molecules_scene / render_molecules / molecules_movie use it once it has finished (job_status)."""
    inputs = {"particles": [str(x) for x in particles]}
    if tomograms:
        inputs["tomograms"] = str(tomograms)
    if micrographs:
        inputs["micrographs"] = str(micrographs)
    st = dict(settings or {})
    if maps:
        st["maps"] = [str(x) for x in maps]
    return new_job("PlaceMolecules", inputs, st, label)


@server.tool()
def molecules_scene(job: str) -> str:
    """A finished Place molecules job's scene: its types (key, label, copies, surface level, colour), tomograms, the
    placement check (r at the poses vs random rotations / positions, z) and the camera / look keys render_molecules and
    molecules_movie take."""
    from . import placerender
    try:
        return _js(placerender.describe(_p(), job))
    except (ValueError, KeyError, FileNotFoundError) as e:
        return _js(dict(error=str(e)))


def _molecules(job, unit, camera, look, levels, hidden, browser):
    from . import placerender
    s = placerender.Scene(_p(), job, unit or None, browser=browser)
    if camera:
        s.camera(**camera)
    if look:
        s.look(**look)
    for k, v in (levels or {}).items():
        s.level(k, v)
    for k in hidden or []:
        s.show(k, False)
    return s


def _render_out(job, ext):
    import tempfile
    import time
    d = os.path.join(tempfile.gettempdir(), "celeris_renders")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{str(job).replace(':', '_')}_{time.strftime('%Y%m%d_%H%M%S')}{ext}")


@server.tool()
def render_molecules(job: str, unit: str = "", camera: dict | None = None, look: dict | None = None,
                     levels: dict | None = None, hidden: list | None = None, width: int = 1600, height: int = 0,
                     out: str = "", preview_px: int = 1024, browser: str = "auto") -> list:
    """A PNG of a Place molecules scene (the job's page in headless Chromium). unit: the tomogram; camera: {axis z / y /
    x / side / tilted, turn_deg, tilt_deg, zoom, at_a [x, y, z] Å}; look: {tomo slice / slab / off, axis, pos 0-1,
    thick_a, slab_a, contrast [lo, hi], invert, clip, box, ao, shadows, outlines, detail, color_by type / class / score /
    depth / orientation / half / localres / membrane}; levels {type: level}; hidden: types left out. Returns the path,
    the renderer (GPU, or SwiftShader: software, slower, no occlusion or shadows), triangles, seconds and a preview."""
    try:
        s = _molecules(job, unit, camera, look, levels, hidden, browser)
        path = s.render(out or _render_out(job, ".png"), width=width, height=height or None)
    except (ValueError, RuntimeError, FileNotFoundError, KeyError) as e:
        return [_js(dict(error=str(e)))]
    rep = dict(path=path, **{k: s.info.get(k) for k in ("renderer", "software", "triangles", "seconds", "page_errors")})
    res = [_js(rep)]
    if preview_px > 0:
        import io
        from PIL import Image as PILImage
        im = PILImage.open(path)
        im.thumbnail((preview_px, preview_px))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        res.append(Image(data=buf.getvalue(), format="png"))
    return res


@server.tool()
def molecules_movie(job: str, unit: str = "", camera: dict | None = None, look: dict | None = None,
                    keys: list | None = None, seconds: float = 8, fps: int = 30, turn_deg: float = 360,
                    width: int = 1280, height: int = 720, out: str = "", browser: str = "auto") -> str:
    """A movie of a Place molecules scene: through camera keyframes `keys` (render_molecules' camera dicts, optional t
    0-1), or a turn of turn_deg about the view's vertical axis from `camera`. out: .mp4 (default), .webm or .gif (ffmpeg;
    without it a folder of PNG frames). Returns the path, frames, seconds per frame and the renderer."""
    try:
        s = _molecules(job, unit, camera, look, None, None, browser)
        path = s.movie(out or _render_out(job, ".mp4"), seconds=seconds, fps=fps, width=width, height=height, keys=keys,
                       turn_deg=turn_deg)
    except (ValueError, RuntimeError, FileNotFoundError, KeyError) as e:
        return _js(dict(error=str(e)))
    return _js(dict(path=path, **{k: s.info.get(k) for k in ("frames", "frame_s", "renderer", "software", "triangles")}))


@server.tool()
def view_spec_help() -> str:
    """The keys of render_view's view spec, with their defaults and meaning (celeris/viewspec.py)."""
    from . import viewspec
    return viewspec.help_text()


@server.tool()
def export_job(job: str, fmt: str = "relion", precision: str = "float16", mrc_dir: str = "", keep_mrc: bool = False) -> str:
    """Write RELION (movies.star / micrographs_ctf.star / autopick.star + coordinates / particles.star) or cryoSPARC
    (particles.cs with 2D / 3D poses; any particle or alignment job) files into the job folder. Paths are relative to the project: run RELION there.
    Tomography (TomoExtract, TomoRefine3D, TomoReconstructParticle): RELION 5 files; a series-layout extraction's
    per-particle stacks are written first, after a disk check (refused with the size needed when they do not fit).
    Compact particle stacks (particle_format int8) are named as MRC stacks written for the export (precision float16 /
    float32): into mrc_dir (default stacks_mrc/ beside the file), or with keep_mrc kept in data/NNN/stacks_mrc (a
    cache) for later exports; the answer says how many GB were written and where."""
    from .export import export
    rep: dict = {}
    out = export(_p(), _p().job(job), fmt, precision=precision, mrc_dir=mrc_dir, keep_mrc=keep_mrc, report=rep)
    return _js(dict(written=_p().rel(out), **rep))


@server.tool()
def save_selection(name: str, which: str = "good", min_p: float = 0.5, label: str = "") -> str:
    """Store a particle set of a 2D result (loaded from a project extract job) in the project as a Select job: a
    list of particle uids, valid for any extraction of the same picks (extract_particles(select=...), e.g. at full
    size after classifying a binned extraction). which: good | bad | ambiguous."""
    from .project import Project
    s = _s()
    if "celUid" not in s.src.parts:
        raise ValueError("the loaded particles are not a Celeris extract job")
    idx = s.sets(name, min_p)[which]
    job_dir = os.path.abspath(s.path).rstrip("/")
    prj = Project(os.path.dirname(os.path.dirname(job_dir)))
    sel = prj.select(prj.job(os.path.basename(job_dir)), s.src.parts["celUid"].to_numpy()[idx],
                     label=label or f"{which}_of_{name}", note=f"result {name}: {which} at P(good) >= {min_p}")
    return _js(dict(job=sel.name, particles=int(len(idx))))


@server.tool()
def project_disk() -> str:
    """Space per job, biggest first: total, purgeable (micrographs / particle stacks that rebuild_job can make again
    from the recorded parameters), and which jobs use it."""
    d = _p().disk()
    return _js(dict(total_gb=round(float(d["gb"].sum()), 2), purgeable_gb=round(float(d["purgeable_gb"].sum()), 2),
                    jobs=d.to_dict("records")))


@server.tool()
def purge_job(job: str) -> str:
    """Delete a job's micrographs / particle stacks, keeping its tables, statistics and figures (rebuild_job remakes
    them). For cleaning up extractions or micrographs no longer worked on."""
    return _js(dict(job=_p().job(job).name, freed_gb=round(_p().purge(job), 3)))


@server.tool()
def clear_plan(jobs: list[str]) -> str:
    """Disk space: what clearing these finished jobs would free - per job the micrographs / particle stacks / maps
    (moved to the project's Trash; the job, its settings, numbers, figures and tables stay), how it runs again (exact:
    MotionCtf / Extract made again in place with the same uids; new: a new run in place; as_new: a new job), and what
    is refused and why. Its "files" is clear_jobs' confirm. Show it to the user before clear_jobs."""
    from . import clearing
    prj = _p()
    return _js(clearing.plan(prj, [prj.job(j).id for j in jobs]))


@server.tool()
def clear_jobs(jobs: list[str], confirm: int, delete: bool = False) -> str:
    """Clear these jobs (clearing.clear): their heavy files to the Trash (delete: deleted now), the jobs marked
    cleared; run_again makes the files again. confirm: clear_plan's "files", exactly - otherwise nothing moves. Only
    on the user's explicit request, after showing them clear_plan."""
    from . import clearing
    prj = _p()
    return _js(clearing.clear(prj, [prj.job(j).id for j in jobs], confirm, delete=delete, log=lambda *a: None))


@server.tool()
def restore_cleared(job: str) -> str:
    """A cleared job's files renamed back from the Trash (exact, instant)."""
    from . import clearing
    return _js(clearing.restore(_p(), job, log=lambda *a: None))


@server.tool()
def run_again(job: str, chain: bool = False, confirm: bool = False, as_new: bool = False) -> str:
    """Queue a cleared job to make its files again from its stored settings and inputs, in place (the jobs made from
    it keep their inputs; the dashboard's queue runs it). The error says when confirm (finished jobs used it: a new
    run is not bit for bit), chain (cleared inputs first) or as_new (a job with classes) is needed."""
    from . import clearing
    return _js(clearing.run_again(_p(), job, chain=chain, confirm=confirm, as_new=as_new, log=lambda *a: None))


@server.tool()
def empty_trash(confirm: int) -> str:
    """Delete the project's Trash for good (deleted jobs, earlier runs, cleared files). confirm: the number of entries
    project_trash lists. Only on the user's explicit request."""
    from . import clearing
    return _js(clearing.empty_trash(_p(), confirm, log=lambda *a: None))


@server.tool()
def project_trash() -> str:
    """What the project's Trash holds: entries with what they are and their size."""
    from . import clearing
    return _js(clearing.trash_entries(_p()))


@server.tool()
def rebuild_job(job: str) -> str:
    """Make a purged job's micrographs / particle stacks again from its recorded parameters (in the background)."""
    from .pipeline import check_rebuild
    prj = _p()
    j = check_rebuild(prj, job)
    _background(prj, [j])
    return _js(dict(job=j.name, note="running in the background: job_status"))


@server.tool()
def resume_job(job: str, acknowledge: bool = False) -> str:
    """Resume a failed or stopped MotionCtf / Pick / Extract / TemplateMatch job: the same job (number, settings),
    every micrograph / particle stack it made kept, its last ones checked and made again when cut short, and the jobs
    that ended with it (its movie chain, jobs that ran beside it, jobs queued on it) queued again with it. It is
    started here from the queue (as a dashboard would; job_status follows it). acknowledge: for a job whose stop on a
    cluster could not be confirmed (its error names the cluster job to look for) - true states that the cluster was
    checked; without it such a job is refused with that warning."""
    from . import access, api
    from .scheduler import resume_job as _resume
    prj = _p()
    with access.acknowledging("stop_unconfirmed" if acknowledge else ""):
        j = _resume(prj, job, log=lambda *a: None)
    started = []
    try:                                              # start it now (claimed atomically: a dashboard on the same
        started = [x.name for x in api.Project(prj.root)._drive(j)]     # queue never starts it twice)
    except Exception as e:                            # noqa: BLE001 - it stays queued for the dashboard's queue
        return _js(dict(job=j.name, status="queued", note=f"queued; not started here: {e}",
                        resumed=prj.summary_of(j).get("resumed")))
    return _js(dict(job=j.name, status=prj.job(j.id).status, started=started, resumed=prj.summary_of(j).get("resumed")))


@server.tool()
def finalize_job(job: str, chain: bool = True, dry_run: bool = False, acknowledge: bool = False) -> str:
    """Finalize a stopped or failed MotionCtf / Pick / DeepPick / FilamentNet / TemplateMatch / Extract job with what it
    has done (the dashboard's "Finalize with what is done"): its last outputs are checked (cut-short or missing ones
    dropped, not made again), its end-of-run step runs on what it has (tables, summary, figures, exports), and it is
    finished with a `finalized` record ("37 of 60 movies") so the jobs after it take it as any finished job. Stopped
    inputs are finalized first (chain=False: refused instead). Refused while it runs or its process ends, when it made
    nothing, when an input still runs, or for the job of a running Live session's stage. dry_run: what it would do (done of
    total, what it drops, the inputs it finalizes first), nothing changed. A finalized job resumes (resume_job) only
    while no started job used it. acknowledge: as resume_job's (a stop on a cluster that could not be confirmed)."""
    from . import access
    from .finalize import chain_of, finalize_job as _finalize, plan
    prj = _p()
    if dry_run:
        return _js(plan(prj, job))
    ups, _ = chain_of(prj, prj.job(job))
    with access.acknowledging("stop_unconfirmed" if acknowledge else ""):
        j = _finalize(prj, job, chain=chain, log=lambda *a: None)
    return _js(dict(job=j.name, status=j.status, finalized=prj.summary_of(j).get("finalized"),
                    chain=[u.name for u in ups]))


@server.tool()
def rename_job(job: str, label: str) -> str:
    """Change the descriptive part of a job's folder name (jobs/NNN_<type>_<label>); references are by number."""
    return _js(dict(job=_p().rename(job, label).name))


@server.tool()
def delete_job(job: str, force: bool = False, downstream: bool = False, confirm: int = 0) -> str:
    """Move a job and its data to Trash/ (refused while other jobs use it, unless force: only this one). downstream:
    the job and every job made from it (list them first with downstream_jobs and show the user; confirm = that number
    of jobs, refused if the tree changed) - refused before anything moves when one of them runs. Only on the user's
    request."""
    prj = _p()
    if downstream:
        return _js(dict(trash=[prj.rel(p) for p in prj.delete_tree(job, confirm=confirm or None)]))
    return _js(dict(trash=prj.rel(prj.delete_job(job, force))))


@server.tool()
def downstream_jobs(job: str) -> str:
    """A job and every job made from it (what delete_job(downstream=True) would move), with their status."""
    prj = _p()
    j = prj.job(job)
    rows = [dict(name=x.name, type=x.type, status=x.status, running=prj.is_running(x))
            for x in (prj.job(n) for n in [j.name, *prj.descendants(j)])]
    return _js(dict(jobs=rows, count=len(rows)))


@server.tool()
def workflows() -> str:
    """Workflows: saved sets of jobs (built-in, the user's, the open project's) - name, description, slots (the inputs
    from outside it needs: name, accepted job types, optional), jobs (key, type, the settings it sets, ask: settings
    you set when applying it) and problems (what of a saved one no longer applies). apply_workflow queues one."""
    from .jobworkflows import load
    prj = None
    try:
        prj = _p()
    except Exception:                                  # noqa: BLE001 - no project open: built-in and user workflows
        pass
    return _js(load(prj))


@server.tool()
def apply_workflow(name: str, inputs: dict | None = None, settings: dict | None = None, label: str = "",
                   preview: bool = False, lane: str = "") -> str:
    """Queue every job of a workflow in the open project: inputs {slot: job number / name / "job:class"}, settings
    {job key | job type | "*": {setting: value}} over its values (the symmetry is the user's: ask, never guess),
    label: a prefix of the jobs' labels. preview=True: the plan only (settings per job and where each comes from,
    errors). The jobs run from the project's queue (a dashboard, or wait on them in Python)."""
    from .jobworkflows import apply, plan
    prj = _p()
    if preview:
        return _js(plan(prj, name, inputs or {}, settings or {}, label))
    r = apply(prj, name, inputs or {}, settings or {}, label, lane=lane or None)
    try:
        from . import api
        last = prj.job(r["jobs"][-1]["name"])
        r["started"] = [x.name for x in api.Project(prj.root)._drive(last)]
    except Exception as e:                            # noqa: BLE001 - they stay queued for a dashboard's queue
        r["note"] = f"queued; not started here: {e}"
    return _js(r)


@server.tool()
def save_workflow(name: str, jobs: list[str] | None = None, job: str = "", before: bool = False,
                  description: str = "", scope: str = "user") -> str:
    """Keep jobs of the open project as a workflow: jobs = a list, or job = it and every job made from it (before:
    also the jobs it was made from). scope "user": every project; "project": the open one. Only on the user's request."""
    from .jobworkflows import capture, family, save
    prj = _p()
    refs = jobs or family(prj, job, before=before)
    c = capture(prj, refs)
    w = save(c["workflow"], name, description, scope=scope, project=prj)
    return _js(dict(w, notes=c["notes"], left_out=c["left_out"]))


@server.tool()
def find_particle(key_or_uid: str) -> str:
    """Everything about one particle: by key '<movie stem>:<x A>:<y A>' or by its uid (a number)."""
    k = int(key_or_uid) if key_or_uid.isdigit() else key_or_uid
    return _js(_p().find(k))


@server.tool()
def audit_log(job: str = "", action: str = "", user: str = "", since: str = "", limit: int = 100,
              verify: bool = False) -> str:
    """The open project's audit trail (docs/audit-trail.md): every change of record - jobs made / queued / started
    (host, GPUs, code commit) / finished / failed / stopped / deleted, settings and inputs changed, thresholds,
    selections, curation, imports, exports, records and signatures - with UTC time, actor (OS user, front end, login,
    agent: name / client / model / session when an AI agent made it) and details, newest first. Filters: job, action (exact, or a prefix ending in "."), user, since (ISO date / time,
    UTC). verify: also walk the hash chain (and record that it was verified)."""
    from . import audit
    prj = _p()
    jid = prj.job(int(job) if job.isdigit() else job).id if job else None
    rows = audit.entries(prj, job=jid, action=action or None, user=user or None, since=since or None,
                         newest_first=True, limit=max(1, min(int(limit), 1000)))
    out = dict(entries=[dict(seq=e["seq"], utc=e["utc"], action=e["action"], job_id=e["job_id"], actor=e["actor"],
                             details=e["details"]) for e in rows], head=audit.head(prj))
    if verify:
        v = audit.verify_and_record(prj)
        out["verification"] = dict(ok=v["ok"], entries=v["entries"], problems=v["problems"][:20], anchors=v.get("anchors"))
    return _js(out)


@server.tool()
def file_integrity(job: str = "", check: bool = False) -> str:
    """Checksums of the open project's files of record (inputs: movies, gain, stacks, maps, models; results of
    finished jobs): counts by status (pending / done / mismatch / missing) and problems, for the project or a job.
    check: read the files again and compare their SHA-256 (slow for movies; changes are recorded)."""
    from . import integrity
    prj = _p()
    jid = prj.job(int(job) if job.isdigit() else job).id if job else None
    if check:
        r = integrity.check(prj, jid)
        return _js(dict(r, problems=r["problems"][:50]))
    return _js(integrity.status(prj, jid))


@server.tool()
def finalise_report(jobs: str, title: str = "", signer: str = "", password: str = "", pdf: bool = True) -> str:
    """Freeze a report of ended jobs (comma-separated numbers / names) as a record: report.html (+ .pdf), manifest.json
    with every result file's SHA-256 and the audit chain's head, read-only, in the audit trail; superseded when a job
    of it changes later. signer: sign it at once as its author. Only on the user's request: a record and signature are
    the user's."""
    from . import records
    prj = _p()
    ids = [int(x) if x.strip().isdigit() else x.strip() for x in str(jobs).split(",") if x.strip()]
    try:
        return _js(records.finalise(prj, ids, title=title, signer=signer or None, password=password or None, pdf=pdf))
    except (PermissionError, ValueError, KeyError) as e:
        return _js(dict(error=str(e)))


@server.tool()
def sign_record(record: int, meaning: str, signer: str, password: str = "", comment: str = "") -> str:
    """An electronic signature on a finalised record: meaning authored / reviewed / approved / rejected, the signer's
    name, the dashboard password when one is set (else the signature is recorded as unauthenticated, also when the
    signer is the OS account the server runs as). A reviewer / approver must not be an author. Only when the user asks to sign, with their own name."""
    from . import records
    try:
        return _js(records.sign(_p(), int(record), signer, meaning, password=password or None, comment=comment))
    except (PermissionError, ValueError, KeyError) as e:
        return _js(dict(error=str(e)))


@server.tool()
def records_list(job: str = "") -> str:
    """The open project's finalised records (or a job's): status final / reviewed / approved / rejected /
    superseded, signatures, manifest SHA-256."""
    from . import records
    prj = _p()
    return _js(records.list_records(prj, prj.job(int(job) if job.isdigit() else job).id if job else None))


@server.tool()
def identify(agent: str = "", model: str = "", session: str = "", note: str = "") -> str:
    """Say who you are, for the project's audit trail: agent (e.g. "Claude Code"), model (e.g. "claude-opus-5-5"),
    session (your session id), note. Kept for the rest of this server's life: every entry you make after it (jobs
    made, settings changed, selections, ...) and every job's requested_by carry it. Self-declared, not verified: call it
    at the start with your true identity. The client's own name and version (MCP clientInfo) are recorded anyway."""
    from . import audit
    return _js(dict(agent=audit.declare(agent=agent, model=model, session=session, note=note),
                    note="self-declared: recorded as given, not verified"))


def _client_info(context):
    """(name, version) of the MCP client from its initialize request, or None (any path the SDK version has)."""
    for get in (lambda c: c.session.client_params, lambda c: c.request_context.session.client_params):
        try:
            p = get(context)
        except Exception:                               # noqa: BLE001 - no request context (a direct call)
            continue
        info = getattr(p, "client_info", None) or getattr(p, "clientInfo", None)
        if info is not None and getattr(info, "name", None):
            return info.name, getattr(info, "version", "") or ""
    return None


_call_tool = server.call_tool


async def _call_tool_recorded(name, arguments, context=None):
    """Every tool call: the client's clientInfo noted for the audit trail (audit.set_mcp_client) before it runs."""
    from . import audit
    ci = _client_info(context) if context is not None else None
    if ci:
        audit.set_mcp_client(*ci)
    return await _call_tool(name, arguments, context)


server.call_tool = _call_tool_recorded              # (MCPServer._handle_call_tool calls self.call_tool)


def _end_background(code: int = 0, exit=os._exit) -> bool:
    """The server is ending (its client went: stdin closed) with a job still running on a background thread (a
    Refine3D for an hour): the job cannot be stopped between two steps, and left running into the interpreter's exit
    it is cut inside a torch call - the process aborts ("terminate called without an active exception", exit 134,
    a core dump) and the catalog keeps the job "running". So its jobs are marked failed and the process ends here
    (`exit`, after the output is flushed) without the interpreter's finalisation. False: nothing was running."""
    live = [st for st in list(_bg.values()) if st.get("thread") is not None and st["thread"].is_alive()]
    if not live:
        return False
    for st in live:
        prj = st.get("project")
        for jid in st.get("jobs") or []:
            try:
                j = prj.job(jid)
                if j.status in ("running", "queued"):
                    when = "while the job ran" if j.status == "running" else "before the job started"
                    prj.set_status(j, "failed", dict(prj.summary_of(j) or {}, error=f"the MCP server ended {when} "
                                                     "(its client closed the connection)"))
            except Exception as e:                   # noqa: BLE001 - the others still
                print(f"[mcp] job {jid} not marked failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    print(f"[mcp] ending with {len(live)} job(s) still running: marked failed", file=sys.stderr, flush=True)
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:                            # noqa: BLE001
            pass
    exit(code)
    return True


def _mcp_refused():
    """The administrator's policy: mcp off = the server does not start, from celeris-mcp or from server.run."""
    from . import siteconfig
    p = siteconfig.policy("mcp")
    if p["value"] != "allowed":
        print(p["text"], file=sys.stderr, flush=True)
        raise SystemExit(1)


_server_run = server.run


def _guarded_run(*args, **kwargs):
    _mcp_refused()
    return _server_run(*args, **kwargs)


server.run = _guarded_run


MCP_USAGE = """usage: celeris-mcp [--help] [--version]

The Celeris MCP server for agents and MCP clients: it speaks the Model Context Protocol on stdin / stdout (stdio
transport). Register the command celeris-mcp in your MCP client's configuration; started by hand it waits for a client.
Its tools: load_particles, classify, show_classes, select_good, ..., and the project tools (project_open, new_job,
job_status, ...); each tool's description is sent to the client."""


def main(argv=None):
    import sys
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in ("-h", "--help"):
        print(MCP_USAGE)
        return 0
    if args and args[0] in ("--version", "-V"):
        from .cli import version_line
        print(version_line())
        return 0
    from . import audit, terms
    _mcp_refused()
    terms.remind()                                  # (stderr: stdout is the protocol)
    audit.set_default("mcp")
    try:
        server.run("stdio")
    except BaseException:
        if any(st.get("thread") is not None and st["thread"].is_alive() for st in list(_bg.values())):
            import traceback                         # (_end_background ends the process before the raise would
            traceback.print_exc()                    # print it: to stderr, stdout is the protocol)
        _end_background(1)
        raise
    _end_background(0)


if __name__ == "__main__":
    main()
