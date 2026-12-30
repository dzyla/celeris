# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Python API: projects, jobs and maps from a script or a notebook (docs/python-api.md).

    import celeris as cel

    prj = cel.open("/data/myproject")
    ref = prj.best_map()                                   # the best finished refinement
    ctf = prj.ctf_refine(refine=ref)                       # queued like the dashboard does it; waits, returns a JobResult
    pol = prj.polish(refine=ref)
    r2 = prj.refine3d(particles=pol, poses=ref, sym="D2")
    vol, apix = r2.map(); curves, res = r2.fsc()
    m = cel.mask(vol, apix)                                # numpy in, numpy out

Three layers, all on the existing code (nothing here is a second implementation):

* Project / JobResult: a project (project.Project, `prj.store`) and its jobs. `prj.run(type, ...)` makes a job with
  jobs.new_job (inputs checked by job type, settings by jobspec.coerce) and queues it with scheduler.queue_job, so it
  appears in the dashboard, runs in a process of its own (scheduler.start: `python -m celeris.scheduler`, its log in
  the job folder) and takes its place in the GPU queue (scheduler.place / gpus_in_use). While a script waits for a job
  it also starts the job's queued inputs and the job itself when they are ready, as the dashboard's queue does (so no
  dashboard is needed); a dashboard with the project open may start them first, which is the same thing.
  `inline=True` runs the job in this Python process instead (scheduler.run_job): no process start-up, breakpoints and
  exceptions where you are, and the CUDA context (with its cached GPU memory) stays in this process afterwards; the
  dashboard shows the job running but its Stop button would end this Python process, and the job does not wait for
  the GPU queue.
* One method per job type, generated from the registries (jobs.registry(), moviejobs.movie_registry(), the
  tomography types in it), so a new job type appears here by itself: prj.refine3d(...), prj.mask_create(...),
  prj.import_movies(...) ... Their signature is the job's inputs, then its settings with their defaults, then the run
  control (wait, inline, label, log, timeout, gpus, lane); their docstring is the settings' help comments and the plain
  words of uimeta.py. Inputs take a JobResult, a job number or name, or "latest" (the newest finished job of a type the
  input accepts).
* Array functions without a project, numpy in and out, on the GPU when there is one: mask, sharpen_maps, fsc,
  local_resolution, resample, flip_hand, align_maps, projections, ctf, read_mrc, write_mrc.
"""
from __future__ import annotations

import builtins
import dataclasses
import fnmatch
import inspect
import json
import os
import re
import time
from collections import namedtuple

import numpy as np
import pandas as pd

from .maputil import read_mrc as read_mrc_
from .project import Job as _Job, Project as _Store, class_table, has_classes

__all__ = ["open", "Project", "JobResult", "JobFailed", "JobWaiting", "NotAvailable", "FSC", "KINDS",
           "mask", "sharpen_maps", "fsc", "local_resolution", "resample", "flip_hand", "align_maps", "projections",
           "ctf", "read_mrc", "write_mrc", "Session", "method_name", "presets", "save_preset", "delete_preset",
           "workflows", "save_workflow", "delete_workflow",
           "citations", "read_model", "fit_model", "model_map", "validate_model", "projects", "handover", "update_dashboard"]


class JobFailed(RuntimeError):
    """A job ended failed or cancelled: .job (JobResult), .error (the job's error), the end of its log in the
    message."""

    def __init__(self, job, error: str, tail: str = ""):
        self.job, self.error = job, error
        super().__init__(f"{job.name} {job.status}: {error}" + (f"\n--- end of its log ---\n{tail}" if tail else ""))


class JobWaiting(RuntimeError):
    """A job (or one of its inputs) waits for the user (a Select job in mode wait, a Curate job in review, a Pick job
    without a particle size, ManualPick ..., with the project's review gate on an input a check flagged:
    JobResult.review, use_anyway()): choose in the
    dashboard, or JobResult.select(classes), then wait() again."""

    def __init__(self, job, waiting_on, why: str):
        self.job, self.waiting_on = job, waiting_on
        super().__init__(f"{job.name}: {waiting_on.name} waits for you" + (f" ({why})" if why else ""))


class NotAvailable(ValueError):
    """The job has no such result (e.g. picks() of a refinement)."""


FSC = namedtuple("FSC", "curves resolution_a")
FSC.__doc__ = """curves: DataFrame, one row per Fourier shell (shell, frequency_inv_a, resolution_a, one column per
curve: corrected / masked / unmasked / randomised / fsc ...; curves.attrs holds the file's other values);
resolution_a: the job's resolution (0.143 of its main curve)."""

Classes2D = namedtuple("Classes2D", "images apix table")
Classes2D.__doc__ = """images (K, b, b), apix (A/px of the class images), table: DataFrame cls (1-based), particles; a
Class2D's also quality (the predicted quality 0-1 of classquality.py: an order to look at, not a selection),
quality_judged (enough particles to judge), quality_why (the reason in a few words). images stay in class order
(index cls - 1) whatever the table's sort."""


def _holding(what: str) -> tuple:
    from .jobinputs import type_holds
    reg = _registry()
    return tuple(t for t in reg if what in type_holds(t, reg))


# kinds of jobs for latest() / input "latest": names for groups of job types
def _kinds() -> dict:
    from . import jobs as jb
    return dict(
        movies=("Import",),
        micrographs=("MotionCtf",),
        picks=("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "FilamentPick", "FilamentNet", "ImportPicks"),
        particles=tuple(jb._PARTICLES) + ("ImportParticles",),
        poses=tuple(jb._POSES_CLS) + tuple(jb._IMPORTED),
        classes2d=("Class2D",),
        map=_holding("map"),                     # every job type that holds a map (jobinputs.HOLDS / JobSpec.holds)
        refinement=("Refine3D", "LocalRefine", "HeteroRefine", "Class3D"),
        mask=_holding("mask"),                   # MaskCreate, and every job that wrote the mask it used (latest: one that did)
        tilt_series=_holding("tilts"),           # TomoImport, TomoMotionCtf, TomoAlign and the corrected series of
                                                 # TomoCtfRefine / TomoPolish (TomoReconstruct's tilts input)
        tomograms=("TomoReconstruct",),
    )


_RUN_OPTIONS = ("wait", "inline", "label", "log", "timeout", "lane", "jobs_per_gpu", "gpu_busy_ok", "follow")
KINDS = ("movies", "micrographs", "picks", "particles", "poses", "classes2d", "map", "refinement", "mask",
         "tilt_series", "tomograms")
DONE_BAD = ("failed", "cancelled", "deleted")


# ----------------------------------------------------------------------------------------------- registries
def _registry() -> dict:
    """Every job type: the movie jobs, then the particle / map / tomography jobs (jobs.registry())."""
    from .jobs import registry
    from .moviejobs import movie_registry
    out = dict(movie_registry())
    out.update(registry())
    return out


_SPECIAL_NAMES = {"Import": "import_movies"}       # `import` is a keyword


def method_name(job_type: str) -> str:
    """The Project method of a job type: snake_case (MotionCtf -> motion_ctf, Refine3D -> refine3d, Import ->
    import_movies)."""
    if job_type in _SPECIAL_NAMES:
        return _SPECIAL_NAMES[job_type]
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", job_type).lower()


def _spec_of(job_type: str):
    reg = _registry()
    if job_type in reg:
        return reg[job_type]
    low = str(job_type).strip().lower()
    for t, sp in reg.items():
        if low in (t.lower(), method_name(t)):
            return sp
    from .uimeta import display_name
    for t, sp in reg.items():
        if low == display_name(t).lower():
            return sp
    raise ValueError(f"unknown job type {job_type!r} (known: {', '.join(sorted(reg))})")


# ------------------------------------------------------------------------------------------------- Project
def open(path: str, create: bool = False, group: str | None = None) -> "Project":      # noqa: A001 - cel.open(path)
    """The project at `path`. create=True makes a new (empty) project there when there is none; otherwise a folder
    without a project.db is an error (a typo must not make an empty project). group: a new project's folder given to
    this group (your laboratory's, for example: group read / write, setgid folders - users.share_with_group, docs/multi-user.md)."""
    p = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.exists(os.path.join(p, "project.db")) and not create:
        raise FileNotFoundError(f"no Celeris project at {p} (cel.open(path, create=True) makes one)")
    new = not os.path.exists(os.path.join(p, "project.db"))
    if group and new:
        import grp
        try:
            grp.getgrnam(group)
        except KeyError:
            raise ValueError(f"no group {group!r} on this machine") from None
    from . import audit
    audit.set_default("api", overwrite=False)    # (the audit trail's front end, unless another one runs this process)
    from . import catalogdb
    probs = catalogdb.check_on_open(p)          # (quick_check, once per process: a damaged catalog is recorded and
    if probs:                                   # opens read-only - repair_catalog() mends it)
        import warnings
        warnings.warn(f"the catalog of {p} is damaged ({'; '.join(probs[:2])}): it opens read-only until "
                      "repaired (cel.open(path).repair_catalog() or `celeris repair-catalog`)", stacklevel=2)
    out = Project(p)
    if group and new:
        from . import users
        users.share_with_group(p, group)
    try:                                   # the user's project list (userprojects.py): every dashboard can switch to it
        from . import userprojects
        userprojects.add(p)
    except Exception:                      # noqa: BLE001 - a convenience: never fails an open
        pass
    return out


def handover(path: str, owner: str, password: str | None = None, force: bool = False) -> dict:
    """Make this OS account the one that runs the project's dashboard and jobs from now on (users.handover: recorded
    in the audit trail; refused while the old account's dashboard serves it unless force). owner: the project user who
    becomes its owner - an existing co-owner, or a new name with a password."""
    from . import audit, users
    audit.set_default("api", overwrite=False)
    return users.handover(os.path.abspath(os.path.expanduser(str(path))), owner, password, force=force)


def projects() -> list[dict]:
    """The user's projects (~/.config/celeris/projects.json: every one opened in a dashboard, by cel.open or the
    CLI), newest first: root, opened, host, and whether it is reachable from here (exists)."""
    from . import userprojects
    return [dict(x, exists=os.path.isfile(os.path.join(x["root"], "project.db"))) for x in userprojects.read()]


def update_dashboard(port: int | None = None, wait: bool = True, reason: str = "", check_only: bool = False,
                     timeout: float = 600.0, user: str = "", password_file: str = "", log=print) -> dict:
    """Update this account's running dashboard on this machine to its origin's newest commit, as `celeris web update` does
    (selfupdate.request_update): the dashboard's own update path with every check and refusal of its Update button, and only when
    its owner allows updates asked for by scripts and agents (Project > Compute & storage; lanes.yaml local update_requests).
    port: the dashboard's port when several run; wait: until the restarted dashboard answers on the new commit; reason: kept with
    who asked and shown on the dashboard; check_only: only ask origin. log: one line per stage (None: quiet).
    Returns {status, code, before, after, message, base}: status updated / current / asked / checked / refused / failed /
    offline / unclear / no_dashboard, before / after the commits the dashboard ran, message the reason when it did not update."""
    from . import audit, selfupdate
    audit.set_default("api", overwrite=False)
    return selfupdate.request_update(port, wait=wait, reason=reason, check_only=check_only, timeout=timeout, user=user,
                                     password_file=password_file, say=log)


open_project = open


def _ids(store: _Store, v):
    """A job reference given to the API (JobResult, project Job, number, name) -> its job number; lists element
    by element; other values unchanged. A JobResult / Job of another project is refused (ValueError): its number names
    another job here (B.delete(a_job) moved B's job of that number to the Trash)."""
    if isinstance(v, (JobResult, _Job)):
        root = v.project.root if isinstance(v, JobResult) else v.root
        if root and os.path.realpath(root) != os.path.realpath(store.root):
            raise ValueError(f"{v!r} is a job of {root}, not of {store.root}: a job of another project is not given "
                             "by its number here (that number is another job in this project)")
        return v.id
    if isinstance(v, (list, tuple)):
        return type(v)(_ids(store, x) for x in v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _printer(log):
    if log is True:
        return lambda line: print(line, flush=True)
    if callable(log):
        return log
    return None


def _queue_params(gpu_param, jobs_per_gpu, gpu_busy_ok, follow) -> dict:
    """The queue's parameters of a job run / run_each queue (scheduler.own_hold reads the GPU ones)."""
    own = dict(gpus=gpu_param) if gpu_param else {}
    if jobs_per_gpu:
        own["jobs_per_gpu"] = int(jobs_per_gpu)
    if gpu_busy_ok:
        own["gpu_busy_ok"] = True
    if follow:
        own["follow"] = True
    return own


def _suits(project, spec, inp, job, settings: dict) -> bool:
    """Whether job fits the settings an input's "latest" is asked with: an InitialModel's start "classes" (2D classes)
    or classes listed (a job that has classes: a Class2D, a Select of one, a 3D classification)."""
    if spec.type != "InitialModel" or inp.name != "class2d":
        return True
    from .jobs_initial import _has_2d_classes
    from .jobinputs_core import _truthy
    from .project import has_classes
    start = str(settings.get("start") or "auto").strip().lower()
    if start == "classes" or _truthy(settings.get("start_check", False)):     # (text booleans: "false" is off)
        return _has_2d_classes(project, job)
    if settings.get("classes") not in (None, "", 0, [], ()):
        if not (_has_2d_classes(project, job) or has_classes(job)):
            return False
        from .jobinputs import _reg
        from .jobinputs_apply import check_class_range, classes_2d
        from .jobinputs_core import _class_list
        try:                                        # (classes the job has: a 2-class Class3D does not hold class 3)
            ks = _class_list(settings["classes"])
            if job.type == "Class2D":
                check_class_range(project, _reg()[spec.type], "classes", ks, job, classes_2d(project, job)[0],
                                  two_d=True)
            elif has_classes(job):
                check_class_range(project, _reg()[spec.type], "classes", ks, job)
        except ValueError:
            return False
    return True


class Project:
    """A Celeris project (cel.open). `store` is the underlying project.Project (catalog, tables) for anything this
    API does not wrap. Job types are methods: prj.refine3d(...), prj.sharpen(...), ... (help(prj.sharpen))."""

    def __init__(self, root: str):
        self.store = _Store(root)
        self.root = self.store.root
        self._procs = {}                       # pid -> Popen of the job processes this Python process started
        _install()

    @classmethod
    def from_store(cls, store: _Store) -> "Project":
        """The API's view of an open project.Project (the MCP server's, a dashboard's): no second catalog connection."""
        p = cls.__new__(cls)
        p.store, p.root, p._procs = store, store.root, {}
        _install()
        return p

    def __repr__(self):
        return f"<celeris Project {self.root} ({len(self.store.jobs())} jobs)>"

    def __getattr__(self, name):               # a job type registered after this module was imported
        if name.startswith("_"):
            raise AttributeError(name)
        _install()
        if name in type(self).__dict__:
            return getattr(self, name)
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r} (job types: "
                             f"{', '.join(method_name(t) for t in _registry())})")

    # ---------------------------------------------------------------- jobs
    def job(self, ref) -> "JobResult":
        """A job by number (12, "012"), folder name, label, or JobResult."""
        return JobResult(self, self.store.job(_ids(self.store, ref)).id)

    def __getitem__(self, ref) -> "JobResult":
        return self.job(ref)

    def _types(self, type_or_kind) -> tuple | None:
        if type_or_kind in (None, "", "any", "all"):
            return None
        if isinstance(type_or_kind, (list, tuple, set)):
            return tuple(t for x in type_or_kind for t in (self._types(x) or ()))
        k = _kinds()
        if type_or_kind in k:
            return k[type_or_kind]
        return (_spec_of(type_or_kind).type,)

    def _job_rows(self):
        from .scheduler import job_status
        rows = self.store.jobs()
        cancelled = rows["status"] == "cancelled"
        if cancelled.any():
            rows.loc[cancelled, "status"] = [job_status(r, self.store) for r in rows[cancelled].itertuples()]
        return rows

    def jobs(self, type=None, status=None) -> pd.DataFrame:  # noqa: A002 - as Project.jobs
        """The job list: id, name, type, label, status, inputs (job numbers), key (the key numbers the job list
        shows), created, updated. type: a job type, a kind (KINDS: "map", "poses", "particles", ...) or a list;
        status: one status or a list."""
        from .jobspec import key_of
        df = self._job_rows()
        types = self._types(type)
        if types is not None:
            df = df[df["type"].isin(types)]
        if status is not None:
            df = df[df["status"].isin([status] if isinstance(status, str) else list(status))]
        df = df.copy()
        df["inputs"] = [json.loads(x) for x in df["inputs"]]
        reg = _registry()
        df["key"] = [key_of(t, self.store.summary_of(int(i)), reg) for t, i in zip(df["type"], df["id"])]
        for c in ("created", "updated"):                 # local time
            df[c] = [pd.Timestamp.fromtimestamp(float(x)) for x in df[c]]
        return df[["id", "name", "type", "label", "status", "inputs", "key", "created", "updated"]].reset_index(drop=True)

    def latest(self, type_or_kind="any", finished: bool = True) -> "JobResult":
        """The newest job of a type ("Refine3D"), a kind ("map", "poses", "particles", "mask", ...: KINDS) or a list of
        them; finished=False: also unfinished ones (queued, running, waiting, suspended), never failed / cancelled ones.
        LookupError when there is none."""
        df = self._job_rows()
        types = self._types(type_or_kind)
        if types is not None:
            df = df[df["type"].isin(types)]
        df = df[df["status"] == "finished"] if finished else df[~df["status"].isin(DONE_BAD)]
        if type_or_kind == "mask":               # a refinement / Sharpen ... holds a mask only when it wrote one
            from .jobinputs import MASK_WRITERS, OPTIONAL_HOLDS, _optional_held
            keep = [t not in MASK_WRITERS and "mask" not in OPTIONAL_HOLDS.get(t, ())
                    or _optional_held(self.store.job(int(i)), "mask") for t, i in zip(df["type"], df["id"])]
            df = df[keep]
        if not len(df):
            raise LookupError(f"no {'finished ' if finished else ''}{type_or_kind} job in {self.root}")
        return JobResult(self, int(df["id"].iloc[-1]))

    def best_map(self, types=("Refine3D", "HeteroRefine", "Class3D", "InitialModel")) -> "JobResult":
        """The finished job with the best (smallest) resolution among these types (a multi-class job counts with its
        best class; JobResult.map() of it gives the class with most particles, map(cls=k) any). Ties: the newest.
        LocalRefine is left out by default (a focused resolution is of a region only)."""
        best = None
        for r in self.store.jobs().itertuples():
            if r.type not in types or r.status != "finished":
                continue
            s = self.store.summary_of(int(r.id))
            res = s.get("resolution_a") or s.get("best_resolution_a")
            try:
                res = float(res)
            except (TypeError, ValueError):
                continue
            if res > 0 and (best is None or res <= best[0]):
                best = (res, int(r.id))
        if best is None:
            raise LookupError(f"no finished {'/'.join(types)} job with a resolution in {self.root}")
        return JobResult(self, best[1])

    def types(self) -> pd.DataFrame:
        """Every job type: type, method (the Project method), name (plain words), group, title, inputs."""
        from .uimeta import TYPES, _order
        order = _order()
        rows = []
        for t, sp in _registry().items():
            g = order.get(t, ("Utilities", 99, 999))
            rows.append(dict(type=t, method=method_name(t), name=TYPES.get(t, {}).get("name", t), group=g[0],
                             order=g[2], title=sp.title, inputs=[i.name for i in sp.inputs]))
        return pd.DataFrame(rows).sort_values("order").drop(columns="order").reset_index(drop=True)

    def describe(self, job_type) -> dict:
        """A job type's inputs and settings with their help (jobspec.describe + uimeta.annotate, as the New job form)."""
        from .jobspec import describe
        from .uimeta import annotate
        return annotate([describe(_spec_of(job_type))])[0]

    def check(self, job_type, inputs: dict | None = None, settings: dict | None = None, *, preset: str | None = None,
              **kwargs) -> dict:
        """Would this job be made? run()'s arguments, checked by the code that makes the job (jobs.check_job) and
        nothing made or written: dict(ok, error - the refusal in the words run() would raise -, type, inputs - as they
        resolve (the poses a particles input brings, "latest" as a job number) -, settings - every value the job would
        run with -, join - what several jobs given for one particles input would be joined to).

            c = prj.check("Refine3D", particles=12, sym="D2")
            if not c["ok"]: print(c["error"])"""
        from .jobs import check_job
        try:
            spec = _spec_of(job_type)
            gpus = kwargs.pop("gpus", None)      # run()'s own options: taken as run takes them (gpus: the job's
            for k in _RUN_OPTIONS:               # setting where it has one), not refused as unknown settings
                kwargs.pop(k, None)
            ins, st = self._split(spec, inputs, settings, kwargs, preset=preset)
            if gpus is not None:
                g = ",".join(str(int(x)) for x in gpus) if isinstance(gpus, (list, tuple)) else str(gpus)
                if "gpus" in {f.name for f in dataclasses.fields(spec.settings)}:
                    st.setdefault("gpus", g)
                else:
                    from .jobspec import gpus_value
                    gpus_value(g)
            if preset:
                from .jobpresets import apply as _apply_preset
                ins, st, _ = _apply_preset(self.store, spec.type, preset, ins, st)
        except (TypeError, ValueError, LookupError, KeyError) as e:
            return dict(ok=False, error=str(e.args[0] if e.args else e), type=str(job_type), inputs={}, settings={},
                        join={})
        return check_job(self.store, spec.type, ins, st)

    def candidates(self, job_type, input: str) -> pd.DataFrame:  # noqa: A002 - the input's name, as in describe()
        """The jobs an input of a job type can take, newest first (the New job form's chooser, jobinputs.candidates):
        one row per job with its id, name, type, status and what it holds (particles, box, pixel size, resolution,
        classes). Empty: nothing in the project fits - describe(job_type) says what the input needs."""
        from .jobinputs import candidates
        spec = _spec_of(job_type)
        rows = candidates(self.store, spec.type, input)
        return pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict,))} for r in rows])

    def prefill(self, job_type, from_job=None, **given) -> dict:
        """The inputs the New job form would start with (jobinputs.prefill): particles with their poses wherever
        they exist, from the job you came from (from_job) or the newest refinement of the same particles. Returns
        dict(inputs, notes: one line per particles input); pass inputs to run() / check()."""
        from .jobinputs import prefill
        spec = _spec_of(job_type)
        given = {k: _ids(self.store, v) for k, v in given.items()}
        return prefill(self.store, spec.type, given, None if from_job is None else _ids(self.store, from_job))

    def next(self, ref, limit: int = 6) -> list[dict]:
        """The usual next jobs after a job (the job page's Next button first, jobinputs.suggest_next): dicts with
        type, inputs, settings and why (one plain line). Run one with prj.run(s["type"], s["inputs"], s["settings"])
        or JobResult.run_next() (a row may leave an input to choose, e.g. a LocalRefine's mask: add it to the
        inputs); a row of type "workflow" with prj.apply_workflow(s["workflow"], s["inputs"],
        s["settings"])."""
        from .jobinputs import suggest_next
        return suggest_next(self.store, _ids(self.store, ref), None, limit)

    # ---------------------------------------------------------------- presets
    def presets(self, job_type=None) -> pd.DataFrame:
        """The settings presets (of one job type): built-in, the user's and this project's (cel.presets)."""
        return presets(job_type, project=self)

    def save_preset(self, job_type, name: str, settings: dict | None = None, description: str = "",
                    scope: str = "project", **kw) -> dict:
        """cel.save_preset with this project (scope "project": kept in its project.json; "user": every project)."""
        return save_preset(job_type, name, settings, description, scope=scope, project=self, **kw)

    def delete_preset(self, job_type, name: str, scope: str = "project"):
        delete_preset(job_type, name, scope=scope, project=self)

    # ---------------------------------------------------------------- running
    def _resolve_input(self, spec, inp, value, settings: dict | None = None):
        """An input value -> what jobs.new_job takes: job number(s), or a "job:class" string as given."""
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() == "latest":
            types = tuple(getattr(inp, "types", ()) or ()) or _kinds().get(str(getattr(inp, "kind", "") or ""), ())
            if not types:
                raise ValueError(f"{spec.type}: input {inp.name!r} names no job types: give a job, not \"latest\"")
            try:
                return self._latest_taken(spec, inp, types, finished=True, settings=settings)
            except LookupError:
                if getattr(inp, "kind", "") == "tilts":     # a tilt series: a finished one only (a queued / running
                    raise LookupError(f"{spec.type}: no finished tilt series for input {inp.name!r} (\"latest\"): "
                                      f"give the job") from None   # correction is never taken by default)
                try:
                    return self._latest_taken(spec, inp, types, finished=False, settings=settings)
                except LookupError:
                    raise LookupError(f"{spec.type}: no {'/'.join(types)} job for input {inp.name!r} (\"latest\")") \
                        from None
        if isinstance(value, (list, tuple)):                 # an input of several jobs
            return [self._resolve_input(spec, inp, v, settings) for v in value]
        return _ids(self.store, value)

    def _latest_taken(self, spec, inp, types, finished: bool, settings: dict | None = None) -> int:
        """The newest job of these types that the input takes (jobinputs.input_refusal: what a job of the type holds by
        its own state counts - a VolumeTools job that moved no poses holds no particles) with the settings asked for
        (InitialModel start "classes" or classes listed: a job with those classes), else LookupError."""
        st = dict(settings or {})
        from .jobinputs import Cached, input_refusal
        df = self._job_rows()
        df = df[df["type"].isin(types)]
        df = df[df["status"] == "finished"] if finished else df[~df["status"].isin(DONE_BAD)]
        prj = Cached(self.store)
        for jid in reversed([int(x) for x in df["id"]]):
            try:
                j_ = prj.job(jid)
                if input_refusal(prj, spec, inp, j_) or not _suits(prj, spec, inp, j_, st):
                    continue
                return jid
            except (ValueError, KeyError, OSError):    # a job that cannot be judged (a refusal raised, a missing row or
                continue                               # file) is not the latest; any other error is a bug: raised
        raise LookupError(f"no {'finished ' if finished else ''}job the input takes")

    def _split(self, spec, inputs, settings, kwargs, preset: str | None = None) -> tuple[dict, dict]:
        """run's and check's arguments -> (inputs as jobs.new_job takes them, settings): **kwargs split by the
        type's input names, map= for the one map input, "latest" and JobResults resolved."""
        names = {i.name for i in spec.inputs}
        fields = {f.name for f in dataclasses.fields(spec.settings)}
        inputs, settings = dict(inputs or {}), dict(settings or {})
        maps_in = [i.name for i in spec.inputs if getattr(i, "kind", "") == "map"]
        for k, v in kwargs.items():
            if k == "map" and k not in names and k not in fields and len(maps_in) == 1:
                k = maps_in[0]        # map= for the one map input of any type (Sharpen "refine", DensityModify "maps")
            if k in names:
                inputs[k] = v
            elif k in fields:
                settings[k] = v
            else:
                raise TypeError(f"{spec.type} has no input or setting {k!r} (inputs: {sorted(names)}; settings: "
                                f"{sorted(fields)})")
        if "map" in inputs and "map" not in names and len(maps_in) == 1:
            inputs[maps_in[0]] = inputs.pop("map")
        bad = set(inputs) - names
        if bad:
            raise TypeError(f"{spec.type} has no input {sorted(bad)} (inputs: {sorted(names)})")
        eff = settings                  # "latest" with the settings the job will have: a preset's under the given ones
        if preset:
            try:
                from .jobpresets import apply as _apply_preset
                _, eff, _ = _apply_preset(self.store, spec.type, preset, {}, dict(settings))
            except (TypeError, ValueError, LookupError, KeyError):
                eff = settings
        ins = {}
        for i in spec.inputs:
            if i.name in inputs and inputs[i.name] is not None:
                ins[i.name] = self._resolve_input(spec, i, inputs[i.name], eff)
        settings = {k: _ids(self.store, v) for k, v in settings.items()}
        return ins, settings

    def run(self, job_type, inputs: dict | None = None, settings: dict | None = None, *, wait: bool = True,
            inline: bool = False, label: str = "", log=True, timeout: float | None = None, gpus=None,
            lane=None, preset: str | None = None, jobs_per_gpu: int = 0, gpu_busy_ok: bool = False,
            follow: bool = False, **kwargs) -> "JobResult":
        """Make a job of any type and run it; returns its JobResult.

        job_type: a registered type ("Refine3D"), its method name ("refine3d") or its plain name. inputs / settings:
        dicts, or both mixed in **kwargs (split by the type's input names). Inputs take a JobResult, a job number or
        name, "latest", or what the input accepts (lists, "job:class"); a particles input given a list of finished
        particle jobs (particles=[12, 15], same box and pixel size) takes their join (a ParticleSets job made and run
        first: jobinputs.make_join). Settings are checked and converted by
        jobspec.coerce (an unknown name is an error); a setting naming a job (e.g. Sharpen mask) also takes a
        JobResult. sym not given: the symmetry of the refinement (classification, ab initio, reconstruction) the inputs
        come from, said in the log (jobinputs.input_symmetry; C1 after a SymExpand, none from a helical refinement).

        Queued (default): the job goes into the project's queue (scheduler.queue_job) exactly as from the dashboard,
        and runs in its own process when its inputs have finished and a GPU is free. wait=True waits for it (raising
        JobFailed / JobWaiting) and starts it and its queued inputs itself when no dashboard does; wait=False returns at
        once (JobResult.wait() later, .status, .log(), .stop()). log: True prints the job's log lines as they come,
        a callable gets each line, False is quiet. gpus: "auto", "0,1" or [0, 1] (nvidia-smi numbers): the job's
        gpus setting when it has one, else where the queue starts it. lane: where it runs (docs/clusters.md) -
        None / "local" this machine, a cluster lane's name, or {"name": ..., "queue", "gpus", "cpus", "mem_gb",
        "time", "extra", "hosts"} (that lane with this job's own resources; hosts: the nodes it may run on, any one
        of them, e.g. ["node07", "node08"]): submitted there when its inputs have finished, and followed
        (cluster.poll) while this script waits.

        preset: a settings preset of this job type by name (cel.presets(job_type): built-in, the user's or the
        project's - docs/presets.md): the job's defaults, then the preset's settings, then the ones given here. What a
        preset could not use (a setting that no longer exists) is printed, not an error.

        follow=True (Pick / DeepPick / Curate on a MotionCtf, Extract on a picking job): start beside the input while it still
        runs, on the micrographs it has made, then on those it adds, and end after it (scheduler.FOLLOWS); default:
        wait for it to finish.

        inline=True: run it here, in this process (scheduler.run_job) - see the module docstring for the trade-off;
        its queued inputs are run (from the queue) and waited for first. Exceptions propagate as raised."""
        from .scheduler import run_job
        from .livesession import queue_user_job, requested_stream
        from .jobs import new_job
        spec = _spec_of(job_type)
        if lane not in (None, "", "local") and inline:
            raise ValueError("inline=True runs the job in this process: not on a cluster lane")
        ins, settings, gpu_param = self._run_args(spec, inputs, settings, kwargs, gpus, preset, log)
        if inline:
            if requested_stream(self.store, spec.type, ins, settings):
                raise ValueError("Live 2D uses the queue. Use inline=False and wait=False.")
            for v in ins.values():                       # its inputs first (queued ones run from the queue)
                for jid in (v if isinstance(v, list) else [v]):
                    if isinstance(jid, (int, np.integer)) and int(jid) > 0:     # (0: an optional input left empty)
                        dep = JobResult(self, int(jid))
                        if dep.status != "finished":
                            dep.wait(timeout=timeout, log=log)
            from . import audit as _audit
            with _audit.making(preset=preset):
                j = new_job(self.store, spec.type, ins, settings, label)
            if gpu_param:
                self.store.update_params(j, gpus=gpu_param)
            if jobs_per_gpu or gpu_busy_ok:              # (read by scheduler.own_hold)
                self.store.update_params(j, jobs_per_gpu=int(jobs_per_gpu or 0), gpu_busy_ok=bool(gpu_busy_ok))
            res = JobResult(self, j.id)
            if self.store.job(j.id).status not in ("finished", "waiting"):   # Import is done when made
                pr = _printer(log)
                run_job(self.store, j.id, log=(lambda *a: pr(" ".join(str(x) for x in a))) if pr else
                        (lambda *a: None), auto_select=False)
            return res
        own = _queue_params(gpu_param, jobs_per_gpu, gpu_busy_ok, follow)
        from . import audit as _audit
        with _audit.making(preset=preset):
            j = queue_user_job(self.store, spec.type, ins, settings, label, lane=lane, params=own or None)
        res = JobResult(self, j.id)
        if wait:
            res.wait(timeout=timeout, log=log)
        return res

    def _run_args(self, spec, inputs, settings, kwargs, gpus, preset, log, sym: bool = True) -> tuple:
        """run's and run_each's inputs and settings (keyword arguments split), gpus given here (the job's gpus setting
        when it has one, else returned as the queue's parameter) and the preset under the settings given, its notes
        printed: (inputs, settings, gpus parameter or None). sym: the inputs' symmetry when not given (run_each: each
        job its own, jobeach.plan)."""
        ins, settings = self._split(spec, inputs, settings, kwargs, preset=preset)
        fields = {f.name for f in dataclasses.fields(spec.settings)}
        gpu_param = None
        if gpus is not None:                         # given here: as explicit as a setting (a preset's gpus under it)
            g = ",".join(str(int(x)) for x in gpus) if isinstance(gpus, (list, tuple)) else str(gpus)
            if "gpus" in fields:
                settings.setdefault("gpus", g)
            else:
                from .jobspec import gpus_value
                gpus_value(g)                        # (refused here, not by a failed job when its turn comes)
                gpu_param = g
        if preset:                                   # only the settings it names, never over the ones given here
            from .jobpresets import apply as _apply_preset
            ins, settings, used = _apply_preset(self.store, spec.type, preset, ins, settings)
            pr = _printer(log)
            for m in used["notes"] + [f"left out: {x}" for x in used["problems"]]:
                if pr:
                    pr(f"[preset {used['name']}] {m}")
        from .jobinputs import with_input_symmetry
        settings, note = with_input_symmetry(self.store, spec.type, ins, settings) if sym else (settings, "")
        if note and (pr := _printer(log)):                    # (not given: the refinement's)
            pr(f"[{spec.type}] {note}")
        return ins, settings, gpu_param

    def run_each(self, job_type, inputs: dict | None = None, settings: dict | None = None, *, wait: bool = False,
                 label: str = "", log=True, timeout: float | None = None, gpus=None, lane=None,
                 preset: str | None = None, jobs_per_gpu: int = 0, gpu_busy_ok: bool = False, follow: bool = False,
                 **kwargs) -> list:
        """One job per class: run(job_type) made once for every reference of the input given several, e.g.
        prj.run_each("Refine3D", particles=["33:1", "33:2", "33:3"]) - three Refine3D jobs, each on its class's
        particles, poses and class map, as if made one at a time (jobeach.py). All are checked before any is made, all
        made before any is queued, all or none. Labels name the source: c033_k1 (class 1 of 033), after `label` if
        given. gpus, lane, preset, jobs_per_gpu, gpu_busy_ok and follow as in run (every job gets them); queued only
        (no inline). Returns their JobResults (wait=True waits for each in turn)."""
        from .jobeach import queue_each
        spec = _spec_of(job_type)
        ins, settings, gpu_param = self._run_args(spec, inputs, settings, kwargs, gpus, preset, log, sym=False)
        own = _queue_params(gpu_param, jobs_per_gpu, gpu_busy_ok, follow)
        from . import audit as _audit
        with _audit.making(preset=preset):
            made = queue_each(self.store, spec.type, ins, settings, label, lane=lane, params=own or None)
        out = [JobResult(self, j.id) for j in made]
        if wait:
            for r in out:
                r.wait(timeout=timeout, log=log)
        return out

    def queue(self, job_type, inputs=None, settings=None, **kwargs) -> "JobResult":
        """run(..., wait=False): queue a job and return its JobResult at once."""
        kwargs.setdefault("wait", False)
        return self.run(job_type, inputs, settings, **kwargs)

    def _drive(self, target: _Job) -> list:
        """Start the queued jobs `target` needs (its queued inputs, then itself) whose inputs have finished, each on
        the GPUs the queue gives it (scheduler.place; a LIGHT_JOB on the CPU when no GPU is free), as the dashboard's
        queue does. A job is claimed in the catalog (queued -> running in one statement) before it is started, so two
        scripts driving one project never start a job twice. Returns the jobs started."""
        from . import gpu
        from .cluster import lane_of, quota_room, submit
        from .clearing import marked_ids
        from .scheduler import (DONE_OK, cpu_only, light, input_status, live_ready, beside, can_ever_start, claim_job, cleared_hold, gpus_in_use,
                                machine_jobs_per_gpu, missing_live_snapshot, queue_gpus, start, tidy_tickets)
        from .review import check_queued, project_gate
        st = self.store
        gate = project_gate(st)                          # (read once per pass)
        jobs = st.jobs(include_deleted=True)
        status = input_status(st, jobs)                 # a stopped movie job that kept micrographs: as finished
        inputs = {int(i): json.loads(x) for i, x in zip(jobs["id"], jobs["inputs"])}
        todo, seen = [], set()
        stack = [target.id]
        while stack:                                     # the target and its queued ancestors
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            if status.get(i) == "queued":
                todo.append(i)
            stack += inputs.get(i, [])
        started = []
        n_gpus = queue_gpus()                            # nvidia-smi numbers the queue may use
        tidy_tickets(st)
        for jid in sorted(todo):
            j = st.job(jid)
            if j.status != "queued":
                continue
            marked = marked_ids(jobs)                    # (as next_job: files it reads cleared - it waits while they
            if marked and cleared_hold(st, j, marked, status):    # are made again, else fails)
                continue
            if missing_live_snapshot(st, j, status):
                continue
            live = live_ready(j, status, st)             # a Live session's job: starts whatever its input does
            bad = [] if live else [i for i in j.inputs if status.get(i, "deleted") in DONE_BAD]
            if bad:                                      # as scheduler.next_job
                names = ", ".join(st.job(i).name for i in bad if i in status)
                from .scheduler import _fail_queued        # (only while still queued: scheduler.next_job)
                if _fail_queued(st, j, dict(error=f"input {names or bad} did not finish")):
                    status[jid] = "failed"
                continue
            ready = live or all(status.get(i) in DONE_OK for i in j.inputs) or beside(st, j, status) is not None
            if not ready:
                continue
            if not live and all(status.get(i) in DONE_OK for i in j.inputs) and not check_queued(st, j, gate):
                continue                                 # an input flagged, gate on: held (review.py, as next_job)
            if lane_of(j) is not None:                   # a cluster lane: submitted (no GPU of this machine)
                if not quota_room(st, j):                # (a Live session's jobs elsewhere: its quota's cluster_jobs)
                    continue
                started += submit(st, j)
                jobs = st.jobs(include_deleted=True)
                status = input_status(st, jobs)        # (a stopped movie job that kept micrographs: finished)
                continue
            try:
                use = gpus_in_use(st, n_gpus)
                cpu = cpu_only(j) and not light(j)       # (a long LigandRestraints list: not light, yet never on a GPU -
                #                                          it takes no GPU slot and waits for none, as next_job's CPU pass)
                got = claim_job(st, j, n_gpus, per=machine_jobs_per_gpu(1)) if not cpu and can_ever_start(j, use) else None
            except TimeoutError:                         # the GPU ledger's gate held elsewhere (gpulock.GATE_WAIT_S):
                continue                                 # not now - the next pass; it failed the user's wait() before
            except ValueError as e:                      # a gpus setting this queue can never give (as next_job)
                from .scheduler import _fail_queued        # (another queue may have started it since the read)
                if _fail_queued(st, j, dict(st.summary_of(j), error=str(e))):
                    status[jid] = "failed"
                continue
            g = got.gpus if got is not None else None
            if got is None and not light(j) and not cpu:
                continue                                 # no free GPU: it waits (the queue will run it)
            try:
                from .scheduler import _claim            # claim it: nobody else starts it now (its run_attempt:
                n = 1 if _claim(st, j) else 0            # a stop before its process exists is not written over)
            except BaseException:                        # (e.g. "database is locked"): the GPU slot is given back -
                if got is not None:                      # held, every dashboard on the machine saw that GPU busy
                    got.release()                        # until this process ended
                raise
            if n != 1:
                if got is not None:
                    got.release()
                continue
            try:
                proc = start(st, jid, auto_select=False, gpus=g, device=None if got is not None else "cpu",
                             claimed=True, hold=got.hold if got is not None else None,
                             limit=got.limit if got is not None else None)
            except BaseException as e:                   # not started (a failure before its process existed: start()
                if getattr(e, "started_pid", None) is None and st.job(jid).status == "running":   # raises nothing
                    st.set_status(st.job(jid), "queued")  # after it): back in the queue
                raise
            self._procs[proc.pid] = proc
            started.append(st.job(jid))
            jobs = st.jobs(include_deleted=True)
            status = input_status(st, jobs)
        return started

    # ---------------------------------------------------------------- other project actions
    def session(self, particles, workdir: str | None = None, **load):
        """A 2D classification Session (session.py) on a particle job's images (an Extract, Select, Polish ...):
        Session.classify / isac / select / export in seconds, without making jobs. workdir: its results (default:
        <project>/sessions/<job>). load: Session.load's options (diameter, max_res, gpus, subset, ...)."""
        from .jobs import particle_source
        from .session import Session as _Session
        j = self.job(particles)
        s = _Session(workdir or os.path.join(self.root, "sessions", j.name), log=load.pop("log", print))
        s.load(particle_source(self.store, j.id), **load)
        return s

    def stop(self, ref):
        """Stop a running job (scheduler.stop: its process ends, the job is cancelled)."""
        from .scheduler import stop
        stop(self.store, self.job(ref).id)
        return self.job(ref)

    def cancel(self, ref):
        """Cancel a queued or waiting job (scheduler.cancel)."""
        from .scheduler import cancel
        cancel(self.store, self.job(ref).id)
        return self.job(ref)

    def render(self, spec=None, out: str = "view.png", width: int = 1600, height: int | None = None, **kw) -> str:
        """A PNG of the dashboard's 3D view of maps / a model of this project (render.py; celeris.viewspec.help_text() lists
        the spec's keys; keyword arguments are spec keys or render options). Returns the path."""
        from . import render as rd
        return rd.render(self, spec, out=out, width=width, height=height, **kw)

    def view_url(self, spec=None, **kw) -> str:
        """The standalone 3D view of a spec as a URL (a temporary view server of this Python process): pose it by hand,
        Copy view spec, give that to render()."""
        from . import render as rd
        return rd.view_url(self, spec, **kw)

    def downstream(self, ref) -> list:
        """The jobs made from a job, directly or further down (names, in the order they were made)."""
        return self.store.descendants(self.job(ref).id)

    def delete(self, ref, downstream: bool = False, force: bool = False) -> list:
        """Move a job to the project's Trash/. Refused when other jobs used it, unless downstream=True (it and every
        job made from it, the last made first; refused before anything moves if one of them runs) or force=True (only
        this one; the others keep their results). Returns the Trash folders (relative to the project)."""
        j = self.job(ref)
        out = self.store.delete_tree(j.id) if downstream else [self.store.delete_job(j.id, force=force)]
        return [self.store.rel(p) for p in out]

    # ---------------------------------------------------------------- disk space (clearing.py)
    def _ids(self, jobs) -> list:
        jobs = jobs if isinstance(jobs, (list, tuple)) else [jobs]
        return [self.job(j).id for j in jobs]

    def clear_plan(self, jobs) -> dict:
        """A dry run of clear(jobs): per job the files and bytes that would go (micrographs, particle stacks, maps),
        how it would run again (exact / new / as_new), and what is refused and why. files: the confirm number."""
        from . import clearing
        return clearing.plan(self.store, self._ids(jobs))

    def clear(self, jobs, confirm: int | None = None, delete: bool = False) -> dict:
        """Free disk space: these finished jobs' micrographs / particle stacks / maps moved to the project's Trash/
        (delete=True: deleted now), their dashboard caches deleted; each job stays in the list with its settings,
        numbers, figures and tables, marked cleared, and run_again() makes its files again in place. Refused for
        imports, Live jobs, jobs a running / queued job reads, folders linked into another project. confirm: the
        number of files clear_plan() counted (needed with delete=True; moved to Trash without it: restore_cleared
        undoes that). Returns {results, bytes, files}."""
        from . import clearing
        ids = self._ids(jobs)
        if confirm is None:
            if delete:
                raise ValueError("delete=True deletes for good: pass confirm=clear_plan(jobs)['files']")
            confirm = clearing.plan(self.store, ids)["files"]
        return clearing.clear(self.store, ids, confirm, delete=delete, log=lambda *a: None)

    def restore_cleared(self, ref) -> dict:
        """A cleared job's files renamed back from the Trash (exact, no run)."""
        from . import clearing
        return clearing.restore(self.store, self.job(ref).id, log=lambda *a: None)

    def run_again(self, ref, chain: bool = False, confirm: bool = False, as_new: bool = False) -> "JobResult":
        """A cleared job queued to make its files again from its stored settings and inputs, in place (same number:
        the jobs made from it keep their inputs). MotionCtf / Extract: the same micrographs / particle uids, checked
        after the run (params rerun_after_clear.check); any other type: a new run, not bit for bit - confirm=True when
        finished jobs used it; a job with classes others chose from runs again as a new job (as_new=True). chain: the
        cleared inputs it needs first, in order. Returns the job (wait() it: its queued inputs start first)."""
        from . import clearing
        out = clearing.run_again(self.store, self.job(ref).id, chain=chain, confirm=confirm, as_new=as_new,
                                 log=lambda *a: None)
        return self.job(out["queued"][-1])

    def trash(self) -> list:
        """What the project's Trash/ holds: [{name, what (cleared files / a deleted job / an earlier run), bytes}]."""
        from . import clearing
        return clearing.trash_entries(self.store)

    def empty_trash(self, confirm: int) -> dict:
        """Delete the Trash for good. confirm: len(trash()). Cleared jobs can still run again afterwards."""
        from . import clearing
        return clearing.empty_trash(self.store, confirm, log=lambda *a: None)

    def claim_storage(self, confirm: int | None = None, re_mark: bool = False, forget=None) -> dict:
        """The project's folders on other disks (links of data/, jobs/, data/NNN, jobs/<job>) marked as its own, so
        that Purge, clear and Empty Trash may delete through them (storage.py). Without confirm: the plan (each
        folder: mark / re-mark / ours / refused, why, warn); confirm = the plan's to_mark marks the "mark" ones;
        re_mark=True with confirm = to_mark + to_remark also marks again those whose mark names this project's old
        place (a moved project - a copy whose original moved reads the same). forget: earlier places, typed as the
        plan's earlier_roots lists them, that no project uses any more (a moved project whose old place cannot be
        reached for good), forgotten first (storage.forget_earlier)."""
        return self.store.claim_storage(confirm, re_mark=re_mark, forget=forget)

    # ---------------------------------------------------------------- the catalog's file (catalogdb.py)
    def catalog_status(self) -> dict:
        """The catalog file: journal mode wanted, network file system, damage record, why this process may not write
        it (refusal: damaged / being repaired / served by a dashboard on another machine), backups, last repair."""
        from . import catalogdb
        return catalogdb.status(self.root)

    def check_catalog(self, full: bool = False) -> list:
        """quick_check (full: integrity_check) of the catalog: [] when sound; a damaged one is recorded (writes are
        then refused until repair_catalog)."""
        from . import catalogdb
        probs = catalogdb.check(os.path.join(self.root, "project.db"), full=full)
        if probs:
            catalogdb.mark_damaged(self.root, probs, "integrity_check" if full else "quick_check")
        return probs

    def backup_catalog(self) -> str | None:
        """A backup of the catalog now (backups/project-YYYYmmdd-HHMMSS.db); None when none was made."""
        from . import catalogdb
        return catalogdb.backup(self.root, log=print)

    def repair_catalog(self, force: bool = False, wait_s: float = 60.0) -> dict:
        """Repair a damaged catalog (catalogdb.repair: damaged files copied aside to backups/damaged-<time>/, rows
        recovered, rows lost filled from the newest intact backup, checked, swapped in). Waits up to wait_s for other
        processes of this machine to close the catalog (force: go on). Returns what it did."""
        from . import catalogdb
        rep = catalogdb.repair(self.root, wait_s=wait_s, force=force)
        self.store = _Store(self.root)
        return rep

    # ---------------------------------------------------------------- workflows (jobworkflows.py)
    def workflows(self) -> pd.DataFrame:
        """The workflows (cel.workflows): built-in, the user's and this project's."""
        return workflows(project=self)

    def workflow(self, name) -> dict:
        """One workflow, checked against the settings of this version: its slots (the inputs it needs), jobs (key,
        type, values, ask, inputs) and problems."""
        from .jobworkflows import get
        return get(name, self.store)

    def save_workflow(self, name: str, jobs, description: str = "", scope: str = "project",
                      before: bool = False) -> dict:
        """Keep jobs of this project as a workflow: jobs = a list of jobs, or one job = it and every job made from it
        (before=True: also every job it was made from). scope "project" (project.json) or "user" (every project,
        ~/.config/celeris/workflows.yaml). What was left out (settings naming files, values the project's context
        gave) is in the result's notes."""
        from .jobworkflows import capture, family, save
        if isinstance(jobs, (list, tuple)):
            refs = [self.job(x).id for x in jobs]
        else:
            refs = family(self.store, self.job(jobs).id, before=before)
        c = capture(self.store, refs)
        w = save(c["workflow"], name, description, scope=scope, project=self.store)
        return dict(w, notes=c["notes"], left_out=c["left_out"])

    def apply_workflow(self, name, inputs: dict | None = None, settings: dict | None = None, label: str = "",
                       lane=None, preview: bool = False, log=True, **slots):
        """Queue every job of a workflow (cel.workflows()) on this project: inputs = {slot: job} (or the slots as
        keywords: particles=12), a JobResult / number / name / "job:class"; settings = {job key | type | "*": {setting:
        value}} over the workflow's values (e.g. {"*": {"sym": "D2"}}), "rounds": n for a workflow with a repeated
        block (its jobs of round r keyed <key>_r; a block key's settings reach every round); label: a prefix of the
        jobs' labels; lane: where they run (None: this machine). Each job is made as by hand (jobs.new_job: the
        context's stain defaults and the sample's sizes under the values) and queued on the ones before it; none is
        queued unless all could be made. preview=True: the plan only (settings per job and where each comes from, what is missing). Returns
        {key: JobResult} in the workflow's order (wait on the last one: it starts the others)."""
        from .jobworkflows import apply, plan
        ins = {k: _ids(self.store, v) for k, v in dict(inputs or {}, **slots).items()}
        if preview:
            return plan(self.store, name, ins, settings, label)
        pr = _printer(log)
        r = apply(self.store, name, ins, settings, label, lane=lane, log=pr)
        if pr:
            for n in r["notes"]:
                pr(f"[workflow] {n}")
        return {j["key"]: JobResult(self, self.store.job(j["name"]).id) for j in r["jobs"]}

    # ---------------------------------------------------------------- particle stacks' format (particlestore.py)
    @property
    def particle_format(self) -> str:
        """The format jobs made from now on write their particle stacks in (project.json "particle_format"): "mrcs"
        (MRC float16, the default), "int8" (Celeris's compact .npy, half the size) or "int8-zstd" (.i8z, about 2.6x
        smaller); numpy reads both compact ones - particlestore's docstring. Jobs already made keep theirs; exports to RELION / cryoSPARC are MRC either way."""
        from .particlestore import project_format
        return project_format(self.store)

    @particle_format.setter
    def particle_format(self, fmt: str):
        from .particlestore import set_project_format
        set_project_format(self.store, fmt)

    # ---------------------------------------------------------------- review gate (review.py)
    @property
    def review_gate(self) -> bool:
        """Whether a job made from a result a check flagged waits until that result is marked as checked (project.json
        review_gate; off by default: a flag is a warning, JobResult.review). Set True to hold such jobs; recorded in
        the audit trail."""
        from .review import project_gate
        return project_gate(self.store)

    @review_gate.setter
    def review_gate(self, on: bool):
        from .review import set_gate
        set_gate(self.store, bool(on))

    # ---------------------------------------------------------------- the sample (sample.py)
    @property
    def sample(self):
        """What the particles are (Project > Sample in the dashboard), read now: a sample.Sample - name, components
        (sample.component("Fab"), by name, chain or UniProt id), mass_da, volume_a3, symmetry (the user's statement),
        diameter_a, longest_a, ids("pdb" | "emdb" | "uniprot" | "alphafold" | "doi"), choices(kind)."""
        from .sample import Sample, read
        return Sample(read(self.store))

    def set_sample(self, **fields):
        """Change fields of the sample and save it (project.json "sample"): name, description, organism,
        expression_system, particle_type, membrane_mimetic, notes, components (list of dicts: name, chains, copies,
        kind, sequence, uniprot, longest_a, mass_da), ligands, symmetry, helical_rise_a / helical_twist_deg /
        helical_sym, longest_a, diameter_a, pdb / emdb / uniprot / alphafold / doi (lists), collection (dict).
        Lists replace the old ones. Returns the Sample."""
        from .sample import Sample, update
        return Sample(update(self.store, **fields))

    def fetch_sample(self, pdb=(), uniprot=(), emdb=(), alphafold=(), apply: bool = True):
        """Fill the sample from public records - RCSB (PDB), UniProt, EMDB, AlphaFold DB: a network call, cached in
        models/metadata/ - empty fields filled, components added, ids appended; symmetry never (the deposited
        assembly's is in sample.ref_info). apply=False: only returned. Returns (Sample, what was filled, errors)."""
        from .sample import Sample, fetch
        r = fetch(self.store, pdb=pdb, uniprot=uniprot, emdb=emdb, alphafold=alphafold, apply=apply)
        return Sample(r["sample"]), r["filled"], r["errors"]

    def sample_fasta(self, fasta: str, replace: bool = False, copies: int = 0):
        """Add a FASTA file's entries (its text or a path) to the sample as components: name, sequence, copies and
        chains from the headers ('copies=N', RCSB / UniProt headers), identical entries joined, a component with the
        same sequence updated; replace: the FASTA's entries only. Returns (Sample, added, updated)."""
        from .sample import Sample, add_fasta
        txt = str(fasta)
        if "\n" not in txt and os.path.isfile(os.path.expanduser(txt)):
            with builtins.open(os.path.expanduser(txt), encoding="utf-8") as f:     # (open here is cel.open)
                txt = f.read()
        r = add_fasta(self.store, txt, replace=replace, copies=copies)
        return Sample(r["sample"]), r["added"], r["updated"]

    def find_structures(self, component, email: str = "", pdb: bool = False, apply: bool = True) -> list:
        """Predicted (AlphaFold DB) and, with pdb, deposited structures for a component's sequence (a network call):
        hits with identity and coverage, best first, stored in the component (the best one chosen when none was).
        email: also BLAST the whole AlphaFold DB at the EBI. Model from sequence builds from the chosen one."""
        from .seqfind import search_component
        return search_component(self.store, component, email=email, pdb=pdb, apply=apply)["hits"]

    def measure_sample(self, map=None, model=None, cls: int = 0, apply: bool = False) -> dict:  # noqa: A002
        """The particle's size from a map job ("012", "12:2") or a model (PDB / AlphaFold id or file): longest_a,
        diameter_a (the middle principal extent), extents_a. apply: write longest_a / diameter_a into the sample."""
        from . import sample as sm
        if model is not None:
            from .modelval import model_source
            r = sm.measure_model(model_source(self.store, str(model), log=lambda *a: None))
        elif map is not None:
            d = sm.derived(sm.read(self.store))
            r = sm.measure_map(self.store, str(int(map) if isinstance(map, JobResult) else map), d["mass_da"], cls,
                               volume_a3=d["volume_a3"])
        else:
            raise ValueError("give map= (a map job) or model= (a PDB id or a file)")
        if apply:
            sm.update(self.store, longest_a=r["longest_a"], diameter_a=r["diameter_a"], size_source=r["source"])
        return r

    # ---------------------------------------------------------------- starred micrographs (stars.py)
    def star(self, stem: str, tags=None, note: str | None = None, kind: str = "micrograph", **kw) -> dict:
        """Star a micrograph (its movie stem) for the project, with optional tags ("publication", "picking", your own)
        and a note; the dashboard shows the star on every page with that micrograph. Starred already: tags / note
        changed where given (add_tags= / remove_tags= change some). prj.starred() makes a micrograph set of the stars."""
        return self.store.star(stem, tags=tags, note=note, kind=kind, **kw)

    def unstar(self, stem: str, kind: str = "micrograph") -> bool:
        """Take a star off (False: there was none)."""
        return self.store.unstar(stem, kind)

    def quarantines(self) -> list:
        """Every micrograph purge (storage.quarantine): tag, micrographs, files held / deleted / restored, bytes."""
        from .storage import quarantines
        return quarantines(self.store)

    def restore_purge(self, tag: str) -> dict:
        """Put a quarantine's files back where they were; its micrographs are no longer purged."""
        from .storage import restore
        return restore(self.store, tag)

    def empty_quarantine(self, tag: str, confirm: int) -> dict:
        """Delete what a quarantine holds, for good: confirm = the number of files held (quarantines()), typed."""
        from .storage import empty_quarantine
        return empty_quarantine(self.store, tag, confirm)

    def stars(self, tags=None, kind: str | None = "micrograph") -> pd.DataFrame:
        """The project's stars, oldest first: stem, movie_id, tags, note, job (the page it was starred on), created
        (tags: only those with one of these; kind None: tilt series too)."""
        return self.store.stars(tags, kind)

    # ---------------------------------------------------------------- audit trail, checksums, records (audit.py)
    def audit(self, job=None, action: str | None = None, user: str | None = None, since: str | None = None,
              until: str | None = None, text: str | None = None, limit: int | None = None) -> pd.DataFrame:
        """The project's audit trail (docs/audit-trail.md), oldest first: seq, utc, action, job, user, frontend, login,
        details, hash. Filters: job, action ("job.deleted", or a prefix "job."), user (OS user or login), since /
        until (ISO date or time, UTC), text (in the details)."""
        from . import audit
        rows = audit.entries(self.store, job=None if job is None else self.store.job(_ids(self.store, job)).id,
                             action=action, user=user, since=since, until=until, text=text, limit=limit)
        names = {int(r.id): r.name for r in self.store.jobs(include_deleted=True).itertuples()}
        return pd.DataFrame([dict(seq=e["seq"], utc=e["utc"], action=e["action"], job=names.get(e["job_id"]),
                                  user=e["actor"].get("user"), frontend=e["actor"].get("frontend"),
                                  login=e["actor"].get("login"), details=e["details"], hash=e["hash"]) for e in rows],
                            columns=["seq", "utc", "action", "job", "user", "frontend", "login", "details", "hash"])

    def verify_audit(self, record: bool = True) -> dict:
        """Walk the audit chain (every hash, link and sequence number; the anchors and records' heads): {ok, entries,
        head, problems, anchors}. record: the result is itself an entry (audit.verified) and the head is anchored."""
        from . import audit
        return audit.verify_and_record(self.store) if record else audit.verify(self.store)

    def export_audit(self, path: str, format: str = "json", **filters) -> str:  # noqa: A002
        """The audit trail (filters as audit()) with its verification, as JSON or CSV at path."""
        from . import audit
        if filters.get("job") is not None:
            filters["job"] = self.store.job(_ids(self.store, filters["job"])).id
        text, _ = audit.export(self.store, format, **filters)
        with builtins.open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return os.path.abspath(path)

    def integrity(self, job=None, files: bool = False) -> dict:
        """Checksums of the files of record (integrity.py): counts by status (pending / done / mismatch / missing ...)
        and problems, for the project or one job; files: the rows too."""
        from . import integrity
        jid = None if job is None else self.store.job(_ids(self.store, job)).id
        out = integrity.status(self.store, jid)
        if files:
            out["files"] = integrity.files(self.store, jid)
        return out

    def hash_files(self, budget_s: float | None = None) -> dict:
        """Compute the pending SHA-256 checksums here (the dashboard does it in a background process)."""
        from . import integrity
        return integrity.hash_pending(self.store, budget_s=budget_s)

    def check_files(self, job=None, rehash: bool = True) -> dict:
        """Read the files of record again and compare (size, time, SHA-256); changes become file.mismatch entries."""
        from . import integrity
        return integrity.check(self.store, None if job is None else self.store.job(_ids(self.store, job)).id, rehash)

    def deposition(self, jobs=None, out_dir: str | None = None, md5: bool = True, particles_mrc: bool = True,
                   precision: str = "float16") -> dict:
        """EMDB (wwPDB OneDep) and EMPIAR deposition files of the jobs marked final (or of `jobs`) in
        <project>/report/deposition (deposition.write): emdb_metadata.cif (em_* categories), fsc_NNN.xml,
        empiar_deposition.json, files.csv (which file to which upload slot, size, md5), README.md (what is filled,
        what is left). Compact particle stacks go to EMPIAR as MRC: an ExportParticles job's stacks, else written
        into the folder's particles_mrc/ (particles_mrc False: named, not written). Returns {dir, files, rows, todo,
        entries, empiar}."""
        from . import deposition
        ids = None if jobs is None else [self.store.job(_ids(self.store, j)).id
                                         for j in (jobs if isinstance(jobs, (list, tuple)) else [jobs])]
        return deposition.write(self.store, ids, out_dir=out_dir, md5=md5, particles_mrc=particles_mrc,
                                precision=precision)

    def onedep_plan(self, job, subtype: str = "single", contour=None, image: str = "") -> dict:
        """What a OneDep deposition of this final map would upload (onedep.plan; no network call; writes only the
        map's folder report/deposition/onedep_NNN): files with their OneDep types, sizes, checksums, voxel sizes and
        contour levels (contour: a number, or one per map by file name or OneDep type); problems; notes."""
        from . import onedep
        return onedep.plan(self.store, self.store.job(_ids(self.store, job)).id, subtype, contour, image)

    def onedep_start(self, job, email: str, users, country: str, contour, subtype: str = "single",
                     image: str = "", related_emdb: str = "", host: str = "", allow_host: bool = False) -> dict:
        """Start a OneDep deposition of this final map with the depositor's own credentials (onedep.start: the
        environment's ONEDEP_REFRESH_TOKEN / ONEDEP_ACCESS_TOKEN or the user's OneDep config file; never stored in
        the project): created, files uploaded, voxel sizes and contour set, processing started. The depositor
        finishes it on the OneDep website (the record's site_url); nothing here submits. A failed run carries on with
        the same deposition when run again. Returns the record written to report/deposition/onedep_NNN/onedep.json."""
        from . import onedep
        return onedep.start(self.store, self.store.job(_ids(self.store, job)).id, email, users, country, contour,
                            subtype, image, related_emdb, host=host or onedep.DEFAULT_HOST, allow_host=allow_host)

    def finalise(self, jobs, title: str = "", signer: str | None = None, password: str | None = None,
                 comment: str = "", pdf: bool = True, **options) -> dict:
        """Freeze a report of these ended jobs as a record (records.py): records/RNNNN_<job>/ with report.html (+ .pdf),
        manifest.json (every result file's SHA-256, the audit chain's head), read-only, recorded. signer: signed as its
        author at once (password: the dashboard password when one is set). Returns the record."""
        from . import records
        ids = [self.store.job(_ids(self.store, j)).id for j in (jobs if isinstance(jobs, (list, tuple)) else [jobs])]
        return records.finalise(self.store, ids, title=title, signer=signer, password=password, comment=comment,
                                pdf=pdf, options=options or None)

    def records(self, job=None) -> list[dict]:
        """The finalised records (all, or a job's), with status final / reviewed / approved / rejected / superseded and
        their signatures."""
        from . import records
        return records.list_records(self.store, None if job is None else self.store.job(_ids(self.store, job)).id)

    def sign(self, record: int, meaning: str, signer: str | None = None, password: str | None = None,
             comment: str = "") -> dict:
        """An electronic signature on a record: meaning authored / reviewed / approved / rejected; signer default this
        OS account (recorded as os_account, not authenticated), password: the dashboard password when one is set - the
        only authenticated signature (else the signature says it is unauthenticated)."""
        from . import audit, records
        return records.sign(self.store, int(record), signer or audit.os_user(), meaning, password=password,
                            comment=comment)

    def request_review(self, record: int, reviewer: str, note: str = "") -> dict:
        from . import records
        return records.request_review(self.store, int(record), reviewer, note)

    def verify_record(self, record: int) -> dict:
        """A record against its manifest and the project now (records.verify_record)."""
        from . import records
        return records.verify_record(self.store, int(record))


# ------------------------------------------------------------------------------------------------- JobResult
_MAP_NAMES = {"map": ("map.mrc", "map_nomask.mrc", "composite_map.mrc"), "nomask": ("map_nomask.mrc",),
              "unmasked": ("map_nomask.mrc",), "sharpened": ("sharpened.mrc",),
              "sharpened_masked": ("sharpened_masked.mrc",), "localres_filtered": ("localres_filtered.mrc",),
              "sharpened_local": ("sharpened_local.mrc",), "half1": ("half1_unfil.mrc", "half1.mrc"), "half2": ("half2_unfil.mrc", "half2.mrc"),
              "composite": ("composite_map.mrc",), "consensus": ("consensus_map.mrc",), "mean": ("mean.mrc",)}
_PICK_JOBS = ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "FilamentPick", "FilamentNet", "TemplateMatch",
              "ImportPicks")


class JobResult:
    """A job of a project and its results. Everything is read from the project when asked (status, summary, files),
    so a JobResult of a running job follows it. Results a job type does not have raise NotAvailable."""

    def __init__(self, project: Project, job_id: int):
        self.project, self.id = project, int(job_id)

    # ---------------------------------------------------------------- record
    @property
    def _job(self) -> _Job:
        return self.project.store.job(self.id)

    @property
    def _store(self) -> _Store:
        return self.project.store

    @property
    def name(self) -> str:
        return self._job.name

    @property
    def type(self) -> str:
        return self._job.type

    @property
    def label(self) -> str:
        return self._job.label

    @property
    def status(self) -> str:
        """queued / waiting / running / suspended / finished / failed / cancelled (read now)."""
        from .scheduler import job_status
        return job_status(self._job)

    @property
    def done(self) -> bool:
        return self.status in ("finished",) + DONE_BAD

    @property
    def path(self) -> str:
        return self._job.path

    @property
    def data_path(self) -> str:
        return self._job.data_path

    @property
    def params(self) -> dict:
        """Everything the job stores (settings, input numbers, run bookkeeping)."""
        return dict(self._job.params)

    @property
    def summary(self) -> dict:
        """The job's key numbers and results (summary.json)."""
        return self._store.summary_of(self.id)

    @property
    def review(self) -> dict:
        """Its review state (review.state): needs_review (a check says the result may be wrong and nobody has marked it
        as checked: a warning), reasons (one sentence each: what was measured, what to try), accepted, held (a queued
        job waiting for review of an input - only with the project's review gate on: why), gate / project_gate."""
        from .review import state
        return state(self._store, self.id)

    def use_anyway(self, note: str = "") -> "JobResult":
        """Mark this flagged result as checked (review.needs_review becomes False; with the project's review gate on,
        the jobs held on it start), or - on a held job - run this job anyway. Recorded in the audit trail."""
        from .review import use_anyway
        use_anyway(self._store, self.id, note)
        return self

    @property
    def settings(self) -> dict:
        """The job's settings (its settings dataclass, upgraded from an older version if need be)."""
        from .jobspec import settings_as_stored
        spec = self._spec()
        if spec is None:
            return {}
        return dataclasses.asdict(settings_as_stored(self._job, spec.settings))

    def citations(self) -> list[dict]:
        """What this job rests on, for its settings (cel.citations(job))."""
        return citations(self)

    def issue_report(self) -> str:
        """A report of this job for a new issue on GitHub, as Markdown: its error and traceback, the run log before the
        error, its changed settings, the Celeris version and the environment, with paths, user and host names, labels,
        movie names and the sample record replaced (issuereport.py). Read it before sending."""
        from .issuereport import markdown
        return markdown(self._store, self.id)

    @property
    def inputs(self) -> dict:
        """Input name -> JobResult (a list for an input of several jobs; a "job:class" value as stored)."""
        spec = self._spec()
        out, p = {}, self._job.params
        for i in (spec.inputs if spec else ()):
            v = p.get(i.name)
            if v in (None, "", 0):
                continue
            out[i.name] = self._ref(v)
        return out

    def _ref(self, v):
        if isinstance(v, (list, tuple)):
            return [self._ref(x) for x in v]
        if isinstance(v, (int, np.integer)) or (isinstance(v, str) and v.isdigit()):
            return JobResult(self.project, int(v))
        return v

    @property
    def key(self) -> str:
        """The key numbers the job list shows ("2.90 Å D2")."""
        from .jobspec import key_of
        return key_of(self.type, self.summary, _registry())

    def _spec(self):
        return _registry().get(self.type)

    def __repr__(self):
        j = self._job
        k = self.key
        return f"<JobResult {j.name} ({j.type}, {j.status})" + (f": {k}" if k else "") + ">"

    def __eq__(self, other):
        return isinstance(other, JobResult) and other.id == self.id and other.project.root == self.project.root

    def __hash__(self):
        return hash((self.project.root, self.id))

    def __int__(self):
        return self.id

    # ---------------------------------------------------------------- waiting, logs, stopping
    @property
    def resolution(self) -> float | None:
        """The result's resolution in A (corrected masked FSC 0.143 of a refinement, a class job's best class), or
        None when the job has none (jobinputs.resolution: the number the dashboard shows)."""
        from .jobinputs import resolution
        return resolution(self.summary or {})

    @property
    def holds(self) -> tuple:
        """What this result holds for other jobs' inputs ("particles", "poses", "map", "halves", "mask", ...):
        what prj.describe(type)["inputs"][i]["require"] asks for."""
        from .jobinputs import holds
        try:
            return tuple(sorted(holds(self._store, self._job)))
        except Exception:                               # noqa: BLE001 - a job without a result yet
            return ()

    @property
    def numbers(self) -> dict:
        """The summary's plain numbers and words (no lists, no nested tables): what a script compares or logs."""
        return {k: v for k, v in (self.summary or {}).items() if isinstance(v, (int, float, str, bool))}

    def next(self, limit: int = 6) -> list[dict]:
        """The usual next jobs after this one (Project.next)."""
        return self.project.next(self.id, limit)

    def edit(self, device=None, log=None):
        """Exemplar's model editing from Python on this Refine model / Fit model job (modeledit_api.ModelEditor): tools,
        checks, accept / undo, save() as a new job. The edits are kept in the job's model_edit folder as the page keeps them."""
        from .modeledit_api import ModelEditor
        return ModelEditor(self.project.store, self.id, device=device, log=log)

    def run_next(self, which=0, **kwargs) -> "JobResult":
        """Run one of next(): its number in that list (0: the job page's Next button), its job type, "workflow" (the
        first workflow row) or a workflow's name; settings and
        run control (wait, inline, lane, ...) as in Project.run, over the suggestion's own. A workflow row (type
        "workflow", e.g. after a Sieve) is queued by Project.apply_workflow (lane, label, log; other keywords: settings
        of every job of it that has them, a name no job of it has is refused) and its last job returned - waited for
        (wait=True, the default, with timeout and log; it starts the jobs before it) or at once (wait=False).
        inline=True, preset, follow, jobs_per_gpu and gpu_busy_ok are run control of one job: refused for a workflow."""
        nx = self.next(limit=12)
        if not nx:
            raise LookupError(f"{self.name}: nothing is suggested after this job")
        if isinstance(which, str):                   # a job type, "workflow" (the first workflow row) or a workflow's name
            pick = builtins.next((s for s in nx if s["type"] == "workflow" and which in ("workflow", s.get("workflow"))),
                                 None)
            if pick is None and which != "workflow":
                t = _spec_of(which).type
                pick = builtins.next((s for s in nx if s["type"] == t), None)
            if pick is None:
                raise LookupError(f"{self.name}: {which} is not among the suggested next jobs "
                                  f"({[s.get('workflow') or s['type'] for s in nx]})")
        else:
            pick = nx[int(which)]
        if pick["type"] == "workflow":
            return self._run_workflow_row(pick, kwargs)
        st = {k: v for k, v in (pick.get("settings") or {}).items() if k not in (pick.get("auto_keys") or ())}
        return self.project.run(pick["type"], dict(pick.get("inputs") or {}), st, **kwargs)   # (auto_keys: filled
        #   again by run from the inputs, under a preset given here - jobinputs.with_input_symmetry)

    def _run_workflow_row(self, pick: dict, kwargs: dict) -> "JobResult":
        """run_next of a workflow row: run control taken out, the rest settings ("*") of the jobs that have them."""
        kw = dict(kwargs)
        wait, timeout, log = kw.pop("wait", True), kw.pop("timeout", None), kw.pop("log", True)
        lane, label = kw.pop("lane", None), kw.pop("label", "")
        one_job = [k for k in ("inline", "preset", "follow", "jobs_per_gpu", "gpu_busy_ok") if kw.pop(k, None)]
        if one_job:
            raise ValueError(f"{', '.join(one_job)}: run control of one job, not taken by the workflow "
                             f"{pick['workflow']!r}; its jobs are queued (wait=True waits for the last one)")
        gpus = kw.pop("gpus", None)
        if gpus is not None:                         # as Project.run: the gpus setting of the jobs that have one
            kw["gpus"] = ",".join(str(int(x)) for x in gpus) if isinstance(gpus, (list, tuple)) else str(gpus)
        if kw:
            w = self.project.workflow(pick["workflow"])
            names = {f.name for j in w["jobs"] for f in dataclasses.fields(_spec_of(j["type"]).settings)}
            bad = sorted(set(kw) - names)
            if bad:
                raise TypeError(f"no job of the workflow {pick['workflow']!r} has a setting {bad} (its jobs: "
                                f"{', '.join(j['type'] for j in w['jobs'])})")
        st = {k: v for k, v in (pick.get("settings") or {}).items() if k != "*"}
        star = dict((pick.get("settings") or {}).get("*") or {}, **{k: _ids(self._store, v) for k, v in kw.items()})
        if star:
            st["*"] = star                               # last: over the row's own per-job values
        made = self.project.apply_workflow(pick["workflow"], dict(pick["inputs"]), st, label=label, lane=lane, log=log)
        last = list(made.values())[-1]
        return last.wait(timeout=timeout, log=log) if wait else last

    def wait(self, timeout: float | None = None, log=True, poll: float = 1.0, drive: bool = True,
             on_waiting: str = "raise") -> "JobResult":
        """Wait until the job has finished; returns self. Raises JobFailed (failed / cancelled, with the end of its
        log), JobWaiting (it, or an input it needs, waits for the user; on_waiting="wait" keeps waiting instead) or
        TimeoutError. drive: start the job and its queued inputs when they are ready and no one else does (as the
        dashboard's queue). log: True prints the job's run log as it grows, a callable gets each line."""
        from .scheduler import job_status
        pr = _printer(log)
        t0, off = time.time(), 0
        while True:
            j = self._job
            off = self._stream(j, off, pr)
            if j.status == "finished":
                return self
            if job_status(j) in DONE_BAD:
                raise JobFailed(self, self.summary.get("error", j.status), self._tail())
            if j.status == "waiting" and on_waiting == "raise":
                raise JobWaiting(self, self, self.summary.get("waiting", ""))
            if j.status == "queued":
                up = self._blocked_on()
                if up is not None and on_waiting == "raise":
                    raise JobWaiting(self, up, up.summary.get("waiting", ""))
                if on_waiting == "raise":                # it, or a queued job it needs, held for review (review.hold)
                    held = self._held_for_review()
                    if held is not None:
                        raise JobWaiting(self, *held)
                if drive:
                    self.project._drive(j)
            if j.status == "running":
                self._check_alive(j)
            if drive:                                    # jobs on cluster lanes (its own, its inputs'): followed
                from .cluster import poll as cluster_poll
                cluster_poll(self._store, log=(lambda *a: pr(" ".join(str(x) for x in a))) if pr else (lambda *a: None))
            if timeout is not None and time.time() - t0 > timeout:
                raise TimeoutError(f"{j.name} is still {j.status} after {timeout:.0f} s")
            time.sleep(poll)

    def _held_for_review(self):
        """(the flagged job, why) when this queued job or a queued job it needs (any number of steps up) has its inputs
        finished and is held because one is flagged (review.hold; only with the project's review gate on): it would
        wait for ever; else None."""
        from .review import hold, project_gate
        st = self._store
        gate = project_gate(st)
        seen, stack = set(), [self.id]
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            j = st.job(i)
            if j.status != "queued":
                continue
            if all(st.job(k).status == "finished" for k in j.inputs):
                h = hold(st, j, gate)
                if h is not None:
                    why = h["text"] if j.id == self.id else f"{j.name}, which this job needs, is {h['text'][:1].lower()}{h['text'][1:]}"
                    return JobResult(self.project, h["jobs"][0]), why
            stack += j.inputs
        return None

    def _blocked_on(self):
        """A job this one needs (itself excluded) that waits for the user, or None."""
        st = self._store
        seen, stack = set(), list(self._job.inputs)
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            j = st.job(i)
            if j.status == "waiting":
                return JobResult(self.project, i)
            if j.status == "queued":
                stack += j.inputs
        return None

    def _check_alive(self, j: _Job):
        """A running job whose process ended without recording how (killed, out of memory): failed, with the end of
        its process log (as the dashboard's queue does)."""
        st = self._store
        if j.params.get("run_device") == "cluster":           # on a cluster: cluster.poll follows it
            return
        pid = j.params.get("run_pid")
        proc = self.project._procs.get(int(pid)) if pid is not None else None
        if proc is not None:
            if proc.poll() is None:
                return
            j = st.job(self.id)
            if j.status == "running" and not self._handed_over(j):
                from .oomguard import explain, process_end
                oom = explain(proc.returncode, j.params.get("run_oom_kills"))
                self._fail(j, process_end(proc.returncode, oom, j.params.get("run_oom_kills")) + ": "
                           + " | ".join(self._tail(5).splitlines()))
            return
        if j.status == "running" and not st.is_running(j):
            j = st.job(self.id)
            if j.status == "running" and not st.is_running(j) and not self._handed_over(j):
                self._fail(j, "the process ended without finishing (crashed or killed)")

    def _handed_over(self, j: _Job) -> bool:
        """The run of this running row is over and handed its final status over (the catalog refused its own write:
        runstate.hand_over): written now, or left to the process that claimed it - never "failed" over it (as
        Project.reap_stale)."""
        from . import runstate
        return runstate.take_over(self._store, j) is not None

    def _fail(self, j: _Job, error: str):
        try:                                         # (only over a row still running: its own status, a reaper's or a
            self._store.set_status(j, "failed", dict(self.summary, error=error), _when=("running",))   # new run stands)
        except ValueError:
            pass

    def _stream(self, j: _Job, off: int, pr) -> int:
        if pr is None or not os.path.exists(j.log_path):
            return off
        with builtins.open(j.log_path, "rb") as f:
            f.seek(off)
            data = f.read()
        if not data:
            return off
        cut = data.rfind(b"\n") + 1                     # whole lines only
        for line in data[:cut].decode(errors="replace").splitlines():
            pr(line)
        return off + cut

    def _tail(self, n: int = 20) -> str:
        from .scheduler import process_log
        j = self._job
        for p in (process_log(j), j.log_path):
            if os.path.exists(p):
                with builtins.open(p, errors="replace", encoding="utf-8") as f:
                    lines = f.read().splitlines()
                if lines:
                    return "\n".join(lines[-n:])
        return ""

    def log(self, tail: int | None = None, process: bool = False) -> str:
        """The job's run log (tail: its last lines only); process=True: everything its process printed (run log plus
        tracebacks: jNNN_process.log)."""
        from .scheduler import process_log
        j = self._job
        p = process_log(j) if process else j.log_path
        if not os.path.exists(p):
            return ""
        with builtins.open(p, errors="replace", encoding="utf-8") as f:
            text = f.read()
        return "\n".join(text.splitlines()[-tail:]) if tail else text

    def stop(self) -> "JobResult":
        """Stop the running job (its process ends; the job is cancelled), or cancel it if it has not started."""
        from .scheduler import cancel, stop
        if self.status == "running":
            stop(self._store, self.id)
        else:
            cancel(self._store, self.id)
        return self

    def rerun(self, acknowledge: bool = False) -> "JobResult":
        """The same job again through the queue (scheduler.queue_rerun: a stopped / failed particle job that nothing
        used runs again as itself - same number, its last run's files to the project's Trash -, another particle job
        is copied with its inputs and settings; a movie job carries on with new movies; a failed / stopped movie job
        resumes). Returns the queued job (wait() it). acknowledge: for a job whose stop on a cluster could not be
        confirmed (its error says so, with the cluster job to look for) - True states that the cluster was checked;
        without it such a job is refused with that warning."""
        from . import access
        from .scheduler import queue_rerun
        with access.acknowledging("stop_unconfirmed" if acknowledge else ""):
            return JobResult(self.project, queue_rerun(self._store, self.id).id)

    def clear(self, confirm: int | None = None, delete: bool = False) -> dict:
        """This job's heavy files cleared to free disk space (Project.clear); it stays, marked cleared."""
        return self.project.clear([self.id], confirm=confirm, delete=delete)

    def run_again(self, chain: bool = False, confirm: bool = False, as_new: bool = False) -> "JobResult":
        """A cleared job's files made again from its settings and inputs (Project.run_again)."""
        return self.project.run_again(self.id, chain=chain, confirm=confirm, as_new=as_new)

    def restore_cleared(self) -> dict:
        """A cleared job's files back from the Trash (Project.restore_cleared)."""
        return self.project.restore_cleared(self.id)

    @property
    def cleared(self) -> dict | None:
        """The clear record (time, bytes, kinds, trash) of a cleared job, None when its files are there."""
        from . import clearing
        return clearing.info(self._job) or None

    def resume(self, acknowledge: bool = False) -> "JobResult":
        """A failed or stopped MotionCtf / Pick / Extract / TemplateMatch job resumed (scheduler.resume_job): the same
        job, what it did kept, its last outputs checked and made again if cut short, the jobs that ended with it queued
        again too. Returns it, queued (wait() it). acknowledge: as rerun's (a stop on a cluster that could not be
        confirmed)."""
        from . import access
        from .scheduler import resume_job
        with access.acknowledging("stop_unconfirmed" if acknowledge else ""):
            return JobResult(self.project, resume_job(self._store, self.id).id)

    def finalize(self, chain: bool = True, acknowledge: bool = False) -> "JobResult":
        """A stopped or failed MotionCtf / Pick / DeepPick / FilamentNet / TemplateMatch / Extract job finalized with
        what it has done (finalize.finalize_job): its last outputs checked (cut-short ones dropped), its end-of-run step
        on what it has, finished with a `finalized` record and warning; stopped inputs first (chain False: refused).
        finalize_plan() says what it would do. Returns it, finished. acknowledge: as rerun's."""
        from . import access
        from .finalize import finalize_job
        with access.acknowledging("stop_unconfirmed" if acknowledge else ""):
            return JobResult(self.project, finalize_job(self._store, self.id, chain=chain, log=lambda *a: None).id)

    def finalize_plan(self) -> dict:
        """What finalize() would do, changing nothing: can / why, done of total, outputs it drops, inputs first."""
        from .finalize import plan
        return plan(self._store, self.id)

    # ---------------------------------------------------------------- Best micrographs (bestmics.py)
    def _best(self):
        if self.type != "BestMicrographs":
            raise NotAvailable(f"{self.name} is a {self.type} job, not Best micrographs")
        return self._job

    def best_set(self, n: int, min_good: int | None = None) -> "JobResult":
        """The micrograph set at the best n (in place while no started job uses it, else a new Best micrographs job,
        returned)."""
        from .bestmics import set_choice
        return JobResult(self.project, set_choice(self._store, self._best(), n, min_good).id)

    def best_subset(self, n: int | None = None, min_good: int | None = None) -> "JobResult":
        """A Select of the good particles on the best n micrographs (the set when n is None), with their poses."""
        from .bestmics import subset
        return JobResult(self.project, subset(self._store, self._best(), n, min_good).id)

    def purge_plan(self, below: int | None = None, outside: bool | None = None, n: int | None = None,
                   raw: bool = False) -> dict:
        """The dry run of a purge: micrographs with fewer than `below` good particles (and outside the best n when
        outside), their files, GB freed and what would be refused. Nothing moves."""
        from .bestmics import purge_plan
        return purge_plan(self._store, self._best(), below, outside, n, raw=raw)

    def purge(self, confirm: int, below: int | None = None, outside: bool | None = None, n: int | None = None,
              raw: bool = False) -> dict:
        """Move those micrographs' files into a quarantine (Purged/<tag>/, with a manifest); confirm = the number of
        micrographs (purge_plan()["micrographs"]), or nothing moves. Restore with prj.restore_purge(tag); the only
        permanent delete is prj.empty_quarantine(tag, confirm=<files held>)."""
        from .bestmics import purge
        return purge(self._store, self._best(), confirm, below, outside, n, raw=raw)

    def save_preset(self, name: str, description: str = "", scope: str = "user") -> dict:
        """This job's settings that differ from the defaults, saved as a preset of its type (those naming jobs of
        this project are left out). scope "user": every project; "project": this one."""
        from .jobpresets import non_default
        vals, _ = non_default(self.type, self.settings)
        return save_preset(self.type, name, vals, description or f"settings of {self.type} {self.name}",
                           scope=scope, project=self.project)

    def report(self, path: str = "", format: str = "html", **options) -> str:
        """A report of this job to share or file (jobreport.export): format "html" (one self-contained page that prints
        to a paged PDF), "pdf" (needs a headless Chromium: playwright or a Chrome / Chromium on the machine), "zip"
        (share bundle: report, settings, preset, summary, figures, small result files) or "json" (the report's data).
        path: a file or folder (default <project>/report/jobs/). options: figures, all_settings, log, pictures,
        large (zip: paths from jobreport.large_files, or "all"), author, org, logo, footer, title. Returns the path."""
        from .jobreport import export
        return export(self._store, self.id, format, path, **options)

    def audit(self, **filters) -> pd.DataFrame:
        """This job's audit trail entries (Project.audit with job=this)."""
        return self.project.audit(job=self.id, **filters)

    def integrity(self, files: bool = False) -> dict:
        """The checksums of this job's inputs and results (Project.integrity)."""
        return self.project.integrity(self.id, files)

    def finalise(self, title: str = "", signer: str | None = None, password: str | None = None, comment: str = "",
                 pdf: bool = True, **options) -> dict:
        """Freeze this job's report as a record (Project.finalise): report, manifest with every result's SHA-256 and the
        audit head, read-only, in the audit trail; superseded when the job changes later."""
        return self.project.finalise([self.id], title, signer, password, comment, pdf, **options)

    def records(self) -> list[dict]:
        return self.project.records(self.id)

    def sign(self, meaning: str = "authored", signer: str | None = None, password: str | None = None,
             comment: str = "", record: int | None = None) -> dict:
        """Sign this job's newest record that is not superseded (or `record`): Project.sign."""
        if record is None:
            live = [r for r in self.records() if r["status"] != "superseded"]
            if not live:
                raise ValueError(f"{self.name} has no record to sign: finalise() it first")
            record = live[-1]["id"]
        return self.project.sign(record, meaning, signer, password, comment)

    def save_workflow(self, name: str, description: str = "", scope: str = "user", before: bool = False) -> dict:
        """This job and every job made from it (before=True: also the jobs it was made from) as a workflow (Project.
        save_workflow). scope "user": every project; "project": this one."""
        return self.project.save_workflow(name, self.id, description or f"from {self.name}", scope=scope,
                                          before=before)

    def downstream(self) -> list:
        """The jobs made from this one (names)."""
        return self.project.downstream(self.id)

    def delete(self, downstream: bool = False, force: bool = False) -> list:
        """To the project's Trash/ (Project.delete): downstream=True with every job made from it."""
        return self.project.delete(self.id, downstream=downstream, force=force)

    # ---------------------------------------------------------------- files
    def files(self, pattern: str | None = None) -> dict:
        """Result files: plain name (no jNNN_ prefix; maps/, figures/, data/, models/ and the job folder) -> absolute
        path. pattern: a glob on the plain name (e.g. "*.mrc"). Light-theme figures and figure data are left out:
        outputs() lists every result with how to read it, figure_data() reads a figure's data."""
        j = self._job
        out = {}
        for sub in ("", "maps", "figures", "data", "models"):
            d = os.path.join(j.path, sub)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if not os.path.isfile(p) or ".light." in f or f.endswith(".plot.json"):
                    continue
                name = f[len(j.prefix):] if f.startswith(j.prefix) else f
                if pattern is None or fnmatch.fnmatch(name, pattern):
                    out.setdefault(name, p)
        return out

    def file(self, name: str) -> str:
        """The path of one result file by its plain name (job.find); NotAvailable when the job has none."""
        p = self._job.find(name)
        if p is None:
            raise NotAvailable(f"{self.name} has no {name} (files: {', '.join(self.files()) or 'none'})")
        return p

    def figures(self, light: bool = False) -> list:
        """The job's figures (PNG paths), its main ones first (the registry's figures); light=True: the light-theme
        versions where they exist."""
        spec = self._spec()
        main = list(spec.figures) if spec else []
        figs = [p for n, p in self.files("*.png").items()]
        rank = {}
        for p in figs:
            n = os.path.basename(p)
            n = n[len(self._job.prefix):] if n.startswith(self._job.prefix) else n
            rank[p] = next((k for k, pat in enumerate(main) if fnmatch.fnmatch(n, pat)), len(main))
        figs.sort(key=lambda p: (rank[p], p))
        if light:
            figs = [p[:-4] + ".light.png" if os.path.exists(p[:-4] + ".light.png") else p for p in figs]
        return figs

    # ---------------------------------------------------------------- every result as data (jobdata.py)
    def outputs(self, pattern: str | None = None) -> pd.DataFrame:
        """Every result of the job, one row each: name (the plain name read() takes; files outside maps/, figures/,
        data/ and models/ with their folder, e.g. relion/tilt_series.star; a sharded table as "table:<name>"), kind
        (summary, json, table, arrays, star, map, stack, model, figure, text, rows, ...), path, bytes, data (whether
        read() / figure_data() / table() return data) and read (the call). pattern: a glob on the name."""
        from . import jobdata as jd
        rows = jd.outputs(self._job)
        if pattern:
            rows = [r for r in rows if fnmatch.fnmatch(r["name"], pattern)]
        return pd.DataFrame(rows, columns=["name", "kind", "path", "bytes", "data", "read"])

    def read(self, name: str, max_bytes: int | None = None):
        """The data of one result by its plain name (outputs()): .json -> dict (.jsonl: list of dicts), .csv -> DataFrame,
        .npz -> dict of arrays, .npy -> array, .star -> {block: DataFrame}, .mrc / .mrcs -> (array, apix), .cif / .pdb
        -> modelval.Model (jobdata.atoms(model): a table of atoms), a figure (.png, or its name) -> figure_data,
        "table:<name>" -> table(name), text files -> str. "summary" -> the summary dict. Only the names outputs() lists
        are read (no paths; a link out of the project is not followed). max_bytes: the limit of a whole-file read
        (default jobdata.MAX_READ_BYTES, 1 GB; maps have map(), particles particles()). NotAvailable when the job has
        no such result, it holds no data (a picture without plot.json, a network) or it is above the limit."""
        from . import jobdata as jd
        if name == "summary":
            return self.summary
        if isinstance(name, str) and name.startswith("table:"):
            return self.table(name[len("table:"):])
        try:
            p = jd.result_path(self._job, name)
            if p is None:
                if jd.find_figure(self._job, name):
                    return self.figure_data(name)
                have = [r["name"] for r in jd.outputs(self._job)]
                raise NotAvailable(f"{self.name} has no {name} (outputs: {', '.join(have) or 'none'})")
            return jd.read_path(p, jd.MAX_READ_BYTES if max_bytes is None else max_bytes)
        except jd.NoData as e:
            raise NotAvailable(f"{self.name}: {e}") from None

    def figure_data(self, name: str) -> dict:
        """The data behind a figure (its plot.json, written with every themed figure; figjson.py): dict(name, png, title,
        texts, panels) with per panel its title, x / y axes (label, unit, scale, limits; a resolution axis says its
        values are 1/Å), series (kind line / scatter / bar / barh / fill / segments, label, x, y as numpy arrays),
        images (shape, extent, values of small ones), notes and legend. name: "fsc", "fsc.png", "class01_fsc" ...
        Lines are thinned to 4,000 points and scatters to 20,000 when the figure is written."""
        from . import jobdata as jd
        try:
            p = jd.find_figure(self._job, name)
        except jd.NoData as e:
            raise NotAvailable(f"{self.name}: {e}") from None
        if p is None:
            have = jd.figure_names(self._job)
            raise NotAvailable(f"{self.name} has no data for figure {name!r} (figures with data: "
                               f"{', '.join(have) or 'none'})")
        return jd.figure_data(p)

    def figure_table(self, name: str) -> pd.DataFrame:
        """figure_data(name)'s series as one long DataFrame: panel, panel_title, series, label, kind, x, y, value,
        x_label, x_unit, y_label, y_unit."""
        from . import jobdata as jd
        return jd.figure_frame(self.figure_data(name))

    def figure_names(self) -> list:
        """Plain names of the job's figures that have data (figure_data takes them)."""
        from . import jobdata as jd
        return jd.figure_names(self._job)

    def tables(self) -> list:
        """The job's sharded tables (particles, picks, rejected, sieve, scores, tilts, ptilts, poses, ishifts ...)."""
        from . import jobdata as jd
        return jd.tables(self._job)

    def table(self, name: str, columns=None) -> pd.DataFrame:
        """One of the job's sharded tables as stored (particles(): the particle table with images, CTF and poses;
        picks(): the picks with stems), column movie as movie_id; columns: a subset."""
        from . import jobdata as jd
        try:
            return jd.table(self._job, name, columns)
        except KeyError as e:
            raise NotAvailable(str(e).strip("'\"")) from None

    def warnings(self, notes: bool = False) -> list:
        """The job's warnings (summary["warnings"]), as its page lists them, without its notes (a check that could not
        decide, celeris.notes: the class check abstaining, anisotropy on a tilted collection): notes() has those.
        notes=True: every entry as stored, notes with their "note: " prefix."""
        from .notes import is_note
        w = (self.summary or {}).get("warnings") or []
        w = [str(x) for x in (w if isinstance(w, (list, tuple)) else [w])]
        return w if notes else [x for x in w if not is_note(x)]

    def notes(self) -> list:
        """The job's notes (summary warnings starting with "note: ", without the prefix): checks that could not decide,
        shown on the job page below its warnings at lower severity - not warnings about the result."""
        from .notes import notes_only
        w = (self.summary or {}).get("warnings") or []
        return notes_only([str(x) for x in (w if isinstance(w, (list, tuple)) else [w])])

    def validation(self) -> dict | None:
        """The half-set record of a 3D result (validation.py; summary["validation"]: status verified / unknown /
        compromised, summary, reasons, checks, per-class records), or the job's validation_scope when it is not
        assessed; None when the job has neither. "verified" (shown "Half sets kept apart, not a test of the map") is about the half sets
        only: it does not test whether the map is right (pure noise from a 30 A start can carry it)."""
        s = self.summary or {}
        v = s.get("validation")
        if isinstance(v, dict):
            return v
        sc = s.get("validation_scope")
        return sc if isinstance(sc, dict) else None

    def checks(self) -> list:
        """What the job page's Checks card says, most serious first: the half-set record, every warning, the Nyquist
        note (a resolution within 1.1 x Nyquist is a bound) and a purged job's note; each a dict(kind: bad / caution /
        info / good, source: validation / warning / nyquist / purged, text[, record])."""
        from . import jobdata as jd
        return jd.checks(self._job, self.summary or {})

    def micrograph_values(self) -> pd.DataFrame:
        """The values the micrograph panel plots, one row per micrograph done so far in processing order (micview.py:
        a MotionCtf job's or its Pick / Extract chain's): stem, defocus / astigmatism / CTF fit (Å), CTF score, drift
        and local motion (Å), ice (Å above the thinnest), ice ring, CTF tilt and, from the chain's Pick and Extract
        jobs, candidates, picks and particles."""
        from .micview import mic_rows
        try:
            rows = mic_rows(self._store, self._job)
        except ValueError as e:
            raise NotAvailable(f"{self.name} ({self.type}) has no micrograph panel: {e}") from None
        if not rows and self.type != "MotionCtf" and self._store.ancestor(self._job, "MotionCtf") is None:
            raise NotAvailable(f"{self.name} ({self.type}) has no micrographs")
        return pd.DataFrame(rows)

    def micrograph(self, stem: str | None = None, bin_to: int = 1024) -> dict:
        """One micrograph of the job's MotionCtf chain with this job's picks on it: dict(stem, image (binned by an
        integer factor so its longer side is <= bin_to; 0: full size), apix (of the binned image), apix_full, picks (a
        picking job's candidates of this micrograph with keep; an Extract: its particles' centres; x_a / y_a in Å from
        the micrograph's corner, image pixel = x_a / apix), diameter_a). stem None: the first micrograph."""
        from .maputil import read_mrc
        from . import jobdata as jd
        mi = self.micrographs()
        if not len(mi):
            raise NotAvailable(f"{self.name} has no micrographs yet")
        row = mi.iloc[0] if stem is None else mi[mi["stem"] == stem]
        if stem is not None:
            if not len(row):
                raise NotAvailable(f"{self.name}: no micrograph {stem!r} (e.g. {', '.join(mi['stem'].head(5))})")
            row = row.iloc[0]
        p = row["mic_path"]
        if not isinstance(p, str) or not os.path.exists(p):
            raise NotAvailable(f"{self.name}: the micrograph file of {row['stem']} is not on disk (purged?)")
        img, apix = read_mrc(p)
        img = img[0] if img.ndim == 3 else img
        img, f = jd.bin_image(img, bin_to)
        picks, diam = None, None
        if self.type in _PICK_JOBS:
            picks = self.picks(kept=False)
            picks = picks[picks["movie_id"] == int(row["movie_id"])].reset_index(drop=True)
            diam = self._job.params.get("diameter_a")
        elif self.type == "Extract":
            t = self._store.table(self._job, "particles").read(["x_a", "y_a"], movies=[int(row["movie_id"])])
            picks = pd.DataFrame(dict(x_a=t.get("x_a", []), y_a=t.get("y_a", [])))
            picks["keep"] = True
            pj = self._job.params.get("picks")
            diam = (self._job.params.get("particle_a") or
                    (JobResult(self.project, int(pj))._job.params.get("diameter_a") if str(pj or "").isdigit() and int(pj)
                     else None))
        return dict(stem=row["stem"], movie_id=int(row["movie_id"]), image=img, apix=float(apix) * f,
                    apix_full=float(apix), picks=picks, diameter_a=float(diam) if diam else None)

    # ---------------------------------------------------------------- maps
    def _pre(self, cls) -> str:
        j = self._job
        if has_classes(j):
            if not cls:
                cl = class_table(self.summary)
                cls = max(cl, key=lambda c: c.get("particles", 0))["cls"] if cl else 1
            return f"class{int(cls):02d}_"
        if cls:
            raise NotAvailable(f"{self.name} ({self.type}) has one map, not classes")
        return ""

    def _map_file(self, which: str, cls=None) -> str:
        j = self._job
        if self.type == "MaskCreate" and which == "map":
            raise NotAvailable(f"{self.name} is a mask: use .mask()")
        pre = self._pre(cls)
        names = list(_MAP_NAMES.get(which, (which if which.endswith((".mrc", ".mrcs")) else which + ".mrc",)))
        if which == "map" and self.type == "Sharpen":
            names = ["sharpened.mrc"] + names
        for n in names:
            p = j.find(pre + n)
            if p:
                return p
        raise NotAvailable(f"{self.name} ({self.type}) has no {pre}{names[0]}"
                           + (f" (maps: {', '.join(self.files('*.mrc'))})" if self.files('*.mrc') else ""))

    def map(self, which: str = "map", cls: int | None = None):
        """(map as a float32 array (z, y, x), pixel size A). which: "map" (a Sharpen job: its sharpened map),
        "nomask", "sharpened", "sharpened_masked", "localres_filtered", "sharpened_local", "half1", "half2", "composite", or any map
        file's plain name. cls: the class (1-based) of a multi-class job (default: the class with most particles)."""
        return read_mrc_(self._map_file(which, cls))

    def half_maps(self, cls: int | None = None):
        """(half 1, half 2, pixel size) of the job's unfiltered half maps (a Sharpen job: its refinement's)."""
        j = self._job
        try:
            h1, h2 = self._map_file("half1", cls), self._map_file("half2", cls)
        except NotAvailable:
            if self.type == "Sharpen":
                rj = JobResult(self.project, j.params["refine"])
                c = j.params.get("cls") or None
                return rj.half_maps(c if has_classes(rj._job) else None)
            raise
        (a, apix), (b, _) = read_mrc_(h1), read_mrc_(h2)
        return a, b, apix

    def defocus_landscapes(self, csv: str | None = None):
        """A CtfRefine job's per-particle defocus landscapes (ctflandscape.py): a dict of arrays (uid, movie, offsets,
        scores (particles x offsets), delta / plane / use offsets, noise_a ...) and its judge numbers under "judge";
        csv: also written there as CSV (one row per particle), the path under "csv"."""
        from . import ctflandscape as cl
        d = cl.load(self._job)
        d["judge"] = cl.judge(d)
        if csv:
            d["csv"] = cl.write_csv(self._store, self._job, csv)
        return d

    def mask(self, cls: int | None = None):
        """(mask, pixel size): a MaskCreate job's mask, a refinement's solvent mask (or the mask its own sharpening
        made), a Sharpen job's mask."""
        pre = self._pre(cls)
        for n in ("mask.mrc", "sharpen_mask.mrc"):
            p = self._job.find(pre + n)
            if p:
                return read_mrc_(p)
        if self.type == "Sharpen":                       # sharpened with another job's mask (or a file)
            m = str(self._job.params.get("mask") or "")
            if m == "refine":
                rj = JobResult(self.project, self._job.params["refine"])
                return rj.mask(self._job.params.get("cls") or None if has_classes(rj._job) else None)
            if m.isdigit():
                return JobResult(self.project, int(m)).mask()
            if m:
                return read_mrc_(self._store.abs(m))
        raise NotAvailable(f"{self.name} ({self.type}) has no mask")

    def local_resolution(self, cls: int | None = None):
        """(local resolution map in A per voxel, pixel size): a Sharpen job's, or a refinement's own sharpening
        (local_res on). The statistics are in summary["local_resolution"]."""
        from .jobinputs import local_resolution_path
        pre = self._pre(cls)
        p = local_resolution_path(self._job, int(pre[5:7]) if pre else 0, self._store)
        if p is None:
            raise NotAvailable(f"{self.name} ({self.type}) has no local resolution map (Sharpen jobs and refinements "
                               f"with local_res make one)")
        return read_mrc_(p)

    def fsc(self, cls: int | None = None, which: str = "") -> FSC:
        """FSC curves (DataFrame: shell, frequency_inv_a, resolution_a and one column per curve) and the resolution.
        which: "" the job's own fsc.json, "sharpen" the one of a refinement's own sharpening (sharpen_fsc.json), or
        another .json name."""
        name = {"": "fsc.json", "sharpen": "sharpen_fsc.json"}.get(which, which)
        pre = self._pre(cls)
        p = self._job.find(pre + name) or (self._job.find(name) if pre else None)
        if p is None:
            raise NotAvailable(f"{self.name} ({self.type}) has no {pre}{name}")
        with builtins.open(p, encoding="utf-8") as f:
            d = json.load(f)
        df = pd.DataFrame(dict(shell=np.arange(len(d["spatial_frequency_inv_a"])),
                               frequency_inv_a=d["spatial_frequency_inv_a"],
                               resolution_a=[np.inf if a is None else a for a in d["resolution_a_per_shell"]]))
        for k, v in d.get("curves", {}).items():
            df[k] = np.array([np.nan if x is None else x for x in v], float)[:len(df)]
        df.attrs.update({k: v for k, v in d.items() if k not in ("spatial_frequency_inv_a", "resolution_a_per_shell",
                                                                 "curves")})
        res = d.get("resolution_a") or self.summary.get("resolution_a")
        if res is None and has_classes(self._job):
            row = next((c for c in class_table(self.summary) if f"class{c['cls']:02d}_" == pre), {})
            res = row.get("resolution_solvent_mask_a") or row.get("resolution_a")
        return FSC(df, None if res is None else float(res))

    def classes(self, load: bool = True, sort: str | None = None):
        """2D (Class2D, a Select of one, ClassAverages): Classes2D(images (K, b, b), apix, table of cls / particles ...;
        a Class2D's with its predicted quality: quality, quality_judged, quality_why; and the class facts
        signal_nats, near_pick_share, edge_r2 - classevidence.py, empty for a job without them). 3D (HeteroRefine,
        Class3D, ModeMaps, InitialModel with several models): a DataFrame of the class table (cls, particles, share, resolution
        ...) with the maps in columns map / apix when load=True (else map_path). sort: the table's rows by "size"
        (largest first), "number", "resolution" (finest first), "quality" (highest predicted quality first; a
        Class2D), "signal" (highest signal first), "neighbours" (lowest share of particles with a neighbouring pick
        first) or "edge" (lowest straight-edge fit first); None: as stored."""
        k = self._classes(load)
        if sort is None:
            return k
        t = k.table if isinstance(k, Classes2D) else k
        by = {"size": ("particles", False), "number": ("cls", True), "quality": ("quality", False),
              "signal": ("signal_nats", False), "neighbours": ("near_pick_share", True), "edge": ("edge_r2", True),
              "resolution": ("res_a" if "res_a" in t else "resolution_a", True)}.get(sort)
        if by is None:
            raise ValueError(f"sort {sort!r}: one of size, number, resolution, quality, signal, neighbours, edge")
        if by[0] not in t:
            raise NotAvailable(f"{self.name}'s classes have no {by[0]} to sort by")
        t = t.sort_values(by[0], ascending=by[1], na_position="last", kind="stable").reset_index(drop=True)
        return k._replace(table=t) if isinstance(k, Classes2D) else t

    def _classes(self, load: bool = True):
        j = self._job
        if self.type == "ClassAverages":                 # averages of a 2D classification (or of 3D view bins)
            p = j.find("classes.mrcs")
            if p is None:
                raise NotAvailable(f"{self.name} has no class averages yet")
            imgs, apix = read_mrc_(p)
            imgs = imgs[None] if imgs.ndim == 2 else imgs
            table = pd.DataFrame(dict(cls=np.arange(1, len(imgs) + 1)))
            rows = pd.DataFrame(self.summary.get("table") or [])
            if len(rows) and "cls" in rows:
                table = table.merge(rows, on="cls", how="left")
                if "particles" in table:
                    table["particles"] = table["particles"].fillna(0).astype(int)
            return Classes2D(imgs, apix, table)
        from .jobs_class2d import live_classes
        snap = live_classes(j) if self.type == "Class2D" else None
        if snap is not None:                     # a continuous Class2D: its newest kept round, one file (the job's
            cls = snap["cls"]                    # table, images and summary are a round apart while one is written);
            imgs = snap["images"]                # select(classes, round=table.round) takes that round's labels
            counts = np.bincount(cls[cls >= 0], minlength=len(imgs))[:len(imgs)]
            table = pd.DataFrame(dict(cls=np.arange(1, len(imgs) + 1), particles=counts, round=int(snap["round"])))
            rows = {int(r["cls"]): r for r in snap["table"] if isinstance(r, dict) and "cls" in r}
            table["res_a"] = [(rows.get(int(c)) or {}).get("res_a") for c in table["cls"]]
            q = {}                               # (scores: of the job's own classes - none on another round)
            if int(snap["round"]) == int(self.summary.get("round") or 0):
                from . import classquality
                try:
                    q = classquality.by_class(classquality.for_job(self._store, j))
                except Exception:                     # noqa: BLE001 - the table comes without the scores
                    q = {}
            for key, f in (("quality", "score"), ("quality_judged", "judged"), ("quality_why", "why")):
                table[key] = [(q.get(int(c)) or {}).get(f) for c in table["cls"]]
            return Classes2D(imgs, snap["apix"], table)
        if self.type == "Class2D" or (self.type == "Select" and j.find("selected_classes.mrcs")):
            p = j.find("classes.mrcs") if self.type == "Class2D" else j.find("selected_classes.mrcs")
            if p is None:
                raise NotAvailable(f"{self.name} has no class images yet")
            imgs, apix = read_mrc_(p)
            if imgs.ndim == 2:
                imgs = imgs[None]
            if self.type == "Class2D":
                cls = self._store.table(j, "particles").read(["cls"])["cls"]
                counts = np.bincount(np.asarray(cls, int), minlength=len(imgs))[:len(imgs)]
                table = pd.DataFrame(dict(cls=np.arange(1, len(imgs) + 1), particles=counts))
                rows = {int(r["cls"]): r for r in (self.summary.get("table") or []) if isinstance(r, dict) and "cls" in r}
                table["res_a"] = [(rows.get(int(c)) or {}).get("res_a") for c in table["cls"]]
                from . import classquality
                try:                                  # kept with the job; an older job's computed now (seconds, CPU)
                    q = classquality.by_class(classquality.for_job(self._store, j))
                except Exception:                     # noqa: BLE001 - the table comes without the scores
                    q = {}
                table["quality"] = [(q.get(int(c)) or {}).get("score") for c in table["cls"]]
                table["quality_judged"] = [(q.get(int(c)) or {}).get("judged") for c in table["cls"]]
                table["quality_why"] = [(q.get(int(c)) or {}).get("why") for c in table["cls"]]
                from . import classevidence
                ev = classevidence.read(j)            # the kept facts only (an older job has none: columns empty)
                for f in ("signal_nats", "near_pick_share", "edge_r2"):
                    table[f] = pd.to_numeric([(ev.get(int(c)) or {}).get(f) for c in table["cls"]])
            else:
                table = pd.DataFrame(dict(cls=list(j.params.get("classes") or range(1, len(imgs) + 1))[:len(imgs)]))
            return Classes2D(imgs, apix, table)
        if has_classes(j):
            t = pd.DataFrame(class_table(self.summary))
            if not len(t):
                raise NotAvailable(f"{self.name} has no class table yet")
            paths = [j.find(f"class{int(c):02d}_map.mrc") for c in t["cls"]]
            if load:
                maps = [read_mrc_(p) if p else (None, None) for p in paths]
                t["map"] = [m for m, _ in maps]
                t["apix"] = [a for _, a in maps]
            else:
                t["map_path"] = paths
            return t
        maps = self.files("*.mrc")
        raise NotAvailable(f"{self.name} ({self.type}) has no classes (Class2D, HeteroRefine, Class3D, ModeMaps, "
                           f"InitialModel with n_models > 1)"
                           + (f"; its map files open by name with .map(name): {', '.join(maps)}" if maps else ""))

    def select(self, classes, note: str = "", round: int | None = None) -> "JobResult":
        """Keep these classes (1-based) of a classification: the choice a waiting Select job waits for - called on
        that job, or on the classification a queued chain's Select waits on (the tutorial's) - else a new Select job
        (scheduler.complete_select). round: a continuous Class2D's round the classes were read from
        (classes().table["round"]; None: its newest kept round - a newer one may have been kept since). Returns the
        Select job."""
        from .scheduler import complete_select
        try:
            made = complete_select(self._store, self.id, [int(c) for c in classes], note, round=round)
        except KeyError as e:                            # (a job whose particles carry no class: it was KeyError 'cls')
            if e.args and e.args[0] in ("cls", "source"):
                raise NotAvailable(f"{self.name} ({self.type}) has no classes to choose from: select() is for a "
                                   "classification (Class2D, a waiting Select job)") from None
            raise
        return JobResult(self.project, made.id)

    # ---------------------------------------------------------------- particles, micrographs, picks
    def particles(self, mrc_dir: str = "", precision: str = "float16") -> pd.DataFrame:
        """One row per particle (per copy for a symmetry-expanded job): uid, image (slice@stack, absolute path, the
        RELION rlnImageName form), stack_format ("mrcs", or "int8" / "int8-zstd" for a compact .npy / .i8z stack: particle_format;
        particlestore.read_images reads either, outside programs read only MRC), stack, slice, box, apix (of the
        images), x_a / y_a (centre on the micrograph), movie_id, stem, mic_path,
        defocus_u / defocus_v / defocus_angle (A, deg) and the job's poses where it has them: rot / tilt / psi (RELION
        Euler, image = A @ volume) or psi (2D), shift_x_a / shift_y_a (the particle centre is +shift from the box
        centre; RELION origin = -shift), half (0 / 1), cls (0-based), maxprob, copy ... For particle jobs (Extract,
        Polish, CtfRefine, Subtract), Select, Class2D, the 3D jobs, SymExpand, ImportParticles. A TemplateMatch job
        has no images: its kept picks with their poses (shift 0), z score (fit) and each pick's own defocus, without the
        image columns (extract its picks for images; .picks() gives every candidate).
        mrc_dir: compact stacks are written there as MRC stacks (precision float16 / float32; reused when already
        there and newer) and image / stack_path name those, stack_format "mrcs" - for cryoDRGN or any program that
        reads RELION-format image names. Without it, image names the .npy file of a compact stack."""
        from .export import aligned_rows
        from .jobs import match_rows
        j = self._job
        try:
            pj, t, kind = aligned_rows(self._store, j)
        except (ValueError, KeyError, FileNotFoundError) as e:
            raise NotAvailable(f"{self.name} ({self.type}) has no particles: {e}") from None
        if pj is None:      # (a classification of tilt-series stacks - a TomoExtract's: no single-particle images)
            raise NotAvailable(f"{self.name} ({self.type}): its images are not single-particle stacks (a tomography "
                               "extraction's tilt stacks?): read its rows with .table('particles')")
        if pj.type == "TemplateMatch":                   # poses at picks, no images (jobs.pose_particles: the job itself)
            return self._posed_picks(pj, t, kind)
        base = self._store.particles(pj)
        from .particlestore import MrcCopies, codec_of
        base["stack_path"] = [self._store.abs(s) if isinstance(s, str) else s for s in base["stack"]]
        if mrc_dir:
            mc = MrcCopies(os.path.abspath(os.path.expanduser(mrc_dir)), precision)
            base["stack_path"] = [mc.path(s) if isinstance(s, str) else s for s in base["stack_path"]]
            if mc.files:
                print(f"[particles] {mc.note()}", flush=True)
        base["stack_format"] = [getattr(codec_of(s), "name", "mrcs") if isinstance(s, str) else "" for s in base["stack_path"]]
        base["image"] = [f"{int(i) + 1:06d}@{s}" for i, s in zip(base["slice"], base["stack_path"])]
        uid = np.asarray(t["uid"], np.int64)             # the job's rows (its poses), matched to their images
        row = match_rows(base["uid"].to_numpy(np.int64), base["copy"].to_numpy(np.int64) if "copy" in base
                         else None, uid, t.get("copy") if "copy" in base else None)
        keep = row >= 0
        df = base.iloc[row[keep]].reset_index(drop=True)
        for k, v in t.items():
            if k in ("uid", "movie") or k in df:
                continue
            v = np.asarray(v)
            if len(v) == len(uid):
                df[k] = v[keep]
        df.attrs.update(particle_job=pj.name, poses=kind)
        return df

    def _posed_picks(self, tj, t: dict, kind) -> pd.DataFrame:
        """particles() of a TemplateMatch job: its particles table (uid, x_a / y_a, rot / tilt / psi, shift 0, fit = z,
        defocus_u / defocus_v of each pick's own depth) as kept, with movie_id, stem, mic_path, apix and the
        micrograph's defocus_angle."""
        mv = np.asarray(t["movie"], np.int64)
        df = pd.DataFrame({k: np.asarray(v) for k, v in t.items() if k != "movie" and len(np.asarray(v)) == len(mv)})
        df.insert(0, "movie_id", mv)
        mics = self._store.micrographs(tj.params["micrographs"])[["movie_id", "stem", "path", "apix", "defocus_angle"]]
        mics = mics.rename(columns=dict(path="mic_path", defocus_angle="mic_defocus_angle"))
        mics["mic_path"] = [self._store.abs(p) for p in mics["mic_path"]]
        df = df.merge(mics, on="movie_id", how="left")
        if "defocus_angle" not in df:
            df["defocus_angle"] = df["mic_defocus_angle"]
        df = df.drop(columns="mic_defocus_angle")
        if "keep" in df:
            df = df[df["keep"].astype(bool)].reset_index(drop=True)
        df.attrs.update(particle_job=tj.name, poses=kind, images=False)
        return df

    def micrographs(self) -> pd.DataFrame:
        """One row per micrograph (a MotionCtf job's, or those of the MotionCtf job a job descends from): movie_id,
        stem, path (relative to the project), apix, ny, nx, defocus_u / defocus_v / defocus_angle (A, deg),
        ctf_fit_res (A), meta (JSON: motion, CTF details), movie_path. A micrograph set job (Curate, Starred, Best
        micrographs, Micrograph subset: its own MotionCtf job's micrographs) adds accepted."""
        from .project import SET_JOBS
        mc = self._store.motion_job(self._job)        # (a set job: its own MotionCtf job, not the lineage's nearest)
        if mc is None:
            raise NotAvailable(f"{self.name} ({self.type}) has no micrographs")
        df = self._store.micrographs(mc)
        df["mic_path"] = [self._store.abs(p) for p in df["path"]]
        if self.type in SET_JOBS:
            from .curate import accepted
            df["accepted"] = [accepted(self._store, self._job, int(m)) for m in df["movie_id"]]
        return df

    def picks(self, kept: bool = True) -> pd.DataFrame:
        """A picking job's candidates (Pick, ManualPick, DeepPick, ReviewPicks, TemplateMatch ...): movie_id, stem, x_a,
        y_a (A on the micrograph), keep, score and the picker's other features. kept=False: every candidate (thresholds
        change without re-picking). TemplateMatch: score = z, rot / tilt / psi (RELION Euler of the template),
        defocus_offset (A, the pick's depth: > 0 lower in the ice), defocus_u / defocus_v at that depth and the
        micrograph's defocus_angle."""
        if self.type not in _PICK_JOBS:
            raise NotAvailable(f"{self.name} ({self.type}) has no picks ({', '.join(_PICK_JOBS)} jobs do)")
        t = self._store.table(self._job, "picks").read()
        df = pd.DataFrame({k: v for k, v in t.items() if k != "movie"})
        df.insert(0, "movie_id", np.asarray(t["movie"], np.int64))
        mv = self._store.movies()[["id", "stem"]].rename(columns=dict(id="movie_id"))
        df = df.merge(mv, on="movie_id", how="left")
        if self.type == "TemplateMatch" and "defocus_u" in df and "defocus_angle" not in df:
            an = self._store.micrographs(self._job.params["micrographs"])[["movie_id", "defocus_angle"]]
            df = df.merge(an, on="movie_id", how="left")
        if kept and "keep" in df:
            df = df[df["keep"].astype(bool)].reset_index(drop=True)
        return df

    # ---------------------------------------------------------------- export
    def export(self, fmt: str = "relion", precision: str = "float16", mrc_dir: str = "", keep_mrc: bool = False) -> str:
        """RELION (.star) or cryoSPARC (.cs) files of the job, written into its folder (export.export: Import,
        MotionCtf, Pick, particle and alignment jobs; TomoExtract / TomoRefine3D / TomoReconstructParticle: RELION 5,
        with a series-layout extraction's per-particle stacks written first after a disk check). Returns the path. Compact particle stacks (particle_format
        int8) are named as MRC stacks written for it (precision float16 / float32): into mrc_dir (default stacks_mrc/
        beside the file), or with keep_mrc kept in the stacks' jobs' data/NNN/stacks_mrc for later exports (a cache
        the storage card clears). The ExportParticles job does the same with its import steps for each program."""
        from .export import export
        return export(self._store, self._job, fmt, precision=precision, mrc_dir=mrc_dir, keep_mrc=keep_mrc)

    def scene(self, unit: str | None = None, **kw):
        """A Place molecules job's scene (placerender.Scene): s.camera(...), s.look(...), s.render(out), s.movie(out);
        unit = the tomogram (default: the saved / first one)."""
        from .placerender import Scene
        return Scene(self._store, self._job, unit, **kw)

    def render(self, out: str = "", spec=None, width: int = 1600, height: int | None = None, cls: int | None = None,
               **kw) -> str:
        """A PNG of this job in the dashboard's 3D viewer (render.py; headless Chromium through playwright): a model job
        (FitModel, RefineModel, ModelValidate ...) with its map, else the job's map (`which` = map, sharpened, ...; cls: a
        class of a multi-class job). spec / keyword arguments: the view spec (celeris.viewspec.help_text()), e.g.
        style="paper", level={"sigma": 3}, surface="solid", color_by="chain", background="white", camera={"axis": "z"}.
        out: default <job name>_3d.png in the working directory. Returns the path."""
        from . import render as rd
        if self._job.type == "PlaceMolecules":          # (its own page: the molecules in their tomogram)
            sc = self.scene(kw.pop("unit", None))
            if spec:
                sp = dict(spec) if not isinstance(spec, str) else json.loads(spec)
                if sp.get("camera"):
                    sc.camera(**sp["camera"])
                if sp.get("look"):
                    sc.look(**sp["look"])
            cam = {k: kw.pop(k) for k in list(kw) if k in ("axis", "turn_deg", "tilt_deg", "zoom", "at_a")}
            if cam:
                sc.camera(**cam)
            if kw.get("camera"):
                sc.camera(**kw.pop("camera"))
            if kw:
                sc.look(**{k: kw.pop(k) for k in list(kw) if k != "background"})
            return sc.render(out or f"{self.name}_scene.png", width=width, height=height, background=kw.get("background", "shown"))
        sp = dict(spec or {}) if not isinstance(spec, str) else json.loads(spec)
        if "maps" not in sp and "map" not in sp and "model" not in sp and "maps" not in kw and "model" not in kw:
            if self._job.find("model_trace.json"):
                sp["model"] = str(self.id)
            else:
                e = {"job": str(self.id)}
                if cls:
                    e["cls"] = int(cls)
                if kw.get("which"):
                    e["which"] = kw.pop("which")
                sp["maps"] = [e]
        kw.pop("which", None)
        return rd.render(self.project, sp, out=out or f"{self.name}_3d.png", width=width, height=height, **kw)


# ------------------------------------------------------------------------------------------- generated methods
_GENERATED = {}


def _joinable(spec, i) -> bool:
    from .jobinputs import joinable
    try:
        return joinable(spec, i)
    except Exception:                               # noqa: BLE001 - a docstring nicety
        return False


def _follows(spec) -> bool:
    """Whether a job of this type may start beside a running input by `follow` (scheduler.follow_types: one of the
    types it may follow is a type one of its inputs takes). The generated method then has follow= and says so."""
    from .scheduler import follow_types
    beside = set(follow_types(spec.type))
    return any(beside & set(getattr(i, "types", ()) or ()) for i in spec.inputs)


def _doc(spec) -> str:
    from .jobspec import schema
    from .uimeta import TYPES
    m = TYPES.get(spec.type, {})
    fm, im = m.get("fields", {}), m.get("inputs", {})
    lines = [f"{m.get('name', spec.type)} ({spec.type} job): {spec.title}.", ""]
    for k in ("blurb", "needs", "typical"):
        if m.get(k):
            lines.append({"blurb": "", "needs": "Needs: ", "typical": "Typical use: "}[k] + m[k])
    from .jobguide import text as when_text
    if when_text(spec.type):                        # when to run it and when not to (jobguide.py, docs/agent-guide.md)
        lines += [""] + when_text(spec.type)
    lines += ["", "Inputs (a JobResult, a job number or name, or \"latest\"):"]
    if not spec.inputs:
        lines.append("    none")
    for i in spec.inputs:
        e = im.get(i.name, {})
        extra = []
        if getattr(i, "kind", None):
            extra.append(f"kind {i.kind}")
        if getattr(i, "many", False):
            extra.append("several jobs")
        elif _joinable(spec, i):
            extra.append("or a list of particle jobs with the same box and pixel size, joined")
        types = "/".join(getattr(i, "types", ()) or ()) or "any"
        lines.append(f"    {i.name}{' (optional)' if getattr(i, 'optional', False) else ''}: {types} job"
                     + (f" [{', '.join(extra)}]" if extra else "") + f". {e.get('help') or getattr(i, 'doc', '')}")
    lines += ["", "Settings (keyword; checked by jobspec.coerce):"]
    for f in schema(spec.settings):
        e = fm.get(f["name"], {})
        d = f["default"]
        # the form's help where it has one (uimeta), with its label; the field's code comment - which also records
        # the measurements behind a default - only for a setting the form does not describe
        lines.append(f"    {f['name']} ({f['kind']}, default {d!r}): "
                     + (f"{e['label'] + ': ' if e.get('label') else ''}{e['help']}" if e.get("help") else f["help"]))
    from .jobpresets import BUILTIN
    pre = [p for p in BUILTIN if p["type"] == spec.type]
    if pre:
        from .jobpresets import when_of
        lines += ["", "Built-in presets (preset=\"name\"; \"Default\" = none; cel.presets() lists yours too):"]
        lines += [f"    {p['name']}{' (experimental)' if p.get('level') == 'experimental' else ''}: {when_of(p)}"
                  f"{'' if when_of(p) == p['description'] else ' ' + p['description']}" for p in pre]
    lines += ["", "Run control: wait=True (wait for it; False returns at once), inline=False (True: run it in this "
                  "process), label (the folder's descriptive part), log=True (print its log), timeout (s), gpus "
                  "(\"auto\", \"0,1\"; a job with a gpus setting takes it as that), lane (None / \"local\": this "
                  "machine; a cluster lane's name, or {\"name\", \"queue\", \"gpus\", \"cpus\", \"mem_gb\", \"time\", "
                  "\"extra\", \"hosts\"}: submitted to that cluster - docs/clusters.md), jobs_per_gpu (0: the machine's) and gpu_busy_ok (docs/gpu-locks.md), preset (a settings preset's name, "
                  "cel.presets(): its settings under the ones given - docs/presets.md)"
                  + (", follow=False (True: start beside its running input, on what it has made so far, and end "
                     "after it)" if _follows(spec) else "") + ".",
              "", "Returns a JobResult" + (f" (main figures: {', '.join(spec.figures)})." if spec.figures else ".")]
    return "\n".join(lines)


def _make_method(spec):
    from .jobspec import schema
    P = inspect.Parameter
    params = [P("self", P.POSITIONAL_ONLY)]
    seen_opt, kw_only = False, False
    for i in spec.inputs:
        opt = i.optional or getattr(i, "kind", "") == "poses"   # poses: from the particles' alignment job when empty
        if opt:
            seen_opt = True
        elif seen_opt:
            kw_only = True                               # a required input after an optional one: keyword
        params.append(P(i.name, P.KEYWORD_ONLY if kw_only else P.POSITIONAL_OR_KEYWORD,
                        default=None if opt else P.empty))
    fields = {f.name: f for f in dataclasses.fields(spec.settings)}
    for f in schema(spec.settings):
        if any(i.name == f["name"] for i in spec.inputs):   # an input kept as its settings field (Input.setting:
            continue                                         # VolumeTools locals, HeteroRefine references)
        fd = fields[f["name"]]
        req = fd.default is dataclasses.MISSING and fd.default_factory is dataclasses.MISSING
        d = P.empty if req else (fd.default if fd.default is not dataclasses.MISSING else fd.default_factory())
        params.append(P(f["name"], P.KEYWORD_ONLY, default=d))
    ctl = dict(wait=True, inline=False, label="", log=True, timeout=None, lane=None, preset=None, jobs_per_gpu=0,
               gpu_busy_ok=False)
    if _follows(spec):                               # scheduler.FOLLOWS: may start beside a running input
        ctl["follow"] = False
    if "gpus" not in fields:
        ctl["gpus"] = "auto"
    for k, v in ctl.items():
        params.append(P(k, P.KEYWORD_ONLY, default=v))
    sig = inspect.Signature(params)
    in_names = [i.name for i in spec.inputs]
    job_type = spec.type

    def method(self, *args, **kwargs):
        ba = sig.bind(self, *args, **kwargs)
        a = dict(ba.arguments)
        a.pop("self")
        c = {k: a.pop(k) for k in list(a) if k in ctl}
        if c.get("gpus") == "auto":
            c.pop("gpus")
        ins = {k: a.pop(k) for k in in_names if k in a}
        return self.run(job_type, ins, a, **c)

    name = method_name(spec.type)
    method.__name__ = method.__qualname__ = name
    method.__signature__ = sig
    method.__doc__ = _doc(spec)
    method._job_type = spec.type
    return name, method


def _install():
    """One Project method per registered job type (again for types registered since)."""
    for t, spec in _registry().items():
        if _GENERATED.get(t) is spec:
            continue
        name, fn = _make_method(spec)
        cur = Project.__dict__.get(name)
        if cur is not None and getattr(cur, "_job_type", None) != t:
            name = name + "_job"                         # never shadow a Project method
            fn.__name__ = fn.__qualname__ = name
        setattr(Project, name, fn)
        _GENERATED[t] = spec


# ---------------------------------------------------------------------------------------------------- presets
def _store_of(project):
    if project is None:
        return None
    if isinstance(project, Project):
        return project.store
    if isinstance(project, str):
        return _Store(project)
    return project


def presets(job_type=None, project=None) -> pd.DataFrame:
    """Settings presets (docs/presets.md): type, name, scope (builtin / user / project), when (its one line: what it
    is for), description, values (the settings it sets, as usable now), ask (settings to look at), problems (what of a
    saved preset could not be used, e.g. a setting that no longer exists), level ("experimental" or ""). job_type: one
    type (its name, method name or plain name); project: also that project's presets. preset="Default" (or no preset)
    is the job's defaults."""
    from .jobpresets import load
    t = _spec_of(job_type).type if job_type else None
    cols = ["type", "name", "scope", "when", "description", "values", "ask", "special", "problems", "level"]
    rows = [{k: p.get(k, "") for k in cols} for p in load(t, _store_of(project))]
    return pd.DataFrame(rows, columns=cols)


def save_preset(job_type, name: str, settings: dict | None = None, description: str = "", *, scope: str = "user",
                project=None, old_name: str | None = None, **kw) -> dict:
    """Save a preset of a job type: settings (a dict and / or keywords) are the settings it sets - checked like a
    job's (an unknown name is an error), none naming a job of a project. scope "user" (~/.config/celeris/presets.yaml,
    CELERIS_PRESETS: every project) or "project" (that project's project.json). Saving under an existing name of yours
    replaces it; old_name renames. Returns the preset."""
    from .jobpresets import save
    vals = dict(settings or {}, **kw)
    return save(_spec_of(job_type).type, name, vals, description, scope=scope, project=_store_of(project),
                old_name=old_name)


def delete_preset(job_type, name: str, *, scope: str = "user", project=None):
    """Remove one of your presets (built-in ones stay)."""
    from .jobpresets import delete
    delete(_spec_of(job_type).type, name, scope=scope, project=_store_of(project))


# ---------------------------------------------------------------------------------------------------- workflows
def workflows(project=None) -> pd.DataFrame:
    """Workflows (docs/workflows.md): saved sets of jobs - name, scope (builtin / user / project), description, jobs
    (their keys and types in order, a repeated block once), inputs (the slots it needs), repeat (the repeated block's
    keys and default rounds, settings {"rounds": n} - its jobs of round r keyed <key>_r -, or None), problems (what of
    a saved one no longer applies). project: also that project's. prj.apply_workflow(name, ...) queues one."""
    from .jobworkflows import load
    rows = [dict(name=w["name"], scope=w["scope"], description=w["description"],
                 jobs=[f"{j['key']} ({j['type']})" for j in w["jobs"]], inputs=[s["name"] for s in w["slots"]],
                 repeat=(dict(keys=w["repeat"]["keys"], rounds=w["repeat"]["rounds"], max=w["repeat"]["max"])
                         if w.get("repeat") else None),
                 problems=w["problems"] + [f"{j['key']}: {x}" for j in w["jobs"] for x in j["problems"]])
            for w in load(_store_of(project))]
    return pd.DataFrame(rows, columns=["name", "scope", "description", "jobs", "inputs", "repeat", "problems"])


def save_workflow(workflow: dict, name: str | None = None, description: str | None = None, *, scope: str = "user",
                  project=None, old_name: str | None = None) -> dict:
    """Save a workflow given as data (as prj.workflow(name) or workflows.capture give it, edited): checked first -
    an unknown setting, a value naming a job or an edge to a job not before it is an error. old_name renames."""
    from .jobworkflows import save
    return save(workflow, name, description, scope=scope, project=_store_of(project), old_name=old_name)


def delete_workflow(name: str, *, scope: str = "user", project=None):
    """Remove one of your workflows (built-in ones stay)."""
    from .jobworkflows import delete
    delete(name, scope=scope, project=_store_of(project))


def citations(job_type=None, settings: dict | None = None) -> list[dict]:
    """The published methods, programs and data Celeris builds on (celeris.citations): a list of dicts with key, short
    ("Punjani et al. 2020"), text (the full reference), doi, link, used_for (what Celeris takes from it), group.
    job_type (its name, method name or plain name, or a JobResult): what that job type rests on, each with `when` (the
    setting that brings it in, "" for the ones it always uses); settings (or a JobResult's): only what those used.
    `cel.citations` is also the module: cel.citations.bibtex(cel.citations.refs_for("Polish"))."""
    from . import citations as cit
    of_job = isinstance(job_type, JobResult)
    if of_job:
        job_type, settings = job_type.type, (job_type.settings if settings is None else settings)
    if job_type is None:
        return cit.citations()
    try:
        t = _spec_of(job_type).type
    except ValueError:
        t = job_type                                   # a module of MODULE_REFS (engine, isac, ...)
    try:
        return cit.citations(t, settings)
    except ValueError:
        if of_job:                                     # a job of a type this version does not have (made by an older
            return []                                  # one): nothing listed, as its report lists none
        raise


# ------------------------------------------------------------------------------------------- array functions
def _dev():
    from . import gpu
    return gpu.default() if gpu.available() else "cpu"


def _t(v, dev=None):
    import torch
    return (v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v, np.float32))).to(dev or _dev()).float()


def _np(v):
    import torch
    return v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)


def read_mrc(path: str, cube: bool = False):
    """(data as float32 (z, y, x) or (n, y, x), pixel size A). cube=True: a non-cubic map padded to a cube about its
    centre with its edge value (as VolumeTools reads EMDB maps)."""
    if cube:
        from .voltools import _read
        return _read(path)
    return read_mrc_(path)


def write_mrc(path: str, data, apix: float) -> str:
    """Write a map or stack as float32 MRC with this pixel size; returns the path."""
    from .maputil import write_mrc as w
    return w(path, _np(data), float(apix))


def _regions(v):
    from .masking import parse_region
    return [parse_region(r) if isinstance(r, str) else r for r in (v or ())]


def mask(volume, apix: float, *, res_a: float | None = None, lowpass_a: float | None = None,
         threshold: float | None = None, k_sigma: float = 6.0, extend_a: float = 3.0, soft_a: float = 6.0,
         keep_frac: float = 0.05, halves=None, include=(), exclude=(), segments=(), n_segments: int = 12,
         invert: bool = False, diameter_a: float | None = None, info: bool = False, markers=(), strokes=(), erase=()):
    """A soft solvent mask of a map (numpy, n^3) - masking.auto_mask, or masking.make_mask when a threshold,
    regions, segments or inversion are asked for. res_a: the map's resolution (low-pass 1.5 x, at least 8 A, at most a quarter of the box but never below 15 A: masking.lowpass_for;
    lowpass_a overrides). threshold: on the low-passed map (None: k_sigma noise SDs above the solvent; with halves=(h1,
    h2) the noise from their difference). include / exclude: "sphere x y z r" / "box x0 y0 z0 x1 y1 z1" (A from the box
    corner) or dicts; segments: 1-based numbers of masking.segment_map; markers: "remove domain x y z r", "keep domain
    x y z r", "remove sphere x y z r", "keep sphere x y z r"; strokes: "remove x y z r x y z r ...", "keep ..." (A from
    the map's corner; masking.apply_edits); erase: "inside x y z r" / "outside x y z r", the low-passed map set to 0
    there before the mask is made (masking.erase_map). extend_a / soft_a: growth and cosine edge (A).
    Returns the mask (float32, 0..1); info=True: (mask, dict of the numbers used)."""
    from . import masking as mk
    dev = _dev()
    v = _t(volume, dev)
    if threshold is None and not (include or exclude or segments or invert or markers or strokes or erase):
        d = {}
        hv = None if halves is None else (_t(halves[0], dev), _t(halves[1], dev))
        m = mk.auto_mask(v, float(apix), res_a=res_a, lowpass_a=lowpass_a, k_sigma=k_sigma, extend_a=extend_a,
                         soft_a=soft_a, keep_frac=keep_frac, diameter_a=diameter_a, halves=hv, info=d)
    else:
        m, d, _ = mk.make_mask(v, float(apix), res_a=res_a, lowpass_a=lowpass_a, threshold=threshold, k_sigma=k_sigma,
                               extend_a=extend_a, soft_a=soft_a, keep_frac=keep_frac, include=_regions(include),
                               exclude=_regions(exclude), segments=tuple(segments),
                               n_segments=n_segments if segments else 0, invert=invert, diameter_a=diameter_a,
                               markers=tuple(markers), strokes=tuple(strokes), erase=tuple(erase))
    out = _np(m).astype(np.float32)
    return (out, d) if info else out


def _fsc_frame(curves: dict, box_a: float) -> pd.DataFrame:
    n = min(len(np.asarray(c)) for c in curves.values())
    sh = np.arange(n)
    df = pd.DataFrame(dict(shell=sh, frequency_inv_a=sh / box_a,
                           resolution_a=np.where(sh > 0, box_a / np.maximum(sh, 1), np.inf)))
    for k, c in curves.items():
        df[k] = np.asarray(c, float)[:n]
    return df


def fsc(a, b, apix: float, mask=None, threshold: float = 0.143) -> FSC:
    """FSC of two maps on one grid (e.g. half maps). Without a mask: the unmasked curve. With a mask (array): also the
    masked FSC, the masked FSC of phase-randomised maps and the corrected masked FSC (RELION PostProcess,
    abinitio.corrected_masked_fsc); the resolution is then read from the corrected curve. Returns FSC(curves,
    resolution_a) with curves a DataFrame (shell, frequency_inv_a, resolution_a, unmasked[, masked, randomised,
    corrected]). curves.attrs (with a mask): randomised_from_shell, fsc_dip (maputil.dip_entry: a dip right past the
    randomisation shell - mask too tight for the mask correction - with the unmasked resolution; None without one)
    and warnings (its note)."""
    from .abinitio import corrected_masked_fsc, fsc_maps, resolution_from_fsc
    dev = _dev()
    ta, tb = _t(a, dev), _t(b, dev)
    box_a = ta.shape[0] * float(apix)
    if mask is None:
        f = fsc_maps(ta, tb)
        curves = dict(unmasked=_np(f))
    else:
        f, f_m, f_r, f_un, k_r = corrected_masked_fsc(ta, tb, _t(mask, dev).clamp(0, 1), parts=True)
        curves = dict(unmasked=_np(f_un), masked=_np(f_m), randomised=_np(f_r), corrected=_np(f))
    df = _fsc_frame(curves, box_a)
    if mask is not None:
        from .abinitio import fsc_info_of
        from .maputil import dip_entry, dip_note
        df.attrs["randomised_from_shell"] = int(k_r)
        d = dip_entry(fsc_info_of(f), box_a, resolution_from_fsc(f_un, box_a, threshold))
        df.attrs["fsc_dip"] = d                    # (None: no dip right past k_r; else the flag and its numbers)
        df.attrs["warnings"] = [dip_note(d)] if d else []
    return FSC(df, float(resolution_from_fsc(f, box_a, threshold)))


def sharpen_maps(half1, half2, apix: float, mask=None, *, b_factor: float = 0.0, resolution_a: float = 0.0,
            fit_from_a: float = 10.0, fsc_weight: bool = True, edge_shells: int = 2, mtf: str = "",
            mtf_apix: float = 0.0, fit_weighted: bool = False, local_res: bool = False, local_window_a: float = 0.0,
            auto_b: bool = True, fit_to_a: float = 0.0, fit_method: str = "empirical", local_memory_mb: float = 512.0):
    """Post-processing of two half maps (sharpen.postprocess, the Sharpen job's code): corrected masked FSC,
    automatic B-factor (Guinier fit from fit_from_a to the resolution; b_factor sets it, RELION sign: negative
    sharpens), FSC weighting and low-pass. mask: an array, or None for the automatic mask from the half maps
    (masks.auto_mask, as the Sharpen job's mask="halves"). mtf: a detector MTF .star file or "ideal" (with mtf_apix).
    auto_b=False permits a manual B of zero. fit_method: empirical (masked RMS amplitude) or relion (unmasked mean
    amplitude); fit_to_a sets its upper fit limit independently of the applied low-pass. local_memory_mb bounds
    local batch working memory. local_res: also approximate local resolution (localres.localres).
    Returns a dict: map (sharpened), map_masked, mask,
    resolution_a, b_factor, b_auto, fsc (FSC tuple), warnings, guinier (dict), and local_resolution (array) / localres_stats;
    fsc_dip: a dip right past the randomisation shell (maputil.dip_entry; its note is in warnings), else None."""
    from .sharpen import SharpenSettings, postprocess
    h1, h2 = _np(half1).astype(np.float32), _np(half2).astype(np.float32)
    mask_info = {}
    if mask is None:
        from .masks import auto_mask
        m, mask_info = auto_mask(h1, h2, float(apix), dev=_dev())
    else:
        m = np.clip(_np(mask).astype(np.float32), 0, 1)
    s = SharpenSettings(b_factor=b_factor, fit_from_a=fit_from_a, resolution_a=resolution_a, fsc_weight=fsc_weight,
                        edge_shells=edge_shells, mtf=mtf, mtf_apix=mtf_apix, fit_weighted=fit_weighted,
                        local_res=local_res, local_window_a=local_window_a, auto_b=auto_b, fit_to_a=fit_to_a,
                        fit_method=fit_method, local_memory_mb=local_memory_mb)
    r = postprocess(h1, h2, m, float(apix), s, dev=_dev(), mtf_path=mtf)
    curves = _fsc_frame({k: v for k, v in r["fsc"].items()}, r["box_a"])
    out = dict(map=r["sharp"], map_masked=r["sharp"] * r["mask"], mask=r["mask"], resolution_a=r["resolution_a"],
               fsc_dip=r.get("fsc_dip"),
               fsc_resolution_a=r["fsc_resolution_a"], applied_lowpass_a=r["applied_lowpass_a"], fit_to_a=r["fit_to_a"],
               filter_mode=r["filter_mode"], b_factor_mode=r["b_factor_mode"],
               resolution_masked_a=r["resolution_masked_a"], resolution_unmasked_a=r["resolution_unmasked_a"],
               b_factor=r["b_factor"], b_auto=r["b_auto"], fsc=FSC(curves, r["resolution_a"]), warnings=r["warnings"],
               guinier=dict(s2=r["s2"], ln_amplitude=np.log(np.maximum(r["amp"], 1e-30)), fit=r["fit"]),
               mask_info=mask_info, apix=float(apix))
    if local_res:
        from .localres import localres
        window = int(round(local_window_a / apix)) if local_window_a else 0
        lr = localres(h1, h2, r["mask"], float(apix), r["resolution_a"], window_px=window, filtered=False, dev=_dev(),
                      memory_mb=local_memory_mb)
        out["local_resolution"], out["localres_stats"] = _np(lr["map"]).astype(np.float32), lr["stats"]
        out["warnings"] += lr["stats"].get("warnings", [])
    return out


def local_resolution(half1, half2, apix: float, mask=None, resolution_a: float | None = None,
                     window_a: float = 0.0, memory_mb: float = 512.0):
    """Local resolution (A per voxel) of two half maps inside a mask (localres.localres). resolution_a: the global
    resolution (sets the default window, ~7 x it; None: from the half maps' FSC, corrected and masked when a mask is
    given). Returns (map, stats dict). An inadequate window gives NaN estimates and stats.assessed=False.
    memory_mb bounds batch working arrays; the input maps and output grids are additional."""
    from .localres import localres
    if resolution_a is None:
        resolution_a = fsc(half1, half2, apix, mask).resolution_a
    window = int(round(window_a / apix)) if window_a else 0
    out = localres(_np(half1).astype(np.float32), _np(half2).astype(np.float32),
                   None if mask is None else _np(mask).astype(np.float32), float(apix), float(resolution_a),
                   window_px=window, filtered=False, dev=_dev(), memory_mb=memory_mb)
    return _np(out["map"]).astype(np.float32), out["stats"]


def resample(volume, apix_in: float, apix_out: float, box: int = 0):
    """A map at another pixel size (exact Fourier crop / pad, voltools.resample) and box (0: the same field of view).
    Returns (map, the pixel size reached)."""
    from .voltools import resample as _r
    v, ap = _r(volume, float(apix_in), float(apix_out), int(box))
    return _np(v).astype(np.float32), float(ap)


def flip_hand(volume, axis: int = 0):
    """The mirror image of a map along one axis (0 = z) about the centre voxel n // 2 (voltools.flip_hand)."""
    from .voltools import flip_hand as _f
    return _f(_np(volume).astype(np.float32), axis)


def align_maps(mov, ref, apix: float, **kw) -> dict:
    """Align map mov onto map ref (voltools.align_maps: rotation, shift and hand). Returns a dict with aligned (mov
    in ref's frame, numpy), R (3x3), t_a (x, y, z in A), flipped, score, angle_deg, fsc ... (arrays as numpy).
    kw: check_hand, mask, res_a, apix_mov, local, max_angle_deg, max_shift_a, step_deg, log."""
    import torch
    from .voltools import align_maps as _a
    kw.setdefault("log", lambda *a: None)
    if kw.get("mask") is not None:
        kw["mask"] = _np(kw["mask"]).astype(np.float32)
    r = _a(_np(mov).astype(np.float32), _np(ref).astype(np.float32), float(apix), **kw)
    return {k: (_np(v) if torch.is_tensor(v) else v) for k, v in r.items()}


def projections(volume, angles, apix: float = 1.0, shifts_a=None, ctf_params=None):
    """Projections of a map (n^3, centre at voxel n // 2) at orientations `angles`: (k, 3) RELION Euler angles
    (rot, tilt, psi in degrees; image = A @ volume, as every Celeris 3D job) or (k, 3, 3) rotation matrices. Sums along
    the beam (central slices of abinitio.Volume, 2x padded, gridding-corrected where the slice is off the grid's nodes:
    volproj.project_map, the projector of the Generate projections job, batched from free memory). shifts_a (k, 2):
    x, y shift of each image (A; the particle centre at +shift). ctf_params: a dict of ctf() arguments (defocus_u, ...)
    applied to every image. Returns (k, n, n)."""
    from .volproj import project_map
    a = np.asarray(angles, np.float64)
    return project_map(_np(volume), a[None] if a.ndim == 1 else a, float(apix), ctf=ctf_params or None,
                       shifts_a=shifts_a, dev=_dev())


project = projections


def ctf(box: int, apix: float, defocus_u: float, defocus_v: float | None = None, angle: float = 0.0,
        voltage: float = 300.0, cs: float = 2.7, amp_contrast: float = 0.1, phase_shift: float = 0.0,
        bfactor: float = 0.0, half: bool = False):
    """The CTF (RELION convention, engine.ctf_2d) on a box x box grid at apix: defocus_u / defocus_v (A, positive =
    underfocus), astigmatism angle (deg), voltage (kV), cs (mm), amplitude contrast, phase shift (deg), B-factor (A^2).
    Returns (box, box) with the zero frequency at the centre (box // 2), or half=True the rfft2 half plane
    (box, box // 2 + 1)."""
    import torch
    from .engine import Optics, ctf_2d, freqs, half_to_full_centered
    fy, fx = freqs(int(box), "cpu")
    p = torch.tensor([[defocus_u, defocus_u if defocus_v is None else defocus_v, angle, phase_shift, bfactor, 1.0]],
                     dtype=torch.float32)
    c = ctf_2d(p, Optics(voltage, cs, amp_contrast), fy, fx, int(box) * float(apix))[0]
    return _np(c if half else half_to_full_centered(c, int(box))).astype(np.float32)


def read_model(model, assembly: str = "", out_dir: str = "."):
    """An atomic model (modelval.Model: xyz in A, element, b, occ, name, resname, chain, resseq, het): a .pdb / .cif
    file, or a PDB id (downloaded into out_dir; assembly: a biological assembly)."""
    from . import modelval as mv
    s = str(model)
    if mv.is_pdb_id(s) and not os.path.exists(s):
        s = mv.fetch_model(s, out_dir, assembly, log=lambda *a: None)
    return mv.read_model(s)


def fit_model(model, volume, apix: float, resolution_a: float = 0.0, origin_a=(0.0, 0.0, 0.0), **kw) -> dict:
    """An atomic model (read_model's, a file or a PDB id) fitted into a map as a rigid body (modelfit.fit_model: global
    search over rotations x FFT translations, local refinement, both hands, copies of a subunit).
    origin_a: the map's origin (x, y, z A; a model in the map's frame has voxel = (x - origin) / apix). kw: search
    ("global" / "local"), search_res_a, angular_step_deg, cascade ("auto" / "on" / "off": the global search coarse to
    fine), check_hand, sym, region (a mask), per_chain, refine_scale, helical (rise_a, twist_deg), copies (1, n or "auto": that many copies refined together, chains renamed), starts
    (placements to refine instead of searching). Returns a dict: model (placed: every copy), R, d (x_map = R x + d,
    the first copy), cc, cc_other_hand, hand_flipped, copies, solutions, confidence, timings."""
    from .modelfit import fit_model as _f
    m = read_model(model) if isinstance(model, (str, os.PathLike)) else model
    kw.setdefault("log", lambda *a: None)
    r = _f(m, _np(volume).astype(np.float32), float(apix), float(resolution_a), origin_a, **kw)
    return {k: v for k, v in r.items() if k not in ("search", "search_other")}


def model_map(model, resolution_a: float, apix: float = 0.0, box: int = 0, origin_a=None, b_factor: float = -1.0,
              filter: str = "cosine"):
    """The map of an atomic model (molmap.model_to_map: five-Gaussian scattering factors, low-passed to resolution_a):
    (map (box^3), pixel size, origin (x, y, z A)). origin_a None: the model centred in the box."""
    from .molmap import model_to_map
    m = read_model(model) if isinstance(model, (str, os.PathLike)) else model
    v, ap, o = model_to_map(m, float(resolution_a), float(apix), int(box), origin_a, float(b_factor), filter)
    return v, float(ap), np.asarray(o)


def validate_model(model, volume, apix: float, origin_a=(0.0, 0.0, 0.0), half1=None, half2=None,
                   resolution_a: float = 0.0, **kw) -> dict:
    """The model-vs-map report (modelval.report): summary (map-model FSC, CC_mask / CC_volume / CC_peaks, Q-scores,
    atom inclusion, Ramachandran, bonds, clashes ...), chains, residues (a table), worst residues, FSC curves. kw:
    work_half, mask_radius_a, q, localres (map), contour, geometry."""
    from .modelval import report
    m = read_model(model) if isinstance(model, (str, os.PathLike)) else model
    r = report(_np(volume).astype(np.float32), m, float(apix), origin_a,
               None if half1 is None else _np(half1).astype(np.float32),
               None if half2 is None else _np(half2).astype(np.float32), float(resolution_a),
               log=kw.pop("log", lambda *a: None), **kw)
    return dict(summary=r["summary"], chains=r["chains"], residues=r["residues"], worst=r["worst"],
                fsc=r["curves"], box_a=r["box_a"])


def __getattr__(name):                       # cel.Session: the 2D session API (session.py), imported when asked
    if name == "Session":
        from .session import Session
        return Session
    raise AttributeError(name)


_install()
