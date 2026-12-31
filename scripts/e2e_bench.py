# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""End-to-end unattended benchmark (results in records/benchmarks/benchmark-e2e.md): a public
movie data set driven from movies to a scored map on DEFAULT settings, in a new project, through the Python API, as a
facility user would - every place where the chain needs a human decision, every failure, warning, wall time,
GPU-hours and disk counted.

    # the configs name their data as $CELERIS_E2E_DATA/<set>/... (movies, gain, models, deposited picks): set it first
    # the batch chain: Import -> MotionCtf -> Pick -> Extract -> Class2D -> Select -> InitialModel -> Refine3D
    #   (-> CtfRefine -> Refine3D, when the dashboard suggests it), then the final maps scored against the model
    python scripts/e2e_bench.py run scripts/e2e_configs/betagal.json --root WORK/bgal_e2e --out bgal.json \
        [--gpus GPU-<uuid>,GPU-<uuid>] [--purge]
    # map-model scores of finished refinements (a process of its own: it holds a GPU in the ledger while it runs)
    python scripts/e2e_bench.py score scripts/e2e_configs/betagal.json --root ROOT --jobs 8 10 --out scores.json
    # the Live path: live_replay.py copies the movies into a folder at the microscope's pace, the session's movie
    #   stages get jobs, every stage is started (as the Live page's Start all), a private dashboard (127.0.0.1) ticks
    #   the session and runs the queue; --finish-after-s after the last movie it presses Collection finished (as the
    #   user does; -1: never); the session's status is recorded until the refine stage has a round after
    #   the collection is over, or nothing changes for --stall-min minutes; then, with Live nodes, until no node has a
    #   round queued or running for --nodes-quiet-min minutes (nodes that need a finished refinement run only then),
    #   at most --nodes-max-min
    python scripts/e2e_bench.py live scripts/e2e_configs/betagal.json --root WORK/bgal_live --out live.json \
        [--per-min 6 | --per-hour 400] [--copy chunks|rename|link] [--first 2] [--port 8901] [--stall-min 45] \
        [--gpus ...]      # (root/arrivals.tsv: when each movie appeared; gain "estimate": nothing copied)
    # Markdown tables of result files
    python scripts/e2e_bench.py report bgal.json t20s.json live.json
    # a panel of data sets in ONE LSF job (jobs inline in this process; CELERIS_GPU_LOCKS off unless set): every
    #   entry of panel.json in turn, each arm it has data for; a resubmitted job skips finished entries
    python scripts/e2e_bench.py prepare panel.json --panel --model-dir DIR      # on a machine with internet first
    python scripts/e2e_bench.py panel panel.json --out-dir DIR --inline --purge [--arms all] [--only a,b]

Arms (--arms, default "default"; "all" = every arm the entry has data for):
  default    blob picks (Pick with the given diameter) -> Extract -> Class2D -> Select -> InitialModel -> Refine3D ...
  deposited  the authors' particle coordinates (cfg deposited_picks {path: RELION .star | cryoSPARC .cs, apix, flip_y})
             on this project's micrographs, written as a Pick job's picks table, then the same downstream steps.
             The convention (coordinate pixel size / binning, y flip) is chosen by matching against our own blob
             candidates (recorded with every alternative's score); file names are matched by empiar.deposited_key.
  tm         TemplateMatch (2DTM) with a template from ANOTHER entry or a homolog (cfg template {emdb | file, res_a,
             omit_sphere [x, y, z, r] A from the map centre or automatic, flip_hand false | true: mirror it first}): Extract,
             Reconstruct at its poses with the omit check (scripts/omit_eval.py against the default arm's map: does the
             region left out of the template come back?), Refine3D from its poses, post steps.

`delete_movies_after_motion` in a config (opt-in, default off): every movie the glob matches is deleted once MotionCtf
has finished (no later step reads them unless Polish runs), only when they are a marked scratch copy: each movies
folder holds `.celeris_scratch_copy` (written by whoever made the copy, e.g. `touch DIR/.celeris_scratch_copy`) and
no matched movie or folder is a symlink. Otherwise nothing is deleted, the run log says why and an intervention
(motion, decision) is recorded.

`job_gpus` in a config (e.g. "all", "any:2"): the `gpus` every GPU job of the chain is given (queued runs only; the
default "auto" is one GPU per job); recorded with the config.

A data set entry (a config file or one panel.json entry; `normalise` maps other tools' key names) states only what a
user knows about the data: movies, gain, acquisition (MotionCtf's apix,
kV, Cs, dose, amplitude contrast; bin 2 for super-resolution movies), the particle diameter (Pick waits without it),
the symmetry (the user's choice: never detected), and for scoring a deposited model (PDB id or file) and FSC bands.
Every other setting is the job's default. Inputs and settings of each next job are taken from the dashboard's own
suggestion (jobinputs.suggest_next: the job page's next steps) when it offers that job type; the first suggestion (the
Next button) is recorded at every step.

Select: the default mode "wait" needs the user's class choice - an intervention. Two branches follow from the same
Class2D: "auto" (Select mode auto, autoselect.py) and "rule" (Live's default select rule, oracle-free: classes at
10 A or better holding >= 0.5 % of the particles: livesession.OPTIONS["select"]). Classes are never chosen by eye.

Scoring: the half maps' average, the model docked into it (scripts/denmod_eval.py dock: align_maps with the hand
checked, then scale about the box centre within +-3 %), modelval.validate: map-model FSC in the model mask, band means
and the FSC 0.5 crossing; `hand_mirrored` says the map came out mirrored (the user must flip it before building).

Result JSON: config, environment (commit, GPUs), stages (job, type, status, seconds, queue wait, GPUs, GPU-hours,
warnings, key numbers, suggestions), interventions (kind: input / decision / wait / failure / not_suggested / hand /
stall), branches with their final scores, disk use (project, data/, jobs/), totals.
"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
import argparse
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

if TYPE_CHECKING:
    import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

LIVE_RULE = dict(max_res_a=10.0, min_share=0.005)       # livesession.OPTIONS["select"] (rule "resolution")
CPU_TYPES = ("Import", "Select", "Curate", "MaskCreate", "Sharpen", "ParticleSets")
MC_KEYS = ("apix", "kv", "cs_mm", "amp_contrast", "dose_total", "bin", "flip_y", "eer_grouping", "eer_upsampling")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# a panel entry's keys as other tools write them -> this harness's (panel.json from the download step)
ALIASES = dict(movie_glob="movies", movies_glob="movies", gain_ref="gain", gain_reference="gain", symmetry="sym",
               point_group="sym", diameter="diameter_a", particle_diameter_a="diameter_a", pdb="model", pdb_id="model",
               emdb="map", emdb_id="map", picks="deposited_picks", deposited="deposited_picks", id="name",
               entry="name")
ACQ = dict(apix=("apix", "pixel_size", "pixel_size_a", "angpix"), kv=("kv", "voltage", "voltage_kv"),
           cs_mm=("cs_mm", "cs", "spherical_aberration"), dose_total=("dose_total", "dose", "total_dose"),
           amp_contrast=("amp_contrast", "amplitude_contrast"), bin=("bin", "binning"), flip_y=("flip_y",),
           eer_grouping=("eer_grouping",), eer_upsampling=("eer_upsampling",))


def normalise(c: dict, where: str = "config") -> dict:
    """A data set entry (a config file, or one entry of a panel.json) in this harness's keys: name, movies (glob),
    gain, acquisition {apix, kv, cs_mm, dose_total, amp_contrast, bin, ...}, frames (checked, not a setting), sym,
    diameter_a (optional with a model: its longest dimension), model (PDB id / file) and / or map (EMDB id / file) for
    scoring, deposited_picks {path, apix, flip_y, ...} and template {...} for the extra arms (cmd_run's docstring)."""
    out = {}
    for k, v in c.items():                                 # an alias never replaces its key given as such, and a
        key = ALIASES.get(k, k)                            # name is a string: panel_run.entry_cfg's "entry" is a
        if key != k and (key in c or (key == "name" and not isinstance(v, str))):   # dict of facts (it had become
            key = k                                        # the record's dataset name)
        out[key] = v
    c = out
    acq = dict(c.get("acquisition") or {})
    for key, names in ACQ.items():
        for n in names:
            if key not in acq and n in c and c[n] not in (None, ""):
                acq[key] = c[n]
    c["acquisition"] = acq
    if isinstance(c.get("deposited_picks"), str):
        c["deposited_picks"] = dict(path=c["deposited_picks"])
    c.setdefault("sym", "C1")
    for k in ("name", "movies"):
        if not c.get(k):
            raise SystemExit(f"{where}: no {k!r}")
    for k in ("apix", "kv", "dose_total"):
        if not acq.get(k):
            raise SystemExit(f"{where} ({c['name']}): no acquisition {k!r}")
    if not c.get("diameter_a") and not c.get("model"):
        raise SystemExit(f"{where} ({c['name']}): no diameter_a and no model to measure it from")
    return c


def _expand(v):
    """Environment variables in a config's strings: the shipped configs name their data as $CELERIS_E2E_DATA/..."""
    if isinstance(v, str):
        return os.path.expandvars(v)
    if isinstance(v, list):
        return [_expand(x) for x in v]
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    return v


def load_config(path: str) -> dict:
    with open(path) as f:
        return normalise(_expand(json.load(f)), path)


def panel_entries(path: str) -> list[dict]:
    """panel.json: a list of entries, {"datasets": [...]}, or {name: entry}."""
    with open(path) as f:
        p = _expand(json.load(f))
    if isinstance(p, dict) and isinstance(p.get("datasets"), list):
        p = p["datasets"]
    if isinstance(p, dict):
        p = [dict(v, name=v.get("name") or k) for k, v in p.items() if isinstance(v, dict)]
    base = os.path.dirname(os.path.abspath(path))
    out = []
    for e in p:
        e = dict(e)
        for k in ("movies", "gain"):                           # relative paths start at panel.json's folder
            if isinstance(e.get(k), str) and e[k] and not os.path.isabs(e[k]):
                e[k] = os.path.join(base, e[k])
        e["_base"] = base
        out.append(normalise(e, path))
    return out


SCRATCH_MARKER = ".celeris_scratch_copy"


def deletable_movies(pattern: str) -> tuple[list, str]:
    """The movies config delete_movies_after_motion may remove: ([files], "") or ([], why they are kept). Every file
    the glob matches must be a regular file (not a symlink: a link farm points into another tree) in a folder holding
    SCRATCH_MARKER, which whoever made the scratch copy writes; the folder must not be a symlink either. One failed
    check keeps every movie - a config rerun on the original data (e.g. $TM2DVC_DATA set to the deposited set) never
    deletes it. A hard-linked copy loses only its own names."""
    files = sorted(glob.glob(pattern))
    if not files:
        return [], "the movies glob matches no file"
    odd = [f for f in files if os.path.islink(f) or not os.path.isfile(f)]
    if odd:
        return [], (f"{len(odd)} of {len(files)} matched movies are symlinks or not regular files "
                    f"(e.g. {os.path.basename(odd[0])})")
    for d in sorted({os.path.dirname(os.path.abspath(f)) for f in files}):
        if os.path.islink(d):
            return [], f"a movies folder is a symlink ({os.path.basename(d)})"
        if not os.path.isfile(os.path.join(d, SCRATCH_MARKER)):
            return [], f"no {SCRATCH_MARKER} in a movies folder ({os.path.basename(d)}): not a marked scratch copy"
    return files, ""


def delete_scratch_movies(pattern: str) -> tuple[int, str]:
    """Deletes the movies deletable_movies allows: (number deleted, "") or (0, why every movie was kept)."""
    files, why = deletable_movies(pattern)
    for f in files:
        os.remove(f)
    return len(files), why


def du(path: str) -> int:
    if not os.path.exists(path):
        return 0
    out = subprocess.run(["du", "-sb", path], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else 0


def disk(root: str) -> dict:
    return dict(project_gb=round(du(root) / 1e9, 3), data_gb=round(du(os.path.join(root, "data")) / 1e9, 3),
                jobs_gb=round(du(os.path.join(root, "jobs")) / 1e9, 3))


def environment() -> dict:
    import celeris
    code = os.path.dirname(os.path.dirname(os.path.abspath(celeris.__file__)))
    commit = subprocess.run(["git", "-C", code, "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    mem_max = ""
    try:                                                   # the cgroup's memory limit (a systemd scope's MemoryMax)
        cg = open("/proc/self/cgroup").read().strip().split("::")[-1]
        mem_max = open(f"/sys/fs/cgroup{cg}/memory.max").read().strip()
    except (OSError, IndexError):
        pass
    return dict(commit=commit, code=code, host=socket.gethostname(), gpus_on_host=gpus,
                queue_gpus=os.environ.get("CELERIS_QUEUE_GPUS", ""), gpu_locks=os.environ.get("CELERIS_GPU_LOCKS", ""),
                memory_max=mem_max, started=time.strftime("%Y-%m-%d %H:%M:%S"))


def read_coordinates(path: str):
    """{micrograph name: (n, 2) coordinates} from a RELION particles / coordinates .star (rlnMicrographName +
    rlnCoordinateX / Y, in the micrograph's pixels) or a cryoSPARC .cs (location/micrograph_path + center_x / y_frac:
    fractions of the micrograph). Also what the file says about the pixel size the coordinates are in."""
    import numpy as np
    info = dict(kind="", apix=0.0, fractions=False)
    if path.endswith(".cs"):
        a = np.load(path)
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in a["location/micrograph_path"]]
        xy = np.stack([a["location/center_x_frac"], a["location/center_y_frac"]], 1).astype(np.float64)
        info.update(kind="cryosparc", fractions=True)
    else:
        from celeris.star import read_star
        blocks = read_star(path)
        t = next(b for b in reversed(list(blocks.values())) if hasattr(b, "columns") and "rlnCoordinateX" in b.columns)
        names = t["rlnMicrographName"].astype(str).tolist()
        xy = np.stack([t["rlnCoordinateX"].astype(float), t["rlnCoordinateY"].astype(float)], 1)
        opt = blocks.get("optics")
        for col in ("rlnMicrographPixelSize", "rlnMicrographOriginalPixelSize"):
            if opt is not None and hasattr(opt, "columns") and col in opt.columns:
                info["apix"] = float(opt[col].astype(float).iloc[0])
                info["apix_from"] = col
                break
        info.update(kind="relion")
    out = {}
    names = np.asarray(names)
    for n in np.unique(names):
        out[str(n)] = xy[names == n]
    info["rows"] = int(len(xy))
    return out, info


def fetch_template(c: dict, t: dict, root: str = "") -> str:
    """The template map of cfg template {emdb: id}: models dir/emd_<id>.mrc, downloaded when missing (run `prepare`
    on a machine with internet before an LSF job on a node without it)."""
    from celeris import voltools
    eid = str(t["emdb"]).upper().replace("EMD-", "").replace("EMD_", "").strip()
    d = c.get("model_dir") or os.path.join(root or ".", "models")
    f = os.path.join(d, f"emd_{eid}.mrc")
    if not os.path.exists(f):
        voltools.fetch_emdb(eid, d, halves=False, log=log)
    return f


# ------------------------------------------------------------------------------------------------ the batch chain
class _Ref:
    """A job id where job_record wants a JobResult."""
    def __init__(self, jid):
        self.id = int(jid)


class Bench:
    def __init__(self, cfg: dict, root: str, out: str, inline: bool = False):
        import celeris as cel
        self.cel = cel
        self.inline = inline
        self.cfg, self.root, self.out = cfg, os.path.abspath(root), out
        self.prj = cel.open(self.root, create=True)
        self.store = self.prj.store
        self.res = dict(dataset=cfg["name"], config=cfg, env=environment(), mode="batch", stages=[],
                        interventions=[], branches={}, notes=[])
        self.logf = open(os.path.join(self.root, "e2e_jobs.log"), "a")
        self.t0 = time.time()

    def save(self):
        self.res["elapsed_s"] = round(time.time() - self.t0, 1)
        tmp = self.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.res, f, indent=1, default=str)
        os.replace(tmp, self.out)

    def intervene(self, stage, kind, what, detail=""):
        self.res["interventions"].append(dict(stage=stage, kind=kind, what=what, detail=str(detail)[:2000]))
        log(f"[intervention] {stage} {kind}: {what}")
        self.save()

    def joblog(self, line):
        self.logf.write(line + "\n")
        self.logf.flush()

    def suggestions(self, job_id) -> list:
        from celeris.jobinputs import suggest_next
        try:
            return suggest_next(self.store, job_id, limit=12)
        except Exception as e:                                 # noqa: BLE001 - recorded, the chain goes on
            self.res["notes"].append(f"suggest_next({job_id}) failed: {type(e).__name__}: {e}")
            return []

    def pick_suggestion(self, prev_id, job_type, stage):
        """The dashboard's suggestion of job_type after prev_id: (inputs, settings, record)."""
        sug = self.suggestions(prev_id) if prev_id is not None else []
        rec = dict(next_button=(dict(type=sug[0]["type"], why=sug[0]["why"][:200]) if sug else None),
                   offered=[s["type"] for s in sug])
        for rank, s in enumerate(sug):
            if s["type"] == job_type and not s.get("warn"):
                rec.update(rank=rank, why=s["why"][:300], inputs=s["inputs"], settings=s.get("settings") or {})
                return dict(s["inputs"]), dict(s.get("settings") or {}), rec
        if prev_id is not None:
            self.intervene(stage, "not_suggested", f"{job_type} is not among the next steps offered after job {prev_id}",
                           f"offered: {rec['offered']}")
        return None, {}, rec

    def job_record(self, r, stage, queued_at, sug=None, user=None):
        """What the catalog and the summary say about a job once it has ended (or waits)."""
        j = self.store.job(r.id)
        s = self.store.summary_of(j) or {}
        p = j.params or {}
        g = p.get("run_gpus") or []
        if isinstance(g, str):
            g = [x for x in g.split(",") if x]
        started = float(p.get("run_started") or 0) or None
        sec = s.get("seconds")
        ngpu = 0 if p.get("run_device") == "cpu" else len(g)
        keys = ("micrographs", "movies", "picks", "particles", "n_kept", "classes", "resolution_a",
                "resolution_interp_a", "b_factor", "box", "apix", "particles_used", "kept", "of", "sym",
                "ctf_failed", "cfar", "start", "auto", "rule", "selected", "n_classes")
        rec = dict(stage=stage, job=j.id, name=j.name, type=j.type, status=j.status, seconds=sec,
                   queue_wait_s=round(started - queued_at, 1) if started else None, gpus=ngpu,
                   gpu_hours=round((sec or 0) * ngpu / 3600, 4) if sec else None,
                   warnings=[str(w)[:400] for w in (s.get("warnings") or [])],
                   numbers={k: s[k] for k in keys if k in s and not isinstance(s[k], (dict, list))},
                   settings_given=user or {}, suggestion=sug, error=s.get("error"), waiting=s.get("waiting"))
        val = s.get("validation")
        if isinstance(val, dict):
            rec["validation"] = val.get("status")
        rv = s.get("review")
        if isinstance(rv, dict) and rv.get("needs_review"):       # flagged by a "may be wrong" check (review.py)
            rec["review"] = [x.get("code") for x in rv.get("reasons") or []]
        return rec

    def pass_review_gate(self, stage, r, e) -> bool:
        """r waits because an input needs review (review.py's gate: a "may be wrong" check flagged it): recorded - the
        flag is what the S2 count of the panel reads - and the flagged result is used anyway, as a user who goes on
        would, so the chain still reaches a map to score (cfg review_gate "use_anyway", the default; "stop" leaves it
        waiting). Each flagged job is passed once. False for any other wait (a Select in mode wait, a Pick without a
        size): those stay the caller's."""
        up = getattr(e, "waiting_on", None)
        if up is None or self.cfg.get("review_gate", "use_anyway") != "use_anyway":
            return False
        done = self.res.setdefault("review_holds", [])
        if any(h.get("flagged_job") == up.id for h in done):
            return False
        try:
            rv = up.review
        except Exception:                                      # noqa: BLE001 - not a job with a review state
            return False
        if not rv.get("needs_review"):
            return False
        reasons = list(rv.get("reasons") or [])
        done.append(dict(stage=stage, held=r.name, held_job=r.id, flagged=up.name, flagged_job=up.id,
                         codes=[x.get("code") for x in reasons], reasons=[x.get("text") for x in reasons]))
        self.intervene(stage, "review", f"{r.name} held for review of {up.name}: Use anyway (the bench goes on to score "
                       "the map)", "; ".join(str(x.get("text")) for x in reasons))
        up.use_anyway(note="benchmark: the flag is recorded, the chain goes on to a scored map")
        return True

    def step(self, stage, job_type, prev_id=None, inputs=None, user=None, settings=None, suggest=True, preset=None):
        """Make and wait for one job; returns its JobResult or None (failed / waiting: recorded). preset: a settings
        preset of the job type (the job's defaults, then the preset's, then the settings given here)."""
        cel = self.cel
        ins, sset, rec = (self.pick_suggestion(prev_id, job_type, stage) if suggest and prev_id is not None
                          else (None, {}, None))
        if ins is None:
            ins = dict(inputs or {})
        st = {**sset, **(settings or {}), **(user or {})}
        log(f"[{stage}] {job_type} inputs {ins} settings {st}" + (f" preset {preset!r}" if preset else ""))
        lim = float(self.cfg.get("min_free_gb") or 0)          # cfg min_free_gb: stop before a job below it
        if lim:
            free = shutil.disk_usage(self.root).free / 1e9
            if free < lim:
                self.intervene(stage, "failure", f"stopped before {job_type}: {free:.0f} GB free on the project's "
                               f"disk, below min_free_gb {lim:g}")
                return None
        t0 = time.time()
        if self.inline:                                        # in this process (one LSF job: no queue processes)
            return self._step_inline(stage, job_type, ins, st, rec, user, t0, preset)
        # cfg "job_gpus" (e.g. "all"): the gpus every GPU job is given (default "auto" = one GPU per job)
        jg = self.cfg.get("job_gpus") if job_type not in CPU_TYPES else None
        try:
            r = self.prj.run(job_type, inputs=ins, settings=st, wait=False, log=False, gpus=jg or None, preset=preset)
        except Exception as e:                                 # noqa: BLE001 - the make refused it
            self.intervene(stage, "failure", f"{job_type} could not be made: {type(e).__name__}: {e}",
                           traceback.format_exc())
            return None
        try:
            while True:
                try:
                    r.wait(log=self.joblog)
                    break
                except cel.JobWaiting as e:
                    if not self.pass_review_gate(stage, r, e):
                        raise
        except cel.JobWaiting as e:
            rec2 = self.job_record(r, stage, t0, rec, user)
            self.res["stages"].append(rec2)
            self.intervene(stage, "wait", f"{r.name} waits for the user", str(e))
            return r
        except cel.JobFailed as e:
            rec2 = self.job_record(r, stage, t0, rec, user)
            rec2["tail"] = r.log(tail=40) if hasattr(r, "log") else ""
            self.res["stages"].append(rec2)
            self.intervene(stage, "failure", f"{r.name} failed: {str(e)[:300]}", rec2.get("tail", ""))
            return None
        rec2 = self.job_record(r, stage, t0, rec, user)
        self.res["stages"].append(rec2)
        for w in rec2["warnings"]:
            self.res["notes"].append(f"{r.name}: warning: {w}")
        log(f"[{stage}] {r.name} {rec2['status']} in {rec2['seconds']} s; {rec2['numbers']}")
        self.save()
        return r

    def _step_inline(self, stage, job_type, ins, st, rec, user, t0, preset=None):
        """step() with api inline=True: the job runs on this thread (scheduler.run_job); a failure raises."""
        before = self._last_job_id()
        try:
            r = self.prj.run(job_type, inputs=ins, settings=st, inline=True, log=self.joblog, preset=preset)
        except Exception as e:                                 # noqa: BLE001 - made and failed, or refused
            jid = self._last_job_id()
            if jid > before:
                rec2 = self.job_record(_Ref(jid), stage, t0, rec, user)
                rec2["tail"] = traceback.format_exc()[-3000:]
                self.res["stages"].append(rec2)
                self.intervene(stage, "failure", f"{rec2['name']} failed: {type(e).__name__}: {str(e)[:300]}",
                               rec2["tail"])
            else:
                self.intervene(stage, "failure", f"{job_type} could not be made: {type(e).__name__}: {e}",
                               traceback.format_exc())
            return None
        rec2 = self.job_record(r, stage, t0, rec, user)
        rec2["queue_wait_s"] = None
        if not rec2["gpus"] and job_type not in CPU_TYPES and rec2.get("seconds"):   # inline: this process's GPU
            rec2["gpus"], rec2["gpu_hours"] = 1, round(rec2["seconds"] / 3600, 4)
        self.res["stages"].append(rec2)
        if rec2["status"] == "waiting":
            self.intervene(stage, "wait", f"{r.name} waits for the user", str(rec2.get("waiting")))
            return r
        for w in rec2["warnings"]:
            self.res["notes"].append(f"{r.name}: warning: {w}")
        log(f"[{stage}] {r.name} {rec2['status']} in {rec2['seconds']} s; {rec2['numbers']}")
        self.save()
        return r

    def _last_job_id(self) -> int:
        j = self.store.jobs(include_deleted=True)
        return int(j["id"].max()) if len(j) else 0

    # ------------------------------------------------------------------ the chain
    def _stored_movie_chain(self, imp: Any, motion: Any) -> tuple:
        """Queue the default movie stages together using the scheduler's chain."""
        from celeris import scheduler
        pick = dict(diameter_a=self.cfg["diameter_a"])
        self.intervene("pick", "input", "particle diameter for the queued picker", str(pick))
        started = time.time()
        mc = self.prj.run("MotionCtf", inputs=dict(movies=imp.id), settings=motion, wait=False, log=False)
        pk = self.prj.run("Pick", inputs=dict(micrographs=mc.id), settings=pick, wait=False, log=False)
        ex = self.prj.run("Extract", inputs=dict(picks=pk.id), settings={}, wait=False, log=False)
        scheduler.run_job(self.store, mc.id, log=self.joblog)
        elapsed = round(time.time() - started, 1)
        log(f"[movie chain] MotionCtf, Pick and Extract together took {elapsed} s")
        for job, stage, settings in [(mc, "motion", motion), (pk, "pick", pick), (ex, "extract", {})]:
            record = self.job_record(job, stage, started, user=settings)
            # All three catalog clocks overlap. Keep them for inspection
            # and account for the complete interval once, at chain entry.
            record["concurrent_s"] = record["seconds"]
            record["seconds"] = elapsed if job is mc else None
            record["gpus"] = record["gpus"] or 1  # Inline jobs share the process device.
            record["gpu_hours"] = round(elapsed * record["gpus"] / 3600, 4) if job is mc else None
            self.res["stages"].append(record)
            for warning in record["warnings"]:
                self.res["notes"].append(f"{job.name}: warning: {warning}")
            if record["status"] != "finished":
                raise RuntimeError(f"{job.name} ended with status {record['status']}")
        self.save()
        return pk, ex

    def run(self, select_modes=("auto", "rule"), arms=("default",)):
        """arms: "default" (blob picks), "deposited" (the authors' coordinates, cfg deposited_picks), "tm" (2D template
        matching with a template from another entry, cfg template). Each arm goes through the same downstream steps."""
        c = self.cfg
        self.select_modes = tuple(select_modes)
        # the inputs a user must give (not decisions about the data: acquisition facts) are listed once
        self.res["user_inputs"] = dict(acquisition=c["acquisition"], gain=c.get("gain", ""), sym=c["sym"],
                                       diameter_a=c.get("diameter_a"))
        self.res["arms"] = list(arms)
        imp = self.step("import", "Import", user=dict(movies=c["movies"]), suggest=False)
        if imp is None:
            return self.finish()
        n_mov = self.store.movie_count(imp.id)
        if c.get("frames"):                                    # a check of the entry, not a setting
            got = (self.store.summary_of(self.store.job(imp.id)) or {}).get("frames")
            self.res["frames"] = dict(expected=c["frames"], import_says=got)
            if got and int(float(str(got).split()[0])) != int(c["frames"]):
                self.res["notes"].append(f"frames: the entry says {c['frames']}, Import read {got}")
        mc_user = {k: v for k, v in c["acquisition"].items() if k in MC_KEYS}
        if c.get("gain"):
            mc_user["gain"] = c["gain"]
        if (os.environ.get("CELERIS_CHAIN_STORED") == "1" and self.inline and tuple(arms) == ("default",)
                and c.get("diameter_a") and not any(c.get(k) for k in
                ("curate", "extract_2d", "delete_movies_after_motion", "min_free_gb", "helical", "stain"))):
            self.res["movies"] = n_mov
            pk, ex = self._stored_movie_chain(imp, mc_user)
            self.particle_arm("default", pk, ex)
            return self.finish()
        mc = self.step("motion", "MotionCtf", imp.id, inputs=dict(movies=imp.id), user=mc_user)
        if mc is None or mc.status != "finished":
            return self.finish()
        if c.get("delete_movies_after_motion"):              # cfg: the movies are not read again (no Polish in
            n, why = delete_scratch_movies(c["movies"])        # the post steps): their disk freed, between jobs -
            if why:                                            # only from a marked scratch copy (deletable_movies)
                log(f"movies kept: delete_movies_after_motion skipped, {why}")
                self.intervene("motion", "decision", "movies kept: delete_movies_after_motion needs a marked scratch "
                               f"copy ({SCRATCH_MARKER} in the movies folder, no symlinks)", why)
            else:
                self.res["notes"].append(f"{n} movies deleted after MotionCtf (config delete_movies_after_motion, "
                                         "marked scratch copy)")
                self.save()
        self.res["movies"] = n_mov
        if not c.get("diameter_a"):
            c["diameter_a"] = self.diameter_from_model()
            self.res["user_inputs"]["diameter_a"] = c["diameter_a"]
            self.res["notes"].append(f"diameter_a {c['diameter_a']} A: the deposited model's longest dimension")
        cu = None
        if c.get("curate"):                                    # cfg curate: a Curate preset; its micrographs are picked
            cu = self.step("curate", "Curate", mc.id, inputs=dict(micrographs=mc.id), suggest=False,
                           preset=c["curate"])
            if cu is None or cu.status != "finished":
                return self.finish()
        self.intervene("pick", "input", "particle diameter: Pick waits (status waiting) until the user gives one",
                       f"given: {c['diameter_a']} A (config)")
        pk = None
        if any(a in ("default", "deposited") for a in arms):
            pk = self.step("pick", "Pick", mc.id, inputs=dict(micrographs=mc.id),
                           user=dict(diameter_a=c["diameter_a"], **(dict(curate=cu.id) if cu is not None else {})))
        blob = pk if pk is not None and pk.status == "finished" else None
        for arm in arms:
            try:
                if arm == "default" and blob is not None:
                    self.particle_arm("default", blob)
                elif arm == "deposited":
                    dp = self.deposited_picks(mc, blob)
                    if dp is not None:
                        self.particle_arm("deposited", dp)
                elif arm == "tm":
                    self.tm_arm(mc, cu)
            except Exception as e:                             # noqa: BLE001 - one arm's harness error: the others go on
                self.intervene(f"{arm}", "failure", f"harness: {type(e).__name__}: {e}", traceback.format_exc())
        return self.finish()

    def _name(self, arm, stage):
        return stage if arm == "default" else f"{arm}_{stage}"

    def particle_arm(self, arm, pk, ex=None):
        """Extract -> Class2D -> Select (each mode) -> InitialModel -> Refine3D -> post steps, from a picks job."""
        nm = lambda st: self._name(arm, st)                     # noqa: E731
        c = self.cfg
        self.pick_job = pk.id
        e2d = dict(c.get("extract_2d") or {})                  # cfg extract_2d {preset, settings...}: binned for 2D
        if ex is None:
            if e2d:
                ex = self.step(nm("extract"), "Extract", pk.id, inputs=dict(picks=pk.id), suggest=False,
                               preset=e2d.pop("preset", None), settings=e2d)
            else:
                ex = self.step(nm("extract"), "Extract", pk.id, inputs=dict(picks=pk.id))
        if ex is None or ex.status != "finished":
            return
        c2d = dict(c.get("class2d") or {})                     # cfg class2d {preset, settings...}
        if c2d:
            c2 = self.step(nm("class2d"), "Class2D", ex.id, inputs=dict(particles=ex.id), suggest=False,
                           preset=c2d.pop("preset", None), settings=c2d)
        else:
            c2 = self.step(nm("class2d"), "Class2D", ex.id, inputs=dict(particles=ex.id))
        if c2 is None or c2.status != "finished":
            return
        tab = self.class_table(c2)
        if arm != "default":
            self.res.setdefault("class2d_tables", {})[arm] = self.res.pop("class2d_table", None) or tab
        self.intervene(nm("select"), "decision", "Select's default mode is 'wait': the user chooses the 2D classes "
                       "(automatic class selection is not relied on)", "branches: Select mode auto, and Live's default "
                       "rule (resolution <= 10 A, share >= 0.5 %)")
        chosen = {}
        for mode in self.select_modes:
            key_b = nm(mode)
            try:
                sel = self.select(mode, c2, stage=nm("select_" + mode))
            except Exception as e:                             # noqa: BLE001
                self.intervene(nm(f"select_{mode}"), "failure", f"Select ({mode}) failed: {type(e).__name__}: {e}",
                               traceback.format_exc())
                continue
            if sel is None:
                continue
            key = tuple(sorted(sel.params.get("classes") or []))
            if key in chosen:
                self.res["branches"][key_b] = dict(arm=arm, same_as=chosen[key], select=sel.id, classes=list(key))
                self.res["notes"].append(f"{arm}: Select {mode} kept the same classes as {chosen[key]}: not repeated")
                continue
            chosen[key] = key_b
            self.branch(key_b, sel, arm=arm)

    def diameter_from_model(self) -> float:
        """The deposited model's longest dimension (A, all atoms, along its principal axes), rounded to 10 A."""
        import numpy as np
        m = self.read_model()
        x = m.xyz - m.xyz.mean(0)
        _, _, vt = np.linalg.svd(x[:: max(1, len(x) // 20000)], full_matrices=False)
        ext = (x @ vt.T).max(0) - (x @ vt.T).min(0)
        return float(max(50.0, round(float(ext.max()) / 10) * 10))

    def read_model(self):
        import numpy as np
        from celeris import modelval
        c = self.cfg
        mdir = c.get("model_dir") or os.path.join(self.root, "models")
        m = self.cel.read_model(c["model"], out_dir=mdir) if not os.path.exists(str(c["model"])) else \
            modelval.read_model(c["model"])
        return modelval.subset(m, ~np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD")))

    def class_table(self, c2):
        from celeris.project import class_table
        s = self.store.summary_of(self.store.job(c2.id))
        tab = s.get("table") or class_table(s)
        self.res["class2d_table"] = [dict(cls=int(r["cls"]), particles=int(r.get("particles") or 0),
                                          res_a=r.get("res_a")) for r in tab]
        return tab

    def select(self, mode, c2, stage=""):
        st = stage or "select_" + mode
        if mode == "auto":
            return self.step(st, "Select", c2.id, inputs=dict(source=c2.id), user=dict(mode="auto"))
        tab = self.class_table(c2)
        tot = sum(float(r.get("particles") or 0) for r in tab) or 1.0
        from celeris.autoselect import detector_classes          # (as the Live rule: classes at one detector
        det = detector_classes(self.store, c2.id)                 # position left out)
        keep = [int(r["cls"]) for r in tab if r.get("res_a") is not None
                and float(r["res_a"]) <= LIVE_RULE["max_res_a"]
                and float(r.get("particles") or 0) / tot >= LIVE_RULE["min_share"] and int(r["cls"]) not in det]
        if not keep:
            self.intervene(st, "failure", "Live's default select rule keeps no class", json.dumps(tab, default=str))
            return None
        t0 = time.time()
        sel = c2.select(keep, note="e2e bench: Live's default select rule")
        self.res["stages"].append(self.job_record(sel, st, t0, None, dict(classes=keep, rule=LIVE_RULE)))
        self.save()
        return sel

    def branch(self, mode, sel, arm="default"):
        c = self.cfg
        b = self.res["branches"].setdefault(mode, dict(arm=arm, select=sel.id, classes=sel.params.get("classes"),
                                                       jobs={}))
        self.intervene(f"initialmodel_{mode}", "input", "symmetry: the user's choice (never detected)",
                       f"given: {c['sym']}")
        im = self.step(f"initialmodel_{mode}", "InitialModel", sel.id, inputs=dict(class2d=sel.id),
                       user=dict(sym=c["sym"]))
        if im is None or im.status != "finished":
            return
        b["jobs"]["initialmodel"] = im.id
        if c.get("extract_full") and getattr(self, "pick_job", None):
            # cfg extract_full: the selected particles cut again from the micrographs (re-centred on the ab initio
            # poses) at the box / pixel of the final refinements, then refined from the ab initio poses
            ef = dict(c["extract_full"])
            ex2 = self.step(f"reextract_{mode}", "Extract", im.id, inputs=dict(picks=self.pick_job), suggest=False,
                            preset=ef.pop("preset", None), settings=dict(ef, select=sel.id, recenter=im.id))
            if ex2 is None or ex2.status != "finished":
                return
            b["jobs"]["reextract"] = ex2.id
            rf = self.step(f"refine3d_{mode}", "Refine3D", ex2.id, inputs=dict(particles=ex2.id, poses=im.id),
                           suggest=False, user=dict(sym=c["sym"]))
        else:
            rf = self.step(f"refine3d_{mode}", "Refine3D", im.id, inputs=dict(particles=im.id), user=dict(sym=c["sym"]))
        if rf is None or rf.status != "finished":
            return
        b["jobs"]["refine3d"] = rf.id
        self.post(mode, b, rf)

    def post(self, mode, b, rf):
        """The config's post steps (CtfRefine, Refine3D, Polish, ...) after refinement rf, each only if suggested."""
        c = self.cfg
        last = rf
        ref = rf                                               # the latest refinement (poses of the next Refine3D)
        for k, t in enumerate(c.get("post", ["CtfRefine", "Refine3D"])):
            sug = [s["type"] for s in self.suggestions(last.id)]
            if c.get("post_fixed") and t in ("CtfRefine", "Refine3D"):
                # cfg post_fixed: every arm gets the same post steps whatever the Next button offers (recorded)
                if t not in sug:
                    self.res["notes"].append(f"{mode}: {t} not suggested after {last.name} ({sug}): run anyway "
                                             "(post_fixed)")
                ins = dict(refine=ref.id) if t == "CtfRefine" else dict(particles=last.id, poses=ref.id)
                nxt = self.step(f"{t.lower()}_{mode}_{k + 2}", t, None, inputs=ins, suggest=False,
                                user=dict(sym=c["sym"]) if t == "Refine3D" else None)
                if nxt is None or nxt.status != "finished":
                    break
                b["jobs"][f"{t.lower()}_{k + 2}"] = nxt.id
                last = nxt
                if t == "Refine3D":
                    ref = nxt
                continue
            if t not in sug:
                self.res["notes"].append(f"{mode}: {t} not suggested after {last.name} ({sug}): the chain ends there")
                break
            nxt = self.step(f"{t.lower()}_{mode}_{k + 2}", t, last.id, inputs={},
                            user=dict(sym=c["sym"]) if t == "Refine3D" else None)
            if nxt is None or nxt.status != "finished":
                break
            b["jobs"][f"{t.lower()}_{k + 2}"] = nxt.id
            last = nxt
        b["final"] = last.id if last.type in ("Refine3D",) else rf.id
        b["next_after_final"] = [dict(type=s["type"], why=s["why"][:160]) for s in self.suggestions(b["final"])][:6]
        self.save()

    # ------------------------------------------------------------------ arm: the authors' particle coordinates
    def deposited_picks(self, mc, blob):
        """A Pick job holding the deposition's coordinates on this project's micrographs (made here, not run: the
        harness writes its picks table as ReviewPicks / ManualPick do). Conventions differ between depositions
        (coordinate pixel size / binning, a y flip - RELION's micrographs of TIFF movies are our y-mirror -, file
        names), so every candidate (scale x flip) is scored by the share of deposited coordinates within a quarter
        diameter of a candidate of our own blob picker (all candidates, kept or not) on the same micrograph, and the
        best is taken when it is clearly best (the choice and every score are recorded)."""
        import numpy as np
        from celeris.empiar import deposited_key
        from celeris.jobs import new_job
        c, dp = self.cfg, dict(self.cfg["deposited_picks"])
        path = dp["path"] if os.path.isabs(dp["path"]) else os.path.join(c.get("_base", ""), dp["path"])
        coords, info = read_coordinates(path)
        self.res["deposited_picks"] = dict(path=path, **info)
        mics = self.store.micrographs(mc.id)
        key2mid = {deposited_key(st): int(m) for st, m in zip(mics["stem"], mics["movie_id"])}
        shape = {int(m): (int(ny), int(nx)) for m, ny, nx in zip(mics["movie_id"], mics["ny"], mics["nx"])}
        apix = {int(m): float(a) for m, a in zip(mics["movie_id"], mics["apix"])}
        per = {}
        for k, v in coords.items():
            mid = key2mid.get(deposited_key(k))
            if mid is not None:
                per.setdefault(mid, []).append(v)
        per = {m: np.concatenate(v) for m, v in per.items()}
        n_dep = sum(len(v) for v in coords.values())
        self.res["deposited_picks"].update(micrographs_matched=len(per), of_micrographs=len(mics),
                                           coordinates_matched=int(sum(len(v) for v in per.values())),
                                           coordinates_in_file=int(n_dep))
        if not per:
            self.intervene("deposited_pick", "failure", "no deposited micrograph name matches a movie of this project",
                           f"file names e.g. {list(coords)[:3]}, movie stems e.g. {list(mics['stem'][:3])}")
            return None
        d = float(c["diameter_a"])
        frac = info.get("fractions", False)
        given = float(dp.get("apix") or info.get("apix") or 0)
        ours = float(np.median(list(apix.values())))
        scales = [1.0] if frac else sorted({round(x, 4) for x in ([given] if given else []) +
                                            [ours, ours * 2, ours / 2, ours * 4]})
        flips = [bool(dp["flip_y"])] if dp.get("flip_y") in (True, False) else [False, True]

        def place(mid, xy, sc, flip):
            ny, nx = shape[mid]
            a = apix[mid]
            q = xy * np.array([nx * a, ny * a]) if frac else xy * sc  # A from the micrograph's corner
            if flip:
                q = np.stack([q[:, 0], ny * a - q[:, 1]], 1)
            return q

        cand = {}
        if blob is not None:
            z = self.store.table(self.store.job(blob.id), "picks").read(["x_a", "y_a"])
            mv = np.asarray(z["movie"])
            for mid in per:
                cand[mid] = np.stack([z["x_a"], z["y_a"]], 1)[mv == mid]
        scores = []
        for sc in scales:
            for fl in flips:
                hit = tot = 0
                for mid, xy in per.items():
                    q = place(mid, xy, sc, fl)
                    ny, nx = shape[mid]
                    inside = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] <= nx * apix[mid]) & (q[:, 1] <= ny * apix[mid])
                    tot += len(q)
                    cd = cand.get(mid)
                    if cd is None or not len(cd) or not inside.any():
                        continue
                    dd = np.sqrt(((q[inside, None, :] - cd[None, :, :]) ** 2).sum(-1)).min(1)
                    hit += int((dd < d / 4).sum())
                scores.append(dict(scale_a_per_unit=sc, flip_y=fl, match=round(hit / max(tot, 1), 4)))
        scores.sort(key=lambda x: -x["match"])
        best = scores[0]
        clear = len(scores) == 1 or best["match"] >= 1.5 * max(scores[1]["match"], 1e-3)
        self.res["deposited_picks"].update(conventions=scores, chosen=best, clear=clear)
        log(f"[deposited] {self.res['deposited_picks']['coordinates_matched']} coordinates on {len(per)} micrographs; "
            f"conventions {scores[:4]}")
        if not clear:
            self.res["notes"].append(f"deposited picks: the coordinate convention is not clear from our picks "
                                     f"({scores[:3]}); the best is used")
        sc, fl = best["scale_a_per_unit"], best["flip_y"]
        t0 = time.time()
        j = new_job(self.store, "Pick", dict(micrographs=mc.id),
                    dict(diameter_a=d), "deposited")
        self.store.update_params(j, deposited_picks=path, deposited_convention=best)
        n = 0
        for mid in shape:
            xy = place(mid, per[mid], sc, fl) if mid in per else np.zeros((0, 2), np.float32)
            ny, nx = shape[mid]
            ok = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] <= nx * apix[mid]) & (xy[:, 1] <= ny * apix[mid])
            xy = xy[ok].astype(np.float32)
            k = len(xy)
            cols = dict(xy_a=xy, score=np.ones(k), local_std=np.ones(k), local_mean=np.zeros(k), inside=np.ones(k),
                        region=np.ones(k), manual=np.ones(k))
            self.store.add_picks(j, mid, cols, np.ones(k, bool), 0.0)
            n += k
        self.store.set_status(j, "finished", dict(micrographs=len(shape), picks=n, diameter_a=d,
                                                  source=os.path.basename(path)))
        rec = self.job_record(_Ref(j.id), "deposited_pick", t0, None, dict(path=path, convention=best))
        self.res["stages"].append(rec)
        self.save()
        return self.prj.job(j.id)

    # ------------------------------------------------------------------ arm: 2D template matching
    def tm_arm(self, mc, cu=None):
        """TemplateMatch with a template from ANOTHER entry or a homolog (cfg template: emdb / file, res_a, omit
        sphere), its picks extracted, a reconstruction at its poses (no refinement: the template-bias check -
        does the region left out of the template come back?), then Refine3D from its poses and the post steps."""
        c, t = self.cfg, dict(self.cfg["template"])
        f = t.get("file") or ""
        if f and not os.path.isabs(f):
            f = os.path.join(c.get("_base", ""), f)
        if not f:
            f = fetch_template(c, t, self.root)
        if c.get("map") and str(t.get("emdb", "")).upper().replace("EMD-", "") == \
                str(c["map"]).upper().replace("EMD-", ""):
            self.res["notes"].append("tm: the template is the entry's own deposited map - template bias is not "
                                     "tested; give another entry or a homolog")
        flip = template_flip(c, t)
        if flip:
            import numpy as np
            from celeris.maputil import read_mrc, write_mrc
            from celeris.voltools import flip_hand
            v, a = read_mrc(f)
            f2 = os.path.join(self.root, "template_flipped_hand.mrc")
            fv = flip_hand(v)
            write_mrc(f2, np.asarray(fv.cpu() if hasattr(fv, "cpu") else fv, np.float32), a)
            f = f2
        omit = t.get("omit_sphere")
        if omit and flip:                                      # given in the deposited map's frame: z mirrored
            omit = [omit[0], omit[1], -omit[2], omit[3]]
        omit = omit or self.auto_omit(f, t)
        self.res["template"] = dict(t, file=f, omit_sphere=omit, flip_hand=bool(flip))
        # template diameter_a: TemplateMatch's own (the longest dimension; 0 = from the template), else the Pick one
        user = dict(template_file=f, sym=c["sym"], diameter_a=float(t.get("diameter_a", c["diameter_a"])),
                    omit_sphere=list(omit))
        if t.get("res_a"):
            user["res_a"] = float(t["res_a"])
        for k in ("mode", "angle_step", "psi_step"):
            if t.get(k):
                user[k] = t[k]
        b = self.res["branches"].setdefault("tm", dict(arm="tm", jobs={}))
        mics = cu if cu is not None else mc                    # cfg curate: the micrographs it kept
        tm = self.step("tm_pick", "TemplateMatch", mics.id, inputs=dict(micrographs=mics.id), user=user)
        if tm is None or tm.status != "finished":
            return
        b["jobs"]["templatematch"] = tm.id
        if c.get("extract_full"):                              # the same box / pixel as the other arm's final cut
            ef = dict(c["extract_full"])
            ex = self.step("tm_extract", "Extract", tm.id, inputs=dict(picks=tm.id), suggest=False,
                           preset=ef.pop("preset", None), settings=ef)
        else:
            ex = self.step("tm_extract", "Extract", tm.id, inputs=dict(picks=tm.id))
        if ex is None or ex.status != "finished":
            return
        b["jobs"]["extract"] = ex.id
        rc = self.step("tm_reconstruct", "Reconstruct", ex.id, inputs=dict(particles=ex.id, poses=tm.id),
                       user=dict(sym=c["sym"]))
        if rc is not None and rc.status == "finished":
            b["jobs"]["reconstruct"] = rc.id
            b["omit_check"] = self.omit_check(rc.id, tm.id, omit)
        rf = self.step("tm_refine3d", "Refine3D", ex.id, inputs=dict(particles=ex.id, poses=tm.id),
                       user=dict(sym=c["sym"]))
        if rf is None or rf.status != "finished":
            b["final"] = b["jobs"].get("reconstruct")
            return
        b["jobs"]["refine3d"] = rf.id
        self.post("tm", b, rf)

    def auto_omit(self, f, t):
        """An omit sphere (x, y, z, r; A from the map centre, x = column) in the template's density: radius
        t.omit_radius_a (20 A), centred on the strongest low-passed voxel about half the particle radius from the
        centre (a region inside the particle, away from the box centre)."""
        import numpy as np
        from celeris import maputil
        v, a = maputil.read_mrc(f)
        v = np.asarray(v, np.float32)
        n = v.shape[0]
        r_out = float(t.get("omit_radius_a") or 20.0)
        k = np.fft.fftfreq(n) / a
        kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
        lp = np.real(np.fft.ifftn(np.fft.fftn(v) * np.exp(-(kk * 15.0) ** 2)))     # ~15 A
        g = (np.indices(v.shape) - n // 2) * a                                  # z, y, x in A
        dist = np.sqrt((g ** 2).sum(0))
        target = 0.25 * float(self.cfg["diameter_a"])
        shell = np.abs(dist - target) < max(5.0, 0.1 * target)
        i = np.argmax(np.where(shell, lp, -np.inf))
        z, y, x = (g.reshape(3, -1)[:, i]).tolist()
        return [round(x, 1), round(y, 1), round(z, 1), r_out]

    def omit_check(self, map_job, tm_job, omit):
        """scripts/omit_eval.py's statistics for the reconstruction at the TemplateMatch poses, with a reference made
        without the template (the default arm's final refinement) ALIGNED onto it first (voltools.align_maps, both
        hands: an ab initio map sits in its own frame - unaligned, omit_eval's numbers mean nothing; the first run
        here read recovery 1.09 with the maps correlating 0.21 outside the sphere). recovery = the density inside the
        omitted sphere relative to the rest, against the reference: ~1 = it came back from the data, ~0 = template
        bias; the template's own value is the control (~0). Computed in a child process (omit_stats; inline: here)."""
        ref = next((v.get("final") for k, v in self.res["branches"].items()
                    if v.get("arm") == "default" and v.get("final")), None)
        if ref is None:
            self.res["notes"].append("tm: no map made without the template to check the omitted region against")
            return None
        res_a = float(self.cfg.get("template", {}).get("check_res_a") or 6.0)
        args = dict(root=self.root, map_job=int(map_job), ref_job=int(ref), tm_job=int(tm_job), omit=list(omit),
                    sym=self.cfg["sym"], res_a=res_a)
        try:
            out = omit_stats(**args) if self.inline else _omit_stats_child(args, self.root)
        except Exception as e:                                 # noqa: BLE001
            self.res["notes"].append(f"tm: omit check failed: {type(e).__name__}: {e}: {traceback.format_exc()[-800:]}")
            return None
        log(f"[tm] omit check: {out}")
        if out["map_corr_outside"] < 0.5:
            self.res["notes"].append("tm: omit check not readable: the reference does not align with the map "
                                     f"(correlation outside the sphere {out['map_corr_outside']})")
        elif out["map_recovery"] < 0.5:
            self.intervene("tm_reconstruct", "failure", "template bias: the region left out of the template came "
                           f"back at {out['map_recovery']} of the rest's density", json.dumps(out))
        return out

    def finish(self):
        self.res["disk_before_purge"] = disk(self.root)
        tot = [s for s in self.res["stages"] if s.get("seconds")]
        self.res["totals"] = dict(job_seconds=round(sum(s["seconds"] for s in tot), 1),
                                  gpu_hours=round(sum(s.get("gpu_hours") or 0 for s in tot), 3),
                                  wall_s=round(time.time() - self.t0, 1), jobs=len(self.res["stages"]),
                                  failures=sum(i["kind"] == "failure" for i in self.res["interventions"]),
                                  waits=sum(i["kind"] == "wait" for i in self.res["interventions"]))
        self.save()
        return self.res


def template_flip(cfg: dict, t: dict) -> bool:
    """Whether the template's hand is mirrored before the search: only when the config says so (template flip_hand
    true). "auto" keeps it. A map reconstructed at TemplateMatch poses has the template's hand whatever the
    micrographs' orientation - a projection does not fix the hand, so a mirrored template matches the same particles
    at mirrored poses (a mirrored template is no control) - and flipping it for TIFF movies made the template-route maps
    mirrored against the deposited model (the same TIFF movies gave the model's hand with the template as made, the
    mirror hand with it flipped)."""
    return t.get("flip_hand", "auto") is True or str(t.get("flip_hand")).lower() == "true"


def omit_stats(root, map_job, ref_job, tm_job, omit, sym, res_a):
    """Bench.omit_check's numbers (its docstring), computed in the process that calls it (GPU work)."""
    import torch
    from celeris import voltools
    from celeris.jobs import _reference_map, map_to_box
    from celeris.masking import auto_mask
    from celeris.project import Project
    from celeris.tm2d import lowpass3d, omit_weight_sym
    store = Project(root)
    jm, jr, jt = (store.job(int(x)) for x in (map_job, ref_job, tm_job))
    rec, apix, _ = _reference_map(jm)
    b = rec.shape[0]
    rv, ra, _ = _reference_map(jr)
    al = voltools.align_maps(rv, rec, apix, check_hand=True, apix_mov=ra, res_a=max(res_a, 8.0), log=lambda *x: None)
    refm = al["aligned"].float().cpu()
    tpl = torch.as_tensor(map_to_box(*_reference_map(jt)[:2], b, apix)).float()
    rec = torch.as_tensor(rec).float()
    lp = [lowpass3d(v, apix, res_a) for v in (rec, refm, tpl)]
    msk = auto_mask(lp[1], apix, res_a=max(res_a, 4.0))
    x, y, z, r = omit
    w_out = omit_weight_sym(b, apix, (x, y, z, r), sym, msk.device)
    w_in = (1 - omit_weight_sym(b, apix, (x, y, z, max(r - 2.5, 1.0)), sym, msk.device)) * msk
    w_rest = w_out * msk
    full = lp[1].to(msk.device)

    def scale(m, wt):
        m = m.to(wt.device)
        return float((m * full * wt).sum() / (full * full * wt).sum().clamp_min(1e-20))

    def corr(m, wt):
        a_, c_ = m.to(wt.device)[wt > 0.5], full[wt > 0.5]
        a_, c_ = a_ - a_.mean(), c_ - c_.mean()
        return float((a_ * c_).sum() / torch.sqrt((a_ * a_).sum() * (c_ * c_).sum()).clamp_min(1e-20))
    out = dict(map=jm.name, reference=jr.name, template=jt.name, omit=list(omit), sym=sym,
               res_a=res_a, reference_aligned=dict(score=al.get("score"), flipped=al.get("flipped"),
                                                  fsc_05_a=al.get("fsc_0.5_a")),
               voxels_inside=int((w_in > 0.5).sum()))
    for name, m in (("map", lp[0]), ("template", lp[2])):
        out[f"{name}_recovery"] = round(scale(m, w_in) / max(scale(m, w_rest), 1e-20), 3)
        out[f"{name}_corr_inside"] = round(corr(m, w_in), 3)
        out[f"{name}_corr_outside"] = round(corr(m, w_rest), 3)
    return out


OMIT_TIMEOUT_S = 3600


def _omit_stats_child(args: dict, root: str) -> dict:
    """omit_stats in a process of its own, so this (the chain's) process never opens the GPU: its CUDA memory would
    be another program's to the ledger, and the scoring child would wait for it for ever."""
    out = os.path.join(root, "omit_check.json")
    env = dict(os.environ)
    if env.get("CELERIS_QUEUE_GPUS"):
        env["CUDA_VISIBLE_DEVICES"] = env["CELERIS_QUEUE_GPUS"]
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "omit-check", json.dumps(args), "--out", out],
                       capture_output=True, text=True, env=env, timeout=OMIT_TIMEOUT_S)
    if r.returncode:
        raise RuntimeError(f"omit-check exit {r.returncode}: {r.stderr[-1500:]}")
    with open(out) as f:
        return json.load(f)


def cmd_omit_check(a):
    with open(a.out, "w") as f:
        json.dump(omit_stats(**json.loads(a.args)), f, indent=1, default=float)


def release_gpu():
    """This process's cached GPU memory back to the driver (the omit check ran on the GPU here): a child that asks
    the ledger for the GPU must not find its parent's cache there as another program's memory (>= foreign_min_gb) -
    the scoring child would wait for its own parent for ever."""
    import gc
    gc.collect()
    t = sys.modules.get("torch")
    if t is not None and t.cuda.is_available() and t.cuda.is_initialized():
        t.cuda.synchronize()
        t.cuda.empty_cache()


SCORE_TIMEOUT_S = 3 * 3600


def run_score(cfg_path, root, jobs, out):
    """`score` in a process of its own (it holds a GPU in the ledger until it ends); None when it fails or takes more
    than SCORE_TIMEOUT_S."""
    release_gpu()
    t = sys.modules.get("torch")
    if t is not None and t.cuda.is_available() and t.cuda.is_initialized():
        log("[score] WARNING: this process has opened the GPU; the scoring child may wait for it in the ledger")
    cmd = [sys.executable, os.path.abspath(__file__), "score", cfg_path, "--root", root, "--out", out, "--jobs",
           *[str(j) for j in jobs]]
    env = dict(os.environ)
    if env.get("CELERIS_QUEUE_GPUS"):                      # any of the queue's GPUs that is free (the ledger's choice)
        env["CUDA_VISIBLE_DEVICES"] = env["CELERIS_QUEUE_GPUS"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=SCORE_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        log(f"[score] no result after {SCORE_TIMEOUT_S} s (stopped):\n{str(e.stdout or '')[-2000:]}")
        return None
    if r.returncode:
        log(f"[score] failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
        return None
    with open(out) as f:
        return json.load(f)


ARMS = ("default", "deposited", "tm")


def arms_for(cfg: dict, asked: str) -> tuple:
    """--arms: "all" = every arm the entry has data for (deposited_picks, template), else a comma list."""
    if asked == "all":
        return tuple(a for a in ARMS if a == "default" or (a == "deposited" and cfg.get("deposited_picks"))
                     or (a == "tm" and cfg.get("template")))
    out = tuple(x for x in asked.split(",") if x)
    bad = set(out) - set(ARMS)
    if bad:
        raise SystemExit(f"--arms: unknown {sorted(bad)} (default, deposited, tm, all)")
    return out


def run_dataset(cfg: dict, root: str, out: str, select="auto,rule", arms="default", inline=False, purge_data=False):
    """One data set: the chain of every arm, scoring of every branch's maps, purge. Returns the result dict."""
    root = os.path.abspath(root)
    os.makedirs(root, exist_ok=True)
    cfg_path = os.path.join(root, "e2e_config.json")           # the normalised entry (score reads it)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=1)
    b = Bench(cfg, root, out, inline=inline)
    try:
        from contextlib import nullcontext
        reports = nullcontext()
        if inline and os.environ.get("CELERIS_BACKGROUND_REPORTS") == "1":
            from celeris.plotstyle import background_reports
            reports = background_reports()
        with reports:
            b.run(tuple(select.split(",")), arms_for(cfg, arms))
    except Exception as e:                                     # noqa: BLE001 - whatever stopped the chain is a result
        b.intervene("harness", "failure", f"{type(e).__name__}: {e}", traceback.format_exc())
        b.finish()
    finals = sorted({int(v["final"]) for v in b.res["branches"].values() if v.get("final")}
                    | {int(v["jobs"][k]) for v in b.res["branches"].values() for k in ("refine3d", "reconstruct")
                       if (v.get("jobs") or {}).get(k)})
    if finals and (cfg.get("model") or cfg.get("map")):
        if inline:
            try:
                sc = score(cfg, root, finals, [], out + ".scores.json", hold=False)
            except Exception as e:                             # noqa: BLE001
                b.res["notes"].append(f"scoring failed: {type(e).__name__}: {e}: {traceback.format_exc()[-1500:]}")
                sc = None
        else:
            sc = run_score(cfg_path, root, finals, out + ".scores.json")
        b.res["scores"] = sc
        if sc is None:
            b.intervene("score", "failure", "scoring of the final maps failed or timed out (log above)")
        for s in (sc or {}).get("rows", []):
            if s.get("hand_mirrored"):
                b.intervene("score", "hand", f"the map of job {s['job']} is mirrored: the user must flip its hand "
                            "before building a model", f"score in the mirrored map {s.get('dock_log')}")
                break
    if purge_data:
        b.res["disk_purged_gb"] = round(purge(root) / 1e9, 3)
        b.res["disk_after_purge"] = disk(root)
    b.finish()
    log(json.dumps(b.res["totals"]))
    return b.res


def _env_inline(a):
    if a.gpus:
        os.environ["CELERIS_QUEUE_GPUS"] = a.gpus
    if a.inline:                                               # one LSF job: no ledger, jobs on this process's GPUs
        os.environ.setdefault("CELERIS_GPU_LOCKS", "off")


def cmd_run(a):
    _env_inline(a)
    run_dataset(load_config(a.config), a.root, a.out, a.select, a.arms, a.inline, a.purge)


def cmd_panel(a):
    """Every entry of panel.json in turn (one LSF job): project <out-dir>/<name>, results <out-dir>/<name>.json;
    an entry with a result file whose totals are written is skipped (a resubmitted job goes on where it ended)."""
    _env_inline(a)
    ents = panel_entries(a.panel)
    if a.only:
        keep = set(a.only.split(","))
        ents = [e for e in ents if e["name"] in keep]
    os.makedirs(a.out_dir, exist_ok=True)
    summary = []
    for e in ents:
        out = os.path.join(a.out_dir, f"{e['name']}.json")
        if os.path.exists(out) and not a.redo:
            try:
                with open(out) as f:
                    done = json.load(f)
                if done.get("totals") and done.get("finished_all"):
                    log(f"[panel] {e['name']}: done before, skipped")
                    summary.append(dict(name=e["name"], skipped=True))
                    continue
            except (OSError, ValueError):
                pass
        log(f"[panel] {e['name']}: start")
        try:
            r = run_dataset(e, os.path.join(a.out_dir, e["name"]), out, a.select, a.arms, a.inline, a.purge)
            r["finished_all"] = True
            with open(out, "w") as f:
                json.dump(r, f, indent=1, default=str)
            summary.append(dict(name=e["name"], totals=r.get("totals"),
                                interventions=len(r.get("interventions") or [])))
        except Exception as ex:                                # noqa: BLE001 - the next entry still runs
            log(f"[panel] {e['name']}: harness error {type(ex).__name__}: {ex}\n{traceback.format_exc()}")
            summary.append(dict(name=e["name"], error=f"{type(ex).__name__}: {ex}"))
        with open(os.path.join(a.out_dir, "panel_summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)


def cmd_prepare(a):
    """Before an LSF job on nodes without internet: download every model / map / template the entries name into
    their model_dir (or --model-dir), and check movies, gain and deposited picks exist."""
    import celeris as cel
    ents = panel_entries(a.config) if a.panel else [load_config(a.config)]
    for e in ents:
        if a.model_dir:
            e["model_dir"] = a.model_dir
        d = e.get("model_dir") or "models"
        os.makedirs(d, exist_ok=True)
        msgs = []
        n = len(glob.glob(e["movies"]))
        msgs.append(f"{n} movies")
        if e.get("gain") and not os.path.exists(e["gain"]):
            msgs.append(f"GAIN MISSING {e['gain']}")
        dp = e.get("deposited_picks")
        if dp:
            pth = dp["path"] if os.path.isabs(dp["path"]) else os.path.join(e.get("_base", ""), dp["path"])
            msgs.append("picks ok" if os.path.exists(pth) else f"PICKS MISSING {pth}")
        if e.get("model") and not os.path.exists(str(e["model"])):
            cel.read_model(e["model"], out_dir=d)
            msgs.append(f"model {e['model']}")
        if e.get("map") and not os.path.exists(str(e["map"])):
            fetch_template(dict(e, model_dir=d), dict(emdb=e["map"]))
            msgs.append(f"map {e['map']}")
        t = e.get("template") or {}
        if t.get("emdb"):
            fetch_template(dict(e, model_dir=d), t)
            msgs.append(f"template EMD-{t['emdb']}")
        log(f"[prepare] {e['name']}: " + ", ".join(msgs))


def purge(root: str) -> int:
    """The heavy files of a scored project: data/ (micrographs, particle stacks, previews) - jobs/ results stay."""
    n = du(os.path.join(root, "data"))
    shutil.rmtree(os.path.join(root, "data"), ignore_errors=True)
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    return n


# ------------------------------------------------------------------------------------------------ scoring
def cmd_score(a):
    score(load_config(a.config), a.root, a.jobs or [], a.files or [], a.out, hold=True)


def deposited_map(cfg: dict, root: str):
    """(map, apix) of cfg map: a file, or an EMDB id (models dir/emd_<id>.mrc, fetched when missing)."""
    from celeris.maputil import read_mrc
    m = str(cfg["map"])
    f = m if os.path.exists(m) else fetch_template(cfg, dict(emdb=m), root)
    v, a = read_mrc(f)
    return v, float(a)


def score(cfg: dict, root: str, jobs, files, out: str, hold: bool = True) -> dict:
    """Map-model scores (cfg model: docked, both hands; map-model FSC in the model mask, bands, FSC 0.5) and / or
    map-map scores (cfg map: the deposited map aligned onto ours, both hands; FSC 0.5 / 0.143, masked by our mask)."""
    import numpy as np
    import celeris as cel
    from celeris import gpu, modelval, voltools
    from celeris.maputil import fsc_crossing
    from denmod_eval import dock
    if hold:
        from celeris.cli import _hold_gpus
        held = _hold_gpus(list(range(max(1, gpu.count()))), 1)
        if held:
            gpu.set_device(gpu.device(held[0]))
    prj = cel.open(root) if root else None
    model = None
    if cfg.get("model"):
        mdir = cfg.get("model_dir") or os.path.join(root or ".", "models")
        model = cel.read_model(cfg["model"], out_dir=mdir) if not os.path.exists(str(cfg["model"])) else \
            modelval.read_model(cfg["model"])
        model = modelval.subset(model, ~np.isin(model.resname.astype(str), ("HOH", "WAT", "DOD")))
    ref = deposited_map(cfg, root) if cfg.get("map") else None
    bands = [tuple(b) for b in cfg.get("bands", [[8, 5], [5, 4], [4, 3.5], [3.5, 3.0]])]
    rows = []

    # Finish each pair before reading the next three full-size volumes.
    def score_one(head: dict, h1: np.ndarray, h2: np.ndarray, apix: float, mk: np.ndarray | None) -> None:
        h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
        mk = np.asarray(mk, np.float32) if mk is not None and np.shape(mk) == h1.shape else None
        if model is not None:
            import torch
            from celeris.engine import gpu_free
            dev = gpu.default()
            # Upload both halves once if there is also room for alignment
            # and validation. Only these private GPU copies may be modified.
            resident = gpu.nvidia_arch(dev) is not None and gpu_free(dev) > 24 * h1.nbytes
            if resident:
                h1, h2 = (torch.as_tensor(h, device=dev).contiguous() for h in (h1, h2))
            else:
                h1, h2 = (torch.as_tensor(h) for h in (h1, h2))
            avg = (h1 + h2).mul_(0.5).to(dev)
        else:
            avg = h1 + h2
            avg *= 0.5
        n = h1.shape[0]
        box_a = n * apix
        row = dict(head, apix=round(float(apix), 4), box=n)
        if model is not None:
            notes = []
            md = dock(model, avg, apix, mk, log=lambda *x: notes.append(" ".join(str(y) for y in x)))
            r = modelval.validate(avg, md, apix, h1, h2, q=False, log=lambda *x: None, overwrite_halves=resident)
            cv = np.asarray(r["curves"]["map_model_masked"], float)
            row.update(cc_mask=r["summary"].get("cc_model_mask"),
                       mm_fsc05_a=round(box_a / max(float(fsc_crossing(cv, 0.5)), 1e-6), 3),
                       hand_mirrored="flipped True" in " ".join(notes), dock_log=notes[-1:] if notes else [])
            for lo, hi in bands:
                k0, k1 = int(np.ceil(box_a / lo)), int(box_a / hi) + 1
                row[f"mm_{lo:g}_{hi:g}"] = round(float(np.nanmean(cv[k0:k1])), 4) if k0 < len(cv) else None
        if ref is not None:
            al = voltools.align_maps(ref[0], avg, float(apix), check_hand=True, mask=mk, apix_mov=ref[1],
                                     log=lambda *x: None)
            row.update(map_fsc05_a=al.get("fsc_0.5_a"), map_fsc0143_a=al.get("fsc_0.143_a"),
                       map_fsc05_masked_a=al.get("fsc_masked_0.5_a"), map_score=al.get("score"),
                       map_hand_mirrored=bool(al["flipped"]))
            row.setdefault("hand_mirrored", bool(al["flipped"]))
        rows.append(row)
        log(json.dumps(row, default=str))

    for jid in jobs:
        j = prj.job(int(jid))
        h1, h2, apix = j.half_maps()
        try:
            mk, _ = j.mask()
        except Exception:                                      # noqa: BLE001
            mk = None
        score_one(dict(job=j.id, name=j.name, type=j.type, resolution_a=j.summary.get("resolution_a"),
                       resolution_interp_a=j.summary.get("resolution_interp_a")), h1, h2, apix, mk)
        del h1, h2, mk
    for spec in files:                                         # NAME=half1.mrc,half2.mrc[,mask.mrc]: other programs
        name, paths = spec.split("=", 1)
        paths = paths.split(",")
        h1, apix = cel.read_mrc(paths[0])
        h2, _ = cel.read_mrc(paths[1])
        mk = cel.read_mrc(paths[2])[0] if len(paths) > 2 else None
        score_one(dict(job=None, name=name, resolution_a=None, resolution_interp_a=None), h1, h2, apix, mk)
        del h1, h2, mk
    res = dict(model=cfg.get("model"), map=cfg.get("map"), bands=bands, rows=rows)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


# ------------------------------------------------------------------------------------------------ the Live path
def free_port(start: int) -> int:
    for p in range(start, start + 200):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise SystemExit("no free port")


def cmd_live(a):
    cfg = load_config(a.config)
    if a.gpus:
        os.environ["CELERIS_QUEUE_GPUS"] = a.gpus
    import celeris as cel
    from celeris import livesession as ls
    root = os.path.abspath(a.root)
    incoming = os.path.abspath(a.incoming) if a.incoming else os.path.join(root, "incoming")   # (the watched folder)
    os.makedirs(incoming, exist_ok=True)
    os.makedirs(root, exist_ok=True)
    res = dict(dataset=cfg["name"], config=cfg, env=environment(), mode="live", snapshots=[], events=[],
               interventions=[], notes=[], timeline={})
    t0 = time.time()
    if a.resume:                                           # (the same project and session after the harness ended:
        with open(a.out) as f:                             # its record goes on, the gap noted)
            res = json.load(f)
        t0 = float(res["replay"]["started"])
        res.setdefault("gaps", []).append(dict(resumed_s=round(time.time() - t0), env=environment(),
                                               last_snapshot_s=(res["snapshots"] or [{}])[-1].get("t_s")))

    def save():
        res["elapsed_s"] = round(time.time() - t0, 1)
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1, default=str)
        os.replace(a.out + ".tmp", a.out)

    def intervene(stage, kind, what, detail=""):
        res["interventions"].append(dict(stage=stage, kind=kind, what=what, detail=str(detail)[:2000],
                                         t_s=round(time.time() - t0)))
        log(f"[intervention] {stage} {kind}: {what}")
        save()

    # the collection: movies arrive at the microscope's pace (the gain first, beside them)
    movies = sorted(f for f in glob.glob(cfg["movies"]) if "gain" not in os.path.basename(f).lower())
    ext = os.path.splitext(movies[0])[1]
    # (--copy rename / link: each movie written under a temporary name and renamed when complete; --per-hour: the pace)
    estimate = cfg.get("gain") == "estimate"               # (the gain estimated from the movies: no file to copy)
    pace = ["--per-hour", str(a.per_hour)] if a.per_hour > 0 else ["--per-min", str(a.per_min)]
    rp = subprocess.Popen([sys.executable, os.path.join(HERE, "live_replay.py"), cfg["movies"], incoming, *pace,
                           "--first", str(0 if a.resume else a.first), "--mode", a.copy,
                           "--arrivals", os.path.join(root, "arrivals.tsv")] + (["--skip-existing"] if a.resume else [])
                          + (["--gain", cfg["gain"]] if cfg.get("gain") and not estimate else [])
                          + (["--with", cfg["with_files"]] if cfg.get("with_files") else []),
                          stdout=open(os.path.join(root, "replay.log"), "a" if a.resume else "w"),
                          stderr=subprocess.STDOUT, start_new_session=True)
    if a.resume:
        res["replay"]["pid"] = rp.pid
        prj = cel.open(root)
        return _live_watch(a, cfg, res, t0, root, prj, ls, rp, save, intervene)
    res["replay"] = dict(pid=rp.pid, movies=len(movies), per_min=a.per_min, per_hour=a.per_hour, copy=a.copy,
                         first=a.first, started=t0)
    while len(glob.glob(os.path.join(incoming, "*" + ext))) < a.first:
        time.sleep(2)
    prj = cel.open(root, create=True)
    gain = "estimate" if estimate else os.path.join(incoming, os.path.basename(cfg["gain"])) if cfg.get("gain") else ""
    # the jobs a user chooses for the movie stages on the Live page (each its job form, defaults + the facts)
    imp = prj.run("Import", movies=os.path.join(incoming, "*" + ext), wait=True, log=False)
    mc_user = dict(cfg["acquisition"], **({"gain": gain} if gain else {}))
    if cfg.get("stain"):                                   # (the user's statement: negative stain)
        mc_user["stain"] = True
    hx = cfg.get("helical") or {}
    mc = prj.queue("MotionCtf", movies=imp, log=False, **mc_user)
    pick_user = dict(diameter_a=cfg["diameter_a"])
    if hx:                                                 # (a filament: traced with the stated width)
        pick_user["filament_width_a"] = hx["width_a"]
    pk = prj.queue("Pick", micrographs=mc, log=False, **pick_user)
    ex = prj.queue("Extract", picks=pk, log=False)
    intervene("pick", "input", "particle diameter (the Pick job waits without it)", f"given {pick_user}")
    intervene("abinitio", "input", "symmetry (stage settings: the user's choice)", f"given {cfg['sym']}"
              + (f", helical rise {hx['rise_a']} A twist {hx['twist_deg']} deg" if hx else ""))
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        ls.set_stage(prj.store, k, job=j.id)
    for k in ("abinitio", "refine"):
        st = dict(sym=cfg["sym"])
        if hx and k == "refine":                           # the stated helical symmetry, refined from a cylinder
            st.update(helical_rise_a=hx["rise_a"], helical_twist_deg=hx["twist_deg"],
                      helical_start=hx.get("start", "cylinder"))
        ls.set_stage(prj.store, k, options=dict(settings=st))
    if a.select_rule != "resolution":                      # hand: a Select waits for the operator's choice by eye
        ls.set_stage(prj.store, "select", options=dict(rule=a.select_rule))
    if a.unattended or a.review == "unattended":           # the Live page's Unattended switch (livereview.py): the
        from celeris import livereview                     # first flagged result retried with the automatic rule once
        livereview.answer(prj.store, "unattended", on=True)
        intervene("review", "input", "the Unattended switch turned on (a setup choice, like the symmetry)")
    for k in ls.STAGES:                                    # the Live page's Start all
        ls.set_stage(prj.store, k, state="running")
    res["stage_jobs"] = dict(import_=imp.id, motion=mc.id, pick=pk.id, extract=ex.id)
    return _live_watch(a, cfg, res, t0, root, prj, ls, rp, save, intervene)


def class_montage(classes_path: str, table: list, out_png: str, title: str = ""):
    """The classes of a 2D round as one picture for the operator's choice by eye: class number, particles, resolution."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris.maputil import read_mrc
    v, _ = read_mrc(classes_path)
    rows = {int(r.get("cls") or 0): r for r in table or []}
    n = v.shape[0]
    cols = 10
    nr = (n + cols - 1) // cols
    fig, axs = plt.subplots(nr, cols, figsize=(cols * 1.6, nr * 1.8))
    for i, ax in enumerate(np.ravel(axs)):
        ax.axis("off")
        if i >= n:
            continue
        im = v[i]
        lo, hi = np.percentile(im, (1, 99.5))
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        r = rows.get(i + 1, {})
        ax.set_title(f"{i + 1}: {int(r.get('particles') or 0)} {float(r.get('res_a') or 0):.1f}A", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=90)
    plt.close(fig)


def hand_choices(prj, root: str, res: dict, intervene) -> bool:
    """Select rule hand without a dashboard user: every waiting Live Select gets ROOT/choices/pending_<job>_r<round>.png
    (+ .json: the round's class table) of its 2D job's newest round; the operator looks at it and writes
    ROOT/choices/choose_<job>.json {"classes": [...], "round": r}, applied here by scheduler.complete_select (refused
    when another round finished meanwhile: renamed .refused with the reason). Returns True when a choice was applied."""
    from celeris.scheduler import complete_select
    cdir = os.path.join(root, "choices")
    os.makedirs(cdir, exist_ok=True)
    st = prj.store
    applied = False
    for f in sorted(glob.glob(os.path.join(cdir, "choose_*.json"))):
        jid = int(os.path.basename(f)[7:-5])
        try:
            ch = json.load(open(f))
            j = complete_select(st, jid, [int(k) for k in ch["classes"]], note="chosen by eye (benchmark operator)",
                                round=ch.get("round"))
            intervene("select", "decision", f"classes chosen by eye for {j.name}: {ch['classes']} (round "
                      f"{ch.get('round')})", ch.get("why", ""))
            os.replace(f, f + ".done")
            applied = True
        except Exception as e:                             # noqa: BLE001 - another round meanwhile: look again
            with open(f + ".refused", "w") as g:
                g.write(f"{type(e).__name__}: {e}\n")
            os.replace(f, f + ".was")
    for r in st.jobs().itertuples():
        if r.type != "Select" or r.status != "waiting":
            continue
        j = st.job(int(r.id))
        src = j.params.get("source")
        if not src:
            continue
        c2 = st.job(int(src))
        sm = st.summary_of(c2) or {}
        rnd = int(sm.get("round") or 0)
        png = os.path.join(cdir, f"pending_{int(r.id)}_r{rnd}.png")
        if os.path.exists(png):
            continue
        cl = c2.find("classes.mrcs")
        if not cl:
            continue
        table = sm.get("table") or []
        try:
            class_montage(cl, table, png, f"{j.name} - {c2.name} round {rnd}: {sm.get('particles')} particles")
        except Exception as e:                             # noqa: BLE001
            res["notes"].append(f"montage {j.name}: {type(e).__name__}: {e}"[:300])
            continue
        with open(png[:-4] + ".json", "w") as g:
            json.dump(dict(select=int(r.id), class2d=c2.id, round=rnd, table=table, t_s=round(time.time()),
                           particles=sm.get("particles"), apix=sm.get("apix")), g, indent=1, default=str)
        log(f"[hand] {j.name} waits: {png}")
    return applied


def review_watch(prj, ls, a, res, t0, intervene) -> bool:
    """The session's review step as the harness sees it (livereview.py): the unattended retry with the automatic rule
    recorded when it happens (res review_auto_retry: the session's own action, no intervention); a hold that waits for
    the user recorded in res review_holds (what, which job, the check codes), and with --on-hold continue answered
    "continue" after --hold-wait-s (an intervention: someone had to answer). Returns True when it answered."""
    from celeris import livereview
    rv = livereview.of(ls.load(prj.store))
    h = rv.get("hold") or {}
    now = round(time.time() - t0)
    codes = sorted({str(r.get("code")) for r in h.get("reasons") or ()})
    if rv.get("auto_retried") and not res.get("review_auto_retry"):
        res["review_auto_retry"] = dict(t_s=now, job=h.get("job"), name=h.get("name"), origin=h.get("origin"),
                                        codes=codes, reasons=[str(r.get("text"))[:400] for r in h.get("reasons") or ()])
        log(f"[review] unattended retry with the automatic rule after {h.get('name')} ({codes})")
    if not h or h.get("kind") == "retry":
        return False
    key = str(h.get("key") or h.get("job"))
    holds = res.setdefault("review_holds", [])
    ent = next((x for x in holds if x["key"] == key and x.get("answered_s") is None), None)
    if ent is None:
        ent = dict(key=key, kind=h.get("kind"), job=h.get("job"), name=h.get("name"), codes=codes, t_s=now,
                   reasons=[str(r.get("text"))[:400] for r in h.get("reasons") or ()], answered_s=None)
        holds.append(ent)
        log(f"[review] hold: {h.get('name')} ({h.get('kind')}, {codes})")
        if a.on_hold == "wait":
            intervene("review", "review_hold", f"{h.get('name')} needs review ({', '.join(codes)}): the 3D stages "
                      "wait for the user", "; ".join(ent["reasons"]))
    if a.on_hold != "continue" or now - ent["t_s"] < a.hold_wait_s:
        return False
    livereview.answer(prj.store, "continue", note="benchmark harness: continued so that the result is scored")
    ent["answered_s"] = round(time.time() - t0)
    intervene("review", "review_continue", f"continued with {h.get('name')} as it is ({', '.join(codes)})",
              "; ".join(ent["reasons"]))
    return True


def B_nodes(d) -> list:
    return [k for k, b in (d.get("branches") or {}).items() if str(k).startswith("b") and isinstance(b, dict)]


def _nodes_busy(prj, ls, d) -> list:
    """The session's Live nodes with work to come: a round queued, waiting or running (a round that cannot be read
    counts as busy), or a running node with a next round due (eta_at ahead, or said due): [(node, what, status)]."""
    out, now = [], time.time()
    for bid in B_nodes(d):
        b = d["branches"][bid]
        for jid in b.get("jobs") or []:
            try:
                st = prj.store.job(int(jid)).status
            except LookupError:                            # (a round deleted meanwhile)
                continue
            except Exception as e:                         # noqa: BLE001 - unread: not taken as idle
                st = f"unread ({type(e).__name__})"
            if st in ("queued", "waiting", "running") or st.startswith("unread"):
                out.append((bid, str(jid), st))
        if b.get("state") == "running" and ((b.get("eta_at") and float(b["eta_at"]) > now)
                                             or str(b.get("why") or "").startswith("due:")):
            # ("due: waits its turn" - a round to come; "due, but <condition>" is skipped: not work to come)
            out.append((bid, "next round", str(b.get("why") or "due")[:80]))
    return out


def _live_watch(a, cfg, res, t0, root, prj, ls, rp, save, intervene):
    """cmd_live's second half: a private dashboard ticking the session and running the queue, the session's status
    recorded until it ends (also after --resume)."""
    # a private dashboard: it ticks the session and runs the queue, as on the microscope's workstation
    port = free_port(a.port)
    env = dict(os.environ)
    dash = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--host", "127.0.0.1", "--port", str(port),
                             "--project", root, "--workdir", os.path.join(root, ".e2e_web"),
                             "--accept-license"],         # (the operator's acknowledgement: no terminal here)
                            stdout=open(os.path.join(root, "dashboard.log"), "w"), stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    res["dashboard"] = dict(pid=dash.pid, port=port)
    save()
    # when each movie's micrograph / picks / particles were FIRST made (a micrograph made again - a new gain estimate,
    # a re-extraction - gets a new catalog time): the movie stages' catalog rows polled every 5 s -> ROOT/first_made.json
    fm_file = os.path.join(root, "first_made.json")
    first_made, stop_poll = (json.load(open(fm_file)) if os.path.exists(fm_file) else {}), threading.Event()

    def poll_made():
        import sqlite3
        tables = dict(motion="micrographs", pick="picks", extract="chunks")
        while not stop_poll.wait(5.0):
            try:
                d = ls.load(prj.store)
                c = sqlite3.connect(f"file:{os.path.join(root, 'project.db')}?mode=ro", uri=True, timeout=30)
                try:
                    for k, tab in tables.items():
                        jid = d["stages"][k].get("job")
                        if not jid:
                            continue
                        jid = prj.store.job(jid).id
                        seen = first_made.setdefault(k, {})
                        for mid, t in c.execute(f"SELECT movie_id, created FROM {tab} WHERE job_id=?", (jid,)):
                            if str(mid) not in seen and t is not None:
                                seen[str(mid)] = round(float(t), 2)
                finally:
                    c.close()
                with open(os.path.join(root, "first_made.json.tmp"), "w") as f:
                    json.dump(first_made, f)
                os.replace(os.path.join(root, "first_made.json.tmp"), os.path.join(root, "first_made.json"))
            except Exception as e:                         # noqa: BLE001 - a locked catalog: next time
                if len(res["notes"]) < 50:
                    res["notes"].append(f"first_made poll: {type(e).__name__}: {e}"[:200])
    threading.Thread(target=poll_made, daemon=True).start()
    last_change, last_sig, replay_end = time.time(), None, None
    line_end, nodes_busy, line_why, line_ended = None, None, "", False                      # (the line's end; when a Live node last had a round going)
    try:
        while True:
            time.sleep(a.every)
            try:
                if hand_choices(prj, root, res, intervene):
                    last_change = time.time()
            except Exception as e:                         # noqa: BLE001
                res["notes"].append(f"hand choices: {type(e).__name__}: {e}"[:300])
            try:
                if review_watch(prj, ls, a, res, t0, intervene):
                    last_change = time.time()
            except Exception as e:                         # noqa: BLE001
                res["notes"].append(f"review watch: {type(e).__name__}: {e}"[:300])
            try:
                st = ls.status(prj.store)
            except Exception as e:                         # noqa: BLE001
                res["notes"].append(f"status failed: {type(e).__name__}: {e}")
                if time.time() - t0 > a.max_h * 3600:      # (failing reads still end at the time limit)
                    res["end"] = f"time limit {a.max_h} h (status reads failing)"
                    break
                continue
            snap = dict(t_s=round(time.time() - t0))
            sig = []
            for s in st.get("stages", []):
                k = s.get("stage")
                row = {x: s.get(x) for x in ("state", "job", "job_status", "done", "of", "why", "eta_s", "error",
                                             "stall", "key", "last", "pending", "waiting", "left_out")}
                snap[k] = row
                # numbers out of "why" ("last done 15 s ago" changes every tick: a run would never read as stalled)
                sig.append((k, s.get("job"), s.get("job_status"), s.get("done"),
                            re.sub(r"[0-9][0-9.,]*", "#", str(s.get("why") or ""))))
                if s.get("job") and s.get("job_status") == "running":   # (a job writing its log is no stall: a
                    try:                                                 # refinement's hour of global search left
                        sig.append((k, os.path.getsize(prj.store.job(s["job"]).log_path)))   # every card the same)
                    except (OSError, KeyError, ValueError, LookupError):
                        pass
                if s.get("job") and k not in res["timeline"]:
                    res["timeline"][k] = dict(first_job_s=snap["t_s"], job=s.get("job"))
                if s.get("stall"):
                    key = (k, "stall: " + str(s["stall"])[:110])
                    if key not in {(i["stage"], i["what"][:120]) for i in res["interventions"]}:
                        intervene(k, "stall", "stall: " + str(s["stall"])[:300], json.dumps(row, default=str))
                if s.get("error"):
                    key = (k, str(s["error"])[:120])
                    if key not in {(i["stage"], i["what"][:120]) for i in res["interventions"]}:
                        intervene(k, "failure", str(s["error"])[:300], json.dumps(row, default=str))
            snap["header"] = {x: st.get(x) for x in ("movies", "particles_per_min", "disk_free_gb", "ticked_s")
                              if x in st}
            try:                                           # the review step (livereview.py): a hold the user must
                rv = (ls.load(prj.store).get("review") or {})          # answer is a decision; the unattended
                h = rv.get("hold") or None                             # retry is the session's own
                snap["review"] = dict(hold=h and {x: h.get(x) for x in ("kind", "origin", "name", "key", "text")},
                                      auto_retried=rv.get("auto_retried"), unattended=rv.get("unattended"))
                if h:
                    kind = "review_retry" if h.get("kind") == "retry" else "decision"
                    what = f"review hold ({h.get('kind')}): {h.get('text') or ''}"[:300]
                    if ("review", what[:120]) not in {(i["stage"], i["what"][:120]) for i in res["interventions"]}:
                        intervene("review", kind, what, json.dumps(h, default=str))
            except Exception as e:                         # noqa: BLE001
                if len(res["notes"]) < 50:
                    res["notes"].append(f"review state: {type(e).__name__}: {e}"[:200])
            res["snapshots"].append(snap)
            res["events"] = st.get("events", [])[:200]
            seen = res.setdefault("events_all", [])          # (status() gives the newest 40: every one kept here)
            have = {(e.get("t"), e.get("text")) for e in seen if isinstance(e, dict)}
            for e in reversed(st.get("events") or []):
                if isinstance(e, dict) and (e.get("t"), e.get("text")) not in have:
                    seen.append(e)
            if dash.poll() is not None:                    # (nothing ticks the session or runs the queue)
                res["end"] = f"the private dashboard ended (exit code {dash.returncode}): dashboard.log"
                intervene("session", "failure", res["end"])
                break
            if rp.poll() is not None and replay_end is None:
                replay_end = time.time()
                res["replay"]["seconds"] = round(replay_end - t0)
            if replay_end is not None and a.finish_after_s >= 0 and "collection_finished_s" not in res and \
                    time.time() - replay_end >= a.finish_after_s:
                try:                                       # the user's end of the collection (the Live page's
                    ls.collection_finished(prj.store)      # Collection finished): a quiet period alone is a pause
                    res["collection_finished_s"] = round(time.time() - t0)
                except Exception as e:                     # noqa: BLE001
                    res["notes"].append(f"collection finished: {type(e).__name__}: {e}"[:200])
            if sig != last_sig:
                last_sig, last_change = sig, time.time()
            d = ls.load(prj.store)
            over = bool(d["stages"]["import"].get("over"))
            if over and "collection_over_s" not in res:
                res["collection_over_s"] = snap["t_s"]
            rj = d["stages"]["refine"].get("job")
            if over and rj and line_end is None:
                j = prj.store.job(rj)
                # (a refinement the session stopped to make room on its GPU (live_yield), or a failed one it starts
                # again (not given up), is no end: the session queues it again)
                again = (j.status == "cancelled" and j.params.get("live_yield")) or (
                    j.status == "failed" and not d["stages"]["refine"].get("gave_up"))
                if (j.status in ("finished", "failed", "cancelled") and not again) or (
                        (prj.store.summary_of(j) or {}).get("resolution_a") and time.time() - last_change > 600):
                    line_why = f"refine job {j.name} {j.status} after the collection ended"
                    line_ended = j.status in ("finished", "failed", "cancelled")   # (else: quiet 600 s with a map)
                    line_end = nodes_busy = time.time()
                    res["line_end_s"] = round(line_end - t0)
                    if not B_nodes(d):
                        res["end"] = line_why
                        break
            if line_end is not None:                       # (from the line's end on: the Live nodes decide; the
                busy = _nodes_busy(prj, ls, d)             # stages' stall rule no longer applies)
                if line_ended and rj and prj.store.job(rj).status in ("queued", "waiting", "running"):
                    busy.append(("refine", str(rj), prj.store.job(rj).status))   # (it went on: another round)
                if busy:
                    nodes_busy = time.time()
                res["nodes_after_line"] = busy
                if time.time() - nodes_busy > a.nodes_quiet_min * 60:
                    res["end"] = line_why + "; its Live nodes quiet"
                    break
                if time.time() - line_end > a.nodes_max_min * 60:
                    res["end"] = line_why + f"; Live nodes still busy after {a.nodes_max_min} min: {busy}"
                    intervene("nodes", "stall", f"Live nodes still busy {a.nodes_max_min} min after the line ended",
                              json.dumps(busy, default=str)[:2000])
                    break
            elif replay_end and time.time() - last_change > a.stall_min * 60:
                res["end"] = f"nothing changed for {a.stall_min} min after the replay ended"
                intervene("session", "stall", f"no change in any stage for {a.stall_min} min",
                          json.dumps(snap, default=str)[:2000])
                break
            if time.time() - t0 > a.max_h * 3600:
                res["end"] = f"time limit {a.max_h} h"
                break
            save()
    finally:
        stop_poll.set()
        for p in (rp, dash):
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
        save()
    # the session's jobs as the batch records them
    jobs = prj.store.jobs()
    res["jobs"] = []
    for r in jobs.itertuples():
        j = prj.store.job(int(r.id))
        sm = prj.store.summary_of(j) or {}
        rv = sm.get("review") or {}
        res["jobs"].append(dict(id=int(r.id), name=r.name, type=r.type, status=r.status, seconds=sm.get("seconds"),
                                resolution_a=sm.get("resolution_a"), particles=sm.get("particles"),
                                warnings=[str(w)[:300] for w in (sm.get("warnings") or [])],
                                review=[dict(code=x.get("code"), text=str(x.get("text"))[:400])
                                        for x in rv.get("reasons") or ()],
                                review_accepted=j.params.get("review_accepted"),
                                live=sm.get("live") if isinstance(sm.get("live"), dict) else None))
    try:
        from celeris import livereview
        d_end = ls.load(prj.store)
        res["review_state"] = livereview.of(d_end)
        res["stages_end"] = {k: {x: v.get(x) for x in ("state", "job", "options", "why", "gave_up", "fails")}
                             for k, v in d_end["stages"].items()}
    except Exception as e:                                 # noqa: BLE001
        res["notes"].append(f"end state: {type(e).__name__}: {e}"[:300])
    refs = [j for j in res["jobs"] if j["type"] == "Refine3D" and j["status"] == "finished"]
    if refs and cfg.get("model") and not a.no_score:
        res["scores"] = run_score(a.config, root, [refs[-1]["id"]], a.out + ".scores.json")
    res["disk"] = disk(root)
    if a.purge:
        res["disk_purged_gb"] = round(purge(root) / 1e9, 3)
        shutil.rmtree(os.path.abspath(a.incoming) if a.incoming else os.path.join(root, "incoming"), ignore_errors=True)
    save()
    # after the record: the session's jobs still queued or running (a continuous refinement goes on after the end the
    # record names; its own process group outlives the dashboard) are stopped, so they do not hold the GPUs
    from celeris import scheduler
    left = []
    for r in prj.store.jobs().itertuples():
        if r.status in ("queued", "running", "waiting"):
            try:
                j = prj.store.job(int(r.id))
                (scheduler.stop if r.status == "running" else scheduler.cancel)(prj.store, j)
                left.append(r.name)
            except Exception as e:                         # noqa: BLE001 - logged, the others still stopped
                print(f"stop {r.name}: {type(e).__name__}: {e}", flush=True)
    if left:
        print(f"stopped after the record: {', '.join(left)}", flush=True)


# ------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    for p in a.results:
        with open(p) as f:
            r = json.load(f)
        print(f"\n### {r['dataset']} ({r['mode']}, commit {r['env']['commit']}, {r['env']['started']})\n")
        if r["mode"] == "batch":
            print("| stage | job | status | s | queue s | GPUs | GPU-h | numbers | warnings |")
            print("|---|---|---|---|---|---|---|---|---|")
            for s in r["stages"]:
                nums = ", ".join(f"{k} {v}" for k, v in s["numbers"].items())
                print(f"| {s['stage']} | {s['name']} | {s['status']} | {s['seconds']} | {s['queue_wait_s']} | "
                      f"{s['gpus']} | {s['gpu_hours']} | {nums} | {len(s['warnings'])} |")
            print(f"\ntotals: {r.get('totals')}; disk {r.get('disk_before_purge')}")
        sc = (r.get("scores") or {}).get("rows") or []
        if sc:
            ks = [k for k in sc[0] if k.startswith("mm_")]
            print("\n| job | resolution A | interp A | CC_mask | " + " | ".join(ks) + " | mirrored |")
            print("|---|---|---|---|" + "---|" * len(ks) + "---|")
            for s in sc:
                print(f"| {s['name']} | {s['resolution_a']} | {s['resolution_interp_a']} | {s['cc_mask']} | "
                      + " | ".join(str(s[k]) for k in ks) + f" | {s['hand_mirrored']} |")
        print("\ninterventions:")
        for i in r["interventions"]:
            print(f"- {i['stage']} [{i['kind']}] {i['what']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gpus", default="", help="CELERIS_QUEUE_GPUS: the GPUs the queue may use (numbers or UUIDs)")
    r.add_argument("--select", default="auto,rule")
    r.add_argument("--arms", default="default", help="default, deposited, tm (comma list) or all")
    r.add_argument("--inline", action="store_true", help="run every job in this process (inside one LSF job: "
                   "CELERIS_GPU_LOCKS off, no queue processes, scoring in-process)")
    r.add_argument("--purge", action="store_true", help="delete data/ after scoring (jobs/ results stay)")
    pn = sub.add_parser("panel")
    pn.add_argument("panel")
    pn.add_argument("--out-dir", required=True)
    pn.add_argument("--only", default="", help="names, comma-separated")
    pn.add_argument("--select", default="auto,rule")
    pn.add_argument("--arms", default="all")
    pn.add_argument("--gpus", default="")
    pn.add_argument("--inline", action="store_true")
    pn.add_argument("--purge", action="store_true")
    pn.add_argument("--redo", action="store_true", help="run entries that have a finished result again")
    pr = sub.add_parser("prepare")
    pr.add_argument("config", help="a config file, or with --panel a panel.json")
    pr.add_argument("--panel", action="store_true")
    pr.add_argument("--model-dir", default="")
    oc = sub.add_parser("omit-check")
    oc.add_argument("args", help="omit_stats arguments as JSON")
    oc.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("config")
    s.add_argument("--root", default="")
    s.add_argument("--jobs", nargs="*", default=[])
    s.add_argument("--files", nargs="*", default=[], help="NAME=half1.mrc,half2.mrc[,mask.mrc] (another program's)")
    s.add_argument("--out", required=True)
    v = sub.add_parser("live")
    v.add_argument("config")
    v.add_argument("--root", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--gpus", default="")
    v.add_argument("--per-min", type=float, default=6.0)
    v.add_argument("--per-hour", type=float, default=0.0, help="the pace in movies per hour (instead of --per-min)")
    v.add_argument("--first", type=int, default=2, help="movies there before the session starts")
    v.add_argument("--copy", choices=("chunks", "rename", "link"), default="chunks",
                   help="how a movie arrives (live_replay.py --mode)")
    v.add_argument("--incoming", default="", help="the folder the movies arrive in (default ROOT/incoming; on the "
                   "movies' disk for --copy link)")
    v.add_argument("--port", type=int, default=8901)
    v.add_argument("--every", type=float, default=30.0)
    v.add_argument("--stall-min", type=float, default=45.0)
    v.add_argument("--finish-after-s", type=float, default=60.0, help="press Collection finished this long after the "
                   "replay's last movie, as the user at the microscope does (-1: never - the session ends the "
                   "collection itself after the import stage's end_after_s)")
    v.add_argument("--max-h", type=float, default=6.0)
    v.add_argument("--nodes-quiet-min", type=float, default=5.0)
    v.add_argument("--nodes-max-min", type=float, default=180.0)
    v.add_argument("--purge", action="store_true")
    v.add_argument("--select-rule", default="resolution", choices=("resolution", "auto", "hand"),
                   help="the select stage's rule; hand: each waiting Select is chosen by the operator by eye through "
                        "ROOT/choices (hand_choices)")
    v.add_argument("--unattended", action="store_true", help="the Live page's Unattended switch on (livereview.py): "
                   "the first flagged result is retried with the automatic select rule by itself, later ones pause")
    v.add_argument("--resume", action="store_true", help="go on with the same project and session (--out's record): "
                   "no new jobs, the copier skipping the movies already there")
    v.add_argument("--review", default="attended", choices=("attended", "unattended"),
                   help="the Live page's review switch: unattended retries the first flagged result with the automatic "
                        "select rule by itself (livereview.py)")
    v.add_argument("--on-hold", default="wait", choices=("wait", "continue"),
                   help="a review hold (the 3D stages wait for the user): wait (recorded; the session waits) or "
                        "continue (answered 'continue' after --hold-wait-s, recorded as an intervention)")
    v.add_argument("--hold-wait-s", type=float, default=60.0)
    v.add_argument("--no-score", action="store_true", help="leave the scoring to the caller")
    p = sub.add_parser("report")
    p.add_argument("results", nargs="+")
    a = ap.parse_args(argv)
    {"run": cmd_run, "score": cmd_score, "omit-check": cmd_omit_check, "live": cmd_live, "report": cmd_report, "panel": cmd_panel,
     "prepare": cmd_prepare}[a.cmd](a)


if __name__ == "__main__":
    main()
