# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: the 2D Session's settings (the keys a load and a run take, their groups, labels and help for the page), the
Session app's state (App: the data set in memory, its one background job) and what its routes (webapp_session2d.py)
share. Moved from webapp.py.
"""
from __future__ import annotations

import collections
import dataclasses
import io
import threading
import time
import traceback

import numpy as np

from . import webapp_browse
from .engine import Params

__all__ = ('App', 'GROUPS', 'LOAD_KEYS', 'POLARITY_UI', 'RUN_KEYS', 'SETTINGS', 'UPLOAD_NAME_MAX', '_FIELDS',
           '_LOAD_KEYS', '_RUN_KEYS', '_defaults', '_lane_hosts', '_progress', 'add_session', 'settings_meta',
           'tile_png')


# settings shown in the UI (Params fields); the dataset-level ones are used at load time
_LOAD_KEYS = ("diameter_a", "max_res_a", "init_res_a", "psi_step_min", "psi_factor", "trans_div", "max_shift_a",
              "notch_thresh", "noise_model", "polarity", "seed")
_RUN_KEYS = ("n_iter", "n_full_iter", "batch_per_class", "march_margin", "recon_margin", "frc_reg", "tau2_fudge",
             "sigma_init_factor", "solvent_flatten", "gold_standard", "solvent_thresh", "solvent_dilate_a",
             "center_classes", "recenter_thresh", "hard_pose", "class_prior", "polish", "align_cap", "reseed_frac", "max_offset_a",
             "local_refine")
_FIELDS = {f.name for f in dataclasses.fields(Params)}
POLARITY_UI = {0: "auto", -1: "invert", 1: "keep"}     # Params.polarity <-> the page's choice
LOAD_KEYS = tuple(k for k in _LOAD_KEYS if k in _FIELDS)   # tolerate Params fields being renamed / removed
RUN_KEYS = tuple(k for k in _RUN_KEYS if k in _FIELDS)
UPLOAD_NAME_MAX = 200           # characters of an uploaded file's name (project_upload)

# Plain-language description of every setting the dashboard shows. Wording follows the Params comments
# (engine.py) and the CLI --help strings (cli.py); keep them in sync when a default or behaviour changes.
# group: where the page shows it; stage: when it takes effect (load = at Load, run = at every Run).
GROUPS = [
    dict(id="load_basic", title="Dataset", stage="load", basic=True,
         help="Used when you press Load. To change them for a loaded dataset, press Load again."),
    dict(id="load_more", title="Loading", stage="load", basic=False,
         help="Which GPUs, a random subset for quick tests, and the sampling preset. Applied at Load."),
    dict(id="load_adv", title="Advanced dataset settings", stage="load", basic=False,
         help="Sampling and preprocessing fixed at Load time. The defaults suit most data sets."),
    dict(id="run_basic", title="Classification", stage="run", basic=True,
         help="Used every time you press Run (no reloading needed)."),
    dict(id="run_more", title="Run options", stage="run", basic=False,
         help="Repeated independent starts (for per-particle P(good))."),
    dict(id="run_schedule", title="Iterations", stage="run", basic=False,
         help="How long the run is and how many particles each iteration sees. -1 means automatic."),
    dict(id="run_align", title="Alignment", stage="run", basic=False,
         help="How particles are matched to classes. 'auto' settings depend on the number of particles in the run."),
    dict(id="run_classes", title="Class averages", stage="run", basic=False,
         help="How class averages are filtered, masked and centred after each iteration."),
    dict(id="opt", title="Settings optimizer", stage="opt", basic=True,
         help="Optional: tries a small grid of settings on a random subset and keeps the most reproducible one."),
]

SETTINGS = {
    # ---- dataset (load) ---------------------------------------------------------------------------------------
    "diameter_a": dict(group="load_basic", label="Particle mask diameter", unit="Å", type="number", important=True,
                       help="Diameter of the circular mask applied to particles and class averages. Use a bit more than the "
                            "longest dimension of the particle. It also sets the in-plane angular step (finer for larger "
                            "particles) and the default offset cap (diameter / 4)."),
    "max_res_a": dict(group="load_basic", label="Maximum resolution", unit="Å", type="number", important=True,
                      help="Final resolution limit for alignment and class averages. Particles are Fourier-cropped to this "
                           "limit when loaded, so a coarser value (e.g. 8-12 Å) loads and runs faster. Values closer than "
                           "2.2 × the pixel size to Nyquist are raised to 2.2 × pixel size."),
    "gpus": dict(group="load_more", label="GPUs", unit="", type="text", default="auto", important=True,
                 help="'auto', or nvidia-smi GPU indices such as 0,2,3. Auto: the GPU with the most memory for small "
                      "jobs, all GPUs once the work (particles × working box²) is worth splitting (about 100k particles "
                      "at a 64 px working box)."),
    "subset": dict(group="load_more", label="Random subset", unit="particles", type="int", default=0, important=True,
                   help="Load only this many randomly chosen particles (0 = all). Useful for quick tests of settings; "
                        "the choice is reproducible through the random seed."),
    "speed": dict(group="load_more", label="Speed preset", unit="", type="choice", default="balanced", important=True,
                  choices=["fast", "balanced"],
                  help="Angular and translational sampling. fast: in-plane step × 1.5 and translation step = "
                       "resolution / 2.5; balanced (the 2D classification job's): step × 1, translation = "
                       "resolution / 4."),
    "project_dir": dict(group="load_adv", label="Project directory", unit="", type="text", default="",
                        help="Leave empty normally: Celeris walks up from the particle file's folder until the image "
                             "paths in the metadata resolve (cryoSPARC: the folder holding the Jxx jobs; RELION: the "
                             "project root). Set it only if loading reports that it cannot locate the images."),
    "init_res_a": dict(group="load_adv", label="Starting resolution", unit="Å", type="number",
                       help="Resolution limit of the first iteration. The limit then moves toward the maximum resolution "
                            "over the first 60 % of the iterations, but never far beyond the resolution the classes "
                            "currently support (see alignment margin)."),
    "psi_step_min": dict(group="load_adv", label="Finest in-plane angle step", unit="°", type="number",
                         help="Lower bound for the in-plane rotation step. The step used is (speed factor) × "
                              "degrees(resolution / diameter), kept between this value and 15°."),
    "max_shift_a": dict(group="load_adv", label="Translation search range", unit="Å", type="number",
                        help="Local translation search radius around each particle's previous offset, per iteration "
                             "(at most 9 × 9 positions). Larger offsets still build up over iterations."),
    "notch_thresh": dict(group="load_adv", label="Artefact notch threshold", unit="× shell mean", type="number",
                         help="Zero Fourier pixels whose mean power over all particles is more than this × the mean of "
                              "their resolution shell (fixed-frame detector or extraction artefacts, e.g. stripes). "
                              "0 = off."),
    "noise_model": dict(group="load_adv", label="Noise model", unit="", type="choice", choices=["coloured", "radial"],
                        help="coloured: one noise value per Fourier pixel in the particle frame, which down-weights "
                             "fixed-frame artefacts; radial: one value per resolution shell."),
    "polarity": dict(group="load_adv", label="Contrast", unit="", type="choice", choices=["auto", "invert", "keep"],
                     value="auto",
                     help="Protein must be white for classification. auto: decided from the CTF-restored average of "
                          "the particles (white protein steps down at the particle's outer edge); when that is not "
                          "clear the run stops and asks for invert or keep. invert: flip the contrast of the images as "
                          "stored; keep: use them as stored. If the classes or the 3D map come out with dark protein, "
                          "set this the other way. The log line [polarity] says what auto chose."),
    "seed": dict(group="load_adv", label="Random seed", unit="", type="int",
                 help="Seeds the random subset and the class initialisation. Change it to get an independent start "
                      "with otherwise identical settings."),
    # ---- classification (run) ---------------------------------------------------------------------------------
    "K": dict(group="run_basic", label="Number of classes (K)", unit="", type="int", default=50, important=True,
              help="More classes separate more views and more kinds of junk, but each class gets fewer particles and a "
                   "noisier average. Run time grows roughly with K."),
    "seeds": dict(group="run_more", label="Independent starts (seeds)", unit="", type="int", default=1, important=True,
                  help="Above 1, the same classification is repeated from different random starts and the classes are "
                       "matched by shared particles. After you select good classes every particle gets P(good) = the "
                       "fraction of starts that put it in a good class. Costs about seeds × one run."),
    "n_iter": dict(group="run_schedule", label="Iterations", unit="", type="int", value=-1, auto="-1",
                   help="Total number of iterations. -1 = auto: 25, or 40 when the run has more than 100,000 particles "
                        "(online-EM iterations on large sets are cheap)."),
    "n_full_iter": dict(group="run_schedule", label="Final full passes", unit="iterations", type="int", auto="-1",
                        help="How many of the last iterations use every particle (earlier ones use online-EM batches). "
                             "-1 = auto: 6 up to 50k particles, 3 up to 500k, 2 above. Full passes are what costs time "
                             "on large sets."),
    "batch_per_class": dict(group="run_schedule", label="Online-EM batch per class", unit="particles / class",
                            type="int",
                            help="Early iterations each use a fresh random batch of this many particles × K "
                                 "(online EM). 0 = every iteration is a full pass over all particles."),
    "reseed_frac": dict(group="run_schedule", label="Reseed small classes below", unit="× average class size",
                        type="number",
                        help="During the first 90 % of iterations (never in full passes), a class holding fewer than this fraction of the "
                             "average class size (N / K) is replaced by one half of the largest class, split along its first principal "
                             "component (reseed_mode split; noise: a perturbed copy). 0 = off."),
    "hard_pose": dict(group="run_align", label="Hard pose assignment", unit="", type="tri",
                      auto="on for runs with ≥ 20,000 particles, off below",
                      help="On: only the best in-plane angle and shift per class is used, while the class assignment "
                           "stays soft (maximum over poses). Off: marginalise over all poses (Scheres 2012). "
                           "Hard pose resists noise attractors on large low-SNR sets."),
    "class_prior": dict(group="run_align", label="Class-size prior", unit="", type="tri",
                        auto="off (uniform prior) for runs with ≥ 100,000 particles, on below",
                        help="On: class populations act as a prior in the assignment (as in Scheres 2012; keeps per-class "
                             "confidence informative). Off: every class is equally likely a priori."),
    "march_margin": dict(group="run_align", label="Alignment resolution margin", unit="Fourier shells", type="number",
                         help="Alignment may use this many shells beyond the resolution the classes currently support "
                              "(SSNR = 1). 0 is safest; values > 0 let alignment chase noise on low-SNR data "
                              "(honeycomb attractors). 5-10 can help clean, high-SNR data."),
    "polish": dict(group="run_align", label="Polish final pass", unit="", type="bool",
                   help="The last iteration aligns out to the reconstruction limit with the classes locked. Sharper "
                        "classes on high-SNR data; scrambles poses on low-SNR or heavily binned data, hence off by default."),
    "align_cap": dict(group="run_align", label="Keep alignment limit in final passes", unit="", type="bool",
                      help="Full passes align no finer than the online batches did (default). Off: sharper class "
                           "averages on binned data, about 40 % slower, classes no better."),
    "local_refine": dict(group="run_align", label="Coarse-to-fine search", unit="", type="bool",
                         help="With hard pose (auto from 20k particles): search all classes at twice the angular step, then "
                              "refine each particle's two best classes at a quarter of that step and half-step shifts. "
                              "About 2x faster with finer angles, and classes separate as well."),
    "max_offset_a": dict(group="run_align", label="Maximum particle offset", unit="Å", type="number", auto="-1",
                         help="Cap on the total shift a particle can accumulate from its picked centre. "
                              "-1 = diameter / 4."),
    "recon_margin": dict(group="run_classes", label="Reconstruction margin", unit="Fourier shells", type="number",
                         help="Class averages may be reconstructed this many shells beyond the alignment limit; the "
                              "half-set FRC Wiener filter decides how much of that is kept."),
    "frc_reg": dict(group="run_classes", label="Half-set FRC filter", unit="", type="bool",
                    help="Wiener-filter class averages using the FRC between odd and even particle halves (recommended). "
                         "Off: estimate the signal from each class's own power (prone to over-fitting noise)."),
    "tau2_fudge": dict(group="run_classes", label="Regularisation T", unit="", type="number",
                       help="Multiplies the signal-power estimate (the regularisation parameter T of Scheres 2012): higher = sharper but noisier "
                            "classes. Only used when the half-set FRC filter is off."),
    "gold_standard": dict(group="run_classes", label="Gold-standard half-sets", unit="", type="bool",
                          help="Experimental. Each half-set is aligned only to classes built from its own half, so "
                               "the half-set FRC cannot mistake a shared noise pattern for signal. Over-smooths "
                               "classes with few particles."),
    "sigma_init_factor": dict(group="run_classes", label="Initial noise inflation", unit="×", type="number",
                              help="Values > 1 inflate the noise estimate at the start and anneal it to 1 between "
                                   "iterations 2 and 17. 1 = off (recommended): inflation separates real particles "
                                   "from junk less well."),
    "center_classes": dict(group="run_classes", label="Re-centre classes", unit="", type="bool",
                           help="Shift every class average so that the centre of mass of its density sits in the box "
                                "centre, every iteration."),
    "recenter_thresh": dict(group="run_classes", label="Re-centring threshold", unit="× class maximum", type="number",
                            help="Only density above this fraction of the class maximum counts for the centre of mass."),
    "solvent_flatten": dict(group="run_classes", label="Solvent flattening", unit="", type="bool",
                            help="Mask each class by a soft envelope of its own density (flat solvent). Off by default: "
                                 "on small or weak particles the envelope takes in surrounding noise "
                                 "and grows a honeycomb. Can help clean, well-separated views."),
    "solvent_thresh": dict(group="run_classes", label="Solvent envelope threshold", unit="× class maximum",
                           type="number",
                           help="Envelope core = class density low-passed to 20 Å above this fraction of its maximum. "
                                "Only used with solvent flattening."),
    "solvent_dilate_a": dict(group="run_classes", label="Solvent envelope padding", unit="Å", type="number",
                             help="The envelope extends this far beyond its core. Only used with solvent flattening."),
    # ---- optimizer / export -------------------------------------------------------------------------------------
    "opt_subset": dict(group="opt", label="Optimizer subset", unit="particles", type="int", default=20000,
                       help="Random particles used for each trial. The optimizer tries the alignment margin (0 / 4 "
                            "shells) × solvent flattening (off / on), each from two independent starts, and applies "
                            "the setting whose starts agree most. It uses K from the Classification section."),
}


def _lane_hosts(prj) -> dict:
    """{lane name: its default nodes} of the project's lanes (the job list's "on nodes ... (the lane's default)")."""
    try:
        from . import lanes
        return {n: list(ln.get("hosts") or []) for n, ln in lanes.load(prj).items()}
    except Exception:                                  # noqa: BLE001 - a list without nodes rather than none at all
        return {}


def _defaults():
    p = Params()
    d = {f.name: getattr(p, f.name) for f in dataclasses.fields(p)}
    d["n_iter"] = -1  # auto (25, or 40 above 100k particles)
    d["polarity"] = POLARITY_UI[d["polarity"]]
    return d


def settings_meta():
    """{key: {value, label, unit, help, group, type, choices?, auto?, important?, stage}} for every setting shown."""
    d = _defaults()
    stage = {g["id"]: g["stage"] for g in GROUPS}
    out = {}
    for k, m in SETTINGS.items():
        if k in _FIELDS:
            if k not in LOAD_KEYS + RUN_KEYS:
                continue
            v = m.get("value", d[k])
        elif "default" in m:
            v = m["default"]
        else:
            continue
        e = {kk: vv for kk, vv in m.items() if kk not in ("default", "value")}
        if e["type"] == "tri":
            v = "auto" if v is None else ("on" if v else "off")
        e.update(value=v, stage=stage[m["group"]], key=k)
        out[k] = e
    for k in LOAD_KEYS + RUN_KEYS:   # a Params field wired in without a description still shows up
        if k not in out and k not in ("psi_factor", "trans_div"):
            out[k] = dict(key=k, value=d[k], label=k, unit="", type="bool" if isinstance(d[k], bool) else
                          "number" if isinstance(d[k], (int, float)) else "text", help="(no description yet)",
                          group="load_adv" if k in LOAD_KEYS else "run_classes",
                          stage="load" if k in LOAD_KEYS else "run")
    return out


class App:
    def __init__(self, workdir):
        self.workdir = workdir
        self.session = None
        self.owner_root = None     # the project whose user loaded session (webapp_session2d: None = loaded without a
                                   # project user - a project without users, a script, the OS account)
        self.job = None            # dict(name, kind, started, done, error)
        self.log = collections.deque(maxlen=400)
        self.lock = threading.Lock()
        self.tiles = {}
        self.optimizer = None
        self.recent = webapp_browse.Recent(workdir)

    def _log(self, *a):
        line = " ".join(str(x) for x in a)
        self.log.append(f"{time.strftime('%H:%M:%S')} {line}")

    def submit(self, kind, name, fn, prepare=None, **info):
        """Run fn on a thread; one GPU job at a time. prepare() -> (name, fn), called under the lock once the slot
        is free (e.g. to create a project job only when it can run)."""
        with self.lock:
            if self.job and not self.job.get("done"):
                raise RuntimeError(f"busy: {self.job['kind']} '{self.job['name']}' is still running")
            if prepare is not None:
                name, fn = prepare()
            self.job = dict(kind=kind, name=name, started=time.time(), done=False, error=None, info=info)

        def run():
            try:
                fn()
            except BaseException as e:  # noqa: BLE001 - incl. SystemExit from the readers; report it to the page
                self.job["error"] = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                self._log("ERROR", self.job["error"])
                tb = traceback.format_exc().splitlines()
                if len(tb) >= 3:
                    self._log(tb[-3])
            finally:
                self.job["done"] = True
                self.job["seconds"] = round(time.time() - self.job["started"], 1)
                self._log(f"[{kind}] {name} finished in {self.job['seconds']}s")
        from . import bgthreads                   # (at the interpreter's exit: asked to stop after its iteration and
        t = bgthreads.start(run, name=f"session-{kind}", stop=self._ask_stop)     # waited for - a classification
        return name, t                            # cut in torch there aborted the dashboard's process)

    def _ask_stop(self):
        """The running job asked to end after its current iteration (and its particle loader to stop)."""
        clf = getattr(self.session, "clf", None) if self.session is not None else None
        if clf is not None:
            clf.stop_requested = True
            stop = getattr(clf, "stop_loading", None)
            if stop is not None:
                stop(timeout=0)


def _progress(c, job):
    """Iteration statistics of the running classification, with elapsed time and a rough time left."""
    h = c.history[-1]
    n_iter = max(int(c.p.n_iter), h["it"])
    first_full = n_iter - max(int(c.p.n_full_iter), 0)          # iterations after this one are full passes
    n_full = int(getattr(c, "Na", h["n"]))
    recent = c.history[-3:]
    per_particle = sum(x["time"] for x in recent) / max(sum(x["n"] for x in recent), 1)
    batch = h["n"] if h["it"] <= first_full else c.history[0]["n"]
    eta = sum(per_particle * (n_full if it > first_full else batch) for it in range(h["it"] + 1, n_iter + 1))
    return dict(it=h["it"], n_iter=n_iter, res=round(h["res"], 1), est_res=round(h["est_res"], 1),
                n=int(h["n"]), changed=round(100 * float(h["changed"]), 1), maxprob=round(float(h["maxprob"]), 3),
                iter_s=round(float(h["time"]), 2), elapsed=round(time.time() - job["started"], 1), eta=round(eta),
                full=h["it"] > first_full, n_rot=int(h["n_rot"]), n_trans=int(h["n_trans"]))


def tile_png(img, size=192):
    from PIL import Image
    im = img.astype(np.float32)
    lo, hi = np.percentile(im, [0.5, 99.7])
    u8 = (np.clip((im - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8).resize((size, size), Image.LANCZOS).save(buf, format="PNG")
    return buf.getvalue()


def add_session(ctx):
    """The Session routes' helpers (create's closures before the move): the loaded Session, a run's and a load's
    arguments from the page's settings, a job submitted."""
    from fastapi import HTTPException
    st = ctx.st

    def sess():
        if st.session is None or st.session.clf is None:
            raise HTTPException(400, "no dataset loaded")
        return st.session

    def run_params(body):
        p = {k: body[k] for k in RUN_KEYS if k in body and body[k] is not None and body[k] != ""}
        for k in ("hard_pose", "class_prior"):          # "auto" -> None
            if p.get(k) in ("auto", "on", "off", "true", "false"):
                p[k] = None if p[k] == "auto" else p[k] in ("on", "true")
        return p

    set_cache = {}

    def set_counts(s, name, r):
        """good / ambiguous / bad particle counts of a result with a selection (cached per selection)."""
        if r.good is None:
            return None
        key = (name, id(r), r.good.tobytes())
        if key not in set_cache:
            set_cache.clear() if len(set_cache) > 64 else None
            set_cache[key] = {kk: int(len(v)) for kk, v in s.sets(name).items()}
        return set_cache[key]

    def load_kwargs(body):
        """Session.load() arguments from the page's load-stage settings."""
        kw = {k: body[k] for k in LOAD_KEYS if k in body and body[k] not in (None, "")}
        if "polarity" in kw:
            v = kw["polarity"]
            kw["polarity"] = {u: k for k, u in POLARITY_UI.items()}.get(v, v) if isinstance(v, str) else int(v)
        return dict(diameter=float(kw.pop("diameter_a", 200)), max_res=float(kw.pop("max_res_a", 6)),
                    gpus=str(body.get("gpus") or "auto").strip() or "auto", subset=int(body.get("subset") or 0),
                    project_dir=body.get("project_dir") or None, **kw)

    def load_changes(s, kw):
        """Load-stage settings that differ from the loaded dataset's (they need the particles loaded again)."""
        old = getattr(s, "load_args", None) or {}
        out = []
        for k, v in kw.items():
            if k == "seed" and not kw.get("subset"):
                continue           # the seed only picks the subset at load; runs take it from the settings below
            o = old[k] if k in old else getattr(s.clf.p, k, v)
            same = (float(o) == float(v)) if isinstance(v, (int, float)) and isinstance(o, (int, float)) else o == v
            if not same:
                out.append(f"{k} {o} -> {v}")
        return out

    def submit(kind, name, fn, **info):
        try:
            return st.submit(kind, name, fn, **info)
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    ctx.load_changes, ctx.load_kwargs, ctx.run_params, ctx.sess = load_changes, load_kwargs, run_params, sess
    ctx.set_counts, ctx.submit = set_counts, submit
