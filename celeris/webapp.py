# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Celeris web dashboard: a processing project (web/project.html at /project) - movies to maps, a job queue,
selections that wait for the user, live progress, interactive figures, 3D maps, the publication report.

    celeris-web --port 8765 --project DIR   # then open http://<host>:8765  (or tunnel: ssh -L 8765:localhost:8765 host)
    celeris-web --host 0.0.0.0 --password-file ~/.config/celeris/web_password   # on the network (or an ssh tunnel)
    celeris web --show-password             # this account's dashboard password (every dashboard has one: webauth.py)

The /api/* Session endpoints (one dataset held in memory for 2D runs) remain for scripts and tests.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import contextlib
import contextvars
import dataclasses
import io
import html
import itertools
import json
import logging
import os
import re
import socket
import threading
import time
import traceback
from urllib.parse import unquote

import numpy as np

from . import pathmap
from . import webtasks
from .engine import SPEED_PRESETS, Params
from .webtiming import note as _note_step, step as _step
from . import webapp_edit, webapp_jobs, webapp_lanes, webapp_open, webapp_report, webapp_session2d, webapp_views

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


# ------------------------------------------------------------------------------------- file discovery
LIST_CAP = 2000          # entries returned per directory listing
SCAN_CAP = 50_000        # entries looked at before giving up on sorting a huge directory
PARTICLE_EXT = (".star", ".cs", ".csg", ".mrcs", ".mrc")
_CS_JOB = re.compile(r"^J\d+$")
_RELION_JOB = re.compile(r"^job\d+$")
_RELION_NO_PARTICLES = {"MotionCorr", "CtfFind", "ManualPick", "AutoPick", "MaskCreate", "PostProcess", "LocalRes",
                        "ModelAngelo", "Movies", "Micrographs", "Import_movies", "DynaMight", "Tomo"}
_RELION_TYPES = {"Import", "Extract", "Select", "Class2D", "Class3D", "InitialModel", "Refine3D", "Polish", "CtfRefine",
                 "Subtract", "JoinStar", "MultiBody", "External", "MotionCorr", "CtfFind", "AutoPick", "ManualPick",
                 "MaskCreate", "PostProcess", "LocalRes"}
_cache = {}              # (kind, path, size, mtime) -> value


def _natkey(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _cached(kind, path, fn):
    try:
        s = os.stat(path)
    except OSError:
        return None
    key = (kind, path, s.st_size, s.st_mtime)
    if key not in _cache:
        if len(_cache) > 5000:
            _cache.clear()
        try:
            _cache[key] = fn(path, s.st_size)
        except Exception:
            _cache[key] = None
    return _cache[key]


def _csg_info(path, size=0):
    """cryoSPARC .csg: group type/title and particle count (num_items) without reading the .cs files."""
    import yaml
    if size > 1 << 20:
        return None
    with open(path, encoding="utf-8") as fh:
        g = yaml.safe_load(fh) or {}
    grp, res = g.get("group") or {}, g.get("results") or {}
    n = None
    for key in ("blob", "ctf", "alignments2D", "location"):
        if isinstance(res.get(key), dict) and "num_items" in res[key]:
            n = int(res[key]["num_items"])
            break
    if n is None:
        ns = [int(v["num_items"]) for v in res.values() if isinstance(v, dict) and "num_items" in v]
        n = max(ns) if ns else None
    return dict(type=grp.get("type"), title=grp.get("title") or grp.get("name"), count=n,
                has_blob="blob" in res, fields=sorted(res))


def _cs_count(path, size=0):
    """Row count of a cryoSPARC .cs (numpy .npy layout) from its header only."""
    with open(path, "rb") as fh:
        ver = np.lib.format.read_magic(fh)
        hdr = np.lib.format.read_array_header_2_0 if ver[0] >= 2 else np.lib.format.read_array_header_1_0
        shape, _, dt = hdr(fh)
    return dict(count=int(shape[0]) if shape else 0, has_blob=bool(dt.names) and "blob/path" in dt.names)


def _mrc_info(path, size=0):
    """nx, ny, nz and pixel size from an MRC header."""
    with open(path, "rb") as fh:
        h = fh.read(1024)
    nx, ny, nz = np.frombuffer(h[:12], "<i4")
    mx = np.frombuffer(h[28:32], "<i4")[0]
    cella = np.frombuffer(h[40:44], "<f4")[0]
    apix = float(cella / mx) if mx > 0 else None
    return dict(count=int(nz), box=int(nx), ny=int(ny), apix=round(apix, 4) if apix else None)


def _star_count(path, size=0, exact_limit=1 << 30):
    """Particles in a RELION star file: rows of data_particles (RELION 3.1+) or of the first loop with
    _rlnImageName (3.0). Exact up to exact_limit bytes, otherwise estimated from the mean row length."""
    with open(path, "rb") as fh:
        head = fh.read(1 << 20)
        lines = head.split(b"\n")
        pos, block, labels, start, in_loop, blocks = 0, None, [], None, False, []
        for ln in lines[:-1]:
            s = ln.strip()
            if s.startswith(b"data_"):
                block, labels, in_loop = s[5:].decode(errors="replace"), [], False
                blocks.append(block)
            elif s == b"loop_":
                in_loop, labels = True, []
            elif s.startswith(b"_") and in_loop:
                labels.append(s.split()[0].decode(errors="replace"))
            elif s and in_loop and labels and not s.startswith(b"#"):
                if block == "particles" or ("_rlnImageName" in labels and "optics" not in blocks):
                    start = pos
                    break
                in_loop = False
            pos += len(ln) + 1
        if start is None:
            return dict(count=0 if blocks else None, blocks=blocks)
        fh.seek(start)
        if size - start > exact_limit:   # estimate from the first rows
            sample = fh.read(4 << 20)
            nl = max(sample.count(b"\n"), 1)
            return dict(count=int((size - start) / (len(sample) / nl)), approx=True, blocks=blocks)
        n, carry, last = 0, b"", b""
        while True:
            chunk = fh.read(16 << 20)
            if not chunk:
                break
            buf = carry + chunk
            j = 0 if buf.startswith(b"data_") else buf.find(b"\ndata_")
            stop = j >= 0
            if stop:   # another block follows: count up to it
                buf = buf[:j + 1] if j else b""
            k = buf.rfind(b"\n")
            complete, carry = buf[:k + 1], buf[k + 1:]
            n += complete.count(b"\n")
            if complete:
                last = complete[-65536:]
            if stop:
                carry = b""
                break
        for ln in reversed(last.split(b"\n")[:-1]):   # trailing blank / comment lines are not particles
            s = ln.strip()
            if s and not s.startswith(b"#"):
                break
            n -= 1
        if carry.strip():
            n += 1
        return dict(count=max(n, 0), blocks=blocks)


def _particle_kind(name):
    """Coarse guess from the file name only (cheap enough for big listings)."""
    low = name.lower()
    if low.endswith(".csg"):
        return "csg"
    if low.endswith(".cs"):
        return "cs-particles" if "particle" in low and "passthrough" not in low else "cs"
    if low.endswith(".star"):
        return ("star-particles" if low == "particles.star" or low.endswith("_data.star") or low.startswith("particles")
                or low in ("shiny.star", "join_particles.star") else "star")
    if low.endswith(".mrcs"):
        return "stack"
    if low.endswith(".mrc"):
        return "mrc"
    return None


def peek(path, exact=True):
    """What a candidate input file is: format, particle count, box/pixel size when cheap."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        return dict(path=path, exists=False, error="file not found")
    if os.path.isdir(path):
        return dict(path=path, exists=True, is_dir=True, error="this is a folder - choose a particle file inside it")
    kind = _particle_kind(os.path.basename(path))
    out = dict(path=path, exists=True, kind=kind, size=os.path.getsize(path))
    try:
        if kind == "csg":
            info = _cached("csg", path, _csg_info) or {}
            out.update(format="cryoSPARC group (.csg)", count=info.get("count"), title=info.get("title"))
            if info.get("type") and info["type"] != "particle":
                out["warning"] = f"this .csg holds '{info['type']}' items, not particles"
            elif info and not info.get("has_blob"):
                out["warning"] = "no particle images in this group (picks only): use an extraction job's output"
        elif kind in ("cs", "cs-particles"):
            info = _cached("cs", path, _cs_count) or {}
            out.update(format="cryoSPARC dataset (.cs)", count=info.get("count"))
            if info and not info.get("has_blob"):
                out["warning"] = ("no particle images in this .cs (blob/path missing) - if the job has a .csg, "
                                  "choose that instead")
        elif kind in ("star", "star-particles"):
            info = _cached("star", path, lambda p, s: _star_count(p, s, (1 << 30) if exact else (64 << 20))) or {}
            out.update(format="RELION star", count=info.get("count"), approx=info.get("approx", False))
            if info.get("count") is None:
                out["warning"] = "no particle table found in this star file"
        elif kind in ("stack", "mrc"):
            info = _cached("mrc", path, _mrc_info) or {}
            out.update(format="MRC stack" if kind == "stack" else "MRC file", count=info.get("count"),
                       box=info.get("box"), apix=info.get("apix"))
            out["note"] = "plain stack: no CTF information"
        else:
            out["error"] = "not a particle file (.star, .cs, .csg, .mrcs or .mrc expected)"
    except PermissionError:
        out["error"] = "permission denied"
    except Exception as e:  # noqa: BLE001 - a peek must never fail the page
        out["error"] = f"could not read: {type(e).__name__}: {e}"
    proj = find_project(os.path.dirname(path))
    if proj:
        out["project"] = proj
    return out


def _is_cs_project(d):
    return os.path.isfile(os.path.join(d, "project.json")) or os.path.isfile(os.path.join(d, "job_manifest.json"))


def _is_relion_project(d):
    if _RELION_JOB.match(os.path.basename(d)):   # job dirs carry their own default_pipeline.star copy
        return False
    if os.path.isfile(os.path.join(d, "default_pipeline.star")):
        return True
    try:
        names = [e.name for e in os.scandir(d) if e.name in _RELION_TYPES and e.is_dir()]
    except OSError:
        return False
    return any(os.path.isdir(os.path.join(d, n, j)) for n in names for j in os.listdir(os.path.join(d, n))[:50]
               if _RELION_JOB.match(j))


def find_project(start, levels=4):
    """The cryoSPARC / RELION project that contains `start` (start itself or up to `levels` parents)."""
    d = os.path.abspath(start)
    for _ in range(levels + 1):
        try:
            if _is_cs_project(d):
                return dict(kind="cryosparc", root=d)
            if _is_relion_project(d):
                return dict(kind="relion", root=d)
        except OSError:
            pass
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return None


def list_dir(path, show_hidden=False, sort="name", ext=""):
    """Directory listing for the file browser: dirs first, then particle-like files, then the rest; capped. sort "time":
    dirs first, then files, each newest first (sorted before the cap, so the newest are never the ones cut off). ext:
    comma-separated endings (".mrc,.map.gz"): only files with one of them (folders all), filtered before the cap;
    the answer's `hidden_files` counts the others."""
    ends = tuple(e.strip().lower() for e in str(ext or "").split(",") if e.strip())
    req = os.path.abspath(os.path.expanduser(path or "~"))
    note, d = None, req
    if os.path.isfile(d):
        d = os.path.dirname(d)
    while not os.path.isdir(d):   # missing: fall back to the nearest existing parent
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    if d != req and not os.path.isfile(req):
        note = f"{req} does not exist; showing {d}"
    crumbs, p = [], d
    while True:
        crumbs.append(dict(name=os.path.basename(p) or p, path=p))
        np_ = os.path.dirname(p)
        if np_ == p:
            break
        p = np_
    out = dict(path=d, parent=os.path.dirname(d) if os.path.dirname(d) != d else None, crumbs=crumbs[::-1],
               home=os.path.expanduser("~"), dirs=[], files=[], truncated=False, note=note,
               selected=req if os.path.isfile(req) else None)
    entries, scanned, n_other = [], 0, 0
    try:
        with os.scandir(d) as it:
            for e in it:
                scanned += 1
                if scanned > SCAN_CAP:
                    out["truncated"] = True
                    break
                if not show_hidden and e.name.startswith("."):
                    continue
                try:
                    is_dir = e.is_dir()
                except OSError:
                    is_dir = False
                if ends and not is_dir and not e.name.lower().endswith(ends):
                    n_other += 1
                    continue
                entries.append((e, is_dir))
    except PermissionError:
        out["error"] = f"permission denied: {d}"
        return out
    except OSError as e:
        out["error"] = f"cannot list {d}: {e.strerror or e}"
        return out
    if sort == "time":
        def _mt(e):
            try:
                return e.stat().st_mtime
            except OSError:
                return 0.0
        entries.sort(key=lambda t: (0 if t[1] else 1, -_mt(t[0]), _natkey(t[0].name)))
    else:
        rank = lambda t: (0 if t[1] else 1 if _particle_kind(t[0].name) else 2, _natkey(t[0].name))  # noqa: E731
        entries.sort(key=rank)
    out["sort"] = "time" if sort == "time" else "name"
    out["hidden_files"] = n_other
    out["total"] = len(entries)
    if len(entries) > LIST_CAP:
        out["truncated"] = True
        entries = entries[:LIST_CAP]
    n_csg = 0
    for e, is_dir in entries:
        try:
            s = e.stat()
            size, mtime = s.st_size, s.st_mtime
        except OSError:
            size, mtime = None, None
        if is_dir:
            hint = ("cryoSPARC job" if _CS_JOB.match(e.name) else "RELION job" if _RELION_JOB.match(e.name)
                    else "RELION job type" if e.name in _RELION_TYPES else None)
            out["dirs"].append(dict(name=e.name, path=e.path, mtime=mtime, hint=hint))
            continue
        kind = _particle_kind(e.name)
        f = dict(name=e.name, path=e.path, size=size, mtime=mtime, kind=kind, particles=False)
        if kind == "csg" and n_csg < 300:   # tiny YAML files: read them for type + count
            n_csg += 1
            info = _cached("csg", e.path, _csg_info)
            if info:
                f.update(count=info["count"], title=info["title"],
                         particles=info["type"] == "particle" and info["has_blob"])
        elif kind == "cs-particles" and n_csg < 300:   # row count from the .npy header only
            n_csg += 1
            info = _cached("cs", e.path, _cs_count)
            f["particles"] = bool(info and info.get("has_blob"))
            if info:
                f["count"] = info["count"]
        elif kind in ("cs-particles", "star-particles", "stack"):
            f["particles"] = True
        out["files"].append(f)
    out["project"] = find_project(d)
    return out


def _json_cached(path):
    return _cached("json", path, lambda p, s: json.load(open(p, encoding="utf-8")))


def _cs_job(root, j):
    """Particle outputs of one cryoSPARC job dir (None if it has none)."""
    jd = os.path.join(root, j)
    try:
        files = os.listdir(jd)
    except OSError:
        return None
    outs = []
    for fn in files:
        if fn.endswith(".csg"):
            info = _cached("csg", os.path.join(jd, fn), _csg_info)
            if info and info.get("type") == "particle":
                outs.append(dict(name=fn, path=os.path.join(jd, fn), count=info["count"], title=info["title"],
                                 format="csg", images=info["has_blob"]))
    if not outs:   # older cryoSPARC: no .csg, take the particle .cs files
        for fn in files:
            if _particle_kind(fn) == "cs-particles":
                info = _cached("cs", os.path.join(jd, fn), _cs_count)
                if info and info.get("has_blob"):
                    outs.append(dict(name=fn, path=os.path.join(jd, fn), count=info["count"], format="cs", images=True))
    if not outs:
        return None
    outs.sort(key=lambda o: (not o["images"], "excluded" in o["name"], "rejected" in o["name"], _natkey(o["name"])))
    meta = _json_cached(os.path.join(jd, "job.json")) or {}
    return dict(job=j, type=meta.get("job_type") or meta.get("type"), status=meta.get("status"),
                title=meta.get("title") or "", outputs=outs)


def _pmap(fn, items):
    """Network file systems answer one metadata request at a time per thread: fan the job dirs out."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(fn, items))


def discover_cryosparc(root):
    try:
        names = [e.name for e in os.scandir(root) if _CS_JOB.match(e.name) and e.is_dir()]
    except OSError as e:
        return dict(kind="cryosparc", root=root, jobs=[], error=f"cannot list {root}: {e.strerror or e}")
    names.sort(key=_natkey, reverse=True)
    jobs = [j for j in _pmap(lambda j: _cs_job(root, j), names) if j]
    proj = _json_cached(os.path.join(root, "project.json")) or {}
    return dict(kind="cryosparc", root=root, title=proj.get("title"), jobs=jobs)


def _relion_outputs(jd):
    try:
        files = os.listdir(jd)
    except OSError:
        return []
    picks, iters = [], {}
    for fn in files:
        low = fn.lower()
        if not low.endswith(".star"):
            continue
        m = re.match(r"^(.*?)_it(\d+)_data\.star$", fn)
        if m:   # keep only the last iteration of each run
            if m.group(1) not in iters or int(m.group(2)) > iters[m.group(1)][0]:
                iters[m.group(1)] = (int(m.group(2)), fn)
        elif low == "particles.star" or low.endswith("_data.star") or low.startswith("particles") \
                or low in ("shiny.star", "join_particles.star"):
            picks.append(fn)
    picks += [fn for _, fn in iters.values()]
    return sorted(picks, key=_natkey)


def discover_relion(root, count_limit=64 << 20):
    jobs = []
    try:
        types = [e.name for e in os.scandir(root) if e.is_dir() and not e.name.startswith(".")
                 and e.name not in _RELION_NO_PARTICLES]
    except OSError as e:
        return dict(kind="relion", root=root, jobs=[], error=f"cannot list {root}: {e.strerror or e}")
    for t in types:
        td = os.path.join(root, t)
        try:
            ents = list(os.scandir(td))
        except OSError:
            continue
        alias = {}
        for e in ents:   # RELION aliases are symlinks next to the jobNNN dirs
            if e.is_symlink():
                alias[os.path.basename(os.path.normpath(os.readlink(e.path)))] = e.name
        def one(e, t=t, alias=alias):
            outs = []
            for fn in _relion_outputs(e.path):
                fp = os.path.join(e.path, fn)
                info = _cached("star-d", fp, lambda p, s: _star_count(p, s, count_limit)) or {}
                if info.get("count"):
                    outs.append(dict(name=fn, path=fp, count=info["count"], approx=info.get("approx", False),
                                     format="star", images=True))
            if not outs:
                return None
            status = next((s.split("_")[-1].lower() for s in ("RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE",
                           "RELION_JOB_EXIT_ABORTED") if os.path.exists(os.path.join(e.path, s))), "running/unknown")
            return dict(job=f"{t}/{e.name}", type=t, status=dict(success="completed", failure="failed").get(status, status),
                        title=alias.get(e.name, ""), outputs=outs, _n=int(e.name[3:]))
        dirs = [e for e in ents if _RELION_JOB.match(e.name) and e.is_dir() and not e.is_symlink()]
        jobs += [j for j in _pmap(one, dirs) if j]
    jobs.sort(key=lambda j: -j.pop("_n"))
    return dict(kind="relion", root=root, jobs=jobs)


def discover(path):
    """Particle outputs of the cryoSPARC / RELION project that contains `path`."""
    path = os.path.abspath(os.path.expanduser(path))
    proj = find_project(path if os.path.isdir(path) else os.path.dirname(path))
    if not proj:
        return dict(kind=None, root=path, jobs=[],
                    error="not inside a cryoSPARC project (Jxx job folders) or a RELION project (Extract/, Class2D/, ...)")
    t0 = time.perf_counter()
    out = discover_cryosparc(proj["root"]) if proj["kind"] == "cryosparc" else discover_relion(proj["root"])
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def project_info(root: str) -> dict:
    """Name, job count and last change of the Celeris project at root (read-only: nothing is created there); {} if
    root is not one."""
    db = os.path.join(root, "project.db")
    if not os.path.isfile(db):
        return {}
    times = []
    for f in (db, db + "-wal"):          # SQLite removes the -wal file when its last connection closes: it can go
        try:                             # between a look and a stat (the project list's "not on disk: project.db-wal")
            times.append(os.path.getmtime(f))
        except OSError:
            pass
    if not times:
        return {}
    out = dict(name=os.path.basename(os.path.normpath(root)), jobs=None, updated=max(times))
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as fh:
            out["name"] = json.load(fh).get("name") or out["name"]
    except (OSError, ValueError):
        pass
    try:
        import sqlite3
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
        try:
            out["jobs"] = int(c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
        finally:
            c.close()
    except Exception:       # noqa: BLE001 - a locked / older catalog: the count is optional
        pass
    return out


_INFO: dict = {}             # root -> (stat key of its files, project_info)
_INFO_RUNNING: dict = {}     # root -> the future looking at it now (one per root: a hung disk holds one thread, not more)
_INFO_POOL: list = []
_INFO_LOCK = threading.Lock()
INFO_BUDGET_S = 2.0          # the project list / browser waits this long for its projects' disks; the rest: "checking"


def _info_key(root: str):
    out = []
    for f in ("project.db", "project.db-wal", "project.json"):
        try:
            s = os.stat(os.path.join(root, f))
            out.append((s.st_ino, s.st_mtime_ns, s.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def project_info_cached(root: str) -> dict:
    """project_info, read again only when its files changed (three stats instead of a catalog connection and a count
    of its jobs)."""
    root = os.path.abspath(root)
    key = _info_key(root)
    hit = _INFO.get(root)
    if hit is not None and hit[0] == key:
        return hit[1]
    info = project_info(root)
    _INFO[root] = (key, info)
    return info


def project_infos(roots, budget: float = INFO_BUDGET_S) -> dict:
    """{root: project_info} of many roots looked at in parallel, waiting at most budget s: a root whose disk did not
    answer by then gets its last known info, or None (not known yet). The look goes on in the background and the next
    call finds it. On a dashboard with many projects the project list took 36 - 57 s and the browser 45 s while its disk was
    busy, one catalog after the other."""
    from concurrent.futures import ThreadPoolExecutor, wait
    roots = [os.path.abspath(r) for r in roots]
    futs = {}
    with _INFO_LOCK:
        if not _INFO_POOL:
            _INFO_POOL.append(ThreadPoolExecutor(16, thread_name_prefix="project-info"))
        for r in roots:
            f = _INFO_RUNNING.get(r)
            if f is None or f.done():
                f = _INFO_RUNNING[r] = _INFO_POOL[0].submit(project_info_cached, r)
            futs[r] = f
    if futs:
        wait(list(futs.values()), timeout=budget)
    out = {}
    for r, f in futs.items():
        if f.done() and f.exception() is None:
            out[r] = f.result()
        else:
            hit = _INFO.get(r)
            out[r] = hit[1] if hit is not None else None
    return out


def project_dirs(path: str) -> dict:
    """A folder for the project browser: its sub-folders (Celeris projects marked, with name and job count),
    breadcrumbs, and whether the folder itself is a project or empty (where a new project may go)."""
    req = os.path.abspath(os.path.expanduser(path or "~"))
    d, note = req, None
    while not os.path.isdir(d):
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    if d != req:
        note = f"{req} does not exist; showing {d}"
    crumbs, p = [], d
    while True:
        crumbs.append(dict(name=os.path.basename(p) or p, path=p))
        np_ = os.path.dirname(p)
        if np_ == p:
            break
        p = np_
    out = dict(path=d, requested=req, parent=os.path.dirname(d) if os.path.dirname(d) != d else None,
               crumbs=crumbs[::-1], home=os.path.expanduser("~"), note=note, project=project_info_cached(d) or None,
               empty=False, dirs=[], truncated=False)
    try:
        with os.scandir(d) as it:
            ents = []
            for i, e in enumerate(it):
                if i >= SCAN_CAP:
                    out["truncated"] = True
                    break
                ents.append(e)
    except OSError as e:
        out["error"] = f"cannot list {d}: {e.strerror or e}"
        return out
    out["empty"] = not ents
    dirs, projs = [], []
    for e in ents:
        if e.name.startswith("."):
            continue
        try:
            if not e.is_dir():
                continue
        except OSError:
            continue
        if os.path.isfile(os.path.join(e.path, "project.db")):
            projs.append(e.path)
        dirs.append(dict(name=e.name, path=e.path, project=None))
    infos = project_infos(projs)                 # (in parallel, at most INFO_BUDGET_S: a folder of 200 projects on a busy
    for x in dirs:                               # disk read every catalog one after the other: 45 s)
        if x["path"] in infos:
            x["project"] = infos[x["path"]] or dict(name=x["name"], jobs=None, updated=None, pending=True)
    dirs.sort(key=lambda x: (x["project"] is None, _natkey(x["name"])))
    out["truncated"] = out["truncated"] or len(dirs) > LIST_CAP
    out["dirs"] = dirs[:LIST_CAP]
    return out


class Projects:
    """The projects this user has opened, newest first: userprojects.py's one file per user (~/.config/celeris/
    projects.json), shared by every dashboard, cel.open and the CLI. An older dashboard's <workdir>/projects.json is
    merged into it once."""

    def __init__(self, workdir, n=30):
        from . import userprojects
        self.n = n
        self.here = os.path.join(workdir, "projects.json")      # this dashboard's own: the last project opened here
        userprojects.adopt(self.here)

    def add(self, root):
        from . import userprojects
        userprojects.add(root)
        try:                                                    # (atomic: the shared list is the one to switch from)
            r = os.path.abspath(root)
            os.makedirs(os.path.dirname(self.here), exist_ok=True)
            tmp = f"{self.here}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(dict(projects=[dict(root=r, opened=time.time())] +
                               [x for x in self._here() if x.get("root") != r][:self.n - 1]), fh, indent=1)
            pathmap.replace(tmp, self.here)
        except OSError:
            pass

    def _here(self) -> list:
        try:
            with open(self.here, encoding="utf-8") as fh:
                return [x for x in json.load(fh).get("projects", []) if isinstance(x, dict) and x.get("root")]
        except (OSError, ValueError):
            return []

    def last_here(self) -> str | None:
        """The project this dashboard had open last (a restart without --project resumes its live session only,
        never another dashboard's)."""
        h = self._here()
        return h[0]["root"] if h else None

    def forget(self, root):
        from . import userprojects
        userprojects.forget(root)

    def list(self) -> list:
        """Each remembered project with its name, job count and last change (missing ones flagged, not dropped:
        a disk that is not mounted now, or a project on another machine's disk)."""
        from . import userprojects
        xs = userprojects.read()[:max(self.n, 30)]
        infos = project_infos([x["root"] for x in xs])
        out = []
        for x in xs:
            info = infos.get(x["root"])
            if info is None:                     # (its disk did not answer within INFO_BUDGET_S: listed, looked at again
                out.append(dict(x, exists=True, pending=True, name=os.path.basename(os.path.normpath(x["root"])),
                                jobs=None, updated=None))     # by the next call)
            else:
                out.append(dict(x, exists=bool(info), **info))
        return out

    def last_known(self) -> str | None:
        """The most recently opened project known to exist, from what the list last saw (no disk is asked: the
        project browser's start folder)."""
        from . import userprojects
        for x in userprojects.read():
            hit = _INFO.get(os.path.abspath(x["root"]))
            if hit is None or hit[1]:
                return x["root"]
        return None


class Recent:
    """Recently loaded inputs, kept in <workdir>/recent.json so they survive restarts."""

    def __init__(self, workdir, n=15):
        self.fn, self.n, self.lock = os.path.join(workdir, "recent.json"), n, threading.Lock()

    def read(self):
        try:
            with open(self.fn, encoding="utf-8") as fh:
                d = json.load(fh)
            return dict(paths=list(d.get("paths", [])), last_dir=d.get("last_dir"))
        except (OSError, ValueError):
            return dict(paths=[], last_dir=None)

    def _write(self, d):
        tmp = self.fn + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1)
        pathmap.replace(tmp, self.fn)

    def add(self, path, **info):
        with self.lock:
            d = self.read()
            path = os.path.abspath(path)
            d["paths"] = [dict(path=path, t=time.time(), **{k: v for k, v in info.items() if v not in (None, "")})] + \
                         [p for p in d["paths"] if p.get("path") != path]
            d["paths"] = d["paths"][:self.n]
            d["last_dir"] = os.path.dirname(path)
            try:
                self._write(d)
            except OSError:
                pass
            return d

    def remove(self, path):
        with self.lock:
            d = self.read()
            d["paths"] = [p for p in d["paths"] if p.get("path") != path]
            try:
                self._write(d)
            except OSError:
                pass
            return d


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
        self.recent = Recent(workdir)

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


DOCUMENT_TYPES = ("text/html", "image/svg+xml", "application/xhtml+xml", "text/xml", "application/xml")


def host_allowed(host: str) -> bool:
    """A Host header a DNS-rebinding page cannot send: an IP address, localhost (or *.localhost), this machine's
    hostname / FQDN, or a name listed in CELERIS_ALLOWED_HOSTS (comma-separated; '*' allows any)."""
    import ipaddress
    import socket
    h = (host or "").strip().lower()
    if h.startswith("["):                            # [::1]:8765
        h = h[1:h.find("]")] if "]" in h else h[1:]
    elif h.count(":") == 1:
        h = h.rsplit(":", 1)[0]
    if not h:
        return False
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        pass
    # "testserver": Starlette's TestClient (a single-label name: not a domain an attacker can point anywhere)
    if h in ("localhost", "testserver") or h.endswith(".localhost"):
        return True
    extra = {x.strip().lower() for x in os.environ.get("CELERIS_ALLOWED_HOSTS", "").split(",") if x.strip()}
    if "*" in extra or h in extra:
        return True
    try:
        names = {n for n in (socket.gethostname().lower(), socket.getfqdn().lower()) if n}
    except OSError:
        names = set()
    if h in names:
        return True
    return h.endswith(".local") and h[:-len(".local")] in {n.split(".")[0] for n in names}      # mDNS: name.local


# GETs that write into the project or run a computation (downloads made on request): refused when another site's page
# asks (same_site_only), and when nothing names this dashboard (over plain http a browser sends no Sec-Fetch-Site and a
# page can withhold its Referer): the dashboard's own links send a same-origin Referer, a bookmark or a typed address
# Sec-Fetch-Site: none (https, localhost), scripts their X-Celeris-* header
SIDE_EFFECT_GETS = frozenset({"/api/project/jobreport", "/api/project/report/download", "/api/studio/home",
                              "/api/project/starred/images.zip", "/api/project/ctflandscape.csv",
                              "/api/project/flow",                    # (writes report/flow_NNN.png / .svg)
                              "/api/project/projections/atlas",       # (writes the atlas page it lacks)
                              "/api/project/latent/volume"})          # (writes the map at z into data/NNN/latent/)


def guard_write_branch(req, what: str):
    """A GET about to write into the project (a result not made yet; reading one made already needs neither): refused
    in a view-only server (409, access.refuse_in_viewer) and when it names no page of this dashboard (403: as
    SIDE_EFFECT_GETS, applied where the request writes)."""
    from fastapi import HTTPException
    from . import access
    access.refuse_in_viewer(what)
    scheme = getattr(req.url, "scheme", "") or "http"
    if not (req.headers.get("sec-fetch-site") == "none" or change_allowed(req.headers, scheme)):
        raise HTTPException(403, f"{what}: " + (proxy_scheme_hint(req.headers, scheme) or
                                                "a request from another site, or one that names no page of this "
                                                "dashboard (neither Origin nor Referer)"))


# Changes from a script carry a header of the dashboard's own (X-Celeris-Password / -User / -Update / -Client, or any other
# X-Celeris-*): a browser sends such a header to another site only after a CORS preflight, which this server never
# grants, so a page of another site cannot make a request that carries one
SCRIPT_HEADER_PREFIX = "x-celeris-"
TRUSTED_PROXY_ENV = "CELERIS_TRUSTED_PROXY"
_BEHIND_PROXY = [False]                  # main: --base-url (a reverse proxy forwards a path to this dashboard)


def trusted_proxy() -> bool:
    """X-Forwarded-Host names this dashboard: a reverse proxy in front of it says so (CELERIS_TRUSTED_PROXY=1, or
    --base-url, which is served only through one). Without one the header is a client's word and not used."""
    return _BEHIND_PROXY[0] or (os.environ.get(TRUSTED_PROXY_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def _request_scheme(headers, scheme: str, trust: bool):
    """The scheme the browser used: X-Forwarded-Proto when given (a TLS proxy in front, as request_is_https and the
    reverse-proxy note of docs/guide-shared.md), TLS of its own, else plain http; None when unknown (a trusted proxy
    that does not say: its outside may be https)."""
    xfp = (headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    if xfp in ("http", "https"):
        return xfp
    if scheme == "https":
        return "https"
    return None if trust else (scheme or "http")


def _same_origin(url: str, headers, scheme: str = "", trust_proxy: bool | None = None) -> bool:
    """url (an Origin or a Referer) is this dashboard: the same scheme and host:port as the request (its Host, or the
    X-Forwarded-Host of a trusted proxy)."""
    from urllib.parse import urlsplit

    def norm(netloc, sch):
        n = (netloc or "").strip().lower().rsplit("@", 1)[-1]
        for port, s_ in ((":80", "http"), (":443", "https")):
            if n.endswith(port) and sch == s_:
                n = n[:-len(port)]
        return n
    try:
        u = urlsplit(url)
    except ValueError:
        return False
    if u.scheme not in ("http", "https") or not u.netloc:
        return False
    trust = trusted_proxy() if trust_proxy is None else bool(trust_proxy)
    want_scheme = _request_scheme(headers, scheme, trust)
    if want_scheme and u.scheme != want_scheme:
        return False
    want = norm(u.netloc, u.scheme)
    hosts = [headers.get("host") or ""]
    if trust:
        hosts += [x.strip() for x in (headers.get("x-forwarded-host") or "").split(",")]
    return bool(want) and any(h and want == norm(h, u.scheme) for h in hosts)


_PROXY_HINTED: set = set()


def proxy_scheme_hint(headers, scheme: str = "") -> str:
    """When a refused change came from this dashboard's own page through a TLS proxy that does not say so - its Origin
    (else Referer) names this host with https while the request arrived over http without X-Forwarded-Proto -, the
    words that say what is missing (logged once per host); "" otherwise."""
    from urllib.parse import urlsplit
    if (headers.get("x-forwarded-proto") or "").strip() or scheme == "https":
        return ""
    src = (headers.get("origin") or headers.get("referer") or "").strip()
    try:
        u = urlsplit(src)
    except ValueError:
        return ""
    if u.scheme != "https" or not u.netloc:
        return ""
    fixed = dict(headers, **{"x-forwarded-proto": "https"})
    if not _same_origin(src, fixed, "https") or not change_allowed(fixed, "https"):   # (a request that the proxy's
        return ""                                                                   # header would not let through:
    #                                                                                 the plain refusal)
    text = ("this page is https but the dashboard received the request over http: the TLS proxy in front must send "
            "X-Forwarded-Proto (or start the dashboard with --base-url / CELERIS_TRUSTED_PROXY=1)")
    if u.netloc not in _PROXY_HINTED and len(_PROXY_HINTED) < 64:
        _PROXY_HINTED.add(u.netloc)
        logging.getLogger("celeris.webapp").warning("dashboard: changes from %s refused - %s", u.netloc, text)
    return text


def origin_matches(headers, scheme: str = "", trust_proxy: bool | None = None) -> bool:
    """A request's Origin header, when it has one, names this dashboard (_same_origin: scheme, host and port; the
    X-Forwarded-Host of a trusted proxy only). No Origin: True here (a GET's navigation sends none); a change also needs
    change_allowed. Sec-Fetch-Site alone missed pages of the same site: browsers send it only to https and localhost,
    so a page on another port of the same host - or any http server of the same domain - could POST with the
    SameSite=Lax session cookie."""
    o = (headers.get("origin") or "").strip()
    if not o:
        return True
    if o == "null":                                   # sandboxed frames, file: pages, some redirects
        return False
    return _same_origin(o, headers, scheme, trust_proxy)


def change_allowed(headers, scheme: str = "", trust_proxy: bool | None = None) -> bool:
    """A change (POST, PUT, PATCH, DELETE) may go on: never one Sec-Fetch-Site marks as another site's; with an Origin,
    that Origin is this dashboard; without one, a Referer of this dashboard, a browser's Sec-Fetch-Site: same-origin,
    or a header of the dashboard's own (SCRIPT_HEADER_PREFIX: the Python API's, the CLI's and scripts'
    webauth.client_headers(), the pages' X-Celeris-Project). A browser POST with neither Origin nor Referer passed
    before (old browsers, privacy add-ons that strip both)."""
    if headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        return False
    o = (headers.get("origin") or "").strip()
    if o:
        return o != "null" and _same_origin(o, headers, scheme, trust_proxy)
    ref = (headers.get("referer") or "").strip()
    if ref:
        return _same_origin(ref, headers, scheme, trust_proxy)
    if headers.get("sec-fetch-site") == "same-origin":
        return True
    return any(str(k).lower().startswith(SCRIPT_HEADER_PREFIX) and str(v).strip() for k, v in headers.items())


_PEER: dict = {}                 # (client, port, server, port) -> (time, uid): one look per connection and second
PEER_TTL_S = 1.0


def _proc_hex(ip: str, v6: bool) -> str:
    """An address as /proc/net/tcp(6) writes it: each 32-bit word in the host's byte order, in hex."""
    import socket
    import struct
    if not v6:
        return "%08X" % struct.unpack("=I", socket.inet_aton(ip))[0]
    if ":" not in ip:
        ip = "::ffff:" + ip                            # (an IPv4 client of a dual-stack socket)
    return "".join("%08X" % w for w in struct.unpack("=4I", socket.inet_pton(socket.AF_INET6, ip)))


def peer_uid(client: str, cport: int, server: str, sport: int, tables=("/proc/net/tcp", "/proc/net/tcp6")):
    """The OS account (uid) owning the client end of a TCP connection made on this machine, from /proc/net/tcp(6);
    None when it is not found (not Linux, another network namespace, the connection gone)."""
    if os.name != "posix" or not client:
        return None
    key = (client, int(cport or 0), server, int(sport or 0))
    hit = _PEER.get(key)
    if hit is not None and time.monotonic() - hit[0] < PEER_TTL_S:
        return hit[1]
    uid = None
    for path in tables:
        v6 = path.endswith("6")
        try:
            want_l = f"{_proc_hex(client.split('%')[0], v6)}:{int(cport):04X}"
            want_r = f"{_proc_hex(server.split('%')[0], v6)}:{int(sport):04X}" if server else None
        except (OSError, ValueError):
            continue
        try:
            with open(path, encoding="ascii", errors="replace") as fh:
                next(fh, None)
                for line in fh:
                    f = line.split()
                    if len(f) > 7 and f[1] == want_l and (want_r is None or f[2] == want_r):
                        uid = int(f[7])
                        break
        except OSError:
            continue
        if uid is not None:
            break
    if len(_PEER) > 512:
        _PEER.clear()
    _PEER[key] = (time.monotonic(), uid)
    return uid


def web_password(workdir) -> str:
    """The explicit dashboard password: CELERIS_WEB_PASSWORD, else the first line of CELERIS_WEB_PASSWORD_FILE; empty:
    none given (a dashboard then uses this account's generated one, webauth.resolve; other front ends - signing in the
    CLI - read only this)."""
    from .webauth import explicit
    return explicit()


def request_is_https(req) -> bool:
    """Served over https: TLS of its own (--ssl-certfile) or a reverse proxy that says so (X-Forwarded-Proto). A client
    that claims https over plain http only gets a cookie its browser will not send back."""
    if getattr(req.url, "scheme", "") == "https":
        return True
    return (req.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower() == "https"


def add_login(app, workdir, password: str, root_of=None, port: int | None = None, kind: str = "explicit",
              on_login=None):
    """The logins. With a dashboard password: every page and API call needs a session cookie, given by /login for the
    password (or a login link, webauth.py) - a random session id the server keeps (webauth.Sessions: per host and port
    in the user's config folder when the port is known, else in the workdir): sessions outlive a restart, Logout ends
    the one it is sent with, a changed password ends them all, an unused one ends after two weeks. Cookies of before
    (an HMAC of the password with the workdir's .web_key) are taken for webauth.LEGACY_S after the first start of this
    code and exchanged for a session. The cookie is Secure when served over https. Scripts can send the password in an
    X-Celeris-Password header instead. port: in the cookie's name (cookies ignore ports: two dashboards on localhost
    would take each other's). kind explicit / generated: the login page says where a generated password is. A project
    with users (users.py) has logins of its own (root_of(request): the project a request is about): its users'
    sessions pass this check and access.Access applies their rights; the shared password alone does not open such a
    project. /login and /logout are always there (without a password and users, /login goes to the page)."""
    import asyncio
    import hashlib
    import hmac
    import secrets
    import urllib.parse

    from fastapi import Request
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

    from . import access, users, webauth
    from .users_api import login_page

    kf = os.path.join(workdir, ".web_key")
    if password and not os.path.isfile(kf):
        fd = os.open(kf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(secrets.token_hex(32))
    if password:
        with open(kf, encoding="utf-8") as fh:
            key = fh.read().strip().encode()
    else:                                         # (no shared password: no typed name to sign, nothing kept on disk)
        key = secrets.token_hex(32).encode()
    legacy_token = hmac.new(key, password.encode(), hashlib.sha256).hexdigest() if password else ""
    legacy_cookie = "celeris_session"
    cookie = f"celeris_session_{int(port)}" if port else legacy_cookie
    sessions = None
    if password:
        try:
            spath = webauth.session_path(port) if port else os.path.join(workdir, ".web_sessions.json")
        except OSError as e:                      # (a config folder that is not this account's: logins in memory only)
            print(f"WARNING: {e}: the dashboard's logins end when it restarts", flush=True)
            spath = None
        sessions = webauth.Sessions(spath, password, legacy=(kind == "explicit"))
    hint = ("The password was printed where this dashboard was started; <code>celeris web --show-password</code> "
            "prints it again, with a login link." if kind == "generated" else "")
    wrong = asyncio.Lock()

    async def slow():
        """A wrong password costs a second, one at a time: guesses sent side by side wait for each other."""
        async with wrong:
            await asyncio.sleep(1.0)

    def project_root(req):
        try:
            r = root_of(req) if root_of else None
        except Exception:                       # noqa: BLE001 - no project: the shared password's rules
            r = None
        return r if r and users.has_users(r) else None

    def how(req) -> str:
        """session / legacy (a cookie of before, still taken) / header / users / "" (not logged in)."""
        if not password:
            return "open"
        if sessions.valid(req.cookies.get(cookie, "")):
            return "session"
        h = req.headers.get("x-celeris-password", "")
        if h and not req.headers.get("x-celeris-user") and hmac.compare_digest(h.encode(), password.encode()):
            return "header"
        old = req.cookies.get(legacy_cookie, "")
        if old and sessions.legacy_open() and hmac.compare_digest(old.encode("utf-8", "replace"), legacy_token.encode()):
            return "legacy"
        r = project_root(req)                   # a session of the request's project's own users
        if r and access.session_user(r, {k.lower(): v for k, v in req.headers.items()})[0] is not None:
            return "users"
        return ""

    def set_session(r, req, tok):
        r.set_cookie(cookie, tok, max_age=webauth.SESSION_MAX_S, httponly=True, samesite="lax",
                     secure=request_is_https(req))
        if legacy_cookie != cookie:
            r.delete_cookie(legacy_cookie)

    def page(nxt="/project", err="", req=None):
        r = project_root(req) if req is not None else None
        return HTMLResponse(login_page(users.state(r)["project"] if r else "", nxt, err, users_on=bool(r),
                                       shared=bool(password), hint=hint, root=r or ""))

    def safe_next(nxt):
        return nxt if nxt.startswith("/") and not nxt.startswith("//") and "\\" not in nxt else "/project"

    if password:
        @app.middleware("http")
        async def guard(req, call_next):
            if req.url.path in ("/login", "/logout", "/favicon.svg", "/favicon.ico", "/api/ping"):
                return await call_next(req)
            w = how(req)
            if w == "legacy":                   # a cookie of before: this request goes on, with a session of its own
                resp = await call_next(req)
                set_session(resp, req, sessions.new())
                return resp
            if w:
                return await call_next(req)
            if req.headers.get("x-celeris-password"):
                await slow()
            if req.method == "GET" and "text/html" in req.headers.get("accept", ""):
                return RedirectResponse("/login?next=" + urllib.parse.quote(req.url.path + (f"?{req.url.query}" if req.url.query else "")), 303)
            return JSONResponse({"detail": "login required"}, 401)

    async def login_form(req, next: str = "/project", token: str = ""):
        if not password and not project_root(req):
            return RedirectResponse(safe_next(next), 303)
        if token and password:                  # a login link (webauth.py): good once, then a session cookie
            if sessions.use_link(password, token):
                r = RedirectResponse(safe_next(next), 303)
                set_session(r, req, sessions.new())
                return r
            await slow()
            return page(safe_next(next), "This login link was used already or has expired: type the password.", req)
        return page(next, req=req)
    login_form.__annotations__ = {"req": Request, "next": str, "token": str}
    app.get("/login")(login_form)

    async def login(req):
        form = urllib.parse.parse_qs((await req.body()).decode(errors="replace"))
        pw = (form.get("password") or [""])[0]
        nxt = safe_next((form.get("next") or ["/project"])[0])     # (/\\host is //host to a browser)
        root = project_root(req)
        if root:                                # the project's own users
            name = (form.get("user") or [""])[0]
            u = await asyncio.get_running_loop().run_in_executor(None, users.authenticate, root, name, pw)
            if u is None:
                await slow()
                return page(nxt, "Wrong name or password (or this user is disabled).", req)
            if nxt.split("#")[0] == "/project":     # (a dashboard serves several projects: the page shows this one -
                nxt = "/project?project=" + urllib.parse.quote(root, safe="") + nxt[len("/project"):]   # dash.js)
            r = RedirectResponse(nxt, 303)
            r.set_cookie(users.cookie_name(root), users.make_token(root, u), max_age=users.SESSION_DAYS * 86400,
                         httponly=True, samesite="lax", secure=request_is_https(req))
            users.note_login(root, u, req.client.host if req.client else None)
            if on_login is not None:              # (a login typed for this project: the dashboard serves it now, by the
                try:                              # same rules as an open - webapp _auto_open)
                    await asyncio.get_running_loop().run_in_executor(None, on_login, root, req.scope, u)
                except Exception:                 # noqa: BLE001 - the page then says it is not open
                    pass
            return r
        if not password:
            return RedirectResponse(nxt, 303)
        if not hmac.compare_digest(pw.encode(), password.encode()):
            await slow()
            return page(nxt, "Wrong password.", req)
        r = RedirectResponse(nxt, 303)
        set_session(r, req, sessions.new())
        who = " ".join((form.get("name") or [""])[0].split())[:80]
        if who:                                   # the name this session acts under (the audit trail's login): signed
            r.set_cookie(NAME_COOKIE, _sign_name(key, who), max_age=webauth.SESSION_MAX_S, httponly=True,
                         samesite="lax", secure=request_is_https(req))
        else:
            r.delete_cookie(NAME_COOKIE)
        return r
    login.__annotations__ = {"req": Request}      # the module's postponed annotations cannot see this import
    app.post("/login")(login)

    def logout(req):
        r = RedirectResponse("/login", 303)
        if sessions is not None:                  # the session ends here, not only in this browser
            sessions.drop(req.cookies.get(cookie, ""))
            old = req.cookies.get(legacy_cookie, "")
            if old and hmac.compare_digest(old.encode("utf-8", "replace"), legacy_token.encode()):
                sessions.end_legacy()             # (every cookie of before is the same value: none is taken any more)
        r.delete_cookie(cookie)
        if legacy_cookie != cookie:
            r.delete_cookie(legacy_cookie)
        r.delete_cookie(NAME_COOKIE)
        root = project_root(req)
        if root:
            r.delete_cookie(users.cookie_name(root))
        return r
    logout.__annotations__ = {"req": Request}

    def logout_page(req):
        """GET /logout ends nothing (a link or an image of another site would log the browser out): a page whose
        button posts the logout - the dashboard's own Log out buttons post it themselves."""
        import html as _html
        q = f"?{req.url.query}" if req.url.query else ""
        return HTMLResponse('<!doctype html><meta charset="utf-8"><title>Log out - Celeris</title>'
                            '<body style="font-family:sans-serif;margin:3em">'
                            f'<form method="post" action="/logout{_html.escape(q, quote=True)}">'
                            '<button type="submit">Log out of the Celeris dashboard</button></form>',
                            headers={"Cache-Control": "no-store"})
    logout_page.__annotations__ = {"req": Request}
    app.get("/logout")(logout_page)
    app.post("/logout")(logout)
    app.state.name_key = key
    app.state.sessions = sessions
    app.state.session_cookie = cookie
    app.state.login_how = how                 # (the account-wide routes: whether the request holds the dashboard's own login)


NAME_COOKIE = "celeris_name"


def _sign_name(key: bytes, name: str) -> str:
    """name.<HMAC>: the login name of a session, signed with the dashboard's key (a page cannot make one up; anyone
    with the shared password can still type any name at the login - it is the name they gave, not an identity)."""
    import hashlib
    import hmac
    import urllib.parse
    q = urllib.parse.quote(name, safe="")
    return f"{q}.{hmac.new(key, q.encode(), hashlib.sha256).hexdigest()[:32]}"


def login_name(req) -> str:
    """The session's login name (NAME_COOKIE, checked against the dashboard's key), or ""."""
    import hashlib
    import hmac
    import urllib.parse
    key = getattr(getattr(req.app, "state", None), "name_key", None)
    v = req.cookies.get(NAME_COOKIE, "")
    if not key or "." not in v:
        return ""
    q, mac = v.rsplit(".", 1)
    if not hmac.compare_digest(mac.encode(), hmac.new(key, q.encode(), hashlib.sha256).hexdigest()[:32].encode()):
        return ""
    return urllib.parse.unquote(q)


@contextlib.contextmanager
def _bad_request(*errors):
    """In a request handler: these errors (a bad job reference, settings, ...) become a 400 with their message."""
    from fastapi import HTTPException
    try:
        yield
    except errors as e:
        from .errorhelp import request_text
        raise HTTPException(400, request_text(e))      # (a KeyError of a column name says what is missing)


_running = []                            # one stop function per create() of this process
REPLACED: set = set()                    # pids of dashboards this start ended (--replace): their served projects come back
REPLACED_ENV = "CELERIS_REPLACED_PIDS"


def stop_background(timeout: float = 10.0):
    """End the background loops (queue, previews, live ticks, catalog closer) of every dashboard this process created.
    A served dashboard lives as long as its process and never calls this. Tests do (tests/conftest.py): a loop left
    running follows the environment of whichever test comes next, and the queue's forget_other_tickets drops that
    test's tickets from its ledger."""
    while _running:
        _running.pop()(timeout)


_FOUND: dict = {}               # _scheduler_commands: PATH -> (time, found)
_FOUND_LOCK = threading.Lock()
FOUND_TTL_S = 600


def _scheduler_commands() -> dict:
    """{kind: {command: on PATH}} for the cluster kinds (sbatch, bsub, qsub ...). shutil.which over a WSL PATH (54
    /mnt/ folders on the Windows side) took 1.1 s, and every page asks /api/project/lanes: kept per PATH, looked up
    again on a thread after FOUND_TTL_S (a scheduler installed meanwhile shows on the next visit after that)."""
    import shutil
    from . import lanes
    path = os.environ.get("PATH", "")

    def look():
        f = {k: {c: shutil.which(c) is not None for c in lanes.kind_commands(k)} for k in lanes.KINDS}
        with _FOUND_LOCK:
            _FOUND[path] = (time.time(), f)
        return f
    with _FOUND_LOCK:
        have = _FOUND.get(path)
    if have is None:
        return look()
    if time.time() - have[0] > FOUND_TTL_S:
        with _FOUND_LOCK:
            _FOUND[path] = (time.time(), have[1])       # one refresh at a time
        threading.Thread(target=look, daemon=True, name="celeris-which").start()
    return have[1]


def create(workdir, project_dir=None, password: str = "", host: str = "127.0.0.1", served: bool = False,
           view_only: bool = False, port: int | None = None, password_kind: str = "explicit", *,
           owner_url: str = "", previous_dashboard: dict | None = None):
    """The app. host: where it listens; served: started by main(), so it can check for updates and restart itself (selfupdate.py).
    view_only: a viewer of the project (render.py's temporary server for GET /view): no queue, preview, live-session loops
    and nothing written into the project (3D payloads cached in memory only; the user's project list untouched).
    port: the port it serves on (its session cookie's name and session file, add_login); password_kind: explicit /
    generated (webauth.resolve: the login page says where a generated one is). owner_url is the serving address saved
    in catalog claims. previous_dashboard identifies the prior process before startup overwrites its record."""
    from fastapi import Body, FastAPI, Header, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from .filesend import SnapshotFileResponse      # (its Content-Length = the bytes it sends: filesend.py)

    from . import selfupdate
    from .optimize import apply as apply_settings
    from .optimize import optimize
    from .session import Session

    wake = threading.Event()             # (the queue's: runs at the next pass)
    end_loops = threading.Event()        # (ends the loops below: stop_background)
    live_wake = threading.Event()
    restarted = selfupdate.take_restart_state()
    if restarted:                        # the update's exec: the job processes are still this pid's children, and a zombie reads as alive
        selfupdate.adopt_children(lambda pid: wake.set())
        if restarted.get("project"):     # the project that was open, which may not be the command line's
            project_dir = restarted["project"]

    app = FastAPI(title="Celeris")
    st = App(workdir)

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

    @app.get("/")
    def index():
        """The dashboard is the project page (2D classification is a Class2D job there)."""
        from fastapi.responses import RedirectResponse
        return RedirectResponse("/project")

    @app.get("/web/plotly.js")
    def plotly_js():
        """Plotly for the interactive figures: the copy inside the Python plotly package when installed (offline),
        else the CDN."""
        try:
            import plotly
            path = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
            if os.path.isfile(path):
                with open(path, "rb") as fh:
                    return Response(fh.read(), media_type="text/javascript",
                                    headers={"Cache-Control": "max-age=86400"})
        except ImportError:
            pass
        from fastapi.responses import RedirectResponse
        return RedirectResponse("https://cdn.plot.ly/plotly-2.35.2.min.js")

    @app.get("/favicon.svg")
    @app.get("/favicon.ico")
    def favicon():
        """The tab icon (web/icon.svg: the Celeris mark, a particle in its mask on vitreous-ice cyan)."""
        return SnapshotFileResponse(os.path.join(os.path.dirname(__file__), "web", "icon.svg"),
                                    media_type="image/svg+xml", headers={"Cache-Control": "max-age=86400"})

    ping_info = dict(app="celeris", pid=os.getpid(), port=int(port) if port else None)

    @app.get("/api/ping")
    async def api_ping(c: str = ""):
        """Whether this dashboard answers (dashboards.ping: a new start finding this one, an open refused because this
        one serves the project, --open waiting for the server): public, nothing about the project, answered by the
        event loop. c: a challenge - `proof` = HMAC(this dashboard's private record key, c), so a start of this account
        can tell this dashboard from anything else on the port (dashboards.verify); the key is never sent."""
        from . import dashboards
        p = dashboards.proof(c) if c else None
        return JSONResponse(dict(ping_info, proof=p) if p else ping_info, headers={"Cache-Control": "no-store"})

    web_files: dict = {}                # name -> (mtime_ns, size, etag, body, gzipped body)

    def web_module(fn: str, request: Request):
        """The page's script modules (plots.js, volume.js) and its layout stylesheet (layout.css). Kept in memory by
        (mtime, size), sent gzip-compressed with an ETag: a reload asks again (no-cache) and gets 304s. Before, each
        load read 59 files (2.2 MB) from the checkout's disk and sent them whole: seconds on a network file system
        behind an ssh tunnel."""
        name = os.path.basename(fn)
        path = os.path.join(os.path.dirname(__file__), "web", name)
        kind = {".js": "text/javascript", ".css": "text/css", ".json": "application/json"}.get(os.path.splitext(name)[1])
        if kind is None:
            raise HTTPException(404, fn)
        try:
            st = os.stat(path)
        except OSError:
            raise HTTPException(404, fn)
        ent = web_files.get(name)
        if ent is None or ent[0] != st.st_mtime_ns or ent[1] != st.st_size:
            import gzip
            import hashlib
            with open(path, "rb") as fh:
                body = fh.read()
            ent = (st.st_mtime_ns, st.st_size, '"' + hashlib.sha1(body).hexdigest()[:20] + '"', body,
                   gzip.compress(body, 6, mtime=0))
            web_files[name] = ent
        # one ETag per representation (the gzip body's is the plain one's + "-gz"): with one tag for both, a browser could
        # revalidate a cached body of one encoding against the other's 304 (strong ETags name the bytes)
        gz = "gzip" in (request.headers.get("accept-encoding") or "")
        tag = ent[2][:-1] + '-gz"' if gz else ent[2]
        head = {"Cache-Control": "no-cache", "ETag": tag, "Vary": "Accept-Encoding"}
        # (If-None-Match compares weakly: a W/ prefix - a proxy's weakened validator - still matches, RFC 9110 13.1.2)
        inm = [t.strip() for t in (request.headers.get("if-none-match") or "").split(",")]
        if "*" in inm or tag in [t[2:] if t.startswith("W/") else t for t in inm]:
            return Response(status_code=304, headers=head)
        if gz:
            return Response(ent[4], media_type=f"{kind}; charset=utf-8", headers=dict(head, **{"Content-Encoding": "gzip"}))
        return Response(ent[3], media_type=f"{kind}; charset=utf-8", headers=head)
    from fastapi import Request as _WebRequest
    web_module.__annotations__ = {"fn": str, "request": _WebRequest}      # (postponed annotations: see login)
    app.get("/web/{fn}")(web_module)

    # ------------------------------------------------------------------ Celeris projects (jobs/, data/, project.db)
    # One dashboard serves several projects at once (`serving`: root -> _Served). Each tab keeps its own project (dash.js
    # sends it: X-Celeris-Project, ?project=), resolved per request (`req_root`, the middleware `which_project`); a
    # request naming none acts on the most recently opened one (`_default_root`: MCP / celeris.api clients over HTTP, old
    # pages, curl). A project joins when a page opens it (`_serve`: claimed first, as one open always was) and leaves when
    # no page has asked about it for PROJECT_KEEP_S and it has no queued / waiting / running job and no running Live
    # session (`_sweep_served`), or when closed (`/api/project/close`); the most recently opened one stays. The queue,
    # the Live ticks and the catalog's care run for every served project; previews only for those a page looks at.
    MAX_PROJECTS = max(1, int(os.environ.get("CELERIS_MAX_PROJECTS") or 8))
    PROJECT_KEEP_S = float(os.environ.get("CELERIS_PROJECT_KEEP_S") or 600)
    proj_state = dict(view_only=bool(view_only))  # dashboard-wide: view_only, jobs_per_gpu (this dashboard's own while
    if "jobs_per_gpu" in restarted:               # the GPU ledger is off: machine-wide otherwise)
        proj_state["jobs_per_gpu"] = int(restarted["jobs_per_gpu"])
    _auto0 = restarted.get("auto_select", False)  # (a bool from an older dashboard's restart: its one project's)

    class _Served:
        """A served project's own state: the jobs this process waits for (runs), the class gallery's auto Select,
        when a request last named it (asked) or showed it to someone (viewed: previews), its CPU light job, the queue's
        starts under way (starting) and whether it is leaving (no new start then: _launch_served / _leave)."""

        def __init__(self, root):
            self.root, self.runs, self.light = root, {}, None
            self.starting, self.leaving = 0, False
            self.auto_select = bool(_auto0.get(root, False) if isinstance(_auto0, dict) else _auto0)
            self.asked = self.viewed = time.monotonic()

    serving: dict = {}                            # root -> _Served (changed only under switch_lock)
    order: list = []                              # served roots, the most recently opened last
    gens: dict = {}                               # root -> generation: +1 when it joins or leaves and when a project
                                                  # made anew at its folder replaces its Project (_OpenScope)
    closed: dict = {}                             # root -> time closed by hand: a page's poll does not open it again
    _UNPINNED = object()                          # (req_root outside a request: _cur_root asks _default_root)
    req_root = contextvars.ContextVar("celeris_request_project", default=_UNPINNED)
    projects = Projects(workdir)
    from . import dashboards
    served_host = socket.gethostname() if port else ""
    served_file = os.path.join(workdir, f"served-{dashboards._host_tag()}-{int(port)}.json") if port else ""
    start_roots, start_live = [], set()          # opened at the start, the most recent last; a live session's
    migrate_legacy = False
    if not view_only:                             # a restart brings back every served project with work (the state of an
        _cands = list(restarted.get("projects") or [])     # update's restart; this host and port's record: --replace, a crash)
        try:
            try:
                with open(served_file, encoding="utf-8") as fh:
                    _rec = json.load(fh)
            except FileNotFoundError:
                if not port:
                    raise
                with open(os.path.join(workdir, f"served-{int(port)}.json"), encoding="utf-8") as fh:
                    _rec = json.load(fh)
                if "host" not in _rec:
                    # An old recovery file can belong to another host on shared storage.
                    _prior = previous_dashboard if previous_dashboard is not None else dashboards.recovery_record(port)
                    _pid = int(_rec.get("pid") or 0)
                    _same_workdir = _prior.get("workdir") and (
                        os.path.normcase(os.path.realpath(_prior["workdir"])) == os.path.normcase(os.path.realpath(workdir)))
                    if (_pid <= 0 or _pid != int(_prior.get("pid") or 0) or not _same_workdir
                            or float(_rec.get("time") or 0) < float(_prior.get("time") or 0)):
                        _rec = {}
                elif _rec.get("host") != served_host:
                    _rec = {}
            _gone = REPLACED | {int(x) for x in (os.environ.get(REPLACED_ENV) or "").split(",") if x.isdigit()}
            if not _rec.get("clean") or int(_rec.get("pid") or 0) in _gone:     # (an unclean end, or --replace of it)
                _cands += [r for r in _rec.get("projects", []) if isinstance(r, str)]
                migrate_legacy = bool(_rec and "host" not in _rec)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        for r in _cands:
            r = os.path.abspath(r)
            if r not in start_roots and os.path.isfile(os.path.join(r, "project.db")):
                start_roots.append(r)
    if project_dir:
        r = os.path.abspath(project_dir)
        start_roots = [x for x in start_roots if x != r] + [r]
        if not view_only and os.path.isfile(os.path.join(r, "project.db")):     # (a viewer adds nothing to the
            projects.add(r)                                                      # user's project list)
    elif not view_only:                           # restarted during a live session: its project opens by itself, so
        last = projects.last_here()                     # the session goes on ticking without a page open
        try:
            with open(os.path.join(last, "live.json"), encoding="utf-8") as fh:
                from . import catalogdb
                if any(s.get("state") == "running" for s in json.load(fh).get("stages", {}).values()) and \
                        not catalogdb.other_dashboard(last) and os.path.abspath(last) not in start_roots:
                    start_roots.append(os.path.abspath(last))     # (not when another dashboard serves it)
                    start_live.add(os.path.abspath(last))
                    print(f"[live] the live session of {last} goes on")
        except (OSError, ValueError, TypeError):
            pass

    # asleep: no page has asked anything for SLEEP_AFTER_S (a hidden tab's polls do not count: dash.js sends
    # X-Celeris-Hidden). Asleep, the dashboard does no work for its pages - no previews made (micview / tomoview warm),
    # its caches of the project's rows, summaries, listings and values dropped, its catalog connection closed - while
    # the queue, the cluster lanes, a live session's ticks and an update's restart go on as before. The first request
    # wakes it. (A dashboard left open on a 1,527-job project with nobody looking used 12 % of a core, mostly previews;
    # asleep 2 %: several dashboards on one workstation each did this.)
    SLEEP_AFTER_S = float(os.environ.get("CELERIS_WEB_SLEEP_S") or 300)
    seen = [time.monotonic()]                    # the last request of a page (or an API client) shown to someone

    def _viewed():
        seen[0] = time.monotonic()

    def _awake() -> bool:
        return time.monotonic() - seen[0] < SLEEP_AFTER_S
    app.state.awake = _awake

    switch_lock = threading.Lock()                       # a change of the served set and its catalog claims, as one
    switch_cv = threading.Condition(switch_lock)         # (a leaving project waits on it for its starts under way)
    prj_cache, prj_lock = {}, threading.Lock()
    prj_making, prj_checked = {}, set()
    prj_made = itertools.count(1)          # root -> lock of the one making its Project; (root, inode) checked

    def _project(root, fresh: bool = False):
        """The Project of a root, made once (Project() runs the catalog's schema script and makes folders: the page
        polls several calls every few seconds). Made again when project.db is another file (a project made anew
        there); None without one. A Project holds only its root and opens a connection per query, so threads share
        it. fresh: project.db looked at now (not the one-second shortcut: _OpenScope's identity)."""
        root = os.path.abspath(root)
        with prj_lock:
            hit = prj_cache.get(root)
        if hit is not None and not fresh and time.monotonic() - hit[2] < 1.0:   # (looked at in the last second: every request
            return hit[1]                                            # of every tab asks)
        try:
            st_ = os.stat(os.path.join(root, "project.db"))
        except OSError:
            return None
        ino = st_.st_ino
        if not st_.st_size and _catalog_gone(root):   # (a 0-byte stub without jobs/ - an older version's, in a deleted
            return None                               # project's folder - is no project: never made into an empty one)
        if hit is not None and hit[0] == ino:
            with prj_lock:
                prj_cache[root] = (ino, hit[1], time.monotonic())
            return hit[1]
        with prj_lock:
            making = prj_making.setdefault(root, threading.Lock())
        with making:                                 # one maker per root: the others wait for it, then take it from the
            with prj_lock:                           # cache (23 opens of one project each made it again, and each
                hit = prj_cache.get(root)            # waited for the others' catalog writes: 54 - 125 s)
            if hit is not None and hit[0] == ino:
                return hit[1]
            prj = _make_project(root)
            prj.made_n = next(prj_made)              # (which Project of the folder: studio_api's task keys)
            if not view_only:                        # a group-shared project: what this dashboard writes stays
                _users.apply_umask(root)             # group-writable (umask 002; users.py)
            with prj_lock:
                if hit is not None:                  # another project at this folder: a new generation (tasks of the
                    gens[root] = gens.get(root, 0) + 1     # old one are not joined, _OpenScope)
                prj_cache[root] = (ino, prj, time.monotonic())
        _after_open(prj, ino)
        return prj

    def _make_project(root):
        """Project(root) without the map catalog's sync (on a thread after: _after_open). Its catalog's quick_check
        first, once per file (a damaged one is recorded, then opens read-only and the page shows the repair banner:
        nothing is written into it meanwhile)."""
        from . import catalogdb, webtasks
        from .project import Project
        webtasks.say("checking the project's catalog")
        if not view_only:                            # (a viewer records nothing in the project, a damaged catalog neither)
            catalogdb.check_on_open(root)
        webtasks.say("reading the project's catalog")
        return Project(root, sync_maps=False, read_only=bool(view_only))     # (a viewer: nothing written into it)

    def _after_open(prj, ino):
        """Once per catalog file, on a thread: the jobs' summaries read into the job list's cache (a dashboard's start
        serves its projects: each is ready for its first click), and, on a thread of its own, the map catalog's sync (mapcatalog.sync: on a
        first open every finished job's map headers are read - minutes on a busy disk, inside the open before; every
        map list syncs it too)."""
        key = (prj.root, ino)
        with prj_lock:
            if key in prj_checked:
                return
            prj_checked.add(key)

        def ahead():
            try:                                      # every job's summary read once now (threads: _summaries), not
                _summaries(prj.root, _rows(prj), sweep=False)     # by the first click on the project (0.9 s for 178
            except Exception:                         # noqa: BLE001 - jobs on a network disk) - the list reads them
                pass                                  # then

        def work():
            from . import catalogdb, mapcatalog
            try:
                if not prj.remote and not catalogdb.migration_pending(prj.db_path) and \
                        not catalogdb.write_refusal(prj.root) and not catalogdb.damaged(prj.root):
                    mapcatalog.sync(prj)
            except Exception as e:                    # noqa: BLE001 - the next open, or a map list, does it again
                st._log(f"[open] {prj.root}: {type(e).__name__}: {e}")
        if not view_only:                             # (a viewer shows no job list; the read-ahead's kept catalog
            # connection put project.db-wal / -shm into the project folder of a view-only server for CAT_IDLE_S; nor
            # does it list maps - view_api resolves map files by job - so it writes no map rows either)
            threading.Thread(target=ahead, daemon=True, name="project-summaries").start()   # (apart: the sync waits
            threading.Thread(target=work, daemon=True, name="project-opened").start()       # for no read-ahead)

    def _default_root():
        """The project of a request that names none: the most recently opened one (None: none served). No lock (the
        middlewares call it on the event loop, and a claim may hold switch_lock on a slow disk): a list read."""
        try:
            return order[-1]
        except IndexError:
            return None

    def _cur_root():
        """The request's project (which_project: the one its page shows), else the most recently opened one."""
        v = req_root.get()
        return _default_root() if v is _UNPINNED else v

    def _served_roots() -> list:
        """The served roots, the most recently opened last (a copy: no lock, as _default_root)."""
        return list(order)

    def _prj(root=None):
        """The request's project (root: another one, served now through _serve and made the most recent). A read never
        changes the served set. Inside a scoped task (webtasks.endpoint scope=_scope): the project the task was checked
        against, never looked up again."""
        if root is None:
            from . import webtasks
            b = webtasks.bound.get()
            if b is not None:
                return b
            webtasks.check_lookup()                  # (tests: a scoped task's own thread must be given its project)
            r = _cur_root()
            if r and r not in serving:                # (closed since the request was checked)
                raise HTTPException(409, f"{r} is not open in this dashboard any more: open it again")
        else:
            r = os.path.abspath(root)
        prj = _project(r) if r else None
        if prj is None:
            raise HTTPException(404, "no Celeris project open (start with --project DIR, or open one)")
        if root:
            _require_served(prj.root, _serve(prj.root, recent=True))
        return prj

    def _require_served(root, st_):
        if st_ == "taken":
            raise HTTPException(409, f"{root} is served by another dashboard on this computer")
        if st_ == "full":
            raise HTTPException(409, _full_text())
        if st_.startswith("failed"):
            raise HTTPException(503, f"{root} could not be claimed for this dashboard ({st_[8:]})")

    def _full_text():
        return (f"This dashboard serves {MAX_PROJECTS} projects at once already (the most it serves: "
                "CELERIS_MAX_PROJECTS). Close one of them first (the project list in the page's header).")

    open_n = itertools.count(1)                    # opens in the order asked (an older open ending later is not the
    opened_at: dict = {}                           # most recent: root -> its newest open's number)
    asked_at: dict = {}                            # root -> the newest number of an open that joined one running
    #                                                (project_open's _joined_open: placed by it, not by the first's)
    asked_lock = threading.Lock()                  # (asked_at's own: a joining request never waits for switch_lock,
    asked_waiting: set = set()                     # which a claim holds up to CLAIM_WAIT_S; roots a thread applies)

    def _asked(root) -> int:
        with asked_lock:
            return asked_at.pop(root, 0)

    def _serve(root, recent: bool = False, seq: int | None = None, *, prepare=None) -> str:
        """A project joins the served set: under switch_lock, claimed first (this dashboard recorded as the project's,
        catalogdb.claim) and served only once the claim is this dashboard's - another dashboard of this machine that
        claimed it first wins ("taken", nothing served). Blocks (callers on the event loop run it on a worker thread:
        `_serve_async`). recent: an explicit open - it becomes the most recent (the project of requests naming none) unless
        an open asked for after it (seq: its number, from open_n) has ended already. "ok" / "taken" / "full"
        (MAX_PROJECTS served, none of them idle) / "failed: why". A tutorial's prepare creates its project only once
        a slot is available, under the lock used to claim that slot."""
        from . import catalogdb
        root = os.path.abspath(root)
        if recent and seq is None:
            seq = next(open_n)

        def place():                                 # (under switch_lock)
            if recent:
                opened_at[root] = max(opened_at.get(root, 0), seq, _asked(root))
                order[:] = sorted(order, key=lambda r: opened_at.get(r, 0))    # (one step: lock-free readers)

        def reopen():
            if prepare is not None:
                prepare()
            closed.pop(root, None)
            place()
            return "ok"

        with switch_lock:
            if root in serving:
                return reopen()
        if len(serving) >= MAX_PROJECTS:              # (an idle one leaves first, if there is one)
            _sweep_served(force_idle=True)
        with switch_lock:
            if root in serving:                      # (joined meanwhile: another request's)
                return reopen()
            if len(serving) >= MAX_PROJECTS:
                return "full"
            if prepare is not None:
                prepare()
            if served and not view_only:
                try:                                     # (claimed now, atomically between the dashboards of this
                    ok, why = catalogdb.claim(root, _catalog_url())     # machine; never served unclaimed)
                except Exception as e:                   # noqa: BLE001 - fail closed
                    ok, why = False, f"{type(e).__name__}: {e}"
                if not ok:
                    return "taken" if why == "taken" else f"failed: {why}"
            serving[root] = _Served(root)
            order.insert(0, root)                    # (a page's first call: the oldest; an open: placed by its number)
            place()
            gens[root] = gens.get(root, 0) + 1
            closed.pop(root, None)
            _note_served()
        st._log(f"[projects] serving {root}" + (f" ({len(serving)} projects)" if len(serving) > 1 else ""))
        return "ok"

    def _leave(root, why: str = "", if_asked_before: float | None = None) -> bool:
        """A project leaves the served set (its claim released: another dashboard may open it now). Under switch_lock.
        if_asked_before (the sweep): only if no request asked about it since that time and it is not the most recent
        one now - looked at again under the lock (an open or a page's call while the sweep weighed it keeps it)."""
        from . import catalogdb
        with switch_lock:
            if root not in serving:
                return False
            if if_asked_before is not None and (serving[root].asked > if_asked_before or order[-1] == root):
                return False
            s_ = serving[root]
            s_.leaving = True                        # (no new start: _launch_served; the ones under way end first)
            t_end = time.monotonic() + 60.0
            while s_.starting > 0 and time.monotonic() < t_end:
                switch_cv.wait(1.0)
            if root not in serving or serving[root] is not s_:
                return False
            if if_asked_before is not None and (s_.asked > if_asked_before or order[-1] == root):
                s_.leaving = False                   # (asked about, or opened, while its starts ended: it stays)
                return False
            serving.pop(root)
            order.remove(root)
            opened_at.pop(root, None)
            _asked(root)
            gens[root] = gens.get(root, 0) + 1
            if served and not view_only:
                try:
                    catalogdb.release(root)
                except Exception:                        # noqa: BLE001
                    pass
            _note_served()
        st._log(f"[projects] {root} closed" + (f" ({why})" if why else ""))
        return True

    def _note_served():
        """(under switch_lock) this dashboard's private record names the projects it serves (dashboards.others)."""
        if served:
            from . import dashboards
            dashboards.note_project(order[-1] if order else None, list(order))

    async def _serve_async(root):
        import anyio
        return await anyio.to_thread.run_sync(lambda: _serve(root))

    def _catalog_gone(root) -> bool:
        """The project at root is gone: no project.db (FileNotFoundError, not any OSError: a passing fault of a network
        mount - ENOTCONN, EIO - must not close a project with running jobs or a Live session) and no jobs/ folder either;
        or a 0-byte project.db without jobs/ (the stub an older version left in a deleted project's folder)."""
        db, jobs = os.path.join(root, "project.db"), os.path.join(root, "jobs")
        try:
            size = os.stat(db).st_size
        except FileNotFoundError:
            size = None
        except OSError:
            return False
        if size:
            return False
        try:
            os.stat(jobs)
            return False
        except FileNotFoundError:
            return True
        except OSError:
            return False

    gone_logged: set = set()

    def _project_or_none(root):
        """_project, None when the project cannot be opened now (its folder deleted or unreadable): a list of several
        projects answers for the others instead of failing as a whole."""
        if _catalog_gone(root):
            return None
        try:
            prj = _project(root)
            gone_logged.discard(root)
            return prj
        except Exception as e:                       # noqa: BLE001
            if root not in gone_logged:              # (once per root: the page polls)
                gone_logged.add(root)
                st._log(f"[projects] {root}: {type(e).__name__}: {e}")
            return None

    def _work_of(root) -> dict:
        """A project's queued, waiting, and running jobs and whether a Live session is running."""
        prj = _project_or_none(root)
        out = dict(running=0, queued=0, waiting=0, live=False)
        if prj is None:
            return out
        try:
            rows = _rows(prj)
            for k in ("running", "queued", "waiting"):
                out[k] = int((rows["status"] == k).sum()) if len(rows) else 0
        except Exception:                            # noqa: BLE001 - not known: kept
            out["running"] = 1
        try:
            from .livesession import running_stages
            out["live"] = bool(running_stages(prj))
        except Exception:                            # noqa: BLE001
            pass
        return out

    def _runs(root) -> dict:
        """The jobs this process started for a served project and waits for (name -> record); a project not served: an
        empty one of its own (before: one dict shared by every such project and never emptied)."""
        s_ = serving.get(os.path.abspath(root)) if root else None
        return s_.runs if s_ is not None else {}

    def _busy(w) -> bool:
        return bool(w["running"] or w["queued"] or w["waiting"] or w["live"])

    def _has_work_to_keep(root) -> bool:
        """Keep projects with work, including tutorials whose workers are still preparing their first jobs."""
        from . import tutorial

        try:
            if tutorial.has_pending_work(root):
                return True
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return _busy(_work_of(root))

    def _sweep_served(force_idle: bool = False):
        """Idle projects no page has asked about for PROJECT_KEEP_S leave. The most recently opened one stays.
        When the set is full, force_idle lets the oldest idle project leave after OTHER_KEEP_S instead."""
        with switch_lock:                            # a project whose folder was moved or deleted under it leaves now
            roots_ = list(serving)                   # (the most recent too; looked at outside the lock: a stat on a
        gone = [r for r in roots_ if _catalog_gone(r)]    # stalled mount must not hold every project switch)
        for r in gone:
            _leave(r, "its catalog is gone: the folder was moved or deleted")
        now = time.monotonic()
        with switch_lock:
            cands = [(s.asked, r) for r, s in serving.items() if order and r != order[-1]]
        for asked, r in sorted(cands):
            if now - asked < (OTHER_KEEP_S if force_idle else PROJECT_KEEP_S):
                continue
            if _has_work_to_keep(r):
                continue
            if _leave(r, "no page asked about it and nothing of it runs or waits", if_asked_before=asked):
                if force_idle:
                    return

    def _batched(f):
        """A handler whose catalog reads share one connection (Project.batch, on the request's project): the Live
        page's polls opened one per query - 6 to 21 a request, ~60 ms each on a Windows drive through WSL."""
        import functools

        @functools.wraps(f)
        def g(*a, **k):
            r = _cur_root()
            prj = _project(r) if r else None
            if prj is None:
                return f(*a, **k)
            with prj.batch():
                return f(*a, **k)
        return g

    NO_PROJECT_PATHS = ("/api/projects", "/api/project/open", "/api/project/close", "/api/project/update")
    TARGET_PATHS = ("/api/project/open", "/api/project/close")      # (their project: ?root=, the one they open / close)
    db_seen: dict = {}                                   # folder -> (monotonic time, has project.db): stats kept 5 s

    def _has_db(root) -> bool:
        """Whether root holds a project.db (served roots: yes, no stat; others looked at once per 5 s - the event
        loop's middlewares ask)."""
        if not root:
            return False
        if root in serving:
            return True
        hit = db_seen.get(root)
        now = time.monotonic()
        if hit is not None and now - hit[0] < 5.0:
            return hit[1]
        ok = os.path.isfile(os.path.join(root, "project.db"))
        if len(db_seen) > 256:
            db_seen.clear()
        db_seen[root] = (now, ok)
        return ok

    def _named(scope, h):
        """The project a request's page names (X-Celeris-Project, percent-encoded: fetch() refuses a header outside
        Latin-1 - a folder named β-gal; or ?project= on image links), as an absolute path, or ""."""
        from urllib.parse import parse_qs
        want = unquote(h.get("x-celeris-project") or "")
        if not want:
            q = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
            want = (q.get("project") or [""])[0]
        return os.path.abspath(want) if want else ""

    def _named_project(req):
        """The project a request's page names, for a project-relative path (/api/browse): its root when served, the
        closed-project answer (409) when not - never the most recent project in its place -, None when it names none."""
        h = {k.lower(): v for k, v in req.headers.items()}
        want = _named(req.scope, h)
        if not want:
            return None
        return want if want in serving else _closed_answer(want, req.scope, h)

    def _query(scope, key) -> str:
        from urllib.parse import parse_qs
        return (parse_qs((scope.get("query_string") or b"").decode("latin-1")).get(key) or [""])[0]

    def _resolve(scope, h):
        """The project a request acts on, without side effects (pin_project, once per request): the project its page
        names on /api/project* (served or, if it has a project.db, the one to open) and on the other /api calls when
        served; else the most recently opened one."""
        path = scope.get("path") or ""
        want = _named(scope, h) if path.startswith("/api/") and not path.startswith(NO_PROJECT_PATHS) else ""
        if want and (want in serving or (path.startswith("/api/project") and _has_db(want))):
            return want
        return _default_root()

    def _pinned(scope, h):
        """The request's project as pin_project fixed it for every layer and the handler (else _resolve: a call
        outside a request)."""
        v = req_root.get()
        return _resolve(scope, h) if v is _UNPINNED else v

    def _subject_root(scope, h):
        """The project a request is about, for its logins and rights (access.Access, add_login's guard, the
        passwordless checks): the request's own project (pinned), except - another project's root a read names
        (/api/project?root=); on /login and /logout the project the page names (?project=); on open / close the project
        opened or closed (?root=: dash.js sends it; none: no project - the dashboard's own rules, and the handler then
        wants the OS account for a project with users); on /api/projects* the page's project when served, else none
        (never the most recent one: its users are not the requester's)."""
        path = scope.get("path") or ""
        if path == "/api/project":
            r = _query(scope, "root")
            if r and _has_db(os.path.abspath(r)):
                return os.path.abspath(r)
        if path in ("/login", "/logout"):
            want = _named(scope, h)
            return want if _has_db(want) else None
        if path in TARGET_PATHS:
            r = _query(scope, "root")
            return os.path.abspath(r) if r and _has_db(os.path.abspath(r)) else None
        if path.startswith("/api/projects"):
            want = _named(scope, h)
            return want if want in serving else None
        if path.startswith("/api/project/update") or path in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
            return None                              # (the dashboard's software and its API description: no project's -
                                                     # its own password or the OS account, never a project's login)
        if path == "/project" or path.startswith(("/web/", "/docs/", "/view")):
            # the page itself and its files: the project it names (?project=, after a project user's login; the page's
            # own address for its files), else one of the served projects with users this browser holds a login of -
            # a project user's browser has no dashboard password
            want = _named(scope, h) or _referer_project(h)
            if want and _has_db(want):
                return want
            for r in list(order):
                if _users.has_users(r) and _access.session_user(r, h)[0] is not None:
                    return r
        return _pinned(scope, h)

    def _referer_project(h) -> str:
        """?project= of the page that asked (Referer of this same dashboard only): the files a page loads while its
        address still names its project."""
        from urllib.parse import parse_qs, urlsplit
        ref = h.get("referer") or ""
        if not ref:
            return ""
        u = urlsplit(ref)
        if u.netloc != (h.get("host") or "") or u.path != "/project":
            return ""
        want = (parse_qs(u.query).get("project") or [""])[0]
        return os.path.abspath(want) if want else ""

    def _update_allowed(req):
        """A change of the dashboard's software (POST /api/project/update*: check, run, restart, setting) - it ends or
        changes every served project's dashboard: with no served project with users, the dashboard's own checks (ran on
        no project); else the dashboard's password, this OS account on this machine (passwordless), or a login with the
        dashboard right in every served project with users. Blocking (peer_uid, session files): a worker thread.
        (True, the project user acting or None) / (False, 401 or 403)."""
        with_users = [r for r in _served_roots() if _users.has_users(r)]
        if not with_users:
            return True, None
        how = getattr(app.state, "login_how", None)
        if password and how is not None and how(req) in ("session", "header", "legacy"):
            return True, None
        if not password:
            hd = {k.lower(): v for k, v in req.headers.items()}
            c, s_ = req.scope.get("client") or ("", 0), req.scope.get("server") or ("", 0)
            if _access.loopback(c[0], hd) and hasattr(os, "getuid"):
                try:
                    if peer_uid(c[0], c[1], s_[0], s_[1]) == os.getuid():
                        return True, None
                except Exception:                    # noqa: BLE001 - not identified: not the account
                    pass
        us = [access_session(r, req) for r in with_users]
        if all(u is None for u in us):
            return False, 401
        if any(u is None or not _users.can(u, "dashboard") for u in us):
            return False, 403
        return True, us[0]

    def _reaches_userless(req) -> bool:
        """The requester passes the dashboard's own checks for a project without users: its password (a session /
        header / a cookie of before), or without one a connection the passwordless checks serve (own_account_only:
        this OS account or root on this machine; network_open: this machine only). Blocking (peer_uid): a thread."""
        how = getattr(app.state, "login_how", None)
        w = how(req) if how is not None else "open"
        if password:
            return w in ("session", "header", "legacy")
        hd = {k.lower(): v for k, v in req.headers.items()}
        c, s = req.scope.get("client") or ("", 0), req.scope.get("server") or ("", 0)
        if not _access.loopback(c[0], hd):
            return not network_open
        if os.environ.get("CELERIS_LOCAL_USERS", "").strip().lower() == "any" or not hasattr(os, "getuid"):
            return True
        try:
            uid = peer_uid(c[0], c[1], s[0], s[1])
        except Exception:                            # noqa: BLE001 - not identified: as own_account_only
            uid = None
        return uid is None or uid in (os.getuid(), 0)

    def _may_see(req, root) -> bool:
        """A served project the requester may see in the project lists: the OS account any, a project with users only
        with a session of its own, one without users when it passes the dashboard's own checks."""
        if _users.has_users(root):
            return access_session(root, req) is not None
        return _reaches_userless(req)

    def access_session(root, req):
        try:
            return _access.session_user(root, {k.lower(): v for k, v in req.headers.items()})[0]
        except Exception:                            # noqa: BLE001 - no valid session
            return None

    def _may_change(req, root) -> bool:
        """Open / close of a project with users: a login of that project with the right to manage the dashboard
        (Access checked it already when the request named the project: ?root=; else looked at here) or the OS account
        running this dashboard; one without users: the dashboard's own checks (passed already: they ran on it when named,
        else on no project at all)."""
        if not _users.has_users(root):
            return True
        u = access_session(root, req)
        if u is not None and _users.can(u, "dashboard"):
            return True
        return _is_account(req)

    def _job_id(root, ref):
        try:
            prj = _project(root)
            return prj.job(int(ref) if str(ref).isdigit() else ref).id if prj else str(ref)
        except Exception:                            # noqa: BLE001 - an unknown reference: its own key
            return str(ref)

    from types import SimpleNamespace
    from . import access as _access
    from . import users as _users
    network_open = not password and host not in ("127.0.0.1", "localhost", "::1")

    def _is_account(req) -> bool:
        """The request comes from the OS account that runs this dashboard - what stopping its other dashboards (and
        seeing their projects) needs, beyond any project role: a login with this dashboard's own password (session,
        header), or, a dashboard without a password, a connection from this machine whose socket this very account
        owns (peer_uid matched: Linux). A peer that cannot be identified - Windows, macOS, a socket not found, a local
        proxy - is not taken for the account: such a dashboard needs its password for these. A
        project user's login alone never is (a co-owner is not the OS account). Blocking (peer_uid reads /proc): call
        it on a worker thread from the event loop."""
        how = getattr(app.state, "login_how", None)
        w = how(req) if how is not None else "open"
        if w in ("session", "header", "legacy"):
            return True
        if w != "open" or network_open or not hasattr(os, "getuid"):
            return False
        c, s = req.scope.get("client") or ("", 0), req.scope.get("server") or ("", 0)
        if any(_users.has_users(r) for r in _served_roots()) or \
                not _access.loopback(c[0], {k.lower(): v for k, v in req.headers.items()}):
            return False
        try:
            return peer_uid(c[0], c[1], s[0], s[1]) == os.getuid()
        except Exception:                                # noqa: BLE001 - not identified: not the account
            return False

    def _may_open(want, scope, h, explicit: bool = False) -> bool:
        """A request naming a project this dashboard does not serve may open it: never from another site, not one
        another dashboard of this machine serves, not one another OS account runs (users.serve_refusal), not one closed
        here by hand (opened again only by an open); on a dashboard serving the network without a password, only from
        this machine. explicit: a login typed for this project (a closed one opens again, as by an open)."""
        from . import catalogdb
        if h.get("sec-fetch-site") in ("cross-site", "same-site") or not os.path.isfile(os.path.join(want, "project.db")):
            return False
        if network_open and not _access.loopback((scope.get("client") or ("", 0))[0], h):
            return False
        if want in closed and not explicit:
            return False
        return not catalogdb.other_dashboard(want) and not _users.serve_refusal(want)

    def _closed_answer(want, scope, h):
        """The 409 for a page whose project this dashboard does not serve and may not open by itself (X-Celeris-
        Project-Closed: the page offers to open it, which says why when it cannot)."""
        from . import catalogdb
        if want in closed:
            why = f"{want} was closed in this dashboard"
        elif os.path.isfile(os.path.join(want, "project.db")) and catalogdb.other_dashboard(want):
            why = f"{want} is served by another dashboard on this computer: open it there"
        else:
            why = f"{want} is not open in this dashboard"
        return JSONResponse({"detail": why, "project": want}, 409, headers={"X-Celeris-Project-Closed": "1"})

    def _auto_open(root, scope, u, explicit: bool = False) -> str:
        """access.Access (on a worker thread): a logged-in user of a project with users this dashboard does not serve -
        that project joins now, once claimed. The refusal's text when it may not, else ""."""
        if root in serving:
            return ""
        if not _may_open(root, scope, {k.decode("latin-1").lower(): v.decode("latin-1")
                                       for k, v in scope.get("headers") or []}, explicit=explicit):
            return f"{root} is not open in this dashboard" + (" (closed here)" if root in closed else "")
        st = _serve(root)
        if st == "taken":
            return f"{root} is served by another dashboard on this computer"
        if st == "full":
            return _full_text()
        if st.startswith("failed"):
            return f"{root} could not be claimed for this dashboard ({st[8:]})"
        return ""

    def _auto_open_needed(root=None, scope=None) -> bool:
        """Access opens a project with users after its login only when it is the page's own project on an /api/project*
        call (which_project's rule) - never the project a read names (/api/project?root=: it stays closed) nor the
        target of an open / close (their handlers decide)."""
        if not root or root in serving:
            return False
        if scope is None:
            return False
        path = scope.get("path") or ""
        if not path.startswith("/api/project") or path.startswith(NO_PROJECT_PATHS):
            return False
        return _named(scope, {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}) \
            == root

    viewer_cache = _access.open_viewer_cache(workdir) if view_only else None   # (its caches: access.cache_path)
    app.state.viewer_cache = viewer_cache
    _access_ctx = SimpleNamespace(app=app, root_of=_subject_root, job_id=_job_id, view_only=bool(view_only),
                                  viewer_cache=viewer_cache,
                                  network_open=network_open, auto_open=_auto_open,
                                  auto_open_needed=_auto_open_needed)
    # the rights of a project's users (access.py): inside the checks below it (host, site, password), outside the
    # handlers and which_project
    app.add_middleware(_access.Access, ctx=_access_ctx)

    # The checks below are one middleware layer: each @app.middleware("http") was a BaseHTTPMiddleware of its own (a
    # task group, memory streams and a task per request and layer), and with eight of them the event loop spent about
    # as long passing a request through them as the handlers' threads spent answering it (py-spy, 16 polling tabs).
    # _http keeps their order: the last one defined is the outermost, as app.middleware would have put it.
    http_chain = []

    def _http(fn):
        http_chain.append(fn)
        return fn

    @app.exception_handler(_access.Refused)
    async def access_refused(req, e):
        return JSONResponse(dict(detail=e.detail, **e.extra), e.status)

    @_http
    async def which_project(req, call_next):
        """The project a request acts on (`req_root`, fixed once per request by pin_project and read by Access, _prj and
        _cur_root): the one its page shows (X-Celeris-Project header, or ?project= on image links) - each tab its own,
        whatever another tab opened -, else the most recently opened one. A page naming a project this dashboard does
        not serve opens it (claimed first, as an open; never from another site's link or image, not one another
        dashboard serves, not one closed here: _may_open) or is refused with 409 X-Celeris-Project-Closed - never
        answered from another project. A project with users is opened by access.Access once its user is known. On /api
        calls outside /api/project* a page's project counts only when served (as before: such calls never opened one).
        The checks of a project not served (files, its owner record, /proc) run on a worker thread."""
        h = {k.lower(): v for k, v in req.headers.items()}
        path = req.url.path
        if path.startswith("/api/project/update") and req.method not in ("GET", "HEAD", "OPTIONS"):
            ok, how = await asyncio.to_thread(_update_allowed, req)
            if not ok:
                return JSONResponse({"detail": "Updating or restarting the dashboard changes every project it serves: it "
                                               "needs the dashboard's own password (or its OS account), or the right to "
                                               "manage the dashboard in every served project with users."
                                     + (" Log in first." if how == 401 else "")}, how)
            if how is not None:                      # (a project user allowed so: the audit trail names them)
                with _audit.acting(login=how["name"], login_id=how["id"], role=how["role"], auth="project_user"):
                    return await call_next(req)
        want = _named(req.scope, h) if path.startswith("/api/project") and not path.startswith(NO_PROJECT_PATHS) else ""
        if want and want not in serving:
            if view_only:                            # (a viewer serves its one project only)
                return await asyncio.to_thread(_closed_answer, want, req.scope, h)
            how = await asyncio.to_thread(_open_check, want, req.scope, h)
            if not isinstance(how, str):
                return how
            if how == "open":
                # (it picks what the queue runs: never another site's). Claimed first, on a worker thread (the lock may
                # wait for another open under way, the claim writes a file); usable only once this dashboard's
                st_ = await _serve_async(want)
                if st_ != "ok":
                    return JSONResponse({"detail": f"{want} is served by another dashboard on this computer: open it "
                                                   "there" if st_ == "taken" else _full_text() if st_ == "full" else
                                         f"{want} could not be claimed for this dashboard ({st_[8:]})",
                                         "project": want}, 409)
        r = _pinned(req.scope, h)
        s_ = serving.get(r) if r else None
        if s_ is not None:                          # (what keeps a project served: a page asking about it)
            s_.asked = time.monotonic()
            if h.get("x-celeris-hidden") != "1":
                s_.viewed = s_.asked
        return await call_next(req)

    def _open_check(want, scope, h):
        """(worker thread) A page's project not served: "open" (this request may open it), "users" (access.Access opens
        it after its login), or the 409 answer."""
        if not _has_db(want) or want in closed:      # (closed by hand: with users too - the page's banner, not
            return _closed_answer(want, scope, h)    # Access's plain refusal)
        if _users.has_users(want):
            return "users"
        if not _may_open(want, scope, h):
            return _closed_answer(want, scope, h)
        return "open"

    def _repeated_selector(scope) -> str:
        """The project selector (?root= / ?project=) a request's query gives twice with different values (the same one
        twice - a link wrapped by withProject twice - is one project), else "": parse_qs here
        reads the first value and FastAPI's scalar argument the last, so a request authorised for one project would
        act on another."""
        from urllib.parse import parse_qs
        q = parse_qs((scope.get("query_string") or b"").decode("latin-1"), keep_blank_values=True)
        return next((k for k in ("root", "project")
                     if len({os.path.abspath(v) if v else "" for v in q.get(k) or ()}) > 1), "")

    class _PinProject:
        """The outermost layer (pure ASGI): the request's project resolved once (_resolve) into `req_root`, so the
        logins, Access, the checks and the handler all see the same project even when another tab opens one meanwhile
        (before, each layer resolved it again: a request authorised against A could act on B)."""

        def __init__(self, app_):
            self.app = app_

        async def __call__(self, scope, receive, send):
            if scope.get("type") != "http":
                return await self.app(scope, receive, send)
            if scope.get("path") == "/api/project/open" and scope.get("method") == "POST":
                scope["celeris.open_seq"] = next(open_n)     # (an open's number as it arrived, before any check:
                # numbered in the handler, after the logins / Access / _may_change looks, an open whose checks took
                # longer than the time to the next open got the later number - the earlier click became the project of
                # requests naming none)
            twice = _repeated_selector(scope)
            if twice:                                # (the checks read the first value, a handler's argument the last:
                body = json.dumps({"detail": f"{twice} given more than once: name one project"}).encode()
                await send({"type": "http.response.start", "status": 400,         # one request, one project)
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode())]})
                return await send({"type": "http.response.body", "body": body})
            h = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
            tok = req_root.set(_resolve(scope, h))
            try:
                return await self.app(scope, receive, send)
            finally:
                req_root.reset(tok)

    @_http
    async def same_site_only(req, call_next):
        """A change asked for by another site's page is refused where the browser says so (Sec-Fetch-Site: sent to
        https and localhost), and a change must name this dashboard's page (Origin, else Referer) or carry a header of
        its own (change_allowed). The session cookie (SameSite=Lax) does not reach cross-site POSTs, but without a password
        (localhost) there is no cookie to withhold, and a POST without a JSON body needs no preflight. The GETs that
        write or compute (SIDE_EFFECT_GETS) follow the same rule: a link, image or top-level navigation from another
        site carries the Lax cookie on GET."""
        scheme = getattr(req.url, "scheme", "") or "http"
        if req.method not in ("GET", "HEAD", "OPTIONS"):
            if not change_allowed(req.headers, scheme):
                h_ = req.headers
                named = h_.get("origin") or h_.get("referer") or h_.get("sec-fetch-site") in ("cross-site", "same-site")
                hint = proxy_scheme_hint(h_, scheme)
                if hint:
                    return JSONResponse({"detail": hint}, 403)
                return JSONResponse({"detail": "a request from another site" if named else
                                     "a change that names no page of this dashboard (neither Origin nor Referer): "
                                     "scripts send webauth.client_headers() (an X-Celeris-* header)"}, 403)
        elif req.url.path in SIDE_EFFECT_GETS and not (
                req.headers.get("sec-fetch-site") == "none" or change_allowed(req.headers, scheme)):
            return JSONResponse({"detail": proxy_scheme_hint(req.headers, scheme) or
                                 "a request from another site, or one that names no page of this dashboard "
                                 "(neither Origin nor Referer)"}, 403)
        return await call_next(req)

    @_http
    async def security_headers(req, call_next):
        """Every answer: not to be framed by another site's page (clicks in a hidden frame are same-origin requests)
        and no content sniffing. A document from the project (an .svg or .html file, a report) is served sandboxed -
        no script, an opaque origin: an SVG of a dataset ran as script on the dashboard's origin."""
        r = await call_next(req)
        h = r.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("X-Frame-Options", "SAMEORIGIN")
        csp = ["frame-ancestors 'self'"]
        ct = (h.get("content-type") or "").split(";")[0].strip().lower()
        if req.url.path.startswith("/api/") and ct in DOCUMENT_TYPES:
            csp.insert(0, "sandbox allow-popups allow-downloads allow-modals")
        old = h.get("content-security-policy")
        h["Content-Security-Policy"] = "; ".join(([old] if old else []) + csp)
        return r

    @_http
    async def known_host_only(req, call_next):
        """Without a password, the API answers only requests addressed to this machine by a name a rebinding attack
        cannot use (host_allowed). A page on another site whose name is re-pointed at 127.0.0.1 (DNS rebinding) is
        'same-origin' to the browser, so Sec-Fetch-Site does not stop it: with any Host accepted it reached purge,
        self-update and the file browser. With a password the session cookie belongs to the real name."""
        if not password and req.url.path.startswith("/api") and not host_allowed(req.headers.get("host", "")) and \
                not _users.has_users(_subject_root(req.scope, {k.lower(): v for k, v in req.headers.items()}) or ""):
            # (a project with users: its logins guard it - access.Access, on the same project)
            return JSONResponse({"detail": "this dashboard has no password and answers only localhost, an IP address or "
                                           "this machine's name; add other names to CELERIS_ALLOWED_HOSTS (comma-"
                                           "separated) or start it with --password-file"}, 403)
        return await call_next(req)

    @_http
    async def own_account_only(req, call_next):
        """Without a password, a connection from this machine is served only to the dashboard's own OS account (or
        root): on a shared workstation every account can connect to 127.0.0.1, and the dashboard acts as its user -
        jobs, file browser, a lane's commands. The connecting socket's
        owner is read from /proc/net/tcp(6) (Linux; elsewhere, or a socket not found there - another network namespace
        - nothing is refused). CELERIS_LOCAL_USERS=any turns it off."""
        if not password and not _users.has_users(_subject_root(req.scope, {k.lower(): v for k, v in req.headers.items()})
                                                 or ""):
            import asyncio
            c, s = req.scope.get("client") or ("", 0), req.scope.get("server") or ("", 0)
            uid = await asyncio.to_thread(peer_uid, c[0], c[1], s[0], s[1]) if c and _access.loopback(c[0]) else None
            if uid is not None and uid not in (os.getuid(), 0) and \
                    os.environ.get("CELERIS_LOCAL_USERS", "").strip().lower() != "any":
                return JSONResponse({"detail": "this dashboard has no password and serves only its own OS account; "
                                               "another account on this machine connected: start it with "
                                               "--password-file to share it"}, 403)
        return await call_next(req)

    changing = [0]                      # requests that change something, in progress (an update's restart waits for them)
    draining = [False]                   # an update's restart is waiting for them: no new ones start

    @_http
    async def count_changes(req, call_next):
        if req.method in ("GET", "HEAD", "OPTIONS"):
            return await call_next(req)
        if draining[0]:
            return JSONResponse({"detail": "the dashboard is restarting for an update: try again in a few seconds"}, 503)
        changing[0] += 1
        try:
            return await call_next(req)
        finally:
            changing[0] -= 1

    from . import audit as _audit
    if not view_only:                    # (render.py's in-process viewer leaves its caller's front end as it is)
        _audit.set_default("dashboard", overwrite=False)

    @_http
    async def audit_actor(req, call_next):
        """Who a request acts for, for the audit trail (audit.acting): the dashboard, its session's login name, the
        browser's address."""
        with _audit.acting(frontend="dashboard", login=login_name(req) or None,
                           client=req.client.host if req.client else None):
            return await call_next(req)

    threads_raised = set()

    @_http
    async def log_slow(req, call_next):
        """A request answered after SLOW_REQUEST_S or more: one line in the dashboard's output (path, without the query's
        values), so a slow page can be traced to its call. Every request but a hidden tab's poll (X-Celeris-Hidden)
        keeps the dashboard awake (SLEEP_AFTER_S). The first request of an event loop raises its thread pool
        (webtasks.REQUEST_THREADS)."""
        t0 = time.perf_counter()
        if req.headers.get("x-celeris-hidden") != "1":
            _viewed()
        from . import webtasks
        webtasks.polls.set(req.headers.get("x-celeris-tasks") == "1")
        loop = id(asyncio.get_running_loop())
        if loop not in threads_raised:
            threads_raised.add(loop)
            webtasks.raise_request_threads()
        from . import webtiming
        rec, tok = webtiming.begin()                 # (the handler's named steps: Server-Timing, webtiming.py)
        resp = None
        try:
            resp = await call_next(req)
            return resp
        finally:
            dt = time.perf_counter() - t0
            webtiming.end(tok)
            if resp is not None:
                try:
                    resp.headers["Server-Timing"] = webtiming.header(rec, dt)
                except Exception:                    # noqa: BLE001 - the answer goes out without it
                    pass
            if dt >= SLOW_REQUEST_S:
                q = ",".join(sorted(req.query_params.keys()))
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [slow] {dt:.1f} s {req.method} {req.url.path}"
                      + (f" ({q})" if q else "")
                      + (f" [{webtiming.header(rec, dt)}]" if webtiming.printing() and rec else ""), flush=True)

    async def http_checks(req, call_next):
        async def at(i, r):
            return await (call_next(r) if i < 0 else http_chain[i](r, lambda rr: at(i - 1, rr)))
        return await at(len(http_chain) - 1, req)
    from starlette.middleware.base import BaseHTTPMiddleware
    app.add_middleware(BaseHTTPMiddleware, dispatch=http_checks)

    @app.exception_handler(KeyError)
    async def no_such_job(req, e):
        """A job that is not in the catalog (Project.job): a 404 with its message for every endpoint; other KeyErrors
        stay errors."""
        if e.args and isinstance(e.args[0], str) and e.args[0].startswith("no job "):
            return JSONResponse({"detail": e.args[0]}, 404)
        raise e

    @app.exception_handler(FileNotFoundError)
    async def not_on_disk(req, e):
        """A job's file that is not there (purged stacks or micrographs, a project copied without its data folder): a
        404 that says which file, not a server error."""
        name = os.path.basename(str(e.filename or "")) or str(e)
        return JSONResponse({"detail": f"not on disk: {name} (purged, moved or not copied)"}, 404)

    # added last: the outermost check, before the ones above (the shared password's; /login, /logout always)
    add_login(app, workdir, password, root_of=lambda req: _subject_root(req.scope, {k.lower(): v for k, v in req.headers.items()}),
              port=port, kind=password_kind, on_login=lambda root, scope, u: _auto_open(root, scope, u, explicit=True))
    app.add_middleware(_PinProject)                     # (outermost: the request's project, once - see _PinProject)

    def _in_project(prj, rel):
        """A file of the project by its path relative to the root, else 404 (403: a catalog file the user may not read):
        filesend.project_file - the path as written and as resolved through its links inside the project, or inside
        data the project linked or imported (a job or data folder that is a link to another disk is still served; a
        link to anything else is not). Returns the path as written (the job and its data folder are found from it)."""
        from .filesend import project_file
        full, _real = project_file(prj.root, rel)
        if not os.path.isfile(full):
            raise HTTPException(404, rel)
        return full

    def _small(summ):
        return {k: v for k, v in (summ or {}).items() if not isinstance(v, (list, dict))}

    summ_cache, summ_lock = {}, threading.Lock()
    summ_sweep = collections.Counter()               # per root: where the slow re-check of idle jobs is
    SUMM_ACTIVE = ("running", "queued", "waiting")
    SUMM_RECENT_S, SUMM_SWEEP, SUMM_RECHECK_S = 120.0, 4, 1.0
    SUMM_PARALLEL_FROM = 16                         # (_summaries: this many files to look at -> the pool's threads)

    def _summaries(root, rows, sweep: bool = True) -> dict:
        """{job id: summary.json} of the catalog rows. The job list is polled every few seconds and a stat() of every
        summary took ~150 ms of 180 per call on a project of 98 jobs on a Windows drive (re-reading them all, ~2 s):
        a job's file is looked at again only when its catalog row changed (`updated`: Project.write_summary and every
        status change bump it), it is running / queued / waiting or changed in the last SUMM_RECENT_S seconds;
        SUMM_SWEEP other jobs per call are re-checked in turn (a file written some other way: seen within a few
        minutes; sweep=False: a job page's call leaves that to the job list's polls). A file is read again only when its
        mtime changed, and looked at (stat) at most every SUMM_RECHECK_S while its row is unchanged: the polls of
        several tabs share one look (a stat per running job per call, beside busy request threads, took ~15 % of the job
        list's time)."""
        now, out = time.time(), {}
        idle = [int(r.id) for r in rows.itertuples() if r.status not in SUMM_ACTIVE]
        with summ_lock:
            k = summ_sweep[root]
            summ_sweep[root] = k + SUMM_SWEEP * sweep
        sweep = {idle[(k + i) % len(idle)] for i in range(min(SUMM_SWEEP, len(idle)))} if sweep else set()
        look = []                                   # (jid, name, updated, cached entry): a stat (and a read) each
        for r in rows.itertuples():
            jid, upd = int(r.id), float(r.updated)
            hit = summ_cache.get((root, jid))       # (name, updated, file key, summary, looked at, (row's updated, when))
            if hit is not None and hit[0] == r.name and hit[1] == upd and jid not in sweep and (
                    now - hit[4] < SUMM_RECHECK_S or r.status not in SUMM_ACTIVE and now - upd > SUMM_RECENT_S):
                out[jid] = hit[3]
            else:
                look.append((jid, r.name, upd, hit))

        def one(it):
            jid, name, upd, hit = it
            p = os.path.join(root, "jobs", name, "summary.json")
            try:                                     # (time, size and inode: every write replaces the file, so the
                s_ = os.stat(p)                      # inode tells two writes within one tick of the file system's
                m = (s_.st_mtime_ns, s_.st_size, s_.st_ino)     # clock apart - 1 - 2 s on some network and FAT
            except OSError:                          # drives; the first one's summary stayed for good)
                m = None
            if m is None:
                summ = {}
            elif hit is not None and hit[0] == name and hit[2] == m:
                summ = hit[3]
            else:
                try:
                    with open(p, encoding="utf-8") as f:
                        summ = json.load(f)
                except (OSError, ValueError):        # being written: the last good copy, or nothing; read again
                    old = hit[3] if hit is not None else {}
                    return jid, old, (name, -1.0, None, old, 0.0, (upd, now))
            return jid, summ, (name, upd, m, summ, now, (upd, now))
        # a project's first list (an open, a dashboard's restart) looks at every job: each stat and read waits on the disk
        # (~5 ms a job on a network file system: 0.9 s for 178 jobs), so many are looked at by threads at once
        got = list(_summary_pool().map(one, look)) if len(look) >= SUMM_PARALLEL_FROM else [one(it) for it in look]
        with summ_lock:                             # (the read-ahead thread and the handlers write it: an older look
            for jid, summ, ent in got:              # never replaces a newer one - a later catalog `updated`, or the same
                cur = summ_cache.get((root, jid))   # row looked at later)
                if cur is None or cur[0] != ent[0] or ent[5] >= cur[5]:
                    summ_cache[(root, jid)] = ent
                out[jid] = summ
        return out

    prog_cache, PROG_RECHECK_S = {}, 2.0
    RAIL_PROGRESS = ("MotionCtf", "Pick", "Extract", "DeepPick", "FilamentNet", "TemplateMatch", "Denoise")

    def _rail_progress(root, r, summ):
        """A running job's micrographs (or other steps) done so far, for the rail's line ("123 of 544 micrographs"):
        the loop in its progress.json (progress.Steps: the job process writes it every few seconds) - looked at (one
        stat) at most every PROG_RECHECK_S and read again only when it changed -, else its summary's progress
        (pipeline._refresh: movies_done / movies_to_do, a job in another job's process). Running jobs only."""
        key = (root, int(r.id))
        now, hit = time.time(), prog_cache.get(key)
        if hit is not None and now - hit[0] < PROG_RECHECK_S:
            d = hit[2]
        else:
            p = os.path.join(root, "jobs", r.name, "progress.json")
            try:
                m = os.stat(p).st_mtime_ns
            except OSError:
                m = None
            if m is None:
                d = None
            elif hit is not None and hit[1] == m:
                d = hit[2]
            else:
                try:
                    with open(p, encoding="utf-8") as f:
                        d = json.load(f)
                except (OSError, ValueError):
                    d = hit[2] if hit is not None else None
            prog_cache[key] = (now, m, d)
        out = None
        lp = (d or {}).get("loop") or {}
        if lp.get("n"):
            out = dict(i=int(lp.get("it") or 0), n=int(lp["n"]), label=str(lp.get("label") or ""))
            # the time left once the pace is known (progress.Steps: after a few steps and some seconds)
            if lp.get("left") is not None and out["i"] >= 2 and float(lp.get("elapsed") or 0) >= 20:
                out["left"] = round(float(lp["left"]))
        elif isinstance((summ or {}).get("progress"), dict) and summ["progress"].get("movies_to_do"):
            sp = summ["progress"]
            out = dict(i=int(sp.get("movies_done") or 0), n=int(sp["movies_to_do"]), label="micrographs")
            if sp.get("text"):                       # a live job: in the user's terms (pipeline.live_counts)
                out["text"] = str(sp["text"])
        if d and d.get("stage"):
            lab = dict((x[0], x[1]) for x in d.get("stages") or [] if len(x) >= 2).get(d["stage"])
            if lab:
                out = dict(out or {}, stage=str(lab))
        return out

    cat_conns, cat_lock = {}, threading.Lock()       # Project -> [read connection, lock, last use, prj, snapshot]
    CAT_IDLE_S = 30.0

    cat_reads = itertools.count(1)

    def _rows(prj):
        """prj.jobs() on a read connection kept open while the dashboard is in use (CAT_IDLE_S; one per Project, so a
        project made anew gets a new one): a new connection, its first read and its close took 50 - 80 ms on a
        Windows drive (9p), a read on an open one a few ms. WAL: every read sees what other processes committed. On
        any error the connection is dropped and a new one is used.
        The rows are one snapshot shared by every request, read again only when `PRAGMA data_version` says a commit
        was made since (by any connection: job processes, the queue, this dashboard's handlers - all write through
        connections of their own): with many jobs running and several tabs open every poll read the table under this
        connection's lock, ~30 % of the request threads' time waiting there (scripts/dashboard_load_bench.py). The
        PRAGMA itself is a few microseconds, so every call still sees every commit. Each caller gets its own copy."""
        from . import catalogdb
        with cat_lock:
            ent = cat_conns.get(id(prj))
            if ent is None or ent[3] is not prj:
                ent = cat_conns[id(prj)] = [None, threading.Lock(), 0.0, prj, None]
        with ent[1]:
            try:
                if ent[0] is None:                   # (read-only: nothing is ever written through it)
                    ent[0] = catalogdb.connect(prj.db_path, readonly=True, check_same_thread=False)
                    ent[4] = None                    # (data_version counts per connection)
                ent[2] = time.time()
                ver = ent[0].execute("PRAGMA data_version").fetchone()[0]
                if ent[4] is None or ent[4][0] != ver:     # (data_version, rows, which read: the job list's
                    ent[4] = (ver, prj.jobs(conn=ent[0]), next(cat_reads))     # answer is shared while it holds)
                rows = ent[4][1].copy()
                rows.attrs["snapshot"] = ent[4][2]
                if catalogdb.migration_pending(prj.db_path) or catalogdb.write_refusal(prj.root):   # a WAL catalog
                    # on a network file system waits for a moment with one connection to leave WAL; a repair waits for
                    # every holder of the file to close it: the reader is not kept open meanwhile
                    ent[0].close()
                    ent[0] = ent[4] = None
                return rows
            except Exception:                        # noqa: BLE001 - a fresh connection, as Project does
                if ent[0] is not None:
                    try:
                        ent[0].close()
                    except Exception:                # noqa: BLE001
                        pass
                    ent[0] = None
                ent[4] = None
                return prj.jobs()

    def _read_with(prj, fn):
        """fn(connection) on _rows' kept read connection (a page's extra small read opens none of its own)."""
        from . import catalogdb
        with cat_lock:
            ent = cat_conns.get(id(prj))
            if ent is None or ent[3] is not prj:
                ent = cat_conns[id(prj)] = [None, threading.Lock(), 0.0, prj, None]
        with ent[1]:
            try:
                if ent[0] is None:
                    ent[0] = catalogdb.connect(prj.db_path, readonly=True, check_same_thread=False)
                    ent[4] = None
                ent[2] = time.time()
                return fn(ent[0])
            except Exception:                        # noqa: BLE001 - a fresh connection next time
                if ent[0] is not None:
                    try:
                        ent[0].close()
                    except Exception:                # noqa: BLE001
                        pass
                ent[0] = ent[4] = None
                raise

    asleep = [False]
    OTHER_KEEP_S = 120.0                         # a project not open, asked for this recently, keeps its Project and caches

    def _sleep():
        """Projects not served: their Project, caches and catalog connection go (every 5 s). Falling asleep (see
        SLEEP_AFTER_S): the served projects' caches go too, once - a hidden tab's poll (every 30 s) makes them again and
        they stay until the next sleep, so its polls stay cheap. The queue's own state is not touched."""
        mine = set(_served_roots())
        now = time.monotonic()
        with prj_lock:                               # (a project being opened, or asked for within OTHER_KEEP_S, stays)
            recent = {k for k, h in prj_cache.items() if now - h[2] < OTHER_KEEP_S} | \
                {k for k, lk in prj_making.items() if lk.locked()}
        keep = mine | recent
        if not asleep[0] and not _awake():
            asleep[0] = True
            keep = recent - mine                     # (the queue's own use keeps the served ones recent)
            st._log(f"[sleep] no page has asked anything for {SLEEP_AFTER_S:.0f} s: no previews, caches dropped "
                    "(the queue and a live session go on)")
        with summ_lock:
            for k in [k for k in summ_cache if k[0] not in keep]:
                summ_cache.pop(k, None)
        for k in [k for k in prog_cache if k[0] not in keep]:
            prog_cache.pop(k, None)
        for k in [k for k in values_cache if k[0] not in keep]:
            values_cache.pop(k, None)
        with listing_lock:
            for k in [k for k in listing_cache if k[0] not in keep]:
                listing_cache.pop(k, None)
        for k in [k for k in finals_cache if k not in keep]:
            finals_cache.pop(k, None)
        for k in [k for k in jobs_answer if k not in keep]:
            jobs_answer.pop(k, None)
        with prj_lock:                               # (other projects: made again when opened; the served ones stay)
            for k in [k for k in prj_cache if k not in mine and k not in keep]:
                prj_cache.pop(k, None)
        with cat_lock:
            ents = list(cat_conns.items())
        for k, ent in ents:
            if ent[3].root in keep:
                continue
            with ent[1]:
                if ent[0] is not None:
                    try:
                        ent[0].close()
                    except Exception:                # noqa: BLE001
                        pass
                ent[0] = ent[4] = None
            with cat_lock:
                cat_conns.pop(k, None)

    def _close_idle():
        while not end_loops.wait(5.0):
            if _awake():
                if asleep[0]:
                    asleep[0] = False
                    st._log("[sleep] woken by a request")
            try:
                _sleep()
            except Exception as e:                    # noqa: BLE001 - the loop must keep running
                st._log(f"[sleep] {type(e).__name__}: {e}")
            with cat_lock:
                ents = list(cat_conns.items())
            for k, ent in ents:
                with ent[1]:
                    if ent[0] is not None and time.time() - ent[2] > CAT_IDLE_S:
                        try:
                            ent[0].close()
                        except Exception:            # noqa: BLE001
                            pass
                        ent[0] = ent[4] = None
                with cat_lock:
                    if ent[0] is None and time.time() - ent[2] > CAT_IDLE_S and _project_alive(ent[3]) is False:
                        cat_conns.pop(k, None)

    def _project_alive(prj):
        with prj_lock:
            return any(h[1] is prj for h in prj_cache.values())

    def _background(target, name):
        """A loop of this dashboard: ends on end_loops, see stop_background; also stopped and waited for at the
        interpreter's exit (bgthreads: the previews loop makes pictures with torch, and a thread cut there aborts)."""
        from . import bgthreads
        loops.append(bgthreads.start(target, name=name, stop=lambda: (end_loops.set(), wake.set())))

    loops = []
    _background(_close_idle, "catalog-idle")
    if served:
        threading.Thread(target=_warm_imports, daemon=True, name="warm-imports").start()

    def _view(prj):
        """The project through one catalog read (jobinputs.Cached: job / lineage / ancestor lookups from memory, the
        summaries from _summaries): a page's handlers made a catalog query per lookup, ~40 ms each on a Windows
        drive (the Refine3D page's lineage of 19 jobs: 1 s)."""
        from .jobinputs import Cached
        rows = _rows(prj)
        return Cached(prj, _summaries(prj.root, rows, sweep=False), rows=rows)

    def _job(prj, ref):
        """prj.job(ref) from the catalog snapshot (_rows): the job page's polls (run log, live maps, the Log panel)
        each opened a connection of their own for it. prj.job's rules (number, "004", folder name or path, label: the
        newest); a job not in the snapshot (deleted) through prj.job."""
        from .project import Job
        if isinstance(ref, Job):
            ref = ref.id
        if isinstance(ref, str):
            ref = os.path.basename(ref.rstrip("/"))
            if ref.isdigit():
                ref = int(ref)
        rows = _rows(prj)
        if isinstance(ref, (int, np.integer)):
            hit = rows[rows["id"] == int(ref)]
        else:
            m = re.match(r"^(\d+)_", ref)
            hit = rows[(rows["name"] == ref) | (rows["label"] == ref) | (rows["id"] == (int(m.group(1)) if m else -1))]
        if not len(hit):
            return prj.job(ref)
        r = hit.iloc[-1]
        return Job(int(r["id"]), r["type"], r["name"], r["label"], json.loads(r["params"]), json.loads(r["inputs"]),
                   r["status"], prj.root)

    reap_at, reap_lock = {}, threading.Lock()        # root -> time.monotonic() of the last reap_stale
    REAP_S = 2.0

    def _reap(prj, wait: bool = False):
        """prj.reap_stale() (running jobs whose process died: failed) at most every REAP_S per project, by whichever
        thread comes first; the others go on without it. The job list and the queue's poll each reaped on every call -
        a catalog read and a /proc look per running job, per tab, every 4 s (with 20 jobs running and 16 tabs, ~15 % of
        the request threads' time). wait: the queue's pass, which must see crashed jobs before it places new ones."""
        if view_only or getattr(prj, "read_only", False):     # (a viewer marks no job failed: it writes nothing)
            return
        if not wait and time.monotonic() - reap_at.get(prj.root, -1e9) < REAP_S:
            return
        if not reap_lock.acquire(blocking=wait):
            return
        try:
            if not wait and time.monotonic() - reap_at.get(prj.root, -1e9) < REAP_S:
                return
            prj.reap_stale()
            reap_at[prj.root] = time.monotonic()
        finally:
            reap_lock.release()

    class _OpenScope:
        """webtasks.endpoint's scope: the request's project's identity (its folder and generation) at a request, and at
        the task's start, atomically with the served set's changes, the project itself if it is still that one and still
        served (else 409). The task's handler gets it from _prj (webtasks.bound) and never looks the project up again
        (a switch between a check and a lookup ran /storage/free on the other project). A
        generation changes when the project joins or leaves the served set and when a project made anew at its folder
        replaces it."""

        @staticmethod
        def token():
            r = _cur_root()
            if r:                                    # project.db looked at now (a project made anew at the folder:
                _project(r, fresh=True)              # a new generation at once, not after _project's one second)
            with switch_lock:
                return (os.path.realpath(r) if r else "", gens.get(r, 0) if r in serving else -1, r or "")

        @staticmethod
        def enter(tok):
            """The project of tok, or 409. Its file looked at and its Project made outside switch_lock (a stat of a
            busy disk, a catalog check, another thread's making must not hold a switch); under the lock only compared
            and taken; once more when a switch came in between."""
            r = tok[2] if len(tok) > 2 else ""
            for _ in range(2):
                prj = _project(r, fresh=True) if r else None
                with switch_lock:
                    now = (os.path.realpath(r) if r else "", gens.get(r, 0) if r in serving else -1, r)
                    with prj_lock:
                        hit = prj_cache.get(os.path.abspath(r)) if r else None
                    if now == tuple(tok) and r in serving and prj is not None and hit is not None and hit[1] is prj:
                        return prj
                if now != tuple(tok):
                    break
            if tok[0] and prj is None and now == tuple(tok):
                raise HTTPException(404, "no Celeris project open")
            raise HTTPException(409, "the project was closed or made anew while this was asked: ask again")
    _scope = _OpenScope()
    app.state.open_scope, app.state.project_of, app.state.serve = _scope, _prj, _serve     # (tests)
    app.state.leave, app.state.serving, app.state.sweep_served = _leave, serving, _sweep_served
    app.state.runs_of = _runs                                                                    # (tests)

    from .manualpick_api import router as manualpick_router
    app.include_router(manualpick_router(_prj, scope=_scope))         # the ManualPick job's picker (web/picker.js)
    from .reviewpicks_api import router as reviewpicks_router
    app.include_router(reviewpicks_router(_prj, lambda: _kick(), scope=_scope))   # web/review.js
    from .tomohandpick_api import router as tomohandpick_router
    app.include_router(tomohandpick_router(_prj, lambda: _kick(), scope=_scope))   # tomography hand picking page
    from .importpicks_api import router as importpicks_router
    app.include_router(importpicks_router(_prj, lambda: _kick()))   # the ImportPicks job's preview: Write the picks
    from .filamentpick_api import router as filamentpick_router
    app.include_router(filamentpick_router(_prj, lambda: _kick()))  # the FilamentPick job's page (web/filamentpick.js)
    from .mapscore_api import router as mapscore_router
    app.include_router(mapscore_router(_prj, lambda: _kick()))      # the MapScore job's page (web/mapscore.js)
    from .statepath_api import router as statepath_router
    app.include_router(statepath_router(_prj))          # the StatePathway job's anchor (web/statepath.js)
    from .helspectra_api import router as helspectra_router
    app.include_router(helspectra_router(_prj))         # helical power spectra of a filament Class2D / Extract (web/helspectra.js)
    from .helindex_api import router as helindex_router
    app.include_router(helindex_router(_prj, lambda p: _view(p)))           # HelicalIndex: the symmetry chosen on its page (and HelicalSearch's)
    from .gaincheck_api import router as gaincheck_router
    app.include_router(gaincheck_router(_prj))          # a MotionCtf job's gain card: fixed-pattern check, estimated gain (web/gaincheck.js)
    from .ctflandscape_api import router as ctflandscape_router
    app.include_router(ctflandscape_router(_prj))       # a CtfRefine job's per-particle defocus landscapes (CSV on request)
    from .modelreport_api import router as modelinput_router
    app.include_router(modelinput_router(_prj))         # a RefineModel's input model report, input vs refined (web/modelreport.js)
    from .modelzone_api import router as modelzone_router
    app.include_router(modelzone_router(_prj, lambda: _kick(), scope=_scope))     # editing a refined model: zone refine, tug (web/modeledit.js)
    from .modelstructs_api import router as modelstructs_router
    app.include_router(modelstructs_router(_prj))       # a model page's Structures panel: list, superpose, compare (web/modelstructs.js)
    from .tomoview_api import router as tomoview_router
    app.include_router(tomoview_router(_prj, lambda: _kick()))      # the tomography pages (web/tomoview.js)
    from .placemol_api import router as placemol_router
    app.include_router(placemol_router(_prj))                        # the Place molecules scene (web/placemol.js)
    from .maskedit_api import router as maskedit_router
    app.include_router(maskedit_router(_prj, lambda: _kick()))      # the mask editor (web/maskedit.js)
    from .volproj_api import router as volproj_router
    app.include_router(volproj_router(_prj))            # the Generate projections job's page (web/projections.js)
    from .miclimits_api import router as miclimits_router
    app.include_router(miclimits_router(_prj, lambda: _kick()))     # the micrograph panel's limits (web/miclimits.js)
    from .stars_api import router as stars_router
    app.include_router(stars_router(_prj, lambda: _kick()))         # starred micrographs (stars.py) + the Starred page (web/stars.js)
    from .denoise_api import router as denoise_router
    app.include_router(denoise_router(_prj, lambda: _kick()))       # the viewers' Denoised switch (web/denoiseui.js)
    from .bestmics_api import router as bestmics_router
    app.include_router(bestmics_router(_prj, lambda: _kick()))      # the Best micrographs page (bestmics.py, web/bestmics.js) + quarantines
    from .scratch_api import router as scratch_router
    app.include_router(scratch_router(_prj))            # Project -> Compute & storage, This machine (web/compute.js)
    from .particlestore_api import router as particleformat_router
    app.include_router(particleformat_router(_prj))     # Project -> Compute & storage: the particle-stack format
    from .results_api import router as results_router
    app.include_router(results_router(_prj, _view))     # the Results gallery (web/results.js)
    from .audit_api import router as audit_router
    app.include_router(audit_router(_prj, lambda: password))   # the audit trail, checksums, records, sign-off (web/audit.js)
    from .users_api import router as users_router
    # a project's people (users.py, web/people.js); the first user - the owner - only from this machine or with the
    # dashboard's shared password (anyone reaching a dashboard without one must not take a project over)
    app.include_router(users_router(_prj, lambda req: bool(password) or _access.loopback(
        req.client.host if req.client else "", {k.lower(): v for k, v in req.headers.items()})))
    from .storage_api import router as storage_router
    app.include_router(storage_router(_prj, lambda: _kick(), scope=_scope))       # Project -> Compute & storage, Project storage (web/storage.js)
    from .sample_api import router as sample_router
    app.include_router(sample_router(_prj))             # Project -> Sample, the header chip, the forms' pickers (web/samplepick.js)
    from .empiar_api import router as empiar_router
    app.include_router(empiar_router(_prj))             # the Download from EMPIAR form's look-ups (web/empiar.js)
    from .logview_api import router as logview_router
    app.include_router(logview_router(_prj, lambda p, ref: _job(p, ref)))            # the job page's Log panel by line: index, lines, search (web/logview.js)
    from .issuereport_api import router as issuereport_router
    app.include_router(issuereport_router(_prj, lambda p, ref: _job(p, ref)))        # Report issue: a job's scrubbed report (web/issuereport.js)
    from .workflows_api import router as workflows_router

    def _maybe_prj():                                   # (workflow lists without an open project: built-in + user's)
        r = _cur_root()
        return _project(r) if r and r in serving else None
    app.include_router(workflows_router(_prj, _maybe_prj, lambda: _kick()))   # workflows + delete with what came after (web/workflows.js)

    def _open_project(root, prepare):
        def create_tutorial():
            prepare()
            if _project(root) is None:
                raise HTTPException(404, "Choose a folder with a tutorial project or start in a new folder.")

        _require_served(root, _serve(root, recent=True, prepare=create_tutorial))
        projects.add(root)
    from .tutorial_api import router as tutorial_router, learn_router
    app.include_router(tutorial_router(_open_project))  # tutorial datasets: /api/tutorials/* (web/learn.js)
    app.include_router(learn_router(_prj))              # the Learn panel's state: /api/project/learn* (web/learn.js)

    # the pages, the job list, a job, its log and files, job types, new jobs, citations, presets (webapp_jobs.py)
    _check_rev, _guard_change, finals_cache, jobs_answer, listing_cache, listing_lock = webapp_jobs.add_routes(app,
        _bad_request=_bad_request, _batched=_batched, _catalog_note=lambda root: _catalog_note(root),
        _cur_root=_cur_root, _in_project=_in_project, _job=_job, JOBS_SHARE_S=JOBS_SHARE_S, _kick=lambda: _kick(),
        _lane_hosts=_lane_hosts, _maybe_prj=_maybe_prj, password=password, _prj=_prj, _project=_project,
        RAIL_PROGRESS=RAIL_PROGRESS, _rail_progress=_rail_progress, _read_with=_read_with, _reap=_reap, _rows=_rows,
        _runs=_runs, _scope=_scope, _small=_small, SUMM_ACTIVE=SUMM_ACTIVE, _summaries=_summaries, _view=_view)


    # opening, closing and listing projects and dashboards, background tasks (webapp_open.py)
    webapp_open.add_routes(app, _asked=_asked, asked_at=asked_at, asked_lock=asked_lock,
        asked_waiting=asked_waiting, _bad_request=_bad_request, _busy=_busy, closed=closed, _default_root=_default_root,
        _full_text=_full_text, _is_account=_is_account, _leave=_leave, MAX_PROJECTS=MAX_PROJECTS,
        _may_change=_may_change, _may_see=_may_see, _named=_named, open_n=open_n, opened_at=opened_at, order=order,
        _project=_project, project_dirs=project_dirs, _project_or_none=_project_or_none, projects=projects,
        _query=_query, _serve=_serve, served=served, _served_roots=_served_roots, serving=serving, st=st,
        switch_lock=switch_lock, view_only=view_only, _viewed=_viewed, _work_of=_work_of)

    # final jobs, review, delete, the report, flow, rerun / resume / finalize / follow (webapp_report.py)
    webapp_report.add_routes(app, _bad_request=_bad_request, _check_rev=_check_rev, _kick=lambda: _kick(),
        live_wake=live_wake, _prj=_prj, st=st, wake=wake)

    # ------------------------------------------------------------------ the queue (scheduler.py)
    queue_pass, live_pass = threading.Lock(), threading.Lock()   # held during a pass of the queue / a live tick: an update's
                                                                 # restart must not cut one in two (a job just being started)

    def _kick():
        wake.set()

    def _launch(prj, j, gpus=None, device=None, kind="queue", hold=None, limit=None):
        """Start a queued job in its own process (scheduler.start; it takes over the GPU slots in hold) and wait for it
        on a thread of its own."""
        from .scheduler import process_log, start
        rec = dict(error=None, job=j)

        def work():
            try:
                from .oomguard import tree_rss
                peak, t_start = 0, time.monotonic()
                while True:                           # (its resident memory sampled: an out-of-memory kill's retry
                    try:                              # waits for this much to be free - livesession._oom_wait; every
                        code = proc.wait(timeout=1.0 if time.monotonic() - t_start < 60 else 5.0)   # second in its
                        break                         # first minute: a retry killed seconds in read 1.0 GB at 5 s)
                    except __import__("subprocess").TimeoutExpired:
                        peak = max(peak, tree_rss(proc.pid))
                try:
                    with open(process_log(prj.job(j.id)), errors="replace", encoding="utf-8") as fh:
                        tail = [x.rstrip() for x in fh.readlines()[-12:]   # (not the interpreter's shutdown noise:
                                if "resource_tracker" not in x and "warnings.warn(" not in x][-5:]   # leaked semaphores)
                except OSError:
                    tail = []
                if peak > 1e8:                            # (the peak its next run reserves: pipeline._chain_reserved)
                    try:
                        old_peak = float(prj.job(j.id).params.get("mem_peak_gb") or 0)
                        if peak / 1e9 > old_peak:
                            prj.update_params(prj.job(j.id), mem_peak_gb=round(peak / 1e9, 2))
                    except Exception:                     # noqa: BLE001
                        pass
                if code:                                  # (killed - out of memory, kill -9: its decode workers and
                    try:                                  # the decoded movies it left in /dev/shm go with it)
                        os.killpg(proc.pid, 9)
                    except (OSError, AttributeError):
                        pass
                    try:
                        from .movieio import sweep_shared
                        sweep_shared(pids=[proc.pid], log=st._log)
                    except Exception:                     # noqa: BLE001
                        pass
                took = None
                if prj.job(j.id).status == "running":     # a final status its process handed over (the catalog refused
                    from . import runstate                # it the write: runstate.hand_over) is written, as the reaper
                    took = runstate.take_over(prj, prj.job(j.id))     # does - not "failed" over a run that finished
                if took is None and prj.job(j.id).status == "running":     # died before recording how it ended
                    from .errorhelp import exit_hint
                    from .oomguard import explain
                    h = exit_hint(code)
                    oom = explain(code, prj.job(j.id).params.get("run_oom_kills"))   # (killed while memory ran out)
                    if oom and peak:                  # (never below an earlier kill's: a run killed sooner samples less)
                        old_peak = float(prj.job(j.id).params.get("oom_peak_gb") or 0)
                        prj.update_params(prj.job(j.id), oom_peak_gb=round(max(old_peak, peak / 1e9), 2))
                    try:                              # (only over a row still running: the reaper or a new run of
                        prj.set_status(prj.job(j.id), "failed", dict(prj.summary_of(j), **({"hint": h} if h else {}),
                                       error=(f"{oom} (exit code {code})" if oom else
                                              f"the job's process ended (exit code {code})") + ": " + " | ".join(tail)),
                                       _when=("running",))    # the job wrote its status meanwhile)
                    except ValueError:
                        pass
                if code and prj.job(j.id).status != "cancelled":
                    rec["error"] = f"exit code {code}"
            except Exception as e:                    # noqa: BLE001 - the scheduler must keep running
                st._log(f"[queue] {j.name}: {type(e).__name__}: {e}")
            finally:
                wake.set()                            # the next queued job
        s_ = serving.get(prj.root)
        proc = start(prj, j, auto_select=bool(s_ and s_.auto_select), gpus=gpus, device=device, hold=hold, limit=limit)
        where = "on the CPU" if device == "cpu" else f"on GPU {','.join(map(str, gpus))}" if gpus else ""
        st._log(f"[{kind}] {j.name} started {where} (process {proc.pid})")
        rec["thread"] = threading.Thread(target=work, daemon=True, name=f"job-{j.id}")
        rec["thread"].start()
        _runs(prj.root)[j.name] = rec
        return rec["thread"]

    QUEUE_IDLE_S = 60.0                          # a project with no job queued, waiting or running: a full pass of the
                                                 # queue this often, or when its catalog files change, or when kicked

    def _catalog_stat(root):
        """The catalog's files as they stand (a commit changes the -wal file, or the file itself without WAL)."""
        out = []
        for f in ("project.db", "project.db-wal"):
            try:
                s_ = os.stat(os.path.join(root, f))
                out.append((s_.st_ino, s_.st_mtime_ns, s_.st_size))
            except OSError:
                out.append(None)
        return tuple(out)

    def _scheduler():
        """Runs the queued jobs of every served project, each on the GPUs it asks for (gpus setting) or, for "auto", on
        a free one; as many at once as there are free GPUs (or jobs_per_gpu per GPU when the GPU has memory to spare),
        counting every Celeris job of this machine through its ledger (gpulock.py, scheduler.claim_job: the projects of
        this dashboard share the GPUs as two dashboards' would). With no free GPU, a streaming Class2D still joins its
        running extraction and quick map jobs run on the CPU."""
        from .scheduler import QueueGpuList, forget_other_tickets
        try:
            gpu_list = QueueGpuList()           # nvidia-smi numbers (CELERIS_GPUS / this process's visible GPUs)
        except ValueError as e:                 # (a GPU list it cannot read: said in the log, nothing started)
            print(f"[queue] not started: {e}", flush=True)
            return
        n_gpus = gpu_list.gpus
        said = [""]
        idle = {}                               # root -> (catalog key, time) of its last full pass with no job queued,
        while not end_loops.is_set():           # waiting or running
            kicked = wake.wait(3.0)
            wake.clear()
            if end_loops.is_set():
                break
            queue_pass.acquire()
            try:
                try:                                # (nvidia-smi answering after a start without it: the list again
                    now = gpu_list.now()            # in its numbers, before any claim reads old places as GPUs)
                except ValueError as e:             # (the old places must not be read as nvidia-smi's numbers:
                    if str(e) != said[0]:           # nothing starts until it can; finally lets the pass go)
                        print(f"[queue] waiting: the GPU list could not be read again ({e})", flush=True)
                        said[0] = str(e)
                    continue
                if now != n_gpus:
                    print(f"[queue] nvidia-smi answers now: GPUs {now}", flush=True)
                    n_gpus = now
                roots = _served_roots()
                prjs = [p for p in (_project(r) for r in roots) if p is not None]
                forget_other_tickets(prjs)        # (a project no longer served: nothing here will start its jobs)
                for k in [k for k in idle if k not in roots]:
                    idle.pop(k, None)
                for prj in reversed(prjs):        # (the most recently opened first)
                    try:
                        _queue_one(prj, kicked, n_gpus, idle, prjs)
                    except Exception as e:        # noqa: BLE001 - the scheduler must keep running
                        st._log(f"[queue] {os.path.basename(prj.root)}: {type(e).__name__}: {e}")
                if st.job and not st.job.get("done"):  # the single-dataset 2D API holds the GPU
                    forget_other_tickets(None)
            except Exception as e:                    # noqa: BLE001 - the scheduler must keep running
                st._log(f"[queue] {type(e).__name__}: {e}")
            finally:
                queue_pass.release()

    def _launch_served(prj, j, hold=None, **kw):
        """_launch, only while the project is served and not leaving - looked at under switch_lock, the start itself
        (Popen, catalog writes) outside it with the project's `starting` count up: _leave marks it leaving and waits for
        the count to reach 0 before it gives the claim back, so a close / sweep is never followed by a start from a pass
        that began before (another dashboard may serve it then), and no open, close or scoped task waits behind the
        queue's starts. Not served: the GPU slots taken for it are given back, None."""
        with switch_lock:
            s_ = serving.get(prj.root)
            ok = s_ is not None and not s_.leaving
            if ok:
                s_.starting += 1
        if not ok:
            if hold is not None:
                hold.release()
            return None
        try:
            return _launch(prj, j, hold=hold, **kw)
        finally:
            with switch_cv:
                s_.starting -= 1
                switch_cv.notify_all()
    app.state.launch_served = _launch_served            # (tests)

    def _queue_one(prj, kicked, n_gpus, idle, prjs):
        """One pass of a served project's queue (_scheduler)."""
        from .scheduler import (HOLD, cpu_only, can_ever_start, claim_job, gpus_in_use, machine_jobs_per_gpu, next_job,
                                ready_count, streaming, tidy_tickets)
        root = prj.root
        key0 = _catalog_stat(root)
        last = idle.get(root)
        if not kicked and last is not None and time.monotonic() - last[1] < QUEUE_IDLE_S and last[0] == key0:
            return                                # nothing to start and nothing written since: no pass
        idle.pop(root, None)
        if _catalog_note(root):                   # damaged, being repaired, or written from another machine:
            return                                # nothing is started (its jobs could not record themselves)
        _reap(prj, wait=True)                     # crashed "running" jobs: failed, not blocking the queue
        try:                                      # the audit trail's head kept outside the catalog now and then,
            from . import audit, integrity        # the checksums of new files by a low-priority process
            audit.anchor(prj, why="dashboard", force=False)
            integrity.maybe_start(prj)
        except Exception as e:                    # noqa: BLE001 - the queue must keep running
            st._log(f"[audit] {type(e).__name__}: {e}")
        s_ = serving.get(root)
        try:                                      # cluster lanes: submit what is ready, follow what runs there
            from .cluster import poll as cluster_poll, submit_ready
            submit_ready(prj, log=st._log)
            cluster_poll(prj, log=st._log, auto_select=bool(s_ and s_.auto_select))
        except Exception as e:                    # noqa: BLE001 - the local queue must keep running
            st._log(f"[cluster] {type(e).__name__}: {e}")
        if st.job and not st.job.get("done"):      # the single-dataset 2D API holds the GPU
            return
        tidy_tickets(prj)
        per = machine_jobs_per_gpu(int(proj_state.get("jobs_per_gpu", 1)))
        placed = {}
        from . import gpulock
        others_ = [p for p in prjs if p.root != root] if gpulock.ledger() is None else []
        # (without the machine's ledger: the other served projects' running jobs count on their GPUs too)

        def claim(x):                             # (the job could run now: its slots, or it waits)
            p = claim_job(prj, x, n_gpus, others, per, also=others_)
            if p is not None:
                placed[x.id] = p
            return p is not None
        for _ in range(16):                       # as many queued jobs as there is room for
            with HOLD:                            # (not while the live session queues a movie chain)
                use = gpus_in_use(prj, n_gpus)
                others = max(0, ready_count(prj) - 1)       # jobs ready beside this one (not those still
                                                            # waiting for their inputs)
                j = next_job(prj, accept=lambda x: not cpu_only(x) and can_ever_start(x, use),
                             claim=claim, where="local")
                if j is None:
                    break
                p = placed.pop(j.id)
                if _launch_served(prj, j, gpus=p.gpus, hold=p.hold, limit=p.limit) is None:
                    return
        running = prj.jobs()
        if not running["status"].isin(("queued", "waiting", "running")).any():
            idle[root] = (key0, time.monotonic())     # (key0: a write during this pass is seen next)
        running = [prj.job(int(r.id)) for r in running[running["status"] == "running"].itertuples()]
        if running:                               # a streaming Class2D may join its running extraction
            s2 = None if any(streaming(x) for x in running) else next_job(prj, stream_only=True, where="local",
                                                                          claim=claim)
            if s2 is not None:
                p = placed.pop(s2.id)
                _launch_served(prj, s2, kind="stream", gpus=p.gpus if p.hold is not None else None, hold=p.hold, limit=p.limit)
        lt = s_.light if s_ is not None else None   # (nothing of this project may run: another's holds the GPUs)
        if s_ is not None and (lt is None or not lt.is_alive()):   # one quick map job at a time per project on the
            s3 = next_job(prj, light_only=True, where="local", accept=lambda x: not cpu_only(x))     # CPU (LIGHT_JOBS)
            if s3 is not None:
                s_.light = _launch_served(prj, s3, device="cpu", kind="light")
        for _ in range(8):                        # jobs that never use a GPU (CPU_JOBS: a Select, a Curate, an
            s4 = next_job(prj, light_only=True, where="local",    # ImportMap fetching an EMDB entry) start
                          accept=cpu_only)                         # at once, none waiting for another
            if s4 is None:
                break
            if _launch_served(prj, s4, device="cpu", kind="cpu") is None:
                break

    if not view_only:
        _background(_scheduler, "project-queue")

    def _previews():
        """The preview worker: micrograph previews (micview.warm) of the served projects a page looks at (a request
        shown to someone within SLEEP_AFTER_S), the most recently looked at first, as micrographs come in, so the live
        panel opens each at once; the jobs never wait for it."""
        from .micview import warm
        while not end_loops.wait(3.0):
            if not _awake():                          # (asleep: no page to show them; made when one asks again)
                continue
            now = time.monotonic()
            with switch_lock:
                looked = [s_.root for s_ in sorted(serving.values(), key=lambda x: -x.viewed)
                          if now - s_.viewed < SLEEP_AFTER_S]
            busy = False
            for root in looked:
                prj = _project(root)
                if prj is None:
                    continue
                try:
                    if warm(prj, budget_s=6.0):
                        busy = True
                        break
                    from .tomoview import warm as tomo_warm      # tilt previews and tomogram view volumes
                    if tomo_warm(prj, budget_s=6.0):
                        busy = True
                        break
                except Exception:                     # noqa: BLE001 - the worker must keep running
                    pass
            if not busy:
                end_loops.wait(5.0)

    if not view_only:
        _background(_previews, "previews")
    from . import tables as _tables                  # a page's one-micrograph reads of picks / particle tables: their
    _tables.SHARD_CACHE = max(_tables.SHARD_CACHE, 8)        # shard kept for the next micrograph (tables.SHARD_CACHE)

    # the queue's settings, GPU locks, compute lanes, the machine and its monitor (webapp_lanes.py)
    webapp_lanes.add_routes(app, _bad_request=_bad_request, _batched=_batched, _check_rev=_check_rev,
        _guard_change=_guard_change, _kick=_kick, _prj=_prj, proj_state=proj_state, _reap=_reap, _rows=_rows,
        _scheduler_commands=_scheduler_commands, serving=serving)

    # editing jobs, inputs, curation, cancel / stop, class selection, the Live session's settings (webapp_edit.py)
    webapp_edit.add_routes(app, _bad_request=_bad_request, _batched=_batched, _check_rev=_check_rev,
        _guard_change=_guard_change, _kick=_kick, live_wake=live_wake, _prj=_prj, _scope=_scope)


    def _live():
        """The live sessions' ticks (livesession.tick) of every served project with one: every 10 s while a stage runs;
        new jobs go to the queue."""
        from . import livesession
        while not end_loops.is_set():
            live_wake.wait(10.0)
            live_wake.clear()
            if end_loops.is_set():
                break
            live_pass.acquire()
            try:
                for root in reversed(_served_roots()):
                    try:
                        if root not in serving or not os.path.exists(os.path.join(root, "live.json")):
                            continue
                        prj = _project(root)
                        if prj is None or _catalog_note(root):      # (a damaged catalog / another machine's: no ticks)
                            continue
                        # The ledger knows slot occupancy, but only the served
                        # catalogs know which waiting jobs have work ready.
                        also = [p for r in _served_roots() if r != root and (p := _project(r)) is not None]
                        did = livesession.tick(prj, log=st._log, also=also, per=int(proj_state.get("jobs_per_gpu", 1)))
                        many = len(serving) > 1
                        for t in did:
                            st._log(f"[live] {os.path.basename(root) + ': ' if many else ''}{t}")
                        if did:
                            _kick()
                    except Exception as e:            # noqa: BLE001 - the session must keep ticking
                        st._log(f"[live] {type(e).__name__}: {e}")
            finally:
                live_pass.release()

    if not view_only:
        _background(_live, "live-session")

    def _stop_loops(timeout):
        end_loops.set()
        wake.set()
        live_wake.set()
        end = time.monotonic() + timeout
        for th in loops:
            th.join(max(0.0, end - time.monotonic()))
    _running.append(_stop_loops)
    app.state.stop_loops = _stop_loops          # (render.py ends its temporary server's loops alone)

    # ------------------------------------------------------------------ the catalog's file (catalogdb.py)
    cat_note = {}                                # root -> (monotonic time, note)

    def _catalog_note(root):
        """What the page's banner needs about the catalog (None when all is well): damage record, why this dashboard may
        not write it, a WAL catalog waiting to leave WAL. Looked at every 5 s at most (the list's poll carries it)."""
        from . import catalogdb
        now = time.monotonic()
        hit = cat_note.get(root)
        if hit is not None and now - hit[0] < 5.0:
            return hit[1]
        d = catalogdb.damaged(root)
        why = catalogdb.write_refusal(root)
        note = None
        if d or why:
            note = dict(damaged=dict(reason=d.get("reason"), time=d.get("time"), how=d.get("how")) if d else None,
                        refusal=why, repairable=bool(d))
        cat_note[root] = (now, note)
        return note

    def _catalog_url():
        if owner_url:
            return owner_url
        port = os.environ.get(PORT_ENV)
        return f"http://{host}:{port}/project" if port else ""

    def _catalog_care():
        """The served projects' catalogs: this dashboard recorded as their writer (network file systems), each backed up
        every catalogdb.BACKUP_EVERY_S when it changed, its backup copy given a full integrity_check hourly; projects
        nobody asks about and with nothing to run leave (_sweep_served); this port's record of the served projects with
        work kept (`served_file`: what a start after --replace or a crash brings back)."""
        from . import catalogdb
        while not end_loops.wait(catalogdb.OWNER_BEAT_S):
            try:
                _sweep_served()
            except Exception as e:                # noqa: BLE001 - the loop must keep running
                st._log(f"[projects] {type(e).__name__}: {e}")
            for root in _served_roots():
                try:
                    with switch_lock:                # (a close meanwhile: never a claim left on a project not served)
                        if root not in serving or not os.path.isfile(os.path.join(root, "project.db")):
                            continue
                        catalogdb.hold(root, _catalog_url(), local=served)
                    if not catalogdb.write_refusal(root):
                        catalogdb.care(root, log=st._log)
                except Exception as e:            # noqa: BLE001 - the loop must keep running
                    st._log(f"[catalog] {type(e).__name__}: {e}")
            _record_served()
        _record_served(clean=True)
        for root in _served_roots():
            try:
                catalogdb.release(root)
            except Exception:                     # noqa: BLE001
                pass

    served_noted = [None]

    def _record_served(clean: bool = False):
        """This host and port's record of served projects with pending or running jobs, a running Live session, or a
        running tutorial worker. A start on this port brings them back only after an unclean end of this process (a crash)
        or when that start replaced it (--replace: webapp.REPLACED); clean: the loops ended in order (Ctrl+C, a stop) -
        marked so, a later start does not serve them again by itself (an update's restart carries its own state)."""
        if not served_file or view_only:
            return
        try:
            keep = [r for r in _served_roots() if _has_work_to_keep(r)]
        except Exception:                         # noqa: BLE001 - kept as it was
            return
        if keep == served_noted[0] and not clean:
            return
        try:
            os.makedirs(os.path.dirname(served_file), exist_ok=True)
            tmp = f"{served_file}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(dict(host=served_host, projects=keep, pid=os.getpid(), time=time.time(), clean=bool(clean)),
                          fh, indent=1)
            pathmap.replace(tmp, served_file)
            served_noted[0] = keep
        except OSError:
            pass

    if not view_only and not migrate_legacy:
        _background(_catalog_care, "catalog-care")
    for r in start_roots:                        # the start's projects: claimed as any open, or not opened; one
        if r != (start_roots[-1] if project_dir else None) and not view_only:     # brought back only with work
            try:                                 # (the command line's project, or a restart's open one, always)
                if not _has_work_to_keep(r) and r not in start_live:
                    continue
            except Exception:                    # noqa: BLE001 - not known: not brought back
                continue
        st_ = _serve(r, recent=True)
        if st_ != "ok":
            print(f"The project {r} was not opened: "
                  + ("another dashboard on this computer serves it" if st_ == "taken" else st_)
                  + ". Open a project on the page.", flush=True)
            continue
        if not served and not view_only:
            try:
                from . import catalogdb
                catalogdb.hold(r, _catalog_url(), local=served)
            except Exception:                    # noqa: BLE001
                pass
    if migrate_legacy:
        _record_served()
        _background(_catalog_care, "catalog-care")

    @app.get("/api/project/catalog")
    def catalog_state():
        """The catalog file's state (catalogdb.status): journal mode, damage, refusal, owner, backups, last repair."""
        from . import catalogdb
        prj = _prj()
        return JSONResponse(json.loads(json.dumps(dict(catalogdb.status(prj.root), mode=catalogdb.journal_mode(
            prj.db_path)), default=str)))

    @app.post("/api/project/catalog/check")
    def catalog_check(body: dict = Body(default={})):
        """quick_check (full: integrity_check) of the request's project's catalog; a damaged one is recorded."""
        from . import catalogdb
        prj = _prj()
        full = bool((body or {}).get("full"))
        probs = catalogdb.check(prj.db_path, full=full)
        if probs:
            catalogdb.mark_damaged(prj.root, probs, "integrity_check" if full else "quick_check")
        cat_note.pop(prj.root, None)
        return dict(ok=not probs, problems=probs[:20])

    @app.post("/api/project/catalog/backup")
    def catalog_backup():
        from . import catalogdb
        prj = _prj()
        p = catalogdb.backup(prj.root, log=st._log)
        if p is None:
            raise HTTPException(409, "no backup made: the catalog is damaged, or another backup is running")
        return dict(path=prj.rel(p))

    @app.post("/api/project/catalog/repair")
    def catalog_repair(body: dict = Body(default={})):
        """Repair the request's project's damaged catalog (catalogdb.repair): the queue and the live session paused, this
        dashboard's catalog reader closed, other processes of this machine given `wait_s` to close the file (force:
        go on), the damaged files copied aside. Returns the repair's record."""
        from . import catalogdb
        prj = _prj()
        b = body or {}
        try:
            release = _update_quiet()
        except TimeoutError as e:
            raise HTTPException(409, str(e))
        try:
            with cat_lock:
                ents = list(cat_conns.values())
            for ent in ents:                      # (this dashboard's own reader must not hold the old file)
                with ent[1]:
                    if ent[0] is not None:
                        try:
                            ent[0].close()
                        except Exception:         # noqa: BLE001
                            pass
                        ent[0] = ent[4] = None
            try:
                rep = catalogdb.repair(prj.root, log=st._log, wait_s=float(b.get("wait_s") or 30.0),
                                       force=bool(b.get("force")))
            except catalogdb.CatalogBusy as e:
                raise HTTPException(409, str(e))
            except (RuntimeError, FileNotFoundError, OSError) as e:
                raise HTTPException(500, f"{type(e).__name__}: {e}")
            with prj_lock:
                prj_cache.pop(prj.root, None)
            cat_note.pop(prj.root, None)
            return JSONResponse(json.loads(json.dumps(rep, default=str)))
        finally:
            release()

    # ------------------------------------------------------------------ a newer version (selfupdate.py, web/update.js)
    def _update_quiet():
        """The queue and the live session stop between passes, so no job starts on half-replaced code and none is caught by the
        restart between being marked running and getting its process. Returns the function that lets them go on."""
        for lk in (queue_pass, live_pass):
            if not lk.acquire(timeout=180.0):
                if lk is live_pass:
                    queue_pass.release()
                raise TimeoutError("the queue is busy (a cluster that does not answer?): try again")

        def release():
            queue_pass.release()
            live_pass.release()
            wake.set()
        return release

    def _update_context():
        """What stands in the way of a restart now (blocks) and what the dialog must say about what is running (notes)."""
        blocks, notes = [], []
        if st.job and not st.job.get("done"):
            blocks.append(f"The 2D {st.job['kind']} '{st.job['name']}' runs inside the dashboard's own process (the /api 2D endpoints), "
                          "and a restart would end it. Wait for it or stop it.")
        if st.session is not None and getattr(st.session, "clf", None) is not None and not blocks:
            notes.append("The 2D dataset loaded in the dashboard's memory (the /api 2D endpoints) is dropped; load it again after.")
        from . import runstate
        here, far, queued, live = [], [], 0, False
        prjs = [p for p in (_project(r) for r in reversed(_served_roots())) if p is not None]
        many = len(prjs) > 1
        for prj in prjs:                         # (every served project's)
            rows = prj.jobs()
            for r in rows[rows["status"] == "running"].itertuples():
                j = prj.job(int(r.id))
                name = f"{os.path.basename(prj.root)}/{j.name}" if many else j.name
                if j.params.get("run_device") == "cluster":
                    far.append(name)
                elif runstate.holds_update(prj, j):      # (the weaker question: a stale heartbeat on another host
                    here.append(name)                    # does not count - runstate.py)
            queued += int((rows["status"] == "queued").sum())
            try:
                with open(os.path.join(prj.root, "live.json"), encoding="utf-8") as fh:
                    live = live or any(s_.get("state") == "running" for s_ in json.load(fh).get("stages", {}).values())
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        if not prjs:
            return dict(blocks=blocks, notes=notes)
        if here:
            notes.append(f"{len(here)} job{'s are' if len(here) != 1 else ' is'} running ({', '.join(here[:6])}{', ...' if len(here) > 6 else ''}). Jobs run in "
                         "processes of their own and go on through the restart, with the code they have loaded; a part of the program a job "
                         "first needs later comes from the new version. If one is hours in and that matters, wait for it.")
        if queued:
            notes.append(f"{queued} queued job{'s start' if queued != 1 else ' starts'} with the new code.")
        if far:
            notes.append(f"{len(far)} job{'s run' if len(far) != 1 else ' runs'} on a cluster ({', '.join(far[:4])}{', ...' if len(far) > 4 else ''}): they go on, and the "
                         "dashboard follows them again after the restart. A node uses its own lane's environment, so this update reaches it only if "
                         "that environment runs this same folder.")
        if live:
            notes.append("A Live session is running: it pauses for the restart and goes on by itself; its next jobs use the new code.")
        return dict(blocks=blocks, notes=notes)

    def _update_busy():
        """Why an automatic update (selfupdate.Updates.auto_tick) must wait now, in words; [] : idle. A running job reads the new
        code in its lazy imports, so any job of a served project running on this machine waits it, a job running on another machine
        that imported this same checkout (runstate.holds_update: its heartbeat or run log says which, compared by samefile - a
        path this machine does not see counts as this checkout; a row whose heartbeat is stale or that has no sign of its
        process does not count), and a cluster job whose node imported this same checkout (its started.json, the lane's
        path_map taken back; a node that did not say: as if it did);
        a pending cluster job imports whatever is on disk when it starts. A running Live session, and a request that changes
        something, wait it too."""
        from . import webtasks
        out = []
        if changing[0] > 0 or webtasks.running(changes=True) > 0:
            out.append("a request that changes something is in progress")
        prjs = [p for p in (_project(r) for r in reversed(_served_roots())) if p is not None]
        if not prjs:
            return out
        from . import cluster as _cluster
        from . import runstate
        here_root = os.path.realpath(selfupdate.package_root())
        here, far, live = [], [], False
        many = len(prjs) > 1
        for prj in prjs:                             # (every served project's)
            rows = prj.jobs()
            for r in rows[rows["status"] == "running"].itertuples():
                j = prj.job(int(r.id))
                name = f"{os.path.basename(prj.root)}/{j.name}" if many else j.name
                if j.params.get("run_device") == "cluster":
                    try:
                        roots = _cluster.node_code_roots(prj, j)
                    except Exception:                # noqa: BLE001 - not known: as if it ran this checkout
                        roots = [None]
                    if any(x is None or os.path.realpath(x) == here_root for x in roots):
                        far.append(name)
                elif runstate.holds_update(prj, j):          # (only here and in the dialog: every guard asks is_running)
                    here.append(name)
            try:
                with open(os.path.join(prj.root, "live.json"), encoding="utf-8") as fh:
                    live = live or any(s_.get("state") == "running" for s_ in json.load(fh).get("stages", {}).values())
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        if here:
            out.append(f"{len(here)} job{'s' * (len(here) != 1)} running ({', '.join(here[:4])}{', ...' if len(here) > 4 else ''})")
        if far:
            out.append(f"{len(far)} cluster job{'s' * (len(far) != 1)} running from this checkout ({', '.join(far[:4])}"
                       f"{', ...' if len(far) > 4 else ''})")
        if live:
            out.append("a Live session is running")
        return out

    def _update_state():
        """What the next process must keep; the rest of the command line and environment is the same. (The served
        projects it does not carry leave in _update_release, right before the restart.)"""
        roots = _served_roots()                     # (project: the most recent - an older dashboard's state key; projects:
        keep = [r for r in roots[:-1] if _has_work_to_keep(r)]  # the others with work, brought back by the start)
        d = dict(project=roots[-1] if roots else None, projects=keep,
                 auto_select={r: serving[r].auto_select for r in roots if r in serving})
        if "jobs_per_gpu" in proj_state:
            d["jobs_per_gpu"] = proj_state["jobs_per_gpu"]
        return d

    def _update_release(state):
        """Right before the restart (selfupdate's hook "release", once the guard started): the served projects the
        state does not carry leave, their claims given back - an exec keeps this pid and start time, so their owner
        records would still name this live dashboard and every other dashboard would be refused them for ever."""
        carried = set(state.get("projects") or []) | ({state["project"]} if state.get("project") else set())
        for r in _served_roots():
            if r not in carried:
                _leave(r, "not carried over the restart (nothing of it runs or waits)")

    def _update_drain(limit=60.0) -> bool:
        """New changes are refused (503), the ones in progress finish; False (and changes accepted again) when one is
        still running after limit s - the restart then does not happen. It waited 10 s and restarted anyway, with new
        changes still coming in: a long POST (a picks reflag, an import, a purge moving files) was cut part-way."""
        from . import storage, webtasks
        draining[0] = True
        t0 = time.monotonic()

        def busy():                                 # (a change running as a task, or a storage clean-up on its thread:
            return (changing[0] > 0 or webtasks.running(changes=True) > 0    # its request answered already)
                    or storage.ops_running() > 0)
        while busy() and time.monotonic() - t0 < limit:
            time.sleep(0.1)
        if busy():
            draining[0] = False
            return False
        return True

    def _update_undrain():
        draining[0] = False

    def _update_audit(action, **details):
        """An update setting changed (selfupdate_api /setting): in the audit trail of every project this dashboard serves."""
        from . import audit
        for r0 in _served_roots():
            p0 = _project(r0)
            if p0 is not None:
                audit.record(p0, action, None, **details)

    updates = selfupdate.Updates(workdir, password=bool(password), host=host, served=served, port=port,
                                 hooks=dict(quiet=_update_quiet, context=_update_context, state=_update_state, release=_update_release,
                                            drain=_update_drain, undrain=_update_undrain, busy=_update_busy, log=st._log,
                                            audit=_update_audit))
    app.state.updates = updates                         # (tests: its hooks - the restart's drain waits for change tasks)
    from .selfupdate_api import router as update_router
    app.include_router(update_router(updates))

    @app.get("/api/project/siteconfig")
    def siteconfig_report():
        """The administrator's machine-wide configuration and each setting in effect with where it comes from
        (siteconfig.report; Compute & storage, `celeris config`). Read only; secrets show as "(set)"."""
        from . import lanes as _lanes, siteconfig
        try:
            loc = _lanes._read_user().get("local") or {}
        except Exception:                               # noqa: BLE001 - a broken lanes.yaml: shown as none
            loc = {}
        return siteconfig.report(loc)
    if served:
        updates.start()
    asked = bool(restarted and restarted.get("kind") == "restart")     # a restart asked for (Restart dashboard), not an update
    if asked:
        by = (restarted.get("requested_by") or {}).get("name") or ""
        st._log(f"[restart] restarted{' as ' + by + ' asked' if by else ' when asked'} on "
                f"{str(restarted.get('to_commit') or '')[:7] or 'the code on disk'} (it ran {str(restarted.get('from_commit') or '?')[:7]})")
    elif restarted and restarted.get("to_commit"):
        rq = restarted.get("requested_by")              # (an update asked for by a script or an agent: celeris web update)
        line = (f"[update] {'updated automatically' if restarted.get('auto') else 'updated'} from "
                f"{str(restarted.get('from_commit') or '?')[:7]} to {str(restarted['to_commit'])[:7]}"
                + (f" on request: {selfupdate.requester_text(rq)}" if rq else ""))
        st._log(line)
        if rq:                                           # (also in the terminal / log file the dashboard was started with)
            print(line, flush=True)
    for r0 in (_served_roots() if restarted and (asked or restarted.get("to_commit")) else []):
        try:                                             # the update / restart, in every served project's trail
            from . import audit
            p0 = _project(r0)
            if p0 is not None and asked:
                audit.record(p0, "dashboard.restarted", None, **{"from": restarted.get("from_commit"), "to": restarted.get("to_commit"),
                                                                 "at": restarted.get("at"), "requested_by": restarted.get("requested_by") or {},
                                                                 "files_changed": int(restarted.get("files_changed") or 0)})
            elif p0 is not None:
                audit.record(p0, "software.updated", None, **{"from": restarted.get("from_commit"),
                                                              "to": restarted.get("to_commit"), "at": restarted.get("at"),
                                                              "auto": bool(restarted.get("auto")),
                                                              **({"requested_by": restarted["requested_by"]} if restarted.get("requested_by") else {})})
        except Exception:                                # noqa: BLE001 - the dashboard starts all the same
            pass
    for r0 in (_served_roots() if restarted else []):    # (same pid: a job marked with it was caught in this process: not running any more)
        prj = _project(r0)
        if prj is not None:
            rows = prj.jobs()
            for r in rows[rows["status"] == "running"].itertuples():
                j = prj.job(int(r.id))
                if j.params.get("run_pid") == os.getpid() and j.params.get("run_device") != "cluster":
                    prj.set_status(j, "failed", dict(prj.summary_of(j), error="ended by a restart of the dashboard"))

    # values, micrographs, picks, particles, Live views, inputs, maps, models and volumes (webapp_views.py)
    values_cache = webapp_views.add_routes(app, _bad_request=_bad_request, _in_project=_in_project, _job=_job,
        _kick=_kick, _prj=_prj, _rows=_rows, _scope=_scope, _summaries=_summaries, UPLOAD_NAME_MAX=UPLOAD_NAME_MAX,
        _view=_view, view_only=view_only, workdir=workdir)

    # the /api/* Session endpoints (one data set in memory for 2D runs: scripts and tests) (webapp_session2d.py)
    webapp_session2d.add_routes(app, _bad_request=_bad_request, _defaults=_defaults, discover=discover,
        GROUPS=GROUPS, list_dir=list_dir, load_changes=load_changes, LOAD_KEYS=LOAD_KEYS, load_kwargs=load_kwargs,
        peek=peek, POLARITY_UI=POLARITY_UI, _prj=_prj, _progress=_progress, RUN_KEYS=RUN_KEYS, run_params=run_params,
        _runs=_runs, sess=sess, set_counts=set_counts, settings_meta=settings_meta, st=st, submit=submit,
        tile_png=tile_png, _named_project=_named_project)

    return app


SLOW_REQUEST_S = 2.0                       # a request this slow is logged (log_slow)
JOBS_SHARE_S = 1.0                         # the job list's answer is shared by every tab this long (project_jobs)
LISTEN_FD_ENV = "CELERIS_WEB_LISTEN_FD"     # the listening socket, kept open across an update's exec (listen_socket)
# modules the page's first requests load (micrograph previews: scipy.ndimage 3.6 s on a network file system; the first
# preview after a start took 30 s with a cold disk): imported on a thread once the dashboard serves
WARM_IMPORTS = ("scipy.ndimage", "mrcfile", "PIL.Image", "celeris.micview", "celeris.jobview", "celeris.gallery",
                "celeris.jobinputs", "celeris.figjson", "celeris.extractview", "celeris.regionview")


def _warm_imports():
    import importlib
    for m in WARM_IMPORTS:
        try:
            importlib.import_module(m)
        except Exception:                     # noqa: BLE001 - an optional module; the request imports it again
            pass


_SUMM_POOL = None
_SUMM_POOL_LOCK = threading.Lock()
SUMM_THREADS = 16


def _summary_pool():
    """One pool for every dashboard's summary reads (webapp _summaries: a project's first list, the read-ahead of an
    open), SUMM_THREADS threads at most, made at the first use and kept: not a pool per call."""
    global _SUMM_POOL
    with _SUMM_POOL_LOCK:
        if _SUMM_POOL is None:
            from concurrent.futures import ThreadPoolExecutor
            _SUMM_POOL = ThreadPoolExecutor(SUMM_THREADS, thread_name_prefix="summaries")
        return _SUMM_POOL


def _loopback(addr: str) -> bool:
    import ipaddress
    try:
        ip = ipaddress.ip_address(addr.split("%")[0])
    except ValueError:
        return addr == "localhost"
    return ip.is_loopback or (getattr(ip, "ipv4_mapped", None) is not None and ip.ipv4_mapped.is_loopback)


def listen_socket(host: str, port: int):
    """The dashboard's listening socket, inheritable, its number in LISTEN_FD_ENV: an update's restart (os.execv) keeps it
    open, so requests that arrive while the new code loads (8 s warm, 40 s cold on a network file system) wait in the
    socket's backlog instead of being refused. After such a restart the inherited socket is taken; None when there is no
    exec (Windows) or it cannot be bound - uvicorn binds then, as before.
    The socket is made with its protocol named (IPPROTO_TCP): asyncio turns Nagle's algorithm off (TCP_NODELAY) only on
    connections whose socket says proto 6, and a connection accepted from socket(fam, SOCK_STREAM) says 0. With Nagle on,
    every answer on a kept-alive connection whose body follows its headers in a second write waited for the browser's
    delayed ACK: +40 ms per request on Linux (measured: /api/project 2 ms of work, 43 ms to the browser), up to 200 ms
    on Windows - a project switch is a chain of such requests."""
    from . import selfupdate, siteconfig
    fd = os.environ.pop(LISTEN_FD_ENV, "")
    sock = None
    if fd:
        try:
            probe = socket.socket(fileno=int(fd))  # (family and type read from the descriptor; the protocol is not
            fam, typ = probe.family, probe.type    # off Linux - no SO_PROTOCOL -, so it is named again: NODELAY)
            probe.detach()
            sock = socket.socket(fam, typ, socket.IPPROTO_TCP if typ == socket.SOCK_STREAM else 0, fileno=int(fd))
            if sock.type != socket.SOCK_STREAM or sock.getsockname()[1] != port:
                sock.detach()
                sock = None
            elif not siteconfig.allowed("dashboard_network") and not _loopback(sock.getsockname()[0]):
                sock.close()                       # (the administrator's policy: this computer only, whatever was passed on)
                sock = None
        except (OSError, ValueError):
            sock = None
    if sock is None and selfupdate.uses_exec():
        try:
            fam = socket.AF_INET6 if ":" in host else socket.AF_INET
            sock = socket.socket(fam, socket.SOCK_STREAM, socket.IPPROTO_TCP)     # (proto named: see the docstring)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
            sock.listen(2048)
        except OSError:
            sock = None
    if sock is not None:
        os.set_inheritable(sock.fileno(), True)
        os.environ[LISTEN_FD_ENV] = str(sock.fileno())
    return sock


def bind_socket(host: str, port: int):
    """The listening socket where listen_socket gives none (Windows), bound as uvicorn binds; SystemExit with the reason
    when the port cannot be bound (taken since free_port looked)."""
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(fam, socket.SOCK_STREAM, socket.IPPROTO_TCP)     # (proto named: see listen_socket)
    try:
        if os.name != "nt":                 # (as free_port: Windows' SO_REUSEADDR would take a port in use)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        # (Windows' event loop makes the accepted sockets itself, without the protocol: they take the option from here)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.listen(2048)
    except OSError as e:
        sock.close()
        raise SystemExit(f"cannot serve on {host}:{port} ({e.strerror or e}): another program has the port; the dashboard "
                         f"did not start - choose another with --port") from None
    return sock


PORT_TRIES = 40                            # ports after --port tried when it is taken
PORT_ENV = "CELERIS_WEB_PORT"               # the port served on, for the process after an update's restart
CWD_PROJECT_ENV = "CELERIS_WEB_CWD_PROJECT"


def free_port(host: str, first: int, tries: int = PORT_TRIES) -> int | None:
    """The first port from `first` that can be bound on host (several dashboards on one workstation each take their
    own), None when all `tries` + 1 are taken."""
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    for p in range(first, min(first + tries, 65535) + 1):
        try:
            with socket.socket(fam) as s:
                if os.name != "nt":        # as uvicorn binds: a port whose last connections are closing (TIME_WAIT, a
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # minute after a restart) is free; on
                s.bind((host, p))          # Windows SO_REUSEADDR would take a port in use
            return p
        except OSError:
            continue
    return None


class _RedactLog(logging.Filter):
    """Secrets out of uvicorn's log records (its access lines carry the query string: a login link's token=)."""

    def filter(self, record):
        from ._rescue import scrub
        try:
            msg = record.getMessage()               # (rendered first: a placeholder is never redacted away)
            if scrub(msg) == msg:
                return True
            args = record.args                      # each argument first: uvicorn's access formatter unpacks all five
            if isinstance(args, tuple) and args:
                record.args = tuple(scrub(a) if isinstance(a, str) else a for a in args)
            elif isinstance(args, dict) and args:
                record.args = {k: scrub(a) if isinstance(a, str) else a for k, a in args.items()}
            msg = record.getMessage()
            clean = scrub(msg)
            if clean != msg:                        # (a secret the arguments make only together, or in the text)
                record.msg, record.args = clean, ()
        except Exception:                    # noqa: BLE001 - a log line is never lost over its redaction
            pass
        return True


def redact_server_logs():
    """Every log sink of the server this process runs (uvicorn's access and error loggers) redacts secrets
    (_rescue.scrub: token=, password=, Authorization). Their access lines are off at log_level warning; a site that
    turns them on gets no login token in them."""
    for name in ("uvicorn.access", "uvicorn.error", "uvicorn"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, _RedactLog) for f in lg.filters):
            lg.addFilter(_RedactLog())


def _url_host(host: str) -> str:
    """The host part of a URL that reaches a dashboard listening on host, from this machine."""
    from .dashboards import url_host
    return url_host(host)


def _print_login(password: str, kind: str, base: str, out=None, *, page: str = "/project"):
    """The start-up lines about the login: a generated password and a login link (good once, LINK_START_S) only to a
    terminal (webauth.safe_to_print); to anything else - a service manager's journal, a pipe, a file - where to find
    them (a log keeps them for as long as it is kept, and is read by whoever reads the log)."""
    import sys
    from . import webauth
    out = out or sys.stdout
    from . import startinfo
    if kind != "generated":
        startinfo.render([("head", "  Log in"),
                          ("text", "    with the password given by --password-file / CELERIS_WEB_PASSWORD")], out)
        return
    if webauth.safe_to_print(out):
        startinfo.render([("head", "  Log in"),
                          ("key", f"    password:  {password}"),
                          ("dim", f"               (this account's dashboard password, saved in {webauth.password_path()})"),
                          ("text", "    or open this one-time link (valid for "
                                   f"{webauth.LINK_START_S // 3600} h):"),
                          ("url", f"      {webauth.login_url(base, password, webauth.LINK_START_S, page)}")], out)
    else:
        print(f"login required: this output is not a terminal, so the password is not written here. It is in "
              f"{webauth.password_path()}; `celeris web --show-password` prints it with a login link",
              file=out, flush=True)


def show_password(port: int = 8765, host: str = "127.0.0.1", https: bool = False) -> int:
    """celeris web --show-password: the password a dashboard started with the same options uses, and a login link for
    the port (good once, for LINK_SHOW_S)."""
    from . import webauth
    try:
        password, kind = webauth.resolve()
    except OSError as e:
        print(f"the dashboard password: {e}")
        return 1
    if not password:
        print(f"no password: {webauth.NO_PASSWORD_ENV} is set")
        return 0
    where = webauth.password_path() if kind == "generated" else "the password given with --password-file / " \
        "CELERIS_WEB_PASSWORD"
    here = _url_host(host)
    print(f"password: {password}   ({where})")
    base = ("https" if https else "http") + f"://{here}:{port}"
    print(f"log in:   {webauth.login_url(base, password, webauth.LINK_SHOW_S)}"
          f"   (works once, for {webauth.LINK_SHOW_S // 60} min; another dashboard: --port N)")
    return 0


def _started_text(t) -> str:
    """When a dashboard started, in words: 09:52 today, else YYYY-MM-DD 09:52."""
    try:
        t = float(t)
    except (TypeError, ValueError):
        return "at an unknown time"
    if not t:
        return "at an unknown time"
    fmt = "%H:%M" if time.strftime("%Y-%m-%d", time.localtime(t)) == time.strftime("%Y-%m-%d") else "%Y-%m-%d %H:%M"
    return "at " + time.strftime(fmt, time.localtime(t))


def _dashboard_page(page: str) -> str:
    return page if page.startswith("/") and not page.startswith("//") else "/project"


def _open_in_browser(base: str, password: str, page: str = "/project", wait_s: float = 60.0, out=None) -> bool:
    """The page in the default browser (logged in by a login link, good once for LINK_OPEN_S) once the dashboard at base
    answers /api/ping - not when its port merely accepts connections (bound before the server runs). False when it did
    not answer within wait_s."""
    import sys
    import webbrowser
    from . import dashboards, startinfo, webauth
    out = out or sys.stdout
    page = _dashboard_page(page)
    t0 = time.monotonic()
    while dashboards.ping(base, timeout=2.0)[0] != "answers":
        if time.monotonic() - t0 > wait_s:
            print(f"The dashboard has not answered within {int(wait_s)} s, so no browser was opened: open {base}{page} "
                  "once it does.", file=out, flush=True)
            return False
        time.sleep(0.3)
    url = webauth.login_url(base, password, webauth.LINK_OPEN_S, page) if password else f"{base}{page}"
    if launcher := startinfo.wsl_browser():
        import subprocess
        # Pass the URL as data. Query parameters and one-time links can contain shell metacharacters.
        ps = os.path.basename(launcher).lower() == "powershell.exe"
        cmd = ([launcher, "-NoProfile", "-NonInteractive", "-Command", "Start-Process -FilePath ([Console]::ReadLine())"]
               if ps else [launcher, url])
        try:
            subprocess.run(cmd, input=url + "\n" if ps else None, text=True, check=True, timeout=10,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            print(f"Windows could not open the browser. Open {base}{page} manually.", file=out, flush=True)
            return False
    else:
        webbrowser.open(url)
    return True


def _interactive() -> bool:
    """A person can answer at this terminal: stdin a console, and not CELERIS_NONINTERACTIVE."""
    import sys
    if (os.environ.get("CELERIS_NONINTERACTIVE") or "").strip().lower() in ("1", "yes", "true", "on"):
        return False
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (OSError, ValueError):
        return False


def _hand_over(a, password: str, project: str | None, scheme: str, prompt=None) -> int | None:
    """Before a new dashboard starts: this account's dashboards already running are named, and the one serving the asked
    port (or the project) is used instead of starting a second one beside it - opened in the browser when it answers,
    said to be stuck (with how to end it) when it does not. On Linux and Windows, --replace ends it and starts here,
    and an interactive start offers the same choice for each dashboard of this account. The exit code when this start ends here,
    None when it goes on. Only a dashboard proven this account's (dashboards.verify: its private record, its process
    run by this account, its ping's proof or, silent, its start time) gets a login link, the offer, or is ended; one
    known only from the project's owner record is named by its address as text, and this start ends."""
    from urllib.parse import parse_qsl, urlencode, urlsplit
    from . import catalogdb, dashboards, startinfo
    can_replace = dashboards.supports_replace()
    if not can_replace:
        prompt = None
    elif prompt is None and _interactive():
        prompt = input

    def told(rec, how):
        pid, base = int(rec.get("pid") or 0), rec.get("base") or ""
        prj = rec.get("project")
        print(f"Another Celeris dashboard of yours is running: {base} (process {pid}"
              + (f", project {prj}" if prj else ", no project open") + f", started {_started_text(rec.get('time'))})"
              + ("" if how == "answers" else ", and it is not responding") + "."
              + (" It keeps its project open, so this dashboard can't open that project." if prj else ""), flush=True)

    def offer(rec, how) -> bool:
        """Asked (a person at the terminal) about one already named (all are named first): y = stop it."""
        if prompt is None:
            return False
        try:
            return str(prompt(f"Stop the dashboard at {rec.get('base')} (process {rec.get('pid')}) and start here? "
                              "[y/N] ")).strip().lower() in ("y", "yes")
        except (EOFError, OSError, KeyboardInterrupt):
            return False

    def there(rec, for_project=False):
        base, pid = rec.get("base") or "", rec.get("pid")
        page = _dashboard_page(a.page)
        print(f"Your Celeris dashboard is already running at {base}{page} (process {pid}, started "
              f"{_started_text(rec.get('time'))}).", flush=True)
        if project and getattr(a, "project", "") and not getattr(a, "project_from_cwd", False):
            requested = os.path.abspath(project)
            current = rec.get("project")
            parts = urlsplit(page)
            roots = (rec.get("projects") or [current]) if parts.path == "/project" else [current]
            if not any(isinstance(root, str) and os.path.normcase(os.path.abspath(root)) == os.path.normcase(requested)
                       for root in roots if root):
                print(f"Open {requested} from the Project menu at {base}/project.", flush=True)
                return 1
            if parts.path == "/project":
                query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "project"]
                page = parts._replace(query=urlencode([*query, ("project", requested)])).geturl()
        if a.open_browser and startinfo.has_screen():
            if _open_in_browser(base, password, page, wait_s=10.0):
                print("It is open in the browser now.", flush=True)
        else:
            if a.open_browser:
                print("No screen here, so no browser was opened.", flush=True)
            print(f"Open {base}{page} in the browser.", flush=True)
        replace_hint = ("To start a new dashboard in its place, add --replace to the command." if can_replace else
                        "Stop the running dashboard by hand before starting a replacement.")
        if for_project:                                  # (another port does not help: the project is the conflict)
            print(f"It serves this project, and one dashboard works on a project at a time. {replace_hint} "
                  "To run a second dashboard beside it, start it with another project or no project.", flush=True)
        else:
            print(f"{replace_hint} To run a second one beside it, give it another port with --port.", flush=True)
        return 0

    def stuck(rec):
        pid = int(rec.get("pid") or 0)
        print(f"Your Celeris dashboard at {rec.get('base')}/project (process {pid}, started "
              f"{_started_text(rec.get('time'))}) does not answer: it may be stuck.", flush=True)
        command = dashboards.end_command(pid)
        if can_replace:
            print(f"Start again with --replace to end it and start a new one, or end it by hand ({command}) first.",
                  flush=True)
        else:
            print(f"End it by hand ({command}), then start again.", flush=True)
        return 1

    def replace(rec):
        pid = int(rec.get("pid") or 0)
        REPLACED.add(pid)                                # (and for a supervised child: its environment)
        os.environ[REPLACED_ENV] = ",".join(str(x) for x in sorted(REPLACED))
        print(f"Ending your dashboard at {rec.get('base')} (process {pid}) ...", flush=True)
        if not dashboards.stop(rec):
            print(f"Process {pid} was not ended (it did not end, or this system gives no safe way to end exactly that "
                  f"process from here). End it by hand ({dashboards.end_command(pid)}), then start again.",
                  flush=True)
            return 1
        print("It has ended (its running jobs go on).", flush=True)
        return None

    def own(rec, how, for_project=False):
        if can_replace and (a.replace or offer(rec, how)):
            return replace(rec)
        return there(rec, for_project) if how == "answers" else stuck(rec)

    why = dashboards.records_problem()
    if why:                                              # (no record believed: no hand-over, no --replace)
        print(f"(Your running dashboards cannot be recognised: {why}. Make that folder private to your account.)",
              flush=True)
    # every other dashboard of this account, proven, named first - whatever is asked or decided after (the port's,
    # the project's, the rest): a "no" on the first one must not leave the others unsaid
    mine = [(r, h) for r in dashboards.running() for h in [dashboards.verify(r)] if h]
    for r, h in mine:
        told(r, h)
        if h != "answers" and prompt is None:
            print(f"  End it with {dashboards.end_command(int(r.get('pid') or 0))} if it is stuck.", flush=True)
    handled = set()
    rec, how = next(((r, h) for r, h in mine if int(r.get("port") or 0) == int(a.port)), (None, None))
    if rec is not None:
        handled.add(int(rec["pid"]))
        code = own(rec, how)
        if code is not None:
            return code
    if project:
        other = catalogdb.other_dashboard(project)
        how = dashboards.state_of(other) if other else "gone"
        if other and how == "gone":
            catalogdb.drop_stale_owner(project, other)
        elif other and int(other.get("pid") or 0) not in handled:
            rec, how_own = next(((r, h) for r, h in mine if int(r.get("pid") or 0) == int(other.get("pid") or 0)),
                                (None, None))
            if rec is not None and rec.get("base") != dashboards.base_of(other.get("url") or ""):
                rec = None                               # (the record names another address than that dashboard's)
            if rec is not None:                          # (one of this account's own, proven)
                handled.add(int(rec["pid"]))
                code = own(rec, how_own, for_project=True)
                if code is not None:
                    return code
            else:                                        # (known only from the project's record: an address, nothing more)
                base = dashboards.base_of(other.get("url") or "")
                where = f" at {base}/project" if base else ""
                print(f"The project {os.path.abspath(project)} is served by another Celeris dashboard on this machine"
                      f"{where} (process {other.get('pid')}"
                      + (", which does not answer" if how == "silent" else "") + "), not one this start can identify as "
                      "yours. One dashboard works on a project at a time: use that dashboard, or have it stopped, then "
                      "start again." + (" (--replace ends only your own dashboards.)" if can_replace else ""),
                      flush=True)
                return 1
    for r, h in mine:                                    # (the others, any port, any project: offered one by one)
        if int(r.get("pid") or 0) not in handled and offer(r, h) and replace(r) is not None:
            return 1
    return None


def _keep_window_on_error(code, programs=None, ask=input, interactive=None) -> bool:
    """A start that ended with an error, in a window made for it (a shortcut, a double click: no shell attached to its
    console - dashboards.started_without_a_shell): waits for Enter, so its message is read before the window closes.
    True when it waited."""
    import sys
    from . import dashboards
    if not code or code in (0xC000013A, -1073741510, 130, -2) or (os.name != "nt" and programs is None):
        return False                        # (ended by Ctrl+C: nothing to read)
    if (os.environ.get("CELERIS_NONINTERACTIVE") or "").strip().lower() in ("1", "yes", "true", "on"):
        return False                        # (an unattended start: nobody to press Enter)
    if not dashboards.started_without_a_shell(dashboards.console_programs() if programs is None else programs):
        return False
    try:
        if not (interactive if interactive is not None else sys.stdin is not None and sys.stdin.isatty()):
            return False
        ask("Press Enter to close this window.")
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    return True


OLD_WORKDIR = "celeris_web"                 # the default before it moved to the user's folder: in the start folder
OLD_WORKDIR_FILES = (".web_key", "recent.json", "projects.json", ".update_check.json")


def default_workdir() -> str:
    """The dashboard's folder without --workdir: <config>/web (webauth.config_dir), never the folder it was started in
    (a project, a read-only share). A ./celeris_web a dashboard used before (its files in it: a restart after an update
    runs the same command in the same folder) is kept while this account can write it."""
    from . import webauth
    old = os.path.abspath(OLD_WORKDIR)
    if (os.path.isdir(old) and any(os.path.exists(os.path.join(old, n)) for n in OLD_WORKDIR_FILES)
            and os.access(old, os.W_OK | os.X_OK)):      # (a read-only one, on a share: its key could not be written)
        return old
    return os.path.join(webauth.config_dir(), "web")


def _supervised_command(a) -> tuple[list, dict, str]:
    """The dashboard command a supervisor runs (selfupdate.supervise), its environment and folder: `python -m
    celeris.webapp` with the parsed options, absolute filesystem paths, PYTHONSAFEPATH (scheduler.safe_path_env) and a
    folder of this account's - never the folder it was started in, which others may write (a celeris/ planted there ran
    as the user before the child's own safety step)."""
    import sys
    from .scheduler import safe_path_env
    from . import selfupdate
    args = ["--host", a.host, "--port", str(a.port), "--workdir", os.path.abspath(a.workdir), "--page", a.page]
    if base_url := getattr(a, "base_url", ""):
        args += ["--base-url", base_url]
    project = a.project or (os.getcwd() if os.path.isfile("project.db") else "")
    for opt, v in (("--project", project), ("--password-file", a.password_file), ("--ssl-certfile", a.ssl_certfile),
                   ("--ssl-keyfile", a.ssl_keyfile)):
        if v:
            args += [opt, os.path.abspath(v)]
    for opt, on in (("--open", a.open_browser), ("--replace", a.replace), ("--accept-license", a.accept_license)):
        if on:
            args.append(opt)
    env = safe_path_env(dict(os.environ))          # (in the folder it was started in: a checkout run there stays found)
    env.pop(CWD_PROJECT_ENV, None)
    if project and not a.project:
        # The child starts in another folder. It needs the inferred path for startup and its origin for reuse.
        env[CWD_PROJECT_ENV] = os.path.abspath(project)
    if env.get("PYTHONPATH"):                      # (the user's own entries keep their meaning in the other folder)
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep) if p)
    return [selfupdate._python() or sys.executable, "-m", "celeris.webapp", *args], env, os.path.expanduser("~")


def main(argv=None):
    import socket
    import sys
    from . import dashboards, selfupdate
    from .oomguard import drop
    drop()                                  # (a worker's CELERIS_OOM_ADJ, inherited: never this dashboard's nor its children's)
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "restart":      # celeris web restart: a running dashboard of this account (selfupdate.cli_restart)
        return selfupdate.cli_restart(args[1:])
    if args and args[0] == "update":       # celeris web update: the same, onto origin's newest commit (selfupdate.cli_update)
        return selfupdate.cli_update(args[1:])
    can_replace = dashboards.supports_replace()
    ap = argparse.ArgumentParser(description="Celeris web dashboard (celeris web restart [--port N]: restart a running one; "
                                 "celeris web update [--port N] [--reason TEXT]: update it to origin's newest commit)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve on the network")
    replace_help = " or use --replace to start a new one" if can_replace else ""
    ap.add_argument("--port", type=int, default=8765, help=f"the port (default 8765). Reuse your dashboard on this port"
                    f"{replace_help}. If the start reports a project conflict, open it from the "
                    "running dashboard's Project menu. When another program has the port, the next free one up to "
                    "+%d is used, with a warning" % PORT_TRIES)
    ap.add_argument("--workdir", default="", help="the dashboard's own folder (recently opened inputs, its key, its "
                    "update state; default: web/ in the user's Celeris folder, CELERIS_CONFIG_DIR or ~/.config/celeris)")
    ap.add_argument("--project", default="", help="a Celeris project directory: its jobs at /project "
                    "(default: the current directory, if it is a project). More projects can be opened on the page: "
                    "the dashboard serves several at once (each tab its own; CELERIS_MAX_PROJECTS, default 8)")
    ap.add_argument("--password-file", default="", help="file whose first line is the dashboard password (or set "
                    "CELERIS_WEB_PASSWORD). Without one the dashboard uses this account's own generated password, "
                    "printed when it starts (CELERIS_WEB_NO_PASSWORD=1: none, for tests and embedded use)")
    ap.add_argument("--show-password", action="store_true", help="print the password a dashboard started like this "
                    "uses (this account's generated one unless one is given) with a login link for --port, and exit")
    ap.add_argument("--ssl-certfile", default="", help="serve https with this certificate (PEM; with --ssl-keyfile). "
                    "On the network use https (this, or a reverse proxy with TLS) or an ssh tunnel: over plain http the "
                    "password and the session cookie cross the network readable")
    ap.add_argument("--ssl-keyfile", default="", help="the certificate's private key (PEM)")
    ap.add_argument("--open", "-o", "--browser", "-b", dest="open_browser", action="store_true",
                    help="open the dashboard in the default web browser")
    ap.add_argument("--replace", action="store_true", help=(
        "end your dashboard that serves --port (or --project) on this machine, then start here; its running jobs go on "
        "(they run in processes of their own)" if can_replace else argparse.SUPPRESS))
    ap.add_argument("--page", default="/project", help="the page --open opens (e.g. /studio?load=7A4M: the Studio)")
    ap.add_argument("--base-url", default=os.environ.get("CELERIS_BASE_URL", ""),
                    help="serve the dashboard below this path, for a reverse proxy that forwards a path to it "
                         "(Open OnDemand: /rnode/HOST/PORT; or CELERIS_BASE_URL). Its pages are then reached through "
                         "the proxy only (basepath.py)")
    ap.add_argument("--accept-license", "--accept-licence", dest="accept_license", action="store_true",
                    help="acknowledge the licence terms printed at the start (noncommercial use; a commercial licence "
                    "for for-profit organisations: terms.py). Without it, or CELERIS_ACCEPT_LICENSE=1, the dashboard "
                    "asks at the terminal and does not start unanswered")
    had_second = "--second" in args
    a = ap.parse_args([arg for arg in args if arg != "--second"] if had_second else args)
    # A restart replays the original command of a running dashboard, including flags accepted when it started.
    restarting = bool(os.environ.get(selfupdate.RESTART_ENV))
    if had_second and not restarting:
        requested = os.path.abspath(os.path.expanduser(a.project)) if a.project else "the project"
        print(f"Open {requested} from the Project menu in the running dashboard.", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if a.replace and not can_replace and not restarting:
        print("Stop the running dashboard by hand, then start again.", file=sys.stderr, flush=True)
        raise SystemExit(1)
    a.workdir = os.path.abspath(os.path.expanduser(a.workdir)) if a.workdir else default_workdir()
    from . import siteconfig                # the administrator's policy: a dashboard on the network may be off (siteconfig.py)
    if not _loopback(a.host) and not siteconfig.allowed("dashboard_network"):
        raise SystemExit(f"--host {a.host}: {siteconfig.policy('dashboard_network')['text']}")
    if a.password_file:
        for name in ("CELERIS_WEB_PASSWORD_FILE", "CELERIS_WEB_PASSWORD"):
            if siteconfig.locked_env(name):
                raise SystemExit(f"--password-file: the administrator's configuration ({siteconfig.path()}) sets {name} "
                                 "for every account")
        os.environ["CELERIS_WEB_PASSWORD_FILE"] = a.password_file
    from . import webauth
    if a.show_password:
        return show_password(a.port, a.host, bool(a.ssl_certfile))
    if selfupdate.needs_supervisor() and not restarting:
        # no exec here (Windows, macOS): the dashboard runs as a child of this process, which starts it again after an
        # update - the command keeps running in its window instead of handing over to a process nobody sees
        cmd, env, cwd = _supervised_command(a)
        code = selfupdate.supervise(cmd, env, cwd=cwd)
        _keep_window_on_error(code)
        raise SystemExit(code)
    a.project_from_cwd = a.project == os.environ.pop(CWD_PROJECT_ENV, None)
    selfupdate.boot()                       # the commit and files this process starts on, before anything can wait (the licence
                                            # question at the terminal): what the header's "code changed on disk" compares with
    from . import terms
    terms.acknowledge(a.accept_license)     # the licence reminder, acknowledged before anything is served (kept in the user's config: asked once per version of the terms)
    if bool(a.ssl_certfile) != bool(a.ssl_keyfile):
        raise SystemExit("https needs both --ssl-certfile and --ssl-keyfile")
    from . import gpu
    gpu.host_only()                         # (first: this process never starts the GPU backend - gpu.host_only)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    from .scheduler import safe_path_env    # its python -m children never import from the folder it was started in
    safe_path_env(os.environ)
    try:
        os.makedirs(a.workdir, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"The dashboard's folder {a.workdir} cannot be made ({e.strerror or e}): give one this "
                         "account can write with --workdir.") from None
    project = a.project or (os.getcwd() if os.path.isfile("project.db") else None)
    if project and not os.path.isfile(os.path.join(project, "project.db")):
        print(f"There is no Celeris project in {os.path.abspath(project)} (that folder has no project.db).", flush=True)
        project = None

    try:                                    # every dashboard has a password: the given one, else this account's own
        password, pw_kind = webauth.resolve()
    except OSError as e:
        raise SystemExit(f"the dashboard password: {e}")
    from . import users as _users
    with_users = bool(project) and _users.has_users(os.path.abspath(project))
    loopback_host = a.host in ("127.0.0.1", "localhost", "::1")
    if not password and not loopback_host and not with_users:
        raise SystemExit("serving on the network needs a password: CELERIS_WEB_NO_PASSWORD is set (unset it to use "
                         "this account's own, or give one with --password-file), or a project with users (Project > "
                         "People, `celeris users PROJECT add NAME`)")
    if project and (why := _users.serve_refusal(os.path.abspath(project))):
        raise SystemExit(why)

    scheme = "https" if a.ssl_certfile else "http"
    restart_state = selfupdate.take_restart_state()
    asked = a.port
    previous_dashboard = {}
    starting = contextlib.ExitStack()       # one start of this account at a time, until this one has published its
    if not restart_state:                   # record and claimed its project (dashboards.starting); (a restart's process
        try:                                              # before may still be ending)
            starting.enter_context(dashboards.starting(say=lambda s: print(s, flush=True)))
        except dashboards.StartBusy as e:
            print(e, flush=True)
            raise SystemExit(1) from None
        except OSError as e:                              # (the lock itself cannot be used: said as such)
            print(f"The start lock in {os.path.join(webauth.config_dir(), 'dashboard')} cannot be used ({e}): the dashboard did not "
                  "start. Check that folder (its disk, its access rights).", flush=True)
            raise SystemExit(1) from None
        previous_dashboard = dashboards.recovery_record(asked)
        code = _hand_over(a, password, project, scheme)
        if code is not None:
            starting.close()
            raise SystemExit(code)
    sock = None
    if restart_state:                       # (restarted by an update: the port it served on, chosen or given - in its
        a.port = int(restart_state.get("port") or os.environ.get(PORT_ENV) or a.port)   # state: a supervisor's child)
        if os.environ.get(LISTEN_FD_ENV):   # (its socket, kept open by the exec: nothing to wait for)
            sock = listen_socket(a.host, a.port)
        if sock is None:
            selfupdate.wait_before_serving(a.host, a.port, restart_state)
    else:
        a.port = free_port(a.host, asked)
        if a.port is None:
            starting.close()
            raise SystemExit(f"ports {asked} - {asked + PORT_TRIES} on {a.host} are all in use: choose another range with --port")
        if a.port != asked:
            print(f"WARNING: port {asked} on {a.host} is in use by another program: serving on port {a.port} instead",
                  flush=True)
    os.environ[PORT_ENV] = str(a.port)      # (an update's restart serves on the same port again)
    if sock is None:                        # the port is bound before anything starts (create's loops): a dashboard
        os.environ.pop(LISTEN_FD_ENV, None)  # that cannot serve ends here instead of running its loops for days
        try:
            sock = listen_socket(a.host, a.port) or bind_socket(a.host, a.port)
        except BaseException:               # (the start lock given back at once, not when the process ends: main may
            starting.close()                # run inside another process - tests)
            raise
    if restart_state or a.port != asked:
        previous_dashboard = dashboards.recovery_record(a.port)
    dashboards.write(a.port, a.host, scheme, a.workdir, project)    # (a new start finds this one: _hand_over)

    here = _url_host(a.host)
    from .basepath import normal as _base_normal
    try:
        prefix = _base_normal(a.base_url)
    except ValueError as e:
        ap.error(str(e))
    _BEHIND_PROXY[0] = bool(prefix)         # (served through the proxy only: its X-Forwarded-Host names this dashboard)
    from . import startinfo
    local_base = f"{scheme}://{here}:{a.port}"
    addr = startinfo.addresses(a.host)
    screen = startinfo.has_screen()
    try:
        from . import __version__ as _ver
    except Exception:                                   # noqa: BLE001 - a version is only shown
        _ver = ""
    import getpass
    try:
        _user = getpass.getuser()
    except Exception:                                   # noqa: BLE001
        _user = ""
    page = _dashboard_page(a.page)
    startinfo.render(startinfo.banner(scheme=scheme, port=a.port, listen_host=a.host, local_base=local_base, addr=addr, page=page,
                                      version=str(_ver or ""), project=os.path.abspath(project) if project else None,
                                      prefix=prefix, user=_user, has_screen=screen,
                                      open_asked=bool(a.open_browser and not restart_state), tls=bool(a.ssl_certfile)))
    if password:
        startinfo.render([("text", "")])
        _print_login(password, pw_kind, local_base, page=page)
    else:
        startinfo.render([("text", ""), ("text", "  the project's users log in" if with_users else
                          f"  no password ({webauth.NO_PASSWORD_ENV}; this machine's other accounts are refused)")])
    login_host = startinfo.login_node()
    if login_host:
        import textwrap
        startinfo.render([("text", "")] + [("warn", ln) for para in startinfo.login_warning(login_host) for ln in
                                           textwrap.wrap(para, 100, initial_indent="  ", subsequent_indent="  ")])
    startinfo.render(startinfo.closing(listen_host=a.host, tls=bool(a.ssl_certfile), prefix=prefix,
                                       local_base=local_base))

    if a.open_browser and not restart_state and screen:   # (a restart after an update: the open pages reconnect - no new
        # tab; without a screen webbrowser would start a text browser in this terminal)
        threading.Thread(target=_open_in_browser, args=(local_base, password, page), daemon=True,
                         name="open-browser").start()

    import uvicorn
    try:                                    # (its project claimed in create: catalogdb.hold)
        app = create(a.workdir, project, password, host=a.host, served=True, port=a.port, password_kind=pw_kind,
                     owner_url=f"https://{here}:{a.port}/project" if a.ssl_certfile else "",
                     previous_dashboard=previous_dashboard)
    except BaseException:
        starting.close()
        raise

    def release_when_serving():             # (a start waiting meanwhile then finds this one answering, not "stuck")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 60 and dashboards.ping(f"{scheme}://{here}:{a.port}", timeout=2.0)[0] != "answers":
            time.sleep(0.2)
        starting.close()
    threading.Thread(target=release_when_serving, daemon=True, name="start-lock").start()
    def stopping():
        print("Stopping the dashboard (running jobs go on)...", flush=True)
        dashboards.remove(a.port)
        stop_background(5.0)
    app.router.on_shutdown.append(stopping)  # (Ctrl+C / SIGTERM: uvicorn re-raises the signal after its shutdown, so
    tls = dict(ssl_certfile=a.ssl_certfile, ssl_keyfile=a.ssl_keyfile) if a.ssl_certfile else {}   # the finally may
    import inspect                                                                                 # not run)
    if "timeout_graceful_shutdown" in inspect.signature(uvicorn.Config).parameters:   # (uvicorn >= 0.25)
        tls["timeout_graceful_shutdown"] = SHUTDOWN_WAIT_S
    try:
        served = app
        if prefix:                          # (outermost: every request and answer, basepath.py)
            from .basepath import BasePath
            served = BasePath(app, prefix)
        config = uvicorn.Config(served, log_level="warning", **tls)
        redact_server_logs()                # (after Config: it sets uvicorn's loggers up)
        uvicorn.Server(config).run(sockets=[sock])
    except KeyboardInterrupt:               # Ctrl+C: uvicorn has shut down and re-raised it; no traceback for that
        pass
    finally:                                # (its loops end with it: none goes on without the server)
        dashboards.remove(a.port)
        stop_background(5.0)
    print("Dashboard stopped.", flush=True)
    return 0


SHUTDOWN_WAIT_S = 5                         # Ctrl+C: open requests (long polls) get this long before they are cut


if __name__ == "__main__":
    raise SystemExit(main())
