# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""DeepPick job ("Learned picking"): picks with the network of picknet.py. Three routes, one output:

    no positives      the general model in the package (picknet.pt, 2.2 MB) as it is: no picks needed
    positives         a new network on particles you trust (a Select of good 2D classes, a refinement, a ManualPick),
                      the classes you rejected as negatives when the positives are a Select: 1-3 min (start "auto")
    start "general"   the general model fine-tuned on them instead (as good on clean picks, worse on 2D-selected ones:
                      AP T20S / ours .59 / .65 vs .78 / .66 new)
    a retrain         a Select of 2D classes of a DeepPick's picks: retrain_route selection (a new network, the default),
                      kept_top / top (the general model fine-tuned on the best-resolved kept / all classes: top_class_labels)

Held-out sets (docs/picking-benchmark.md; recall of the true particles inside the good 2D classes after one Class2D, share
of picks in good classes; Topaz 0.2.5 on the same micrographs): 1000 hand picks - bgal .89 / .81 (Topaz trained on the
same 1000: .73 / .50), our held-out D2 set .71 / .38 (.69 / .26), HCN1 10081 .89 / .66 (.87 / .53), 10345 at the pick level (recall / precision
at the threshold) .85 / .64 (Topaz trained on the same 1000: .95 / .28 at 3.5 x the truth); no picks (general) - bgal .77 / .79 (Topaz pretrained .40 / .38), 10081
.79 / .70 (.78 / .58), our held-out D2 set .39 / .63 (.63 / .53: worse), 10345 weak (pick level .67 / .27, AP .26:
a 200 A particle at 1.345 A/px, inside the training range; cause unknown; Topaz pretrained .79 / .34, AP .44). Speed ~0.1 s per micrograph, training 1-3 min on one GPU, peak ~3 GB.

Local maxima of the probability map are stored as a Pick job's candidates (x_a, y_a, score = probability, local_std,
local_mean, inside, region), so the Pick page's threshold slider, pipeline.rethreshold, ReviewPicks and Extract work on
them unchanged. Jobs made before the rebuild keep their tables and load as before (their deeppick.pt is not read).

Numbers, the general model's training sets and comparison with Topaz: docs/picking-benchmark.md.
"""
from __future__ import annotations

import dataclasses
import math
import os
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import pathmap
from . import gpu
from . import picking as pk
from . import pickon
from .jobrules import PICK2D_JOB_TYPES
from .jobspec import params_of, settings_of
from .preprocess import _grid, crop_half
from .project import SET_JOBS, Job, Project, logged, on_job_gpu


@dataclass
class DeepPickSettings:
    diameter_a: float = 0.0             # particle (short dimension, A); 0: the diameter of the positives' Pick job
    expected_per_micrograph: float = 0.0  # particles you expect per micrograph: nnPU's class prior (loss); 0: estimated
                                        # when needed (from a BCE network's picks on micrographs it was not trained on)
    train_micrographs: int = 0          # train on at most this many of the micrographs with positives (0: all)
    steps: int = 0                      # training steps; 0: 1500 fine-tuning the general model, 3000 from scratch
    start: str = "auto"                 # auto: the general model without positives, a new network with them (route from
                                        # 2D classes, AP on T20S: new .78, fine-tuned .59); general;
                                        # scratch; picker: fine-tune the network of the DeepPick job the good particles
                                        # were picked by (a retrain from a 2D selection of its picks)
    loss: str = "auto"                  # bce: unlabelled = background; nnpu: non-negative PU (Kiryo et al. 2017), class
                                        # prior = expected_per_micrograph; auto: nnpu for 100 - 1000 good particles
                                        # covering < half the particles of their micrographs (hand picks), else bce
                                        # (picknet.choose_loss; +.014 - +.072 AP at 200 labels, -.014 - -.094 with all)
    retrain_route: str = "selection"    # a retrain from a 2D selection of a picker's picks with start auto: selection -
                                        # a new network on the selection's particles, its rejected classes as negatives;
                                        # kept_top - the general model fine-tuned 1,500 steps at 1e-4 on the kept classes
                                        # at or better than their median resolution, less the picks the picker scored
                                        # below 0.5 (0.2 when the picker ran the general model: GENERAL_TOP_SCORE_MIN),
                                        # the rejected classes as negatives (other kept classes unlabelled);
                                        # top - the same fine-tune on ALL the 2D classes at or better than their median
                                        # resolution (of those holding >= 0.5 % of the particles), kept or not, the
                                        # rejected classes outside them as negatives: it overrides the selection. AP
                                        # against the general model, 9 sets:
                                        # top -.03 - +.03 where the general model works, +.09 / +.23 where it is weak;
                                        # kept_top -.05 - +.11 (-.03 on one of two fresh sets: not the default);
                                        # selection down to -.32 (-.315 on one set)
    carry_negatives: bool = True        # a retrain: the classes rejected in earlier rounds of this picker stay negatives
                                        # (without them rounds 2-3 lost AP: docs/picking-benchmark.md)
    network: int = 0                    # a DeepPick job whose network this job picks with - its trained weights, its
                                        # threshold (as set on its page) and particle diameter: nothing is trained, no
                                        # good particles given ("train once, pick many": new micrographs, a Live
                                        # session's pick stage); 0: the network of `start` and the good particles
    threshold: float | None = None      # keep candidates with probability >= this; None: automatic (with positives,
                                        # where 5 % of held-back positives fall: keeps 95 %; else picknet.GENERAL_THRESHOLD)
    min_dist_frac: float | None = None  # x diameter: picks closer than this keep only the best; None: automatic -
                                        # picknet.GENERAL_MIN_DIST (0.35) for the general model as it is, 0.5 (as
                                        # Pick) for a trained network
    max_std: float = 2.0                # contamination filters (picking.select): local standard deviation ...
    max_mean: float = 3.0               # ... and large-scale mean, in micrograph standard deviations
    pick_on_carbon: bool = False        # keep picks on the carbon film (a sample that adsorbs to it), as Pick's
    region_filter: bool = True          # regions.py: leave out candidates off pickable ice, as Pick's (column "region")
    dark: bool = True                   # particles darker than the background (cryo); False for negative stain
    seed: int = 0                       # random seed of the training (same seed, same picker)
    curate: int = 0                     # a Curate job: only the micrographs it accepts are picked (and extracted), as
                                        # a Pick job's curate; 0: every micrograph
    gpus: str = "auto"                  # GPUs: "auto" (one free), "any:2", "all" or a list "0,2": training on the
                                        # first, picking shared among all (multigpu.map_devices)
    multiscale: str = "auto"            # auto: the general model as it is (no positives) scores at five scales
                                        # (picknet.GENERAL_SCALES) and averages them (picknet.score_map_multi);
                                        # on: also a trained network (picknet.SCALES); off: one scale
    pick_on: str = "raw"                # raw: the motion-corrected micrographs; denoised: the copies of the newest
                                        # finished Denoise job of these micrographs, for training and picking (as
                                        # Pick's pick_on: fixed at make - params denoise_job -, no fallback to raw,
                                        # positions in the raw frame, Extract from the raw micrographs). The general
                                        # model was trained on raw micrographs.

    VERSION: ClassVar[int] = 3          # 2: retrain_route (version-1 jobs: "selection", the route they ran); 3: pick_on
                                        # (older jobs: raw)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        p = dict(params)
        if from_version < 2:
            p.setdefault("retrain_route", "selection")   # made before the route: a new network on the selection
        if from_version < 3:
            p.setdefault("pick_on", "raw")           # made before the setting: the raw micrographs
        return p


# the dashboard's plain-language entry (uimeta.TYPES["DeepPick"] once the job type is registered)
UI = dict(
    name="Learned picking",
    blurb="Picks with a neural network: the general model in Celeris as it is, or fine-tuned in about a minute on "
          "particles you trust (a selection of good 2D classes, a refinement, hand picks).",
    needs="Motion-corrected micrographs; best with a job holding good particles on some of them.",
    typical="The usual route: Pick, Extract, Class2D, select the good classes, then this from that selection (a new "
            "network trained on them in 1-3 min). Without good particles it runs the general model in Celeris: fine "
            "for a first look, weaker on small particles (< 120 Å). Then extract as from a Pick job. A network "
            "trained once picks other micrographs without training again (Trained network from), also as the "
            "Live session's pick stage, where it picks each micrograph as it arrives.",
    inputs={"micrographs": dict(label="Micrographs", help="The motion-corrected, CTF-fitted micrographs to pick."),
            "positives": dict(label="Good particles", help="Particles you trust: a Select of good 2D classes (its rejected "
                                                           "classes teach what to avoid), a refinement or a ManualPick / "
                                                           "Pick job. A Select of 2D classes of this kind of job's own "
                                                           "picks retrains that picker: the kept classes are its good "
                                                           "particles, the rejected ones - and those rejected in its "
                                                           "earlier rounds - what to avoid. Leave empty to pick with the "
                                                           "general model, or with a network trained before (Trained "
                                                           "network from).")},
    fields={
        "diameter_a": dict(label="Particle diameter (Å)", help="The particle's short dimension. 0: the diameter of "
                                                              "the Pick job the good particles came from.",
                           level="basic", section=""),
        "threshold": dict(label="Score threshold", help="Keep picks the network gives at least this probability "
                                                         "(0-1). Empty: automatic. Change it later on the Pick page "
                                                         "without picking again.", level="basic", section=""),
        "network": dict(label="Trained network from", help="A finished Learned picking job whose network picks here: "
                      "its trained weights, its score threshold (as set on its page) and its particle diameter. Nothing "
                      "is trained again and Good particles stays empty: train once on good 2D classes, then pick new "
                      "micrographs (or a Live session's) with it. 0: train here, or the model in Celeris.",
                      level="basic", section="", job_types=("DeepPick",)),
        "start": dict(label="Start from", help="auto: the model in Celeris without particles, a new network with them. general: fine-tune the model in Celeris. "
                      "scratch: a new network from random weights. picker: fine-tune the network of the learned picking "
                      "job whose picks the good particles are (a retrain from a 2D selection of its picks). Not used "
                      "with a trained network from another job.",
                      level="advanced", section="Training",
                      choices=[["auto", "auto"], ["general", "general"], ["scratch", "scratch"], ["picker", "picker"]]),
        "loss": dict(label="Training loss", help="auto: positive-unlabelled (nnPU) when 100 - 1000 good particles cover "
                     "less than half of the particles on their micrographs (a few hand picks per micrograph), else the "
                     "plain loss (BCE: everything not labelled is background), as for a 2D selection of every pick. "
                     "nnPU needs the particles per micrograph: Expected particles per micrograph, or estimated.",
                     level="advanced", section="Training", choices=[["auto", "auto"], ["bce", "bce"], ["nnpu", "nnpu"]]),
        # retrain_route: on nine test sets top stayed within .03 AP of the general model where it works and gained
        # .09 - .23 where it is weak; kept_top -.05 to +.11 (lost .03 on one of two new sets); selection lost up to .32
        "retrain_route": dict(label="Retrain from", help="Retraining a picker from a 2D selection of its picks (Start "
                              "from auto). selection: a new network on the kept classes, the rejected ones what to "
                              "avoid. kept_top: the model in Celeris fine-tuned on the better half of the kept classes "
                              "by resolution, leaving out the picks the picker scored below 0.5 (below 0.2 when the "
                              "picker ran the model in Celeris untrained); the rejected classes are what to avoid. "
                              "top: the same fine-tune on the better half of all the 2D classes by resolution, kept "
                              "or not, so classes you rejected can become good particles. The "
                              "retrained network can pick worse than the original picker: compare its picks with "
                              "the original picker's before using them.",
                              level="advanced",
                              section="Training",
                              choices=[["selection", "selection"], ["kept_top", "best kept classes"],
                                       ["top", "best classes (kept or not)"]]),
        "carry_negatives": dict(label="Keep earlier rejected classes", help="Retraining a picker from a 2D selection of "
                                "its picks: the particles of classes rejected in its earlier rounds stay examples of what "
                                "to avoid, not only those of this selection.", level="advanced", section="Training"),
        "pick_on_carbon": dict(label="Keep picks on carbon", help="For a sample that sticks to the carbon film. Off: "
                               "picks on the carbon beyond the edge of a hole are left out.", level="advanced",
                               section="Picks"),
        "region_filter": dict(label="Leave out picks off ice", help="Use the region map (ice, film, thick, edge, "
                              "contamination) to leave out picks on ice crystals, edges, the carbon beyond a hole and "
                              "other non-ice.", level="advanced", section="Picks"),
        "train_micrographs": dict(label="Training micrographs", help="Train on at most this many of the micrographs "
                                  "that hold good particles. 0: all.", level="advanced", section="Training"),
        "steps": dict(label="Training steps", help="More steps fit the particles more closely (and take longer); 0 = "
                      "automatic.",
                      level="advanced", section="Training"),
        "min_dist_frac": dict(label="Minimum distance (× diameter)", help="Picks closer than this keep only the "
                              "best one. Empty: automatic, 0.35 for the general model and 0.5 for a trained network.",
                              level="advanced", section="Picks"),
        "max_std": dict(label="Max. local contrast", help="Leave out picks in regions of high local variance (carbon "
                        "edges, ice crystals), in micrograph standard deviations.", level="advanced", section="Picks"),
        "max_mean": dict(label="Max. local mean", help="Leave out picks in very dark or bright regions (thick ice, "
                         "carbon).", level="advanced", section="Picks"),
        "dark": dict(label="Dark particles", help="Particles darker than the background (cryo-EM). Off for negative "
                     "stain.", level="advanced", section="Picks"),
        "curate": dict(label="Only curated micrographs", help="A Curate micrographs job: only the micrographs it "
                       "accepts are picked (and extracted). 0: all micrographs.", level="advanced", section="Picking",
                       job_types=SET_JOBS),
        "seed": dict(label="Random seed", help="Seed of the training's random choices.", level="advanced",
                     section="Other"),
        "expected_per_micrograph": dict(label="Expected particles per micrograph",
                                        help="How many particles a typical micrograph holds: the nnPU loss's class "
                                        "prior, and what decides the automatic loss. 0: estimated when needed.",
                                        level="advanced", section="Training"),
        "pick_on": dict(label="Pick on", help="The micrographs as motion-corrected (raw), or the copies the newest "
                        "finished Denoise job of them made (denoised): the network is trained and picks on those, the "
                        "positions are placed on the raw micrographs, and Extract cuts the particles from the raw "
                        "micrographs. The model in Celeris was trained on raw micrographs.", level="advanced",
                        section="Picking", choices=[["raw", "Raw micrographs"], ["denoised", "Denoised copies"]]),
        "multiscale": dict(label="Several scales", help="auto: the general model (no good particles given) scores the micrograph at five working scales and averages them: better picks at several times the scoring time of one scale. on: also a trained network; off: one scale.", level="advanced",
                           section="Other", choices=[["auto", "auto"], ["on", "on"], ["off", "off"]]),
        "gpus": dict(label="GPUs", help="auto: one free GPU. Several (any:2, all, or numbers such as 0,2): training on "
                     "the first, the micrographs then picked on all of them, one worker each.", level="advanced",
                     section="Other", free=True,
                     choices=[["auto", "One free GPU"], ["any:2", "Two free GPUs"], ["all", "All free GPUs"]]),
    })


def prepare(mic: torch.Tensor, apix: float, diameter_a: float, ctf=None, optics=None, dark: bool = True):
    """Binned (diameter/16 per pixel), phase-flipped, band-passed micrograph, particles white, unit variance: (image,
    pixel size: a picking.WorkApix). As picking.prepare but with a milder low-pass (diameter/16 instead of /8): the
    network uses detail."""
    ny, nx = mic.shape
    wa = max(apix, diameter_a / 16)
    my = min(int(round(ny * apix / wa / 2)) * 2, ny // 2 * 2)    # (never past an odd image: picknet.prepare)
    mx = min(int(round(nx * apix / wa / 2)) * 2, nx // 2 * 2)
    wa = pk.WorkApix(apix * ny / my, apix * nx / mx)
    F = crop_half(torch.fft.rfft2(mic.float(), norm="forward"), my, mx)
    if ctf is not None and optics is not None and not optics.no_ctf:     # ctf none (MotionCtf): no phase flip
        F = F * pk.ctf_sign(my, mx, wa, ctf.defocus_u, ctf.defocus_v, ctf.angle, optics, mic.device,
                             getattr(ctf, "phase_shift", 0.0) or 0.0)
    ky, kx = _grid(my, mx, wa, mic.device)
    k2 = ky * ky + kx * kx
    F = F * (1 - torch.exp(-k2 * (2 * diameter_a) ** 2)) * torch.exp(-k2 * (diameter_a / 16) ** 2) * (-1.0 if dark else 1.0)
    F[0, 0] = 0
    img = torch.fft.irfft2(F, s=(my, mx), norm="forward")
    return img / img.std(), wa


def _valid(img: torch.Tensor, wa: float, diameter_a: float) -> torch.Tensor:
    """Pixels whose particle box lies in the micrograph's real area (padded border and half a diameter excluded)."""
    x0, x1, y0, y1 = pk.valid_bounds(img)
    e = int(math.ceil(0.5 * diameter_a / wa))
    m = torch.zeros_like(img, dtype=torch.bool)
    m[y0 + e:y1 - e, x0 + e:x1 - e] = True
    return m


def pu_loss(logit: torch.Tensor, pos: torch.Tensor, unl: torch.Tensor, pi: float, beta: float = 0.0):
    """Non-negative PU risk (Kiryo et al. 2017) with the logistic loss: pi E_p[l(f)] + max(0, E_u[l(-f)] - pi
    E_p[l(-f)]). Returns (loss to minimise, negative-class risk); when that risk goes below -beta the network has
    started to fit the unlabelled positives and the step descends on minus it instead."""
    lp, lu = logit[pos], logit[unl]

    def mean(v):                # (a batch without positives - or without unlabelled pixels - : that term is 0, not the
        return v.mean() if v.numel() else logit.sum() * 0.0     # NaN of a mean over nothing; its gradient is 0 either way)
    rp = mean(torch.nn.functional.softplus(-lp))             # positives called positive
    rpn = mean(torch.nn.functional.softplus(lp))             # positives called negative
    run = mean(torch.nn.functional.softplus(lu))             # unlabelled called negative
    neg = run - pi * rpn
    if neg < -beta:
        return -neg, neg
    return pi * rp + neg, neg


# ------------------------------------------------------------------------------------------------ the job
def positive_positions(project: Project, job) -> dict:
    """Movie id -> (n, 2) positions (A) of a job's particles: a particle job's (Select, Extract, Class2D, Refine3D, ...:
    by uid, in the extraction they descend from) or a Pick / ManualPick job's kept picks."""
    job = project.job(job)
    if job.type in PICK2D_JOB_TYPES:
        z = project.table(job, "picks").read(["x_a", "y_a", "keep"])
        k = z["keep"] > 0
        mv, xy = z["movie"][k], np.stack([z["x_a"][k], z["y_a"][k]], 1)
    else:
        ex = job if job.type == "Extract" else project.ancestor(job, ("Extract",))
        if ex is None:
            raise ValueError(f"{job.name} has no extraction to take particle positions from")
        if job.type == "Select":
            uids = project.selected_uids(job)
        elif job.type == "Extract":
            uids = None
        else:
            uids = np.unique(project.table(job, "particles").read(["uid"])["uid"])
        t = project.table(ex, "particles").read(["uid", "x_a", "y_a"])
        k = np.ones(len(t["uid"]), bool) if uids is None else np.isin(t["uid"], uids)
        mv, xy = t["movie"][k], np.stack([t["x_a"][k], t["y_a"][k]], 1)   # (re-centred extraction: its centres)
    out = {}
    for m in np.unique(mv):
        out[int(m)] = xy[mv == m].astype(np.float64)
    return out


def _diameter(project: Project, job, s: DeepPickSettings) -> float:
    if s.diameter_a > 0:
        return s.diameter_a
    pj = project.job(job)
    p = pj if pj.type in PICK_TYPES else project.ancestor(pj, PICK_TYPES)
    d = float((p.params.get("diameter_a") or p.params.get("diameter") or 0) if p is not None else 0)
    if not d > 0:
        raise ValueError("DeepPick: set diameter_a (the positives' Pick job has none)")
    return d


def deeppick_job(project: Project, micrographs, positives=None, s: DeepPickSettings | None = None, label: str = "") -> Job:
    """The diameter is taken from the positives' Pick job now when not set, so an Extract job made before this job
    runs has its box (Extract reads the picks job's diameter_a and micrographs, as for a Pick job)."""
    s = s or DeepPickSettings()
    if s.retrain_route not in ROUTES:
        raise ValueError(f"retrain_route {s.retrain_route!r}: one of {', '.join(ROUTES)}")
    s = dataclasses.replace(s, pick_on=pickon.check(s.pick_on))
    mj = project.job(micrographs)
    pj = project.job(positives) if positives else None
    dn_params, dn_ins = {}, []                         # pick_on denoised: the Denoise job fixed now
    if s.pick_on == "denoised":
        dn_params, den = pickon.fix(project, mj, int(s.curate or 0) or None)
        dn_ins = [den]
    if int(s.network or 0):                            # a network trained before: nothing to train here
        src = project.job(int(s.network))
        if src.type != "DeepPick":
            raise ValueError(f"Trained network from: {src.name} is a {src.type} job, not a Learned picking (DeepPick) job")
        if pj is not None:
            raise ValueError(f"good particles and a trained network from {src.name} both given: the network is used as "
                             "it is (nothing is trained), so leave Good particles empty - or Trained network from at 0 "
                             "to train a new one")
        net = reused_network(project, src, need_weights=False)
        if net["trained"]:                           # the weights work at the diameter / contrast they were trained at
            if s.diameter_a > 0 and abs(s.diameter_a - net["diameter_a"]) > 0.01 * net["diameter_a"]:
                raise ValueError(f"{src.name}'s network was trained for a {net['diameter_a']:g} Å particle: leave the "
                                 f"particle diameter at 0 (or {net['diameter_a']:g})")
            if bool(s.dark) != net["dark"]:
                raise ValueError(f"{src.name}'s network was trained on {'dark' if net['dark'] else 'white'} particles: "
                                 f"Dark particles must be {'on' if net['dark'] else 'off'}")
            s = dataclasses.replace(s, diameter_a=net["diameter_a"])
        elif not s.diameter_a > 0:                   # the general model, as that job ran it: its diameter
            s = dataclasses.replace(s, diameter_a=net["diameter_a"])
        if not s.diameter_a > 0:
            raise ValueError(f"{src.name} has no particle diameter: set diameter_a")
        ins = [mj, src] + ([project.job(s.curate)] if s.curate else []) + dn_ins
        return project.new_job("DeepPick", dict(params_of(s), network=src.id, micrographs=mj.id, positives=None,
                                                **dn_params), ins,
                               label or (f"net{src.id:03d}" + ("_dn" if dn_ins else "")))
    if not s.diameter_a > 0 and pj is not None:
        try:
            s = dataclasses.replace(s, diameter_a=_diameter(project, pj, s))
        except ValueError:
            pass
    if pj is None and not s.diameter_a > 0:
        raise ValueError("the general model needs the particle diameter: set diameter_a, or give good particles")
    if pj is None and s.start in ("scratch", "picker"):
        raise ValueError("a new network needs good particles to train on")
    picker = picker_of(project, pj) if pj is not None else None
    if s.start == "picker" and picker is None:
        raise ValueError(f"start picker: {pj.name} is not a selection of particles a learned picking (DeepPick) job "
                         "picked - choose a Select of 2D classes of its picks, or another start")
    if pj is not None:                                 # not ended empty (a live extraction: its particles so far)
        got = usable_positives(project, pj, mj)
        if got.id != pj.id:                            # (a Select of them made now: its own lineage)
            pj, picker = got, picker_of(project, got)
    pf = frame_of(project, pj) if pj is not None else None
    if pf is not None:
        why = frame_mismatch(project, pf, frame_of(project, mj))
        if why:
            raise ValueError(f"good particles {pj.name} are on other micrographs than {mj.name}'s: {why}. Choose the "
                             "micrographs they were picked on")
    extra = dict(retrain_of=picker.id) if picker is not None else {}
    ins = [mj] + ([pj] if pj is not None else []) + ([project.job(s.curate)] if s.curate else []) + dn_ins
    return project.new_job("DeepPick", dict(params_of(s), micrographs=mj.id, positives=pj.id if pj is not None else None,
                                            **extra, **dn_params), ins,
                           label or ((f"retrain{picker.id:03d}" if picker is not None else
                                      f"from{pj.id:03d}" if pj is not None else "general") + ("_dn" if dn_ins else "")))


def negative_positions(project: Project, pos_job) -> dict:
    """Movie id -> positions of the particles a Select left out (the classes the user rejected): known non-particles."""
    pj = project.job(pos_job)
    rj = pj.params.get("rejected_job") if pj.type == "Select" else None
    return positive_positions(project, rj) if rj else {}


def usable_positives(project: Project, pj: Job, mj: Job) -> Job:
    """The job a new network trains on, checked when the job is made. DeepPick jobs made on good particles that were
    not there - an Extract stopped before it had extracted anything, one of a failed picker that "finished" with 0
    micrographs - failed when they ran, and a Live session queued them again and again (one Live session's 010 and
    012). Refused now with what to choose instead: a job that ended without particles on the micrographs to pick (their
    MotionCtf job's), or stopped / failed with nothing (it will never finish). A Live session's running Extract (it
    never finishes while the session runs) gives the particles it has so far, as a Select job of them made now; its
    running picker is refused (its picks are not final). Any other job still to run (queued, waiting, running) is
    taken as before: the new job runs after it."""
    from .scheduler import input_status
    st = input_status(project).get(pj.id, pj.status)
    if pj.status == "running" and pj.params.get("live"):
        if pj.type != "Extract":
            raise ValueError(f"good particles: {pj.name} picks live: its picks are not final - choose its Extract job "
                             "(the particles extracted so far are taken) or a Select of good 2D classes")
        uids = project.table(pj, "particles").read(["uid"])["uid"]
        if not len(uids):
            raise ValueError(f"good particles: {pj.name} has extracted no particles yet - choose it once it has some, "
                             "or a Select of good 2D classes")
        mine = frame_of(project, mj)                  # (the frame check before the Select: no stray job on a refusal)
        why = frame_mismatch(project, frame_of(project, pj), mine) if mine is not None else ""
        if why:
            raise ValueError(f"good particles {pj.name} are on other micrographs than {mj.name}'s: {why}")
        return project.select(pj, uids, label=f"sofar{pj.id:03d}",
                              note=f"the {len(uids):,} particles {pj.name} had extracted when a learned picker was "
                                   "made on them")
    why = positives_problem(project, pj, mj, st)
    if why:
        raise ValueError(why)
    return pj                                         # (one still to run: the job runs once it has finished)


def positives_problem(project: Project, pj: Job, mj: Job, st: str | None = None) -> str | None:
    """Why good particles pj cannot train a network picking mj's micrographs, or None: pj ended without making
    anything (stopped, failed), or finished without particles on those micrographs. A job still to run is no problem
    here (the picker runs after it). st: pj's status as inputs see it (scheduler.input_status)."""
    if st is None:
        from .scheduler import input_status
        st = input_status(project).get(pj.id, pj.status)
    if st in ("failed", "cancelled"):
        return (f"good particles: {pj.name} was {'stopped' if st == 'cancelled' else 'failed'} before it made anything "
                "- choose a job that holds particles you trust (a Select of good 2D classes, a ManualPick that has "
                "picked)")
    if st != "finished":
        return None
    frame = frame_of(project, mj)
    have = set(int(m) for m in project.micrographs(frame)["movie_id"]) if frame is not None else None
    try:
        pos = positive_positions(project, pj)
    except (ValueError, KeyError, OSError) as e:
        return f"good particles: {pj.name} has no particle positions to train on ({e})"
    if not sum(len(v) for m, v in pos.items() if have is None or m in have):
        return (f"good particles: {pj.name} holds no particles on the micrographs of {(frame or mj).name} - choose a "
                "job that holds particles you trust there")
    return None


# ------------------------------------------------------------------------------------------------ retraining a picker
ROUTES = ("selection", "kept_top", "top")      # DeepPickSettings.retrain_route
TOP_SHARE_MIN = 0.005       # kept_top / top: the classes considered hold at least this share of the selection's Class2D
TOP_SCORE_MIN = 0.5         # kept_top / top: positives a trained picker scored at least this (a BCE / nnPU network)
GENERAL_TOP_SCORE_MIN = 0.2  # ... a picker that ran the general model as it is (its GE probabilities are lower: as
                             # many development-entry candidates at 0.2 as the BCE general network kept at 0.5,
                             # picknet.CONFIRM_THRESHOLD)
TOP_STEPS, TOP_LR = 1500, 1e-4   # kept_top / top: the general model fine-tuned so


def top_class_labels(project: Project, pos_job, picker: Job, diam: float, route: str) -> tuple[dict, dict, dict] | str:
    """Positives and negatives (movie id -> (n, 2) positions, A) of a retrain by route kept_top / top, and numbers for
    the summary; or why the route cannot be taken (the selection is not one of a Class2D's classes, its classes have no
    resolution, the picker has no scores). Positives: the classes at or better than the median class resolution - of
    the kept classes (kept_top) or of all classes (top) holding >= TOP_SHARE_MIN of the particles - less the particles
    the picker scored below TOP_SCORE_MIN (GENERAL_TOP_SCORE_MIN for a picker running the general model; its pick
    within 0.25 d). Negatives: the rejected classes (top: those not
    among the positives' classes). Other particles are unlabelled."""
    from scipy.spatial import cKDTree
    from .project import class_table
    sel = project.job(pos_job)
    if sel.type != "Select" or not sel.params.get("classes") or not sel.params.get("source"):
        return f"{sel.name} is not a selection of 2D classes"
    c2 = project.job(int(sel.params["source"]))
    sm = project.summary_of(c2) or {}
    tab = sm.get("table") or class_table(sm)
    tot = sum(float(r.get("particles") or 0) for r in tab) or 1.0
    kept = {int(k) for k in sel.params["classes"]}
    cons = [r for r in tab if float(r.get("particles") or 0) / tot >= TOP_SHARE_MIN and r.get("res_a") is not None
            and (route == "top" or int(r["cls"]) in kept)]
    if not cons:
        return f"{c2.name}'s classes have no resolution"
    med = float(np.median([float(r["res_a"]) for r in cons]))
    top = sorted(int(r["cls"]) for r in cons if float(r["res_a"]) <= med)
    ex = project.ancestor(c2, ("Extract",))
    if ex is None:
        return f"{c2.name} has no extraction"
    try:
        z = project.table(picker, "picks").read(["x_a", "y_a", "score"])
    except (KeyError, OSError, ValueError) as e:
        return f"{picker.name} has no pick scores ({e})"
    if not len(z["score"]):
        return f"{picker.name} has no pick scores"
    c = project.table(c2, "particles").read(["uid", "cls"])
    e = project.table(ex, "particles").read(["uid", "x_a", "y_a"])
    row = {int(u): i for i, u in enumerate(e["uid"].tolist())}
    rr = np.array([row.get(int(u), -1) for u in c["uid"]], int)
    ok = rr >= 0
    cls = np.asarray(c["cls"]).astype(int)[ok] + 1
    rr = rr[ok]
    mov = np.asarray(e["movie"])[rr]
    xy = np.stack([e["x_a"][rr], e["y_a"][rr]], 1).astype(np.float64)
    in_top = np.isin(cls, top)
    is_neg = ~np.isin(cls, sorted(kept)) & ~in_top
    score = np.full(len(xy), -1.0)
    zm = np.asarray(z["movie"])
    for m in np.unique(mov):
        k = np.nonzero(mov == m)[0]
        q = zm == m
        if q.any():
            d, j = cKDTree(np.stack([z["x_a"][q], z["y_a"][q]], 1)).query(xy[k])
            score[k] = np.where(d <= 0.25 * diam, np.asarray(z["score"])[q][j], -1.0)
    smin = TOP_SCORE_MIN if reused_network(project, picker, need_weights=False)["trained"] else GENERAL_TOP_SCORE_MIN
    is_pos = in_top & (score >= smin)
    pos, neg = {}, {}
    for m in np.unique(mov):
        k = mov == m
        if (k & is_pos).any():
            pos[int(m)] = xy[k & is_pos]
        if (k & is_neg).any():
            neg[int(m)] = xy[k & is_neg]
    if not pos:
        return f"no particle of the classes {top} scored >= {smin} by {picker.name}"
    info = dict(positives_from=route, top_classes=top, top_median_res_a=round(med, 2),
                dropped_low_score=int((in_top & ~is_pos).sum()), top_score_min=smin)
    return pos, neg, info


RETRAIN_START = "scratch"   # start "auto" on a retrain: a new network. Fine-tuning the picker's instead (start picker)
#                             lost AP on all three sets through the job (scripts/picking/retrain_check.py, 2 draws):
#                             10017 0.802 -> 0.755, HCN1 0.814 -> 0.806, our D2 set 0.738 -> 0.734; it trains ~2x faster.


def picker_of(project: Project, pos_job) -> Job | None:
    """The DeepPick job a Select's particles were picked by (Select -> ... -> Extract -> its picks), or None: what a
    DeepPick trained on that Select retrains (the route "Retrain picker from this selection")."""
    pj = project.job(pos_job)
    if pj.type != "Select" or pj.params.get("rejected_of"):    # (the left-out half of a selection retrains nothing)
        return None
    try:
        ex = project.ancestor(pj, ("Extract",))
        p = int(ex.params.get("picks") or 0) if ex is not None else 0
        j = project.job(p) if p else None
    except (KeyError, ValueError):
        return None
    return j if j is not None and j.type == "DeepPick" else None


PICK_TYPES = PICK2D_JOB_TYPES
FRAME_APIX_TOL = 0.002      # relative: micrograph pixel sizes this close are the same pixel


def frame_of(project: Project, job) -> Job | None:
    """The MotionCtf job whose micrographs a job's positions (Å from the micrograph's corner) are on: a micrographs job
    (MotionCtf, ImportMicrographs, Curate, Starred ...) itself, a picks job's micrographs, a particle job's extraction's
    micrographs; None when not known (imported particles)."""
    from .micview import _mc_job
    try:
        j = project.job(job)
        if j.type not in PICK_TYPES and j.params.get("micrographs") in (None, "", 0) and j.type != "MotionCtf":
            ex = j if j.type == "Extract" else project.ancestor(j, ("Extract",))
            if ex is not None and ex.params.get("micrographs"):
                j = project.job(int(ex.params["micrographs"]))
        elif j.type != "MotionCtf" and j.params.get("micrographs") not in (None, "", 0):
            j = project.job(int(j.params["micrographs"]))
        return _mc_job(project, j)
    except (KeyError, ValueError, TypeError):
        return None


def _flip(job) -> str | None:
    """How a MotionCtf job read its movies; None when not recorded (a stand-in MotionCtf of imported or joined
    micrographs without flip_y: compared by pixel size only)."""
    if "flip_y" not in job.params and job.params.get("imported"):
        return None
    v = job.params.get("flip_y")
    return str(v).lower() if isinstance(v, str) else ("y-flipped" if v else "as stored")


def frame_mismatch(project: Project, a, b) -> str:
    """'' when positions on MotionCtf job a's micrographs are positions on b's: the same job, or the same frame - the
    movies read the same way (flip_y) and every micrograph both hold at the same pixel size. Else why not (a different
    MotionCtf with flip_y changed, other binning or pixel size, or no micrograph in common would put positions in the
    wrong place without any error)."""
    if a is None or b is None:
        return "the micrographs its positions are on are not known"
    from .ctfrefit import motion_source               # a CTF refit's micrographs are its source's files, and its
    a, b = motion_source(project, a), motion_source(project, b)   # movies were read as the source read them
    if a.id == b.id:
        return ""
    if None not in (_flip(a), _flip(b)) and _flip(a) != _flip(b):
        return f"{a.name} reads the movies {_flip(a)}, {b.name} {_flip(b)} (flip_y)"
    ma = project.micrographs(a)[["movie_id", "apix"]]
    mb = project.micrographs(b)[["movie_id", "apix"]]
    both = ma.merge(mb, on="movie_id", suffixes=("_a", "_b"))
    if not len(both):
        return f"{a.name} and {b.name} have no micrograph in common"
    off = (both.apix_a / both.apix_b - 1).abs() > FRAME_APIX_TOL
    if off.any():
        r = both[off].iloc[0]
        return (f"{a.name}'s micrographs are at {r.apix_a:.4g} Å/px, {b.name}'s at {r.apix_b:.4g} Å/px "
                f"({int(off.sum())} of {len(both)} in common)")
    return ""


def earlier_negatives(project: Project, pos_job, frame=None) -> tuple[dict, list, list]:
    """The particles rejected in the earlier rounds of the picker a Select retrains: movie id -> positions (A), and the
    Select jobs they come from. Walks back picker -> the job that trained its network -> its good particles (a Select:
    its rejected classes) -> the picker of those, and so on. A later round's picks are clean, its 2D classes reject few,
    so without them the next network has few negatives (trained-picker experiments: rounds 2-3 then lost AP).
    frame: the MotionCtf job the new network trains on (frame_of); a round whose particles are on micrographs of
    another frame (frame_mismatch) is left out and listed in `skipped` as (Select, reason). (out, names, skipped)."""
    out, names, skipped, seen = {}, [], [], set()
    picker = picker_of(project, pos_job)
    while picker is not None and picker.id not in seen:
        seen.add(picker.id)
        try:
            src = network_source(project, picker)
        except ValueError:
            break
        if src is None or not src.params.get("positives"):
            break
        sj = project.job(int(src.params["positives"]))
        if sj.type == "Select" and sj.params.get("rejected_job"):
            why = frame_mismatch(project, frame_of(project, sj), frame) if frame is not None else ""
            if why:
                skipped.append((sj.name, why))
            else:
                for m, xy in negative_positions(project, sj).items():
                    out[m] = np.concatenate([out[m], xy]) if m in out else xy
                names.append(sj.name)
        picker = picker_of(project, sj)
    return out, names, skipped




# ------------------------------------------------------------------------------------------------ the network
def network_source(project: Project, job) -> Job | None:
    """The DeepPick job that trained the network `job` picks with: `job` itself when it trains one (good particles
    given), else the job its `network` setting names, followed through jobs that themselves reuse another's network;
    None for the general model in the package."""
    j, seen = project.job(job), set()
    while True:
        if j.id in seen:
            raise ValueError(f"{project.job(job).name}: its trained networks name each other in a loop")
        seen.add(j.id)
        m = int(j.params.get("network") or 0)
        if not m:
            return j if j.params.get("positives") else None
        j = project.job(m)
        if j.type != "DeepPick":
            raise ValueError(f"{j.name} is a {j.type} job: a trained network comes from a DeepPick job")


def reused_network(project: Project, src, need_weights: bool = True) -> dict:
    """What a job picking with DeepPick job `src`'s network takes from it: {job, trained_by, trained (False: the
    general model), path (picknet.pt; None for the general model), threshold (src's as set on its page, else the one it
    picked with, followed down the jobs it reuses; None when none has picked yet), diameter_a, dark}. need_weights:
    refuse a network not trained yet or without a known threshold (the run; making the job needs the diameter only)."""
    from . import picknet as pn
    src = project.job(src)
    tj = network_source(project, src)
    th, j, seen = None, src, set()
    while j is not None and j.id not in seen:         # src's threshold, else that of the job whose network it takes
        seen.add(j.id)
        th = j.params.get("threshold")
        if th is None:
            th = j.params.get("threshold_used")
        if th is not None:
            break
        j = project.job(int(j.params["network"])) if j.params.get("network") else None
    base = tj if tj is not None else src
    diam = float(base.params.get("diameter_a") or 0)
    if not diam > 0 and tj is not None and tj.params.get("positives"):
        try:
            diam = _diameter(project, tj.params["positives"], settings_of(tj, DeepPickSettings))
        except ValueError:
            pass
    path = tj.find("picknet.pt") if tj is not None else None
    if need_weights:
        if tj is not None and not path:
            raise ValueError(f"{tj.name} ({tj.status}) has not trained its network yet: this job picks with it once "
                             "it has")
        if th is None and tj is not None:
            raise ValueError(f"{src.name} ({src.status}) has not picked yet: the threshold of its network is not known")
    if th is None and tj is None:
        th = pn.GENERAL_THRESHOLD
    return dict(job=src.name, trained_by=tj.name if tj is not None else None, trained=tj is not None, path=path,
                threshold=None if th is None else float(th), diameter_a=diam, dark=bool(base.params.get("dark", True)))


def load_network(path: str, device=None):
    """A job's picknet.pt: picknet.save's format, or a plain state dict (what DeepPick jobs write; its widths read
    from the encoder's weights)."""
    from . import picknet as pn
    from .safeload import torch_load    # (safeload.check_checkpoint first: an allowlist of its own)
    d = torch_load(path, map_location="cpu")
    if isinstance(d, dict) and "model" in d and "widths" in d:
        return pn.load(path, device)
    widths, i = [], 0
    while f"enc.{i}.a.weight" in d:
        widths.append(int(d[f"enc.{i}.a.weight"].shape[0]))
        i += 1
    net = pn.PickNet(tuple(widths)) if widths else pn.PickNet()
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in d.items()})
    return net.to(device or "cpu").eval()


def _network(project: Project, job: Job, s: DeepPickSettings, mic_job: Job, pos_job, movies, optics, dev, log,
             load=None):
    """(network, automatic threshold, diameter, dark, kind, training numbers): another job's network (`network`), the one
    this job trained in an earlier run (resumed, or started again by a Live session: never trained twice), a network
    trained now on the good particles, or the general model. kind: general / reused / fine-tuned / new. load: movie id
    -> (image, apix, ctf) the network trains on (pick_on denoised: the Denoise job's copies); None: _load_mic."""
    from . import picknet as pn
    from .pipeline import _load_mic
    if job.params.get("network"):
        src = project.job(int(job.params["network"]))
        r = reused_network(project, src)
        mine, theirs = str(job.params.get("pick_on") or "raw"), str(src.params.get("pick_on") or "raw")
        if r["trained"] and mine != theirs:
            log(f"[deeppick] WARNING: {src.name}'s network was trained on {theirs} micrographs; this job picks on "
                f"{mine} ones")
        net = load_network(r["path"], dev) if r["path"] else pn.load(device=dev)
        diam = r["diameter_a"] if r["trained"] or not s.diameter_a > 0 else s.diameter_a
        by = f" (trained by {r['trained_by']})" if r["trained_by"] and r["trained_by"] != src.name else ""
        log(f"[deeppick] the network of {src.name}{by}, threshold {r['threshold']:.3f}, diameter {diam:g} Å: nothing "
            "trained")
        return (net, r["threshold"], diam, r["dark"] if r["trained"] else s.dark, "reused" if r["trained"] else "general",
                dict(network_from=src.name))
    picker = picker_of(project, pos_job) if pos_job is not None else None
    route = s.retrain_route if picker is not None and s.start == "auto" else "selection"
    fallback = ""                   # a route asked for that cannot run here: said in the log and the summary
    if s.retrain_route != "selection" and route == "selection" and pos_job is not None:
        fallback = (f"start {s.start}: the route applies only with start auto" if s.start != "auto" else
                    f"{pos_job.name} is not a 2D selection of a learned picking job's picks")
    if route not in ROUTES:
        raise ValueError(f"retrain_route {route!r}: one of {', '.join(ROUTES)}")
    if route != "selection" and job.params.get("retrain_route_used") == "selection":   # (an earlier run fell back)
        route = "selection"
    general = s.start == "general" or (s.start == "auto" and pos_job is None) or route != "selection"
    from_picker = picker is not None and (s.start == "picker" or (s.start == "auto" and RETRAIN_START == "picker"))
    if fallback:                    # what trains instead: the start that actually runs
        fallback = f"{fallback} - {_selection_training(general, from_picker)} instead"
        log(f"[deeppick] WARNING: retrain route {s.retrain_route}: {fallback}")
    if s.start == "picker" and picker is None:
        raise ValueError(f"start picker: {pos_job.name if pos_job is not None else 'no good particles'} - not a "
                         "selection of a learned picking job's picks")
    diam = _diameter(project, pos_job, s) if pos_job is not None else s.diameter_a
    if not diam > 0:
        raise ValueError("DeepPick: set diameter_a")
    if pos_job is None:
        return pn.load(device=dev), pn.GENERAL_THRESHOLD, diam, s.dark, "general", {}
    own = job.find("picknet.pt")
    if own and job.params.get("threshold_auto") is not None:     # trained by an earlier run of this job
        log(f"[deeppick] the network this job trained before (threshold {float(job.params['threshold_auto']):.3f}): "
            "not trained again")
        old = project.summary_of(job)
        tr = {k: old[k] for k in TRAIN_KEYS if k in old}
        return (load_network(own, dev), float(job.params["threshold_auto"]), diam, s.dark, _kind(general, picker, from_picker), tr)
    pf = frame_of(project, pos_job)
    why = frame_mismatch(project, pf, frame_of(project, mic_job)) if pf is not None else ""
    if why:
        raise ValueError(f"{pos_job.name}'s particles are on other micrographs than {mic_job.name}'s: {why}. Choose "
                         "the micrographs they were picked on, or pick again on these")
    tr0, lr, steps = {}, None, s.steps
    if fallback:
        tr0["route_fallback"] = fallback
    if route != "selection":
        route_asked = route
        lab = top_class_labels(project, pos_job, picker, diam, route)
        if isinstance(lab, str):
            route, general = "selection", s.start == "general"
            log(f"[deeppick] WARNING: retrain route {route_asked}: {lab} - {_selection_training(general, from_picker)} "
                "instead")
            tr0["route_fallback"] = lab
        else:
            pos, neg, info = lab
            tr0.update(info)
            lr, steps = TOP_LR, s.steps or TOP_STEPS
            log(f"[deeppick] retrain route {route}: positives from classes {info['top_classes']} (median "
                f"{info['top_median_res_a']:g} Å), {info['dropped_low_score']:,} picks scored < {info['top_score_min']:g} left out")
    if route == "selection":
        pos = positive_positions(project, pos_job)
        neg = negative_positions(project, pos_job)
    if picker is not None:
        project.update_params(job, retrain_route_used=route)
    if picker is not None:
        tr0["retrain_of"] = picker.name
        if s.carry_negatives:
            carried, names, skipped = earlier_negatives(project, pos_job, frame_of(project, mic_job))
            if skipped:
                tr0["negatives_skipped"] = [dict(select=n, why=w) for n, w in skipped]
                for n, w in skipped:
                    log(f"[deeppick] WARNING: the particles rejected in {n} are not carried as negatives: {w}")
            if names:
                n_c = sum(len(v) for v in carried.values())
                for m, xy in carried.items():
                    neg[m] = np.concatenate([neg[m], xy]) if m in neg else xy
                tr0.update(negatives_carried=n_c, carried_from=names)
                log(f"[deeppick] retraining {picker.name}: {n_c:,} particles rejected in earlier rounds "
                    f"({', '.join(names)}) stay negatives")
    train_ids = [m for m in movies if m in pos]
    if not train_ids:
        raise ValueError(f"{pos_job.name} has no particles on the micrographs of {mic_job.name}")
    # given (on these micrographs) vs trained on: the training's positives are after train_micrographs' cap and the
    # held-back share, its training_micrographs after the cap - the card shows both
    tr0.update(given_positives=int(sum(len(np.asarray(pos[m]).reshape(-1, 2)) for m in train_ids)),
               given_micrographs=len(train_ids))
    rng = np.random.default_rng(s.seed)
    if s.train_micrographs and len(train_ids) > s.train_micrographs:
        train_ids = sorted(rng.choice(train_ids, s.train_micrographs, replace=False).tolist())
    trained = set(train_ids)
    others = [m for m in movies if m not in trained]     # for an estimate of the particles per micrograph
    if len(others) > pn.ESTIMATE_MICS:
        others = sorted(np.random.default_rng(s.seed).choice(others, pn.ESTIMATE_MICS, replace=False).tolist())
    get = load or (lambda m: _load_mic(project, mic_job, m))                                      # noqa: E731
    if from_picker:
        src = network_source(project, picker)
        p0 = src.find("picknet.pt") if src is not None else None
        if src is not None and not p0:               # (a trained picker without its file: the general model was taken
            raise ValueError(f"{src.name} trained {picker.name}'s network, but its picknet.pt is not there: "   # in
                             "start from the general model (start general), a new network (auto) or another picker")  # its place, silently)
        init = load_network(p0, dev) if p0 else pn.load(device=dev)
        what = f"retraining {picker.name}'s network"
        if src is None:
            what += " (the general model it picked with)"
        elif src.id != picker.id:
            what += f" (trained by {src.name})"
    else:
        init = pn.load(device=dev) if general else None
        what = (f"retraining {picker.name}: the general model fine-tuned ({route})" if route != "selection" else
                f"retraining {picker.name} as a new network" if picker is not None else "")
    net, auto, tr = pn.fine_tune(init, get, train_ids, pos, neg, diam, optics, s.dark, steps, s.seed, dev, log,
                                 loss=s.loss, expected=float(s.expected_per_micrograph or 0), estimate_ids=others,
                                 what=what, lr=lr)
    tr = dict(tr0, **tr)
    path = job.out("picknet.pt")                      # whole or not at all: a live job picking with it may load it
    tmp = f"{path}.tmp{os.getpid()}"                  # while this job runs (scheduler.network_written)
    torch.save(net.state_dict(), tmp)
    pathmap.replace(tmp, path)
    project.update_params(job, threshold_auto=float(auto), loss_used=tr.get("loss"))
    return net, float(auto), diam, s.dark, _kind(general, picker, from_picker), tr


TRAIN_KEYS = ("positives", "negatives", "training_micrographs", "train_steps", "loss", "loss_why", "prior",
              "expected_used", "expected_estimated", "expected_interval", "held_back_scored", "labelled_share", "retrain_of",
              "negatives_carried", "carried_from", "negatives_skipped", "train_lr", "positives_from", "top_classes",
              "top_median_res_a", "dropped_low_score", "top_score_min", "route_fallback", "given_positives", "given_micrographs")


def _selection_training(general: bool, from_picker: bool) -> str:
    """What trains on a selection's kept / rejected classes for this start (the words of a route fallback)."""
    return ("the picker's network fine-tuned on the selection" if from_picker else
            "the model in Celeris fine-tuned on the selection" if general else "a new network on the selection")


def _kind(general: bool, picker, from_picker: bool) -> str:
    """The summary's model: fine-tuned (the general model), retrained (the picker's network fine-tuned), new."""
    return "retrained" if from_picker else "fine-tuned" if general else "new"


# ------------------------------------------------------------------------------------------------ the job
def _counts(project: Project, job: Job) -> tuple[int, int, int]:
    """(micrographs, candidates, picks) the job has written: its catalog rows."""
    with project._db() as c:
        n, nc, nk = c.execute("SELECT COUNT(*), COALESCE(SUM(n_candidates), 0), COALESCE(SUM(n_kept), 0) FROM picks "
                              "WHERE job_id=?", (job.id,)).fetchone()
    return int(n), int(nc), int(nk)


PROGRESS_S = 15.0          # while picking: the summary's micrographs / picks counts every this many seconds

# The general model as it is (no good particles) on denoised copies (pick_on denoised): warned, not refused and no
# fallback to raw. The picking comparison of the record denoise-better (five EMPIAR sets, the default Denoise job, AP
# of all candidates within 0.5 diameters of the deposited particles) run again with the network of 0.4.4,
# DeepPick's general route, raw -> denoised:
# EMPIAR-10345 .605 -> .041, 10028 .893 -> .746, 10444 .299 -> .231, 10671 .159 -> .133, 10216 level (.934 / .933);
# lower on 4 of 5. The earlier network in the same rerun: 10345 .579 -> .251, lower on 5 of 5. A network trained on the
# denoised copies from the same 2D selection: better on 1, worse on 2 of 5 (benchmarks/pick-on-denoised-2026-11.md).
GENERAL_DENOISED_WARNING = ("The general model (no good particles given) was trained on raw micrographs and can pick "
                            "far worse on denoised copies: pick on the raw micrographs (pick_on raw), or give good "
                            "particles so that a network is trained on these images.")


def denoised_warning(kind: str, denoised: bool) -> str:
    """The warning of a job that runs the general model as it is (kind general: no good particles, or the `network` of
    a job that ran it) on denoised copies; "" otherwise (raw micrographs, or a network trained on good particles)."""
    return GENERAL_DENOISED_WARNING if denoised and kind == "general" else ""


@logged
@on_job_gpu
def run_deeppick(project: Project, job, log=print) -> dict:
    """Train when there are good particles (or take the network of the job `network` names, or the general model), then
    pick the micrographs of the MotionCtf job (candidates + kept), in one of three ways:

      one run   every micrograph it has now
      beside    (param follow, scheduler.FOLLOWS) a MotionCtf still running in another process: what it has made, then
                what it adds every pipeline.FOLLOW_POLL_S, until it ends; this job ends as it did (stopped / failed:
                "stopped with" it, the picks kept; Resume goes on)
      live      (param live: a Live session's pick stage) each micrograph as the MotionCtf adds it, every
                pipeline.LIVE_POLL_S, until the session ends it - live_paused: nothing new picked; live_end: it ends
                once its MotionCtf has ended and every micrograph is picked; live_stop: it ends now (pipeline._live's
                rules for a Pick job)

    Micrographs picked by an earlier run of the job (resumed, or started again by the session) keep their picks and are
    not picked again, nor is the network trained again (picknet.pt + threshold_auto). Each micrograph is written through
    pickthreshold.job_write, so a threshold changed on the page while it runs applies from the next micrograph on (and
    re-flags those before); every candidate keeps the network's automatic threshold (auto_th)."""
    from . import multigpu
    from . import picknet as pn
    from . import pipeline as pl
    from . import regions as rg
    from .pickthreshold import catch_up, job_write
    from .pipeline import _load_mic, optics_of
    job = project.job(job)
    s = settings_of(job, DeepPickSettings)
    mic_job = project.job(job.params["micrographs"])
    pos_job = project.job(job.params["positives"]) if job.params.get("positives") else None
    dev = torch.device(gpu.one_device(s.gpus))
    optics = optics_of(project, mic_job)
    gate = LiveGate(project, job, log)              # rejected micrographs are neither trained on nor picked
    accepted = gate.accepted
    # Observe completion before taking the batch snapshot. A running source
    # is drained again by the follow loop after network initialization.
    from .cluster import lane_of
    up = None if job.params.get("live") or lane_of(job) is not None else pl.followed(project, [job])
    movies =[m for m in project.micrographs(mic_job)["movie_id"].astype(int).tolist() if accepted(m)]
    den = None
    if pickon.wanted(job.params):                   # the Denoise job fixed at make; the run log names it
        den = pickon.resolved(project, job, log)
        log(f"[deeppick] {pickon.describe(project, den)}")

    def load(m, raw_too: bool = False):              # the image trained / picked on (and the raw micrograph)
        mic, apix, ctf = _load_mic(project, mic_job, m)
        img = pickon.image(project, den, m, mic, mic_job) if den is not None else mic
        return (img, apix, ctf, mic) if raw_too else (img, apix, ctf)
    t0 = time.time()
    net, auto, diam, dark, kind, tr = _network(project, job, s, mic_job, pos_job, movies, optics, dev, log, load=load)
    warns = [w] if (w := denoised_warning(kind, den is not None)) else []
    if warns:                                        # (shown on the job page while it picks; kept in the final summary)
        log(f"[deeppick] WARNING: {w}")
        project.write_summary(job, dict(project.summary_of(job), warnings=warns))
    threshold = float(auto) if s.threshold is None else float(s.threshold)
    min_dist = float(s.min_dist_frac) if s.min_dist_frac is not None else (
        pn.GENERAL_MIN_DIST if kind == "general" else 0.5)
    upd = dict(threshold_used=threshold, threshold_auto=float(auto), min_dist_used=min_dist)
    if not s.diameter_a > 0 or abs(s.diameter_a - diam) > 1e-6:
        upd["diameter_a"] = diam
    project.update_params(job, **upd)
    pj = project.job(job.id)                         # (the filters saved with this revision: a P(ice) limit or rules
    rev = int(pj.params.get("threshold_rev") or 0)   # applied on the page before a (re)start - job_write keeps a
    from . import pickthreshold as pt_               # same-revision keep as given)
    lim = pt_._limit(pj, dict(pj.params, region_filter=s.region_filter))   # (on / off as the settings read it: an
    rules = pt_.rules_of(pj.params)                                         # absent key = the default, on)
    multi = s.multiscale == "on" or (s.multiscale == "auto" and kind == "general")   # the general model as it is
    t1 = time.time()
    devs = gpu.job_devices(s.gpus)                  # inference shared among the job's GPUs (training: the first)
    if len(devs) > 1:
        log(f"[deeppick] picking on {multigpu.describe(devs)}")
    state, nets = net.state_dict(), {}

    def init(d):                                     # the network on each worker's GPU (once per GPU for the job)
        if len(devs) == 1:
            return net, torch.device(dev)
        if str(d) not in nets:
            import copy
            n2 = copy.deepcopy(net).to(d)
            n2.load_state_dict(state)
            nets[str(d)] = (n2.eval(), torch.device(d))
        return nets[str(d)]

    def pick(st, m):                                 # one micrograph on one GPU: its picks, written by the caller
        net_, dev_ = st
        mic, apix, ctf, raw = load(m, raw_too=True)  # (pick_on denoised: mic the copy, raw for the region map)
        mic = mic.to(dev_)
        img, wa = pn.prepare(mic, apix, diam, ctf, optics, dark)
        prob = (pn.score_map_multi(net_, mic, apix, diam, ctf, optics, dark, img,
                                   npxs=pn.GENERAL_SCALES if kind == "general" else pn.SCALES)
                if multi else pn.score_map(net_, img))
        c = pn.candidates(prob, img, wa, diam, min_dist)
        if den is not None and len(c.score):        # contamination features of the raw micrograph (as Pick's)
            im_r, wa_r = pn.prepare(raw.to(dev_), apix, diam, ctf, optics, dark)
            c.local_std, c.local_mean = pk.window_features(im_r, wa_r, diam, c.xy_a)
        # the raw micrograph's real area, as Pick's inside column (pipeline_movie._inside): on the prepared image
        # valid_bounds finds no padded border (its filters leave no constant rows)
        from .pipeline_movie import inside_bounds, save_regions
        inside = np.asarray(inside_bounds(pk.valid_bounds(raw), apix, c.xy_a), bool)
        keep = np.zeros(len(c.score), bool)
        keep[pk.select(c, threshold, s.max_std, s.max_mean)] = True
        keep &= inside
        cols = dict(xy_a=c.xy_a, score=c.score, local_std=c.local_std, local_mean=c.local_mean, inside=inside,
                    auto_th=np.full(len(c.score), auto, np.float64))
        rm = rg.region_map(raw.to(dev_), apix, dark=dark)          # the region map for the page's overlay, always
        from .junkpicks import region_column         # (P(ice), 0 on a crystal, an edge or the carbon film: as Pick's)
        cols["region"] = region_column(rm, raw.to(dev_), apix, c.xy_a, c.score, keep, diam, dark, on_carbon=s.pick_on_carbon)
        save_regions(job.per_movie("Regions", project.movie(m), ".npz"), rm.compact())
        if lim > 0:                                  # the job's limit (region_min; default regions.MIN_ICE)
            keep &= cols["region"] >= lim
        if rules:
            xy = np.asarray(c.xy_a, np.float64).reshape(-1, 2)
            zr = pt_.rule_values(project, pj, dict(cols, movie=np.full(len(xy), int(m)), x_a=xy[:, 0], y_a=xy[:, 1]),
                                 pj.params)
            keep &= pt_.rules_mask(rules, zr)
        return cols, keep

    picked = set(pl._done_ids(project, job))         # an earlier run's micrographs: kept as they are
    if picked:
        log(f"[deeppick] {len(picked)} micrographs picked by an earlier run of this job: kept")
    tried = gate.tried                               # a micrograph its Curate job left out: when it was looked at

    prog = dict(steps=None, i=0, shown=time.time())

    def write(m, r):                                 # (the job's one writer: this thread)
        cols, keep = r
        job_write(project, job, m, cols, keep, threshold, rev, log)
        picked.add(int(m))
        if prog["steps"] is not None:                # progress: the run strip, a log line every minute, and the
            prog["i"] += 1                           # summary's counts every PROGRESS_S (the page's numbers)
            prog["steps"](prog["i"])
            if time.time() - prog["shown"] >= PROGRESS_S:
                prog["shown"] = time.time()
                refresh()

    def do(ids, now_all: bool = False) -> int:
        """Pick those of ids not picked yet that its Curate job accepts (one it left out: again after
        pipeline.LIVE_RETRY_S, at once when its gate changed, or now_all): how many were picked."""
        gate.now()
        now = time.time()
        todo = []
        for m in ids:
            m = int(m)
            if m in picked or (not now_all and now - tried.get(m, -1e18) < pl.LIVE_RETRY_S):
                continue
            if not accepted(m):
                tried[m] = now
                continue
            todo.append(m)
        if todo:
            if len(todo) > 1:
                from .progress import Steps
                prog.update(steps=Steps(len(todo), "micrographs picked", log=log, tag="[deeppick]", every=60.0,
                                        last=not job.params.get("live")), i=0)
            try:
                multigpu.map_devices(devs, todo, pick, write, init=init)
            finally:
                prog["steps"] = None
            if len(todo) > 1:
                refresh()
        return len(todo)

    def refresh():
        n, nc, nk = _counts(project, job)
        project.write_summary(job, dict(project.summary_of(job), micrographs=n, candidates=nc, picks=nk,
                                        picks_per_micrograph=round(nk / max(n, 1), 1), diameter_a=diam))

    status, error, mode = "finished", None, "one run"
    if job.params.get("live"):
        mode = "live"
        status, error = _live_loop(project, job, mic_job, do, refresh, log, poll=gate.now)
    elif up is not None:
        mode = f"beside {up.name}"
        status, error = _follow_loop(project, job, up, do, log)
    else:
        do(movies, now_all=True)
    project.table(job, "picks").close()
    n, n_cand, n_keep = _counts(project, job)
    old = project.summary_of(job)
    summ = {k: old[k] for k in pl.SUMMARY_KEEP if k in old}
    summ.update(micrographs=n, candidates=n_cand, picks=n_keep, threshold=round(float(threshold), 4),
                picks_per_micrograph=round(n_keep / max(n, 1), 1), diameter_a=diam, gpus=len(devs),
                model=kind, pick_seconds=round(time.time() - t1, 1), train_seconds=round(t1 - t0, 1), **tr)
    if error:
        summ["error"] = error
    if warns:
        summ["warnings"] = warns
    log(f"[deeppick] {n_keep:,} picks ({n_cand:,} candidates) on {n} micrographs ({mode}), threshold {threshold:.3f}; "
        f"train {t1 - t0:.0f} s, pick {time.time() - t1:.0f} s")
    project.set_status(job, status, summ)
    if catch_up(project, job, log) is not None:      # a threshold changed on its page while it ran: applied now
        summ = project.summary_of(job)
    return summ


class LiveGate:
    """A picking job's micrograph gate - its curate job (a Curate job, the Live session's in mode panel: the Motion
    correction page's micrograph panel; Starred; Best micrographs) - read again from the catalog before every pass
    (now()): the Live session may give a running job its gate, or another one, and the verdicts change with the
    panel's limits and hand verdicts. A changed gate or changed verdicts: the micrographs it left out (tried) are
    looked at again at once, not after pipeline.LIVE_RETRY_S. The job says which gate it applies (pipeline.gate_ack)."""

    def __init__(self, project: Project, job: Job, log=print, tag: str = "[deeppick]"):
        from . import curate as cur
        from . import pipeline as pl
        self.p, self.id, self.log, self.tag, self.cur, self.pl = project, job.id, log, tag, cur, pl
        self.live = bool(job.params.get("live"))
        self.g = pl.gate_of(project, [job])
        self._refuse(job, self.g)
        self.rev = cur.revision(project, self.g)
        self.tried: dict = {}                    # a micrograph the gate left out: when it was looked at

    def _refuse(self, job: Job, g):
        """A gate holding another MotionCtf job's micrographs than the job picks (pipeline.gate_mismatch): refused."""
        why = self.pl.gate_mismatch(self.p, [job], g) if g is not None else ""
        if why:
            raise ValueError(why)

    def accepted(self, m) -> bool:
        if self.g is None:
            return True
        try:
            return self.cur.accepted(self.p, self.g, m)
        except ValueError:                       # its Curate job has not run yet: a live job looks again later
            if self.live:
                return False
            raise

    def now(self):
        j = self.p.job(self.id)
        g = self.pl.gate_of(self.p, [j])
        self._refuse(j, g)
        rev = self.cur.revision(self.p, g)
        if rev != self.rev:
            held = len(self.tried)
            self.tried.clear()
            if (g is None) != (self.g is None) or (g is not None and self.g is not None and g.id != self.g.id):
                self.log(f"{self.tag} micrograph gate: " + (f"{g.name}" if g is not None else "none (every micrograph)")
                         + (f" - {held} micrograph{'s' * (held > 1)} held back looked at again" if held else ""))
            elif held:
                self.log(f"{self.tag} the micrograph gate's verdicts changed - {held} micrograph{'s' * (held > 1)} "
                         "held back looked at again")
        self.g, self.rev = g, rev
        self.pl.gate_ack(self.p, j, g)


def _drive_batches(batches, do):
    """Run each picker pass and send its count back to the polling loop."""
    count = None
    while True:
        try:
            ids, ending = batches.send(count)
        except StopIteration as end:
            return end.value
        count = do(ids, now_all=ending)


def _follow_loop(project: Project, job: Job, up: Job, do, log, tag: str = "[deeppick]") -> tuple[str, str | None]:
    return _drive_batches(_follow_batches(project, job, up, log, tag), do)


def _follow_batches(project, job, up, log, tag):
    """Beside a MotionCtf running in another process (pipeline._follow's rules): what it has made, then what it adds
    every pipeline.FOLLOW_POLL_S, until it is no longer running; then the rest. (status, error) as it ended."""
    from . import pipeline as pl
    imp = project.ancestor(job, "Import")
    n_all = len(project.movies(imp)) if imp is not None else 0
    dead_since, st = None, "running"
    log(f"{tag} beside {up.name} (running): its micrographs as they come; this job ends after it")
    while True:
        u = project.job(up.id)
        st, dead_since = pl.follow_state(project, u, dead_since)
        ending = st != "running"
        ids = pl._ids_of(project, u)
        pl._follow_note(project, [job], u, len(ids), n_all, "ended" if ending else "running")
        yield ids, ending
        if ending:
            break
        time.sleep(pl.FOLLOW_POLL_S)
    if st != "finished":
        log(f"{tag} {up.name} {'was stopped' if st == 'cancelled' else 'failed'}: this job stops too, its picks "
            f"kept (Resume {up.name} and this job resumes with it)")
        return (("cancelled", f"stopped with {up.name}") if st == "cancelled" else
                ("failed", f"{up.name} failed: resume {up.name} and this job resumes with it"))
    log(f"{tag} {up.name} has finished: this job has picked all of it")
    return "finished", None


def _live_loop(project: Project, job: Job, mic_job: Job, do, refresh, log, tag: str = "[deeppick]",
               poll=None) -> tuple[str, str | None]:
    return _drive_batches(_live_batches(project, job, mic_job, refresh, log, tag, poll), do)


def _live_batches(project, job, mic_job, refresh, log, tag, poll):
    """A Live session's pick stage (pipeline._live's rules, for one job): every micrograph its MotionCtf has made, then
    each new one, every pipeline.LIVE_POLL_S, whatever that job does; live_paused: nothing new; live_end: it ends once
    its MotionCtf has ended and nothing is left; live_stop: it ends now. A threshold changed on the page is applied
    while it waits too (pickthreshold.catch_up). (status, error) as it ended."""
    from . import pipeline as pl
    log(f"{tag} live: every new micrograph as it comes; it ends when the session ends it")
    last_new, waiting_logged, last_refresh = None, False, 0.0
    while True:
        cur = project.job(job.id)
        if cur.params.get("live_stop"):
            log(f"{tag} live: stopped by the user")
            _live_ended(project, cur)
            return "cancelled", "stopped by the user"
        if cur.params.get("live_yield"):
            _live_ended(project, cur)
            return "cancelled", None
        pl._threshold_catch_up(project, cur, log)
        if poll is not None:                     # (its micrograph gate as the catalog has it now: LiveGate.now)
            try:
                poll()
            except Exception as e:               # noqa: BLE001 - logged; looked at again at the next poll
                log(f"{tag} micrograph gate not read: {type(e).__name__}: {e}")
        ending, paused = bool(cur.params.get("live_end")), bool(cur.params.get("live_paused"))
        u = project.job(mic_job.id)
        up_ended = pl.input_done(u)                # (running: it may add micrographs; stopped / failed: it may be resumed)
        did = 0
        if not paused:
            done = pl._done_ids(project, cur)
            new = [i for i in pl._ids_of(project, u) if i not in done]
            if new:
                pl._live_note(project, cur, "working", dict(done=len(done), todo=len(new), last_new=last_new))
                did = yield new, ending
                if did:
                    if waiting_logged:
                        log(f"{tag} live: {did} new micrograph{'s' * (did > 1)} picked")
                    last_new, waiting_logged = time.time(), False
        if did and time.time() - last_refresh > pl.LIVE_REFRESH_S:
            last_refresh = time.time()
            refresh()
        if ending and up_ended and did == 0 and not paused:
            log(f"{tag} live: the session ended it")
            _live_ended(project, project.job(job.id))
            return "finished", None
        pl._live_note(project, project.job(job.id), "paused" if paused else "ending" if ending else "waiting",
                      dict(done=len(pl._done_ids(project, cur)), last_new=last_new))
        if not waiting_logged and not did:
            log(f"{tag} live: caught up - waiting for new micrographs" + (" (paused)" if paused else ""))
            waiting_logged = True
        time.sleep(pl.LIVE_POLL_S)


def _live_ended(project: Project, job: Job):
    s = project.summary_of(job)
    if "live" in s:
        project.write_summary(job, dict(s, live=dict(s["live"], state="ended", since=time.time())))
