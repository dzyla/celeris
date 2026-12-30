# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModelMap ("Map from model"): an atomic model (a PDB id, a file or a fitted model) as a map at a chosen resolution,
pixel size and box - a map job (map.mrc) that every map input takes: a refinement's or classification's starting
reference, a template for picking or template matching, a mask, a comparison.

The density is modelval.model_map (five-Gaussian electron scattering factors of each atom with its B-factor or one B
for all), then low-passed: "cosine" (a raised-cosine edge between 0.85 and 1.15 / resolution, as a refinement's
reference filter), "gaussian" (a Gaussian of the B-factor whose amplitude falls to exp(-1) at 1 / resolution:
B = 4 res^2) or none. The grid: another map's (its box, pixel size and origin: the model stays in that map's frame; a
box or pixel size given instead of the map's keeps that frame - the map's centre voxel at the same point, as
jobs.map_to_box resamples), a
particle set's box and pixel size (the model centred), or the box and pixel size given (0: 1/3 of the resolution, the
model's extent + 2 x the resolution, centred). A centred map keeps the shift in its header origin, so the model still
lies on it (Fit model / Map vs model read the origin). A model that its fit placed in the mirrored map (FitModel's
hand_flipped) has its coordinates in the mirrored frame: on a grid input its map is mirrored back onto that map
(grid_hand; the summary's mirrored_to_grid and a warning say so).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import pathmap
from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged


@dataclass
class ModelMapSettings:
    model: str = ""                 # the atomic model: a PDB id (downloaded) or a .pdb / .cif file; empty: the model of
                                    # the model input (a fit)
    assembly: str = ""              # PDB id: a biological assembly (1, 2, ...) instead of the deposited model
    chains: str = ""                # only these chains (e.g. "A, B"); empty: all
    resolution_a: float = 8.0       # low-pass to this resolution (A); with filter none not applied, but still recorded as
                                    # the map's resolution (what jobs taking the map read: fits, validation, starts)
    apix: float = 0.0               # pixel size (A); 0: the grid input's, else a third of the resolution
    box: int = 0                    # box (px); 0: the grid input's, else the model's extent + 2 x the resolution
    b_factor: float = -1.0          # one B-factor (A^2) for every atom; -1: each atom's own
    filter: str = "cosine"          # low-pass: cosine (sharp edge at the resolution), gaussian (B = 4 res^2) or none
    centre: bool = True             # no grid input: the model's centre on the box centre (the shift kept in the header's
                                    # origin)
    sym: str = "C1"                 # the map's symmetry, recorded for jobs that start from it
    hydrogens: bool = False         # include hydrogen atoms when the model has them


def model_map_job(project: Project, model_job=None, grid=None, particles=None, s: ModelMapSettings = None,
                  label: str = "") -> Job:
    from .modelval import is_pdb_id
    s = s or ModelMapSettings()
    if not s.model and model_job in (None, "", 0):
        raise ValueError("Map from model: give the model (a PDB id or a .pdb / .cif file) or a fitted model job")
    if s.resolution_a <= 0:
        raise ValueError("Map from model: resolution_a must be > 0")
    if s.filter not in ("cosine", "gaussian", "none"):
        raise ValueError(f"filter {s.filter!r}: cosine, gaussian or none")
    from .abinitio import symmetry_ops
    symmetry_ops(s.sym or "C1")
    params, ins = dict(params_of(s), sym=str(s.sym or "C1").upper()), []
    for name, ref in (("model_job", model_job), ("grid", grid), ("particles", particles)):
        if ref in (None, "", 0):
            continue
        if name == "grid":
            from .jobinputs import need
            j = need(project, ref, who="ModelMap")
            params[name] = str(ref) if ":" in str(ref) else j.id
        else:
            j = project.job(ref)
            params[name] = j.id
        if j.id not in [x.id for x in ins]:
            ins.append(j)
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) else os.path.splitext(os.path.basename(m))[0]) if m else f"fit{params['model_job']:03d}"
    return project.new_job("ModelMap", params, ins, label or f"{tag}_{s.resolution_a:g}A")


def model_to_map(model, resolution_a: float, apix: float = 0.0, box: int = 0, origin_a=None, b_factor: float = -1.0,
                 filter: str = "cosine", hydrogens: bool = False, dev=None) -> tuple[np.ndarray, float, np.ndarray]:
    """The model's map: (map (box^3, z y x), pixel size, origin (x, y, z A)). origin_a None: the model centred (its
    centroid on voxel box // 2)."""
    from dataclasses import replace
    from .modelfit import lowpass
    from .modelval import model_map
    apix = float(apix) if apix and apix > 0 else max(0.5, resolution_a / 3.0)
    xyz = np.asarray(model.xyz, np.float64)
    c = xyz.mean(0)
    if not box:
        ext = float(np.linalg.norm(xyz - c, axis=1).max()) if len(xyz) else 10.0
        box = int(math.ceil((2 * ext + 2 * resolution_a + 10) / apix))
        box += box % 2
    origin = (c - (box // 2) * apix) if origin_a is None else np.asarray(origin_a, np.float64)
    m = model if b_factor is None or b_factor < 0 else replace(model, b=np.full(len(model), float(b_factor), np.float32))
    v = model_map(m, int(box), apix, origin, hydrogens=hydrogens, dev=dev)
    if filter == "cosine":
        v = lowpass(v, apix, resolution_a)
    elif filter == "gaussian":
        n = v.shape[0]
        from .maputil import kgrid3
        k2 = (kgrid3(n, v.device) / (n * apix)) ** 2
        v = torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-k2 * resolution_a ** 2), s=v.shape)
    return v.cpu().numpy().astype(np.float32), apix, origin


def grid_hand(project: Project, job, s: ModelMapSettings, v: np.ndarray, jm: dict, log=print) -> tuple:
    """(map, None or {fit, note, cc, cc_other_hand}): the model map put in the grid map's hand. A fit that placed the
    model in the mirrored map (modelval.mirrored_fit: FitModel's hand_flipped, or the fit behind refinements of its
    model) leaves the model's coordinates in the mirrored frame, so its map on the grid of the map it was fitted
    into is that map's mirror image (z about the centre voxel, voltools.flip_hand) - a mask or a comparison made from
    it would lie on the wrong side. It is mirrored back, unless the grid is the fit's own mirrored map. On the grid
    map's own box and pixel size the two hands are also correlated with it and a clearly better one (by 0.02) kept."""
    from . import modelval as mv
    from .voltools import flip_hand
    mj = job.params.get("model_job")
    if s.model.strip() or mj in (None, "", 0):
        return v, None
    fit = mv.mirrored_fit(project, project.job(mj))
    if fit is None:
        return v, None
    own = mv._flipped_map(fit)
    flip = not (own and os.path.realpath(own) == os.path.realpath(str(jm["source"])))
    g = np.asarray(jm["map"], np.float32)
    cc = cc_o = None
    if g.shape == v.shape:
        def corr(a, b):
            a, b = a - a.mean(), b - b.mean()
            d = float(np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()))
            return float((a * b).sum() / d) if d > 0 else 0.0
        c_as, c_fl = corr(v, g), corr(np.asarray(flip_hand(v)), g)
        if abs(c_fl - c_as) > 0.02:             # (a clear difference decides, as modelmaps.prepare: else the rule above)
            flip = c_fl > c_as
        cc, cc_o = (c_fl, c_as) if flip else (c_as, c_fl)
        cc, cc_o = round(cc, 4), round(cc_o, 4)
    if not flip:
        return v, None
    note = (f"{fit.name} placed the model in the mirrored map: the map from the model is mirrored back so that it lies "
            f"on {jm['name']} (that map's hand, the mirror image of the model's)")
    log(f"[modelmap] {note}" + (f"; correlation with it {cc} (not mirrored {cc_o})" if cc is not None else ""))
    return np.ascontiguousarray(flip_hand(v)), dict(fit=fit.name, note=note, cc=cc, cc_other_hand=cc_o)


@logged
def run_model_map(project: Project, job, log=print) -> dict:
    from . import modelval as mv
    from .importmap import _write
    from .plots3d import map_views_figure
    job = project.job(job)
    s = settings_of(job, ModelMapSettings)
    t0 = time.time()
    path, model = mv.resolve_model(project, s, job.params.get("model_job"), log=log)
    model = mv.select_chains(model, s.chains)
    apix, box, origin, src = s.apix, s.box, None, "the model"
    jm = None
    if job.params.get("grid") not in (None, ""):
        from .voltools import job_maps
        jm = job_maps(project, job.params["grid"], halves=False)
        n0 = int(jm["map"].shape[0])
        apix, box = s.apix or jm["apix"], s.box or n0
        from .voltools import cube_origin
        origin = cube_origin(jm["source"], jm["apix"], n0)
        if abs(apix - jm["apix"]) >= 1e-6 * apix or box != n0:      # another pixel size / box: the grid's frame kept
            origin = origin + (n0 // 2) * jm["apix"] - (box // 2) * apix   # (its centre voxel's point, as map_to_box)
        src = jm["name"]
    elif job.params.get("particles") not in (None, ""):
        from .jobinputs import _geometry, _reg
        pj = project.job(job.params["particles"])
        b, a = _geometry(project, pj, project.summary_of(pj) if pj.status == "finished" else {}, _reg())
        if not (b and a):
            raise ValueError(f"{pj.name}: no box / pixel size found for its particles")
        apix, box, src = s.apix or a, s.box or int(b), pj.name
    centre = origin is None and s.centre
    if origin is None and not s.centre:
        origin = np.zeros(3)
    v, apix, origin = model_to_map(model, s.resolution_a, apix, box, None if centre else origin, s.b_factor,
                                   s.filter, s.hydrogens)
    n = v.shape[0]
    inside = (model.xyz - origin[None]) / apix
    frac = float((((inside >= 0) & (inside < n)).all(1)).mean()) if len(model) else 0.0
    warnings = []
    mirrored = None
    if jm is not None:
        v, mirrored = grid_hand(project, job, s, v, jm, log)
        if mirrored:
            warnings.append(mirrored["note"])
    for name in ("map.mrc", "map_nomask.mrc"):
        _write(job.out(name), v, apix, origin)
    map_views_figure(job.out("map_views.png"), [v], ["map"], f"{job.name} · {os.path.basename(path)} at "
                                                             f"{s.resolution_a:g} Å")
    if frac < 0.99:
        warnings.append(f"{100 * (1 - frac):.1f} % of the atoms lie outside the box: a larger box (or no grid input) "
                        f"keeps the whole model")
    if s.resolution_a < 2 * apix:
        warnings.append(f"resolution {s.resolution_a} A is finer than Nyquist ({2 * apix:.2f} A) at this pixel size")
    summ = dict(model=pathmap.rel(path, project.root) if path.startswith(str(project.root)) else path,
                atoms=int(len(model)), chains=int(len(np.unique(model.chain.astype(str)))),
                resolution_a=float(s.resolution_a),
                resolution_source=("model map (low-pass)" if s.filter != "none" else
                                   "model map (stated; not low-passed: filter none)"), box=int(n),
                apix=round(float(apix), 5), sym=str(s.sym or "C1").upper(), origin_a=[round(float(x), 3) for x in origin],
                grid=src, atoms_in_box=round(frac, 4), filter=s.filter,
                b_factor="model" if s.b_factor < 0 else float(s.b_factor), warnings=warnings,
                seconds=round(time.time() - t0, 1))
    if mirrored:
        summ["mirrored_to_grid"] = {k: mirrored[k] for k in ("fit", "cc", "cc_other_hand") if mirrored.get(k) is not None}
    log(f"[modelmap] {os.path.basename(path)}: {len(model):,} atoms -> {n} px at {apix:.4f} A/px, {s.resolution_a:g} A "
        f"({s.filter}), grid from {src}")
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if not s.get("box"):
        return ""
    return (f"{s['resolution_a']:g} Å · box {s['box']} · pixel {s.get('apix', 0):.3f}"
            + warn_mark(s))


def spec():
    """The ModelMap entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("ModelMap", "a map computed from an atomic model (PDB id, file or a fitted model) at a resolution, "
                   "pixel size and box (or another map's / the particles' grid): a starting reference or template",
                   ModelMapSettings,
                   (Input("model_job", ("FitModel", "ModelFromSequence", "Structor", "RefineModel"), optional=True, doc="a job holding the model (a fit); or the model "
                                                                        "setting"),
                    Input("grid", (), optional=True, kind="map", classes=False,
                          doc="a map whose box, pixel size and origin the model map takes"),
                    Input("particles", (), optional=True, kind="particles", classes=False,
                          doc="particles whose box and pixel size the model map takes (the model centred)")),
                   model_map_job, run_model_map, key=key, figures=("map_views.png",), holds=("map",))
