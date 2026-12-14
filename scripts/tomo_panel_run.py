# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tomography panel: one public EMPIAR entry from tilt movies (or tilt stacks)
to a refined subtomogram average, every stage scored against the entry's independent answer, in ONE process (one LSF
job per entry, on the code checkout of PYTHONPATH). Built on the panel.json written by scripts/tomo_panel_build.py.

    python scripts/tomo_panel_run.py run PANEL_JSON KEY --out-dir DIR [--stages main|comparator|import,...] [--redo STAGE]
    python scripts/tomo_panel_run.py report DIR [--md STATUS.md] [--json results.json]

Chain (every job through celeris.api inline, label "panel:<stage>"; settings = Celeris defaults, the built-in presets
named below, and only what a user states - panel.json `import` / `motion` / `particle`):
  import       TomoImport (mdoc + movies, or tilt stacks) with the stated pixel size, voltage, Cs, dose, tilt axis
  motion       TomoMotionCtf (the stated binning of super-resolution movies and gain; on stacks: the CTF fit only)
  align        TomoAlign
  reconstruct  TomoReconstruct
  pick         TomoPick template: a map from an INDEPENDENT EMDB entry, the stated diameter and symmetry
  extract2     TomoExtract preset "Bin 2 for refinement"
  refine2      TomoRefine3D preset "Bin 2 from picks", reference = the template, symmetry and diameter stated
  ctfrefine    TomoCtfRefine
  polish       TomoPolish
  extract1     TomoExtract preset "Bin 1 for high resolution" (tilts = the polish)
  refine1      TomoRefine3D preset "Bin 1 from a bin-2 refinement" (reference = refine2)

Deposited picks (--stages deposited): dpick = TomoPick mode star on the entry's deposited picks brought into our
tomograms by the same registration the pick scorer uses (none deposited: RELION 5 centred coordinates as they are),
then the template chain's stages from it (dextract2 ... drefine1): everything after picking on the same particles as
the RELION 5 arm (scripts/tomo_panel_relion.py).

Comparator (--stages comparator, in a process of its own: the cluster's GPUs are in Exclusive_Process mode, so AreTomo2
cannot open the GPU this process already holds - "GPU 0 is invalid"): aretomo = AreTomo2 on the motion stage's tilt
images, aretomo_reconstruct / aretomo_pick = TomoImport of its .aln files, TomoReconstruct, TomoPick as above.

A stage that raises is a result (stage, error, traceback); the later stages are skipped. A finished stage of the same
type and label in the project is reused (a second call adds what is missing; --redo names stages to make again).

Scores (scripts/tomo_panel_score.py; both hands wherever a hand can be wrong):
  align        TomoAlign's own summary (landmark residual / held-out cc per series, rejected tilts, axis)
  reconstruct  registration of each tomogram to the deposited one (truth.tomograms): best cc of the proper and of the
               improper orientations (mirror = the hand differs), affine residual
  pick         recall / precision / F1 against the deposited picks within truth.radius_a (and 0.7 / 1.4 x), at the
               job's own cut-off and the best F1 over the score ranking; the answer brought into our frame by that
               registration, or by point-set registration where no deposited tomogram is given (an upper bound)
  refine*      the job's corrected masked FSC 0.143 (summary resolution_a) and the FSC against the deposited EMDB map
               (answer.map) in a soft sphere, each hand
Every stage: wall seconds, GPU hours (1 GPU), the job's warnings. Results: DIR/results/<KEY>.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import tomo_panel_score as ps  # noqa: E402

STAGES = ("import", "motion", "align", "reconstruct", "pick", "extract2", "refine2", "ctfrefine", "polish",
          "extract1", "refine1", "aretomo", "aretomo_reconstruct", "aretomo_pick",
          "dpick", "dextract2", "drefine2", "dctfrefine", "dpolish", "dextract1", "drefine1")
COMPARATOR = ("aretomo", "aretomo_reconstruct", "aretomo_pick")    # AreTomo2's alignment of the same tilt images
DEPOSITED = ("dpick", "dextract2", "drefine2", "dctfrefine", "dpolish", "dextract1", "drefine1")   # from deposited picks
# drefine2 on coordinates without orientations (TomoPick star: identity poses, tilt prior 0): every orientation searched
# first, as RELION's Refine3D does from such picks. 10988 (19,516): the preset alone 27.8 A, vs EMD-51648 FSC 0.5 157 A
# (a wrong map); with this 14.1 A, 14.8 A, 31 min (global_iters 5 at 7.5 deg: ~7 h per global iteration)
DEPOSITED_SEARCH = dict(global_iters=2, global_step_deg=15.0, global_cone_deg=180.0, sigma_tilt_deg=0.0,
                        res_start_a=40.0, n_iter=12)
ARETOMO = os.environ.get("ARETOMO2", "")      # the AreTomo2 binary for the comparator stages (no default)
ARETOMO_Z_A = 2000.0           # AreTomo2 -AlignZ (Å): one value for every entry (no per-entry hand-measured thickness)
TYPES = dict(import_="TomoImport", motion="TomoMotionCtf", align="TomoAlign", reconstruct="TomoReconstruct",
             pick="TomoPick", extract2="TomoExtract", refine2="TomoRefine3D", ctfrefine="TomoCtfRefine",
             polish="TomoPolish", extract1="TomoExtract", refine1="TomoRefine3D", aretomo="TomoImport",
             aretomo_reconstruct="TomoReconstruct", aretomo_pick="TomoPick", dpick="TomoPick", dextract2="TomoExtract",
             drefine2="TomoRefine3D", dctfrefine="TomoCtfRefine", dpolish="TomoPolish", dextract1="TomoExtract",
             drefine1="TomoRefine3D")
PRESETS = dict(extract2="Bin 2 for refinement", refine2="Bin 2 from picks", extract1="Bin 1 for high resolution",
               refine1="Bin 1 from a bin-2 refinement")
PRESETS.update({"d" + k: v for k, v in PRESETS.items()})
KEEP_SUMMARY = ("tilt_series", "tilts", "tilts_used", "defocus_median_a", "ctf_fit_median_a", "drift_median_a",
                "hand_from_ctf", "slope_vs_tan", "frames", "resid_mean_a", "held_out_cc", "landmarks", "aligned",
                "rejected_tilts", "axis_consensus", "tomograms", "apix", "shape", "candidates", "picks",
                "picks_per_tomogram", "cutoff", "particles", "images", "resolution_a", "resolution_interp_a",
                "resolution_unmasked_a", "resolution_sphere_a", "resolution_loose_a", "box", "sym",
                "orientation_change_deg_median", "tilts_fitted", "delta_abs_median_a", "shift_median_a",
                "warp_rms_median_a", "seconds", "not_aligned", "methods", "series_without_landmarks")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _type(stage):
    return TYPES["import_" if stage == "import" else stage]


def _brief(d):
    """A JSON-able short form of a summary value (lists / dicts of a few items kept, long ones cut)."""
    if isinstance(d, dict):
        return {k: _brief(v) for k, v in list(d.items())[:40]}
    if isinstance(d, (list, tuple)):
        return [_brief(v) for v in d[:40]]
    if isinstance(d, float):
        return round(d, 5)
    return d


# ------------------------------------------------------------------------------------------------ the answer
def truth_points(spec: dict, series: str):
    """The deposited picks of one series as (points, frame): frame 'vox' = voxels (x, y, z) of the deposited
    tomogram (spec voxel_a), 'centred_a' = Å about that reconstruction's centre (x, y, z)."""
    kind, pat = spec["format"], spec["picks"].format(series=series)
    files = sorted(glob.glob(pat))
    if not files:
        return None, None
    f = files[0]
    if kind == "auto":
        kind = dict(txt="txt_xyz_vox", csv="csv_xyz_vox", mrc="label_mrc", star="relion_star",
                    coords="coords_xyz_vox").get(f.rsplit(".", 1)[-1].lower(), "txt_xyz_vox")
    if kind in ("txt_xyz_vox", "coords_xyz_vox"):
        return np.loadtxt(f, ndmin=2, comments="#")[:, :3].astype(float), "vox"
    if kind == "csv_xyz_vox":
        return np.loadtxt(f, ndmin=2, delimiter=",", comments="#")[:, :3].astype(float), "vox"
    if kind == "label_mrc":
        import mrcfile
        from scipy import ndimage as ndi
        with mrcfile.mmap(f, permissive=True) as m:
            lab = np.asarray(m.data)
        ids = np.unique(lab)
        ids = ids[ids > 0]
        if len(ids) > 20:                                  # instance labels
            com = ndi.center_of_mass(np.ones(lab.shape, np.uint8), lab, ids)
        else:                                              # a mask: connected components >= 20 % of the median size
            cc, n = ndi.label(lab > 0)
            sizes = ndi.sum(np.ones(lab.shape, np.uint8), cc, np.arange(1, n + 1))
            keep = np.arange(1, n + 1)[sizes >= max(3, 0.2 * np.median(sizes))]
            com = ndi.center_of_mass(np.ones(lab.shape, np.uint8), cc, keep)
        return np.asarray(com, float)[:, ::-1].copy(), "vox"
    if kind == "relion_star":
        from celeris.star import read_star
        blocks = read_star(f)
        df = next(b for k, b in blocks.items() if "rlnTomoName" in b.columns or "rlnCoordinateX" in b.columns
                  or "rlnCenteredCoordinateXAngst" in b.columns)
        if "rlnTomoName" in df.columns:
            df = df[df["rlnTomoName"].astype(str).map(lambda s: _series_key(s) == _series_key(series))]
        if "rlnCenteredCoordinateXAngst" in df.columns:
            p = df[["rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst",
                    "rlnCenteredCoordinateZAngst"]].to_numpy(float)
            if spec.get("apply_origins", True) and "rlnOriginXAngst" in df.columns:
                p = p - df[["rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst"]].to_numpy(float)
            return p, "centred_a"
        return df[["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]].to_numpy(float), "vox"
    raise ValueError(f"unknown truth format {kind}")


def _series_key(name: str) -> str:
    return re.sub(r"[^0-9a-z]", "", os.path.basename(str(name)).lower().split(".")[0])


# ------------------------------------------------------------------------------------------------ the chain
class Run:
    def __init__(self, panel: str, key: str, out_dir: str, redo=()):
        with open(panel) as f:
            pj = json.load(f)
        self.entry = next(e for e in pj["entries"] if e["key"] == key)
        self.key, self.out_dir, self.redo = key, out_dir, set(redo)
        self.root = os.path.join(out_dir, "projects", key)
        os.makedirs(os.path.join(out_dir, "results"), exist_ok=True)
        self.out_path = os.path.join(out_dir, "results", f"{key}.json")
        self.res = json.load(open(self.out_path)) if os.path.exists(self.out_path) else {}
        self.res.update(key=key, empiar=self.entry.get("empiar"), host=platform.node(),
                        code=_code_version(), series=self.entry.get("series"))
        self.res.setdefault("stages", {})
        import celeris as cel
        self.prj = cel.open(self.root, create=not os.path.exists(os.path.join(self.root, "project.json")))
        self.jobs = {}
        self.reg = {}                                  # series -> deposited-tomogram registration (with its map)

    def save(self):
        tmp = self.out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.res, f, indent=1, default=str)
        os.replace(tmp, self.out_path)

    def _done(self, stage):
        st = self.prj.store
        jobs = st.jobs()
        t = _type(stage)
        # the newest finished job of the stage; the catalog keeps a label as "panel_<stage>" (the folder name's form:
        # matching "panel:<stage>" alone found none, so every rerun ran every stage again and a comparator or
        # deposited-picks run in a process of its own skipped all its stages)
        want = {f"panel:{stage}", f"panel_{stage}"}
        for r in sorted(jobs[(jobs["type"] == t) & (jobs["status"] == "finished")].itertuples(), key=lambda r: -int(r.id)):
            if (st.job(r.id).label or "") in want:
                return self.prj.job(r.id)
        return None

    def settings(self, stage) -> tuple[dict, dict, str | None]:
        e, j = self.entry, self.jobs
        if stage == "import":
            return {}, dict(e["import"]), None
        if stage == "motion":
            return dict(tilts=j["import"].id), dict(e.get("motion") or {}), None
        if stage == "align":
            return dict(tilts=j["motion"].id), dict(e.get("align") or {}), None
        if stage == "reconstruct":
            return dict(tilts=j["align"].id), dict(e.get("reconstruct") or {}), None
        p = e["particle"]
        if stage == "pick":
            return dict(tomograms=j["reconstruct"].id), dict(mode="template", reference=p["template"],
                                                             diameter_a=p["diameter_a"], symmetry=p["sym"]), None
        if stage == "extract2":         # (an entry's extract2 / extract1: a box the user states, e.g. a large particle)
            return dict(picks=j["pick"].id), dict(e.get("extract2") or {}), PRESETS[stage]
        if stage == "refine2":
            return dict(stacks=j["extract2"].id), dict(sym=p["sym"], diameter_a=p["diameter_a"],
                                                       reference_map=p["template"]), PRESETS[stage]
        if stage == "ctfrefine":
            return dict(stacks=j["refine2"].id), {}, None
        if stage == "polish":
            return dict(stacks=j["refine2"].id, tilts=j["ctfrefine"].id), {}, None
        if stage == "extract1":
            return dict(picks=j["refine2"].id, tilts=j["polish"].id), dict(e.get("extract1") or {}), PRESETS[stage]
        if stage == "refine1":
            return dict(stacks=j["extract1"].id, reference=j["refine2"].id), dict(sym=p["sym"],
                                                                                  diameter_a=p["diameter_a"]), PRESETS[stage]
        if stage == "dpick":
            return dict(tomograms=j["reconstruct"].id), dict(mode="star", star=self.deposited_star(),
                                                             diameter_a=p["diameter_a"]), None
        if stage in DEPOSITED:                                     # the template chain's settings, its jobs d-prefixed
            base = stage[1:]
            saved = dict(self.jobs)
            try:
                for k in ("pick", "extract2", "refine2", "ctfrefine", "polish", "extract1"):
                    if "d" + k in self.jobs:
                        self.jobs[k] = self.jobs["d" + k]
                inputs, st, preset = self.settings(base)
                if stage == "drefine2":   # the picks have no orientations: what a user states then - search them all
                    st = dict(st, **DEPOSITED_SEARCH)
                return inputs, st, preset
            finally:
                self.jobs.clear()
                self.jobs.update(saved)
        if stage == "aretomo":
            folder = self.run_aretomo()
            return dict(tilts=j["motion"].id), dict(alignments=folder), None
        if stage == "aretomo_reconstruct":
            return dict(tilts=j["aretomo"].id), dict(e.get("reconstruct") or {}), None
        if stage == "aretomo_pick":
            return dict(tomograms=j["aretomo_reconstruct"].id), dict(mode="template", reference=p["template"],
                                                                     diameter_a=p["diameter_a"], symmetry=p["sym"]), None
        raise KeyError(stage)

    def deposited_in_ours(self, rec_stage="reconstruct") -> dict:
        """{series: (N, 3) deposited picks in Å, our tilt-series frame (as the picks table's x_a, y_a, z_a)}, brought
        there as score_picks does: registration onto the deposited tomogram, or - none deposited, RELION 5 centred
        coordinates (hiv: RELION's tutorial picks, Celeris' geometry is RELION 5's) - as they are."""
        from celeris import tomoview
        tr = self.entry.get("truth") or {}
        if tr.get("tomograms") and rec_stage not in self.reg:
            if self.jobs.get(rec_stage) is None:
                self.jobs[rec_stage] = self._done(rec_stage)
            self.score_tomograms(rec_stage)
        _, tset = tomoview.tilt_set(self.prj.store, self.jobs[rec_stage].id)
        made = set(self._tomograms(rec_stage))
        out, how = {}, {}
        for s in tset.series:
            name = s["name"]
            if name not in made:            # (no tomogram: not aligned - the template arm picks none there either)
                how[name] = "no tomogram of ours (series not aligned)"
                continue
            gt, frame = truth_points(tr, name)
            reg = self.reg.get(rec_stage, {}).get(name)
            if gt is None:
                how[name] = "no deposited picks"
                continue
            if reg is not None:
                if frame == "centred_a":
                    gt = gt / reg["deposited_apix"] + np.array(reg["deposited_shape"][::-1]) // 2
                pts = reg["map"](gt)
                pts[:, 2] += reg["z_offset_a"]
                how[name] = dict(registration="tomogram", cc=reg["cc"], mirror=reg["mirror"])
            elif frame == "centred_a":
                pts = np.asarray(gt, float)
                how[name] = dict(registration="none: deposited RELION 5 centred coordinates as they are")
            else:
                how[name] = "voxel picks without a deposited tomogram: no frame to bring them into"
                continue
            out[name] = pts
        self.res["deposited_picks"] = dict(how=how, particles={k: len(v) for k, v in out.items()})
        return out

    def deposited_star(self) -> str:
        pts = self.deposited_in_ours()
        if not pts:
            raise RuntimeError(f"no deposited picks in our frame: {self.res.get('deposited_picks')}")
        path = os.path.join(self.out_dir, "deposited", self.key, "deposited_particles.star")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("\n# version 50001\n\ndata_particles\n\nloop_\n_rlnTomoName #1\n_rlnCenteredCoordinateXAngst #2\n"
                    "_rlnCenteredCoordinateYAngst #3\n_rlnCenteredCoordinateZAngst #4\n")
            for name, p in pts.items():
                for x, y, z in p:
                    f.write(f"{name} {x:.2f} {y:.2f} {z:.2f}\n")
        self.res["deposited_picks"]["star"] = path
        return path

    def score_deposited_pick(self) -> dict:
        """The star picks against the coordinates written (TomoPick's reading of RELION 5 centred coordinates is
        the frame the deposited arm starts from): per series the largest distance from each written point to the
        nearest pick (Å)."""
        P = self.prj.store
        job = self.jobs["dpick"].id
        tab = P.table(job, "picks").read()
        from celeris import tomoview
        _, tset = tomoview.tilt_set(P, job)
        want = self.deposited_in_ours()
        out = {}
        for ts, s in enumerate(tset.series):
            m = np.asarray(tab["movie"]) == ts
            xyz = np.stack([np.asarray(tab[k], float)[m] for k in ("x_a", "y_a", "z_a")], 1)
            w = want.get(s["name"])
            if w is None or not len(xyz):
                out[s["name"]] = dict(picks=int(m.sum()), written=0 if w is None else len(w))
                continue
            d = np.sqrt(((w[:, None, :] - xyz[None]) ** 2).sum(-1)).min(1)
            out[s["name"]] = dict(picks=int(m.sum()), written=len(w), max_dist_a=round(float(d.max()), 2),
                                  median_dist_a=round(float(np.median(d)), 2))
        return dict(series=out, how=self.res.get("deposited_picks", {}).get("how"))

    def run_aretomo(self) -> str:
        """AreTomo2 on every series' motion-corrected tilt images (a stack in tilt order + .rawtlt), the stated
        tilt axis, -AlignZ ARETOMO_Z_A, no volume: DIR/aretomo/<key>/<series>.aln (TomoImport matches .aln rows to
        the tilts by angle). Records per series return code and seconds in the results."""
        import subprocess

        import mrcfile

        from celeris.tomo_io import TiltSeriesSet
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            raise RuntimeError("this process already holds the GPU (Exclusive_Process: AreTomo2 would find no GPU): "
                               "run the comparator stages in a process of their own (--stages comparator)")
        P = self.prj.store
        ts = TiltSeriesSet.load(P, self.jobs["motion"].id)
        out = os.path.join(self.out_dir, "aretomo", self.key)
        os.makedirs(out, exist_ok=True)
        info = {}
        for i, ser in enumerate(ts.series):
            name = ser["name"]
            aln = os.path.join(out, f"{name}.aln")
            if os.path.exists(aln):
                info[name] = dict(reused=True)
                continue
            r = ts.rows(i)
            fl = list(ts.tilt_files(P, i, "micrograph"))
            if len(fl) != len(np.asarray(ts.tilts["enabled"])[r]):     # (a series without motion-corrected images)
                info[name] = dict(skipped=f"{len(fl)} tilt images")
                continue
            en = np.asarray(ts.tilts["enabled"], bool)[r] & np.array([bool(f) and os.path.exists(f) for f in fl], bool)
            if en.sum() < 5:                                    # (no motion-corrected images: nothing to align)
                info[name] = dict(skipped=f"{int(en.sum())} tilt images")
                continue
            tilt = np.asarray(ts.tilts["tilt_deg"], float)[r][en]
            axis = float(np.nanmedian(np.asarray(ts.tilts["axis_deg"], float)[r]))
            files = [f for f, k in zip(fl, en) if k]
            order = np.argsort(tilt)
            with mrcfile.open(files[0], permissive=True) as f:
                ny, nx = f.data.shape[-2:]
                apix = float(f.voxel_size.x)
            stack = os.path.join(out, f"{name}.mrc")
            with mrcfile.new_mmap(stack, shape=(len(files), ny, nx), mrc_mode=2, overwrite=True) as m:
                for k, o in enumerate(order):
                    with mrcfile.open(files[o], permissive=True) as f:
                        m.data[k] = np.asarray(f.data, np.float32).reshape(ny, nx)
                m.voxel_size = apix
            with open(os.path.join(out, f"{name}.rawtlt"), "w") as f:
                f.write("\n".join(f"{t:.2f}" for t in tilt[order]) + "\n")
            if not ARETOMO:
                raise SystemExit("set ARETOMO2 to the AreTomo2 binary (no default) for the comparator stages")
            cmd = [ARETOMO, "-InMrc", stack, "-OutMrc", os.path.join(out, f"{name}_vol.mrc"),
                   "-AngFile", os.path.join(out, f"{name}.rawtlt"), "-TiltAxis", f"{axis:.2f}",
                   "-AlignZ", str(int(round(ARETOMO_Z_A / apix))), "-VolZ", "0", "-OutBin", "8", "-Gpu", "0",
                   "-PixSize", f"{apix:.4f}"]
            t0 = time.time()
            with open(os.path.join(out, f"{name}.log"), "w") as lg:
                rc = subprocess.run(cmd, cwd=out, stdout=lg, stderr=subprocess.STDOUT).returncode
            found = [q for q in glob.glob(os.path.join(out, "*.aln")) if os.path.basename(q).startswith(name)]
            if found and found[0] != aln:
                os.replace(found[0], aln)
            info[name] = dict(returncode=rc, seconds=round(time.time() - t0, 1), aln=os.path.exists(aln),
                              tilts=int(len(files)), apix=apix, axis_deg=round(axis, 2))
            try:
                os.remove(stack)
            except OSError:
                pass
            log("aretomo", name, info[name])
        self.res.setdefault("aretomo_runs", {}).update(info)
        self.save()
        if not glob.glob(os.path.join(out, "*.aln")):
            raise RuntimeError(f"AreTomo2 wrote no alignment: {info}")
        return out

    def stage(self, stage) -> bool:
        rec = self.res["stages"].get(stage) or {}
        done = None if stage in self.redo else self._done(stage)
        if done is not None:
            self.jobs[stage] = done
            if rec.get("status") == "finished" and rec.get("job") == done.id and "score" in rec \
                    and stage not in getattr(self, "rescore", ()):
                log(stage, "reused", done.name)
                return True
        t0 = time.time()
        rec = dict(type=_type(stage))
        try:
            if done is None:
                inputs, st, preset = self.settings(stage)
                rec.update(inputs={k: int(v) for k, v in inputs.items()}, settings=st, preset=preset)
                log(stage, "start", _type(stage), json.dumps(st, default=str)[:300], preset or "")
                r = self.prj.run(_type(stage), inputs, st, inline=True, label=f"panel:{stage}", preset=preset,
                                 log=False)
                self.jobs[stage] = r
                rec["seconds"] = round(time.time() - t0, 1)
            else:
                rec.update(reused=True)
            j = self.jobs[stage]
            summ = self.prj.store.summary_of(j.id) or {}
            rec.update(job=j.id, name=j.name, status=self.prj.store.job(j.id).status,
                       summary={k: _brief(summ[k]) for k in KEEP_SUMMARY if k in summ},
                       warnings=[str(w)[:400] for w in (summ.get("warnings") or [])],
                       job_seconds=summ.get("seconds"))
            rec["gpu_h"] = round(float(rec.get("job_seconds") or rec.get("seconds") or 0) / 3600.0, 3)
        except Exception as e:                                         # noqa: BLE001 - a crash is a result
            rec.update(status="crashed", error=f"{type(e).__name__}: {e}"[:2000], traceback=traceback.format_exc()[-6000:],
                       seconds=round(time.time() - t0, 1))
            self.res["stages"][stage] = rec
            self.res["crashed_at"] = stage
            self.save()
            log(stage, "CRASHED", rec["error"][:400])
            return False
        try:
            t1 = time.time()
            rec["score"] = self.score(stage)
            rec["score_seconds"] = round(time.time() - t1, 1)
        except Exception as e:                                         # noqa: BLE001 - a scorer's failure too
            rec["score"] = dict(error=f"{type(e).__name__}: {e}"[:1000], traceback=traceback.format_exc()[-4000:])
        self.res["stages"][stage] = rec
        self.res.pop("crashed_at", None)
        self.save()
        log(stage, rec.get("status"), rec.get("seconds"), "s", json.dumps(rec.get("score"), default=str)[:600])
        return True

    # -------------------------------------------------------------------------------------------- scorers
    def score(self, stage) -> dict:
        if stage == "align":
            return self.score_align()
        if stage in ("reconstruct", "aretomo_reconstruct"):
            return self.score_tomograms(stage)
        if stage in ("pick", "aretomo_pick"):
            return self.score_picks(stage, "reconstruct" if stage == "pick" else "aretomo_reconstruct")
        if stage in ("refine2", "refine1", "drefine2", "drefine1"):
            return self.score_map(stage)
        if stage == "dpick":
            return self.score_deposited_pick()
        return {}

    def score_align(self) -> dict:
        s = self.prj.store.summary_of(self.jobs["align"].id) or {}
        out = {}
        for ser in s.get("series") or []:
            if isinstance(ser, dict):
                out[str(ser.get("name"))] = {k: _brief(v) for k, v in ser.items()
                                             if k in ("resid_mean_a", "resid_heldout_a", "held_out_cc", "landmarks",
                                                      "method", "engine", "axis_deg", "tilt_axis_deg", "rejected",
                                                      "aligned", "hand", "psi_deg", "tilts_used", "heldout", "beads")}
        return dict(resid_mean_a=s.get("resid_mean_a"), held_out_cc=s.get("held_out_cc"), series=out)

    def _tomograms(self, stage="reconstruct"):
        from celeris import tomoview
        return tomoview.tomograms(self.prj.store, self.jobs[stage].id)

    def score_tomograms(self, stage="reconstruct") -> dict:
        tr = self.entry.get("truth") or {}
        pat = tr.get("tomograms")
        if not pat:
            return dict(note="no deposited tomogram for this entry")
        import mrcfile
        out = {}
        for name, T in self._tomograms(stage).items():
            files = sorted(glob.glob(pat.format(series=name)))
            if not files:
                out[name] = dict(error="no deposited tomogram")
                continue
            with mrcfile.mmap(self.prj.store.abs(T["path"]), permissive=True) as f:
                ours = np.array(f.data, np.float32)
            with mrcfile.mmap(files[0], permissive=True) as f:
                dep = np.array(f.data, np.float32)
            with mrcfile.open(files[0], header_only=True, permissive=True) as f:
                hdr_apix = float(f.voxel_size.x)
            dep_apix = float(tr.get("tomogram_apix") or hdr_apix)
            r = ps.register_volumes(ours, float(T["apix"]), dep, dep_apix,
                                    voxel_a=float(tr.get("register_voxel_a") or 40.0))
            r["z_offset_a"] = float(T.get("z_offset_a") or 0.0)
            self.reg.setdefault(stage, {})[name] = r
            out[name] = {k: v for k, v in r.items() if k != "map"}
            out[name].update(ours_shape=list(ours.shape), deposited_shape=list(dep.shape), deposited_apix=dep_apix,
                             deposited_file=os.path.basename(files[0]))
            r["deposited_shape"], r["deposited_apix"] = list(dep.shape), dep_apix
            log("registration", name, json.dumps(out[name])[:300])
        return out

    def score_picks(self, stage="pick", rec_stage="reconstruct") -> dict:
        from celeris import tomoview
        tr = self.entry.get("truth") or {}
        if not tr.get("picks"):
            return dict(note="no deposited picks")
        P = self.prj.store
        job = self.jobs[stage].id
        tab = P.table(job, "picks").read()
        _, tset = tomoview.tilt_set(P, job)
        names = [s["name"] for s in tset.series]
        if tr.get("tomograms") and rec_stage not in self.reg:
            if self.jobs.get(rec_stage) is None:
                self.jobs[rec_stage] = self._done(rec_stage)
            self.score_tomograms(rec_stage)
        out = {}
        R = float(tr.get("radius_a") or 0.5 * self.entry["particle"]["diameter_a"])
        if self.jobs.get(rec_stage) is None:
            self.jobs[rec_stage] = self._done(rec_stage)
        made = set(self._tomograms(rec_stage)) if self.jobs.get(rec_stage) is not None else set(names)
        for ts, name in enumerate(names):
            if name not in made:        # (never aligned - hiv's series without movies: their deposited picks are not
                out[name] = dict(note="no tomogram of ours: not scored")   # counted as missed)
                continue
            gt, frame = truth_points(tr, name)
            if gt is None:
                out[name] = dict(error="no deposited picks for this series")
                continue
            m = np.asarray(tab["movie"]) == ts
            xyz = np.stack([np.asarray(tab[k], float)[m] for k in ("x_a", "y_a", "z_a")], 1)
            score = np.asarray(tab["score"], float)[m]
            keep = np.asarray(tab["keep"], bool)[m]
            reg = self.reg.get(rec_stage, {}).get(name)
            if frame == "centred_a" and reg is not None:          # Å about the deposited tomogram's centre -> voxels
                gt = gt / reg["deposited_apix"] + np.array(reg["deposited_shape"][::-1]) // 2
                frame = "vox"
            if frame == "vox" and reg is not None:
                truth_a = reg["map"](gt)
                truth_a[:, 2] += reg["z_offset_a"]
                how = dict(registration="tomogram", cc=reg["cc"], mirror=reg["mirror"])
            else:
                sc = tr.get("picks_apix") or tr.get("tomogram_apix") or 1.0
                best = None
                for a_ in (sc if isinstance(sc, (list, tuple)) else [sc]) if frame == "vox" else [1.0]:
                    pts = gt * float(a_)
                    if frame == "vox":
                        pts = pts - np.median(pts, 0)
                    rp = ps.register_points(pts, xyz[keep] if keep.sum() >= 20 else xyz, R)
                    if best is None or rp["matched"] > best[0]["matched"]:
                        best = (rp, pts, a_)
                rp, pts, a_ = best
                truth_a = rp["map"](pts)
                how = dict(registration="points (an upper bound: the registration uses our picks)", picks_apix=a_,
                           **{k: v for k, v in rp.items() if k != "map"})
            row = ps.pick_scores(xyz, score, keep, truth_a, R)
            row.update(how)
            out[name] = row
        tot = dict(truth=sum(r.get("truth", 0) for r in out.values()), kept=sum(r.get("kept", 0) for r in out.values()),
                   matched=sum((r.get(f"r{int(round(R))}") or {}).get("matched", 0) for r in out.values()))
        tot["recall"] = round(tot["matched"] / max(tot["truth"], 1), 3)
        tot["precision"] = round(tot["matched"] / max(tot["kept"], 1), 3)
        tot["f1"] = round(2 * tot["recall"] * tot["precision"] / max(tot["recall"] + tot["precision"], 1e-9), 3)
        return dict(radius_a=R, total=tot, series=out)

    def score_map(self, stage) -> dict:
        from celeris.maputil import read_mrc
        j = self.jobs[stage]
        s = self.prj.store.summary_of(j.id) or {}
        out = dict(resolution_a=s.get("resolution_a"), resolution_interp_a=s.get("resolution_interp_a"),
                   particles=s.get("particles"), apix=s.get("apix"), box=s.get("box"))
        A = self.entry.get("answer") or {}
        m, a = read_mrc(self.prj.store.job(j.id).find("map_nomask.mrc"))
        d = self.entry["particle"]["diameter_a"]
        if A.get("map") and os.path.exists(A["map"]):
            e, ea = read_mrc(A["map"])
            out["vs_deposited_map"] = ps.map_scores(m, a, e, ea, d, log=log, answer_body=A.get("mask") == "body")
            out["deposited_map"] = os.path.basename(A["map"])
        if A.get("relion_map") and os.path.exists(A["relion_map"]):     # the RELION comparator, in its own mask
            e, ea = read_mrc(A["relion_map"])
            mk = read_mrc(A["relion_mask"]) if A.get("relion_mask") and os.path.exists(A["relion_mask"]) else (None, 0)
            out["vs_relion_map"] = ps.map_scores(m, a, e, ea, d, mask=mk[0], mask_apix=mk[1], log=log)
        return out

    def run(self, stages):
        t0 = time.time()
        for st in STAGES:
            if st not in stages:
                d = self._done(st)
                if d is not None:
                    self.jobs[st] = d
                continue
            chain = list(COMPARATOR if st in COMPARATOR else ("import", "motion", "align", "reconstruct") + DEPOSITED
                         if st in DEPOSITED else [x for x in STAGES if x not in COMPARATOR + DEPOSITED])
            if any(self.res["stages"].get(x, {}).get("status") in ("crashed", "skipped") and x in stages
                   and chain.index(x) < chain.index(st) for x in chain) or (st in COMPARATOR and "motion" not in self.jobs) \
                    or (st in DEPOSITED and "reconstruct" not in self.jobs):
                self.res["stages"][st] = dict(status="skipped", why="an earlier stage crashed")
                self.save()
                continue
            self.stage(st)
        self.res["seconds_this_call"] = round(time.time() - t0, 1)
        S = self.res["stages"]
        self.res["gpu_h_total"] = round(sum(float(v.get("gpu_h") or 0) for k, v in S.items() if k not in COMPARATOR), 3)
        self.res["gpu_h_comparator"] = round(sum(float(v.get("gpu_h") or 0) for k, v in S.items() if k in COMPARATOR), 3)
        self.save()


def _code_version() -> dict:
    root = os.path.join(HERE, "..")
    out = {}
    for f in ("VERSION",):
        p = os.path.join(root, f)
        if os.path.exists(p):
            out["version_file"] = open(p).read().strip()[:80]
    try:
        import subprocess
        r = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["git"] = r.stdout.strip()
    except Exception:                                                  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------------------------------------ report
def _v(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def report(out_dir: str, md: str = "", js: str = ""):
    recs = []
    for p in sorted(glob.glob(os.path.join(out_dir, "results", "*.json"))):
        with open(p) as f:
            recs.append(json.load(f))
    lines = ["# Tomography panel: STATUS", "",
             f"Written {time.strftime('%Y-%m-%d %H:%M')} by scripts/tomo_panel_run.py report from {len(recs)} entries.", "",
             "| entry | code | crashed at | align resid (A) / held-out cc | tomogram reg. cc (proper / improper) | "
             "picks recall / precision / F1 | refine2 res (A) | refine1 res (A) | vs EMDB FSC 0.5 (A), hand | GPU h | warnings | "
             "AreTomo2: tomogram reg. cc / picks F1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        S = r.get("stages", {})
        al = (S.get("align") or {}).get("score") or {}
        rc = (S.get("reconstruct") or {}).get("score") or {}
        regs = [v for v in rc.values() if isinstance(v, dict) and "cc" in v]
        reg = "-" if not regs else f"{np.mean([v['proper_cc'] for v in regs]):.2f} / {np.mean([v['improper_cc'] for v in regs]):.2f}"
        pk = ((S.get("pick") or {}).get("score") or {}).get("total") or {}
        r2 = (S.get("refine2") or {}).get("score") or {}
        r1 = (S.get("refine1") or {}).get("score") or {}
        last = r1 if r1.get("resolution_a") else r2
        vs = last.get("vs_deposited_map") or {}
        hand = vs.get("better_hand")
        vtxt = "-" if not hand else f"{_v(vs[hand].get('fsc05_a'), 1)} ({hand}; other {_v(vs[[h for h in ('as_is', 'flipped') if h != hand][0]].get('fsc05_a'), 1)})"
        nw = sum(len(v.get("warnings") or []) for k, v in S.items() if k not in COMPARATOR)
        ar = [v for v in ((S.get("aretomo_reconstruct") or {}).get("score") or {}).values()
              if isinstance(v, dict) and "cc" in v]
        apk = ((S.get("aretomo_pick") or {}).get("score") or {}).get("total") or {}
        atxt = (f"{np.mean([v['cc'] for v in ar]):.2f}" if ar else "-") + f" / {_v(apk.get('f1'), 3)}"
        if (S.get("aretomo") or {}).get("status") in ("crashed", "skipped"):
            atxt = S["aretomo"]["status"]
        lines.append(f"| {r['key']} | {(r.get('code') or {}).get('version_file', '')[:8]} | {r.get('crashed_at') or '-'} | "
                     f"{_v(al.get('resid_mean_a'))} / {_v(al.get('held_out_cc'), 3)} | {reg} | "
                     f"{_v(pk.get('recall'), 3)} / {_v(pk.get('precision'), 3)} / {_v(pk.get('f1'), 3)} | "
                     f"{_v(r2.get('resolution_a'))} | {_v(r1.get('resolution_a'))} | {vtxt} | {_v(r.get('gpu_h_total'))} | {nw} | {atxt} |")
    lines += ["", "## Per entry, per stage", ""]
    for r in recs:
        lines += [f"### {r['key']} (EMPIAR-{r.get('empiar')}; series {', '.join(r.get('series') or [])})", "",
                  "| stage | job | status | wall s | GPU h | warnings |", "|---|---|---|---|---|---|"]
        for st in STAGES:
            v = r.get("stages", {}).get(st)
            if not v:
                continue
            w = "; ".join(v.get("warnings") or [])[:300]
            err = v.get("error", "")[:200]
            lines.append(f"| {st} | {v.get('name', '-')} | {v.get('status')} {err} | {_v(v.get('seconds'), 0)} | "
                         f"{_v(v.get('gpu_h'), 3)} | {w} |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    if md:
        with open(md, "w") as f:
            f.write(text)
    if js:
        with open(js, "w") as f:
            json.dump(recs, f, indent=1, default=str)
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("panel")
    a.add_argument("key")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--stages", default=",".join(STAGES))
    a.add_argument("--redo", default="")
    a.add_argument("--rescore", default="", help="stages whose finished job is scored again (a scorer changed)")
    b = sub.add_parser("report")
    b.add_argument("out_dir")
    b.add_argument("--md", default="")
    b.add_argument("--json", default="")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        alias = dict(main=[x for x in STAGES if x not in COMPARATOR + DEPOSITED], comparator=list(COMPARATOR),
                     deposited=list(DEPOSITED))
        stages = [x for s in args.stages.split(",") if s for x in alias.get(s, [s])]
        bad = [s for s in stages if s not in STAGES]
        if bad:
            raise SystemExit(f"unknown stages {bad}; known: {STAGES}")
        r = Run(args.panel, args.key, args.out_dir, [s for s in args.redo.split(",") if s])
        r.rescore = {x for s in args.rescore.split(",") if s for x in alias.get(s, [s])}
        r.run(stages)
    else:
        report(args.out_dir, args.md, args.json)


if __name__ == "__main__":
    main()
