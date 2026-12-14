# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EMPIAR panel benchmark: one public data set (100 movies) from movies to scored maps in
ONE LSF job per entry on the cluster (its jobs run from the project's queue on that node, each in a process of its own), every
job's settings at their defaults except what a user states about the data (acquisition, particle size, symmetry).
Built on scripts/e2e_bench.py (Bench: the chain, interventions, stage records, scoring).

    python scripts/panel_run.py run PANEL_JSON ID --out-dir DIR [--arms default,tm,deposited] [--purge]
    python scripts/panel_run.py report DIR [--md RESULTS.md] [--json results.json]

Arms (each from the same Import -> MotionCtf -> blob Pick):
  default    Extract -> Class2D -> Select (rule below) -> InitialModel (the deposited symmetry, stated as the user's
             choice) -> Refine3D -> Sharpen. Helical entries: filament Pick -> Extract -> Class2D -> Select ->
             Refine3D (helical, cylinder start, the EMDB rise / twist) -> Sharpen; the other twist sign only when that
             refinement fails or its map does not dock (an intervention).
  tm         TemplateMatch with a template from ANOTHER data set (panel.json template_candidates) -> Extract ->
             Reconstruct at the TM poses (with the omit check) -> Refine3D from the TM poses -> Sharpen. The template's
             hand is kept: a map at TemplateMatch poses has the template's hand whatever the micrographs' orientation
             (e2e_bench.template_flip); the coordinate orientation is recorded beside it. Not for filaments.
  deposited  upper reference: the authors' particles at the authors' poses. Their coordinates placed on our
             micrographs (orientation below, each micrograph's offset to our blob candidates removed), extracted,
             written as a RELION star with their poses / half sets / per-particle defocus transformed into our frame,
             ImportParticles -> Reconstruct -> Refine3D from those poses -> Sharpen. Only for entries whose star holds
             poses and whose orientation is verified.

Select: the Live session's rule (class resolution <= 10 A, share >= 0.5 %), never autoselect and never by eye; when it
keeps fewer classes than ab initio needs (abinitio.MIN_START_CLASSES), 15 A then 20 A, each recorded as an intervention.

Orientation of the deposited coordinates (decided here, panel.json's coordcheck only recorded): the 8 dihedral maps of
the micrograph (identity, flip_y, flip_x, flip_xy, transpose, anti_transpose, rot90, rot270) x the coordinate scale
(panel.json's, x 2, / 2), each scored by the share of deposited points within a quarter diameter of one of our kept
blob picks; accepted when the best scores >= 1.5 x the next and >= 0.2.

Pick statistics against the deposited coordinates (micrographs with deposited picks only; matched one-to-one, greedy
by distance, within d/4 and d/2): blob candidates, blob kept, blob after Select, TM kept, deposited -> extracted. The
deposited sets are the authors' FINAL particles: recall is the share of them we found, precision a lower bound (true
particles the authors dropped count as false). Filaments: the authors' helix boxes as line segments.

Scores: e2e_bench.score (the model docked into the half maps' average, both hands; map-model FSC in the model mask,
FSC 0.5, band means, CC_mask; the deposited map aligned onto ours); when the docked model does not fit (map-model
FSC 0.5 coarser than 10 A or none), modelfit.fit_model's global search instead (recorded as docking "fitmodel").

Purge (--purge): micrographs, particle stacks, previews and region maps under data/ (and stray .mrcs); tables, maps,
half maps, masks, logs and figures stay.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import e2e_bench as eb  # noqa: E402

log = eb.log
# the largest particle box (px) a 24 GB card holds through Refine3D: the default box of 10216 (640 px at 0.517 A/px)
# ran out of GPU memory in Refine3D on a 24 GB RTX PRO 4000 (pad 1 already; smoke test); a user
# Fourier-crops the extraction then (Extract box_px), an intervention recorded where it happens
MAX_BOX = 512
SELECT_STEPS = (10.0, 15.0, 20.0)                      # the Live rule's resolution, then the relaxations (interventions)
MIN_SHARE = eb.LIVE_RULE["min_share"]

# what a user states about each entry beyond panel.json (all of it the deposition's: symmetry as deposited, the
# binning of super-resolution movies, Cs where EMPIAR has none, the session's gain); diameter = the scoring model's
# longest dimension (references/model_extents.json), the filament's width for helical entries
ENTRY = {
    "10025": dict(sym="D7", bin=2, diameter_a=160),
    "10216": dict(sym="O", diameter_a=130),
    "10028": dict(sym="C1", diameter_a=280, picks_folder="MRC_0601"),
    "10097": dict(sym="C3", diameter_a=130, gain="estimate",
                  gain_base="data/Raw-Frames/16nov14z_16nov08a_08124646_01_3838x3710_norm_0.mrc"),
    "10671": dict(sym="C1", diameter_a=100),
    "10345": dict(sym="C1", bin=2, diameter_a=150),
    "10444": dict(sym="C8", diameter_a=110),
    "10031": dict(sym="C1", diameter_a=90, helical=dict(rise_a=5.06, twist_deg=101.21, width_a=90.0)),
}

# the 8 maps of the plane that keep a rectangle's frame: (name, 2x2 T, offset in units of (W, H)), out = T xy + o
MAPS = (("identity", ((1, 0), (0, 1)), (0, 0)), ("flip_y", ((1, 0), (0, -1)), (0, 1)),
        ("flip_x", ((-1, 0), (0, 1)), (1, 0)), ("flip_xy", ((-1, 0), (0, -1)), (1, 1)),
        ("transpose", ((0, 1), (1, 0)), (0, 0)), ("anti_transpose", ((0, -1), (-1, 0)), (1, 1)),
        ("rot90", ((0, -1), (1, 0)), (1, 0)), ("rot270", ((0, 1), (-1, 0)), (0, 1)))


def _gunzip(src: str, dst_dir: str) -> str:
    """A .gz map decompressed once into dst_dir (read_mrc reads plain files)."""
    if not src.endswith(".gz"):
        return src
    os.makedirs(dst_dir, exist_ok=True)
    out = os.path.join(dst_dir, os.path.basename(src)[:-3].replace(".map", ".mrc"))
    if not os.path.exists(out):
        with gzip.open(src, "rb") as f, open(out + ".tmp", "wb") as g:
            shutil.copyfileobj(f, g, 1 << 24)
        os.replace(out + ".tmp", out)
    return out


def entry_cfg(panel_path: str, eid: str, root: str, remap: dict | None = None) -> dict:
    """The e2e_bench config of one panel.json entry (e2e_bench.normalise's keys) plus this script's own keys."""
    with open(panel_path) as f:
        p = json.load(f)
    ent = next(e for e in p["entries"] if str(e["id"]) == str(eid))

    def rp(x):                                          # paths of another machine (a smoke test's copy)
        for a, b in (remap or {}).items():
            if isinstance(x, str) and x.startswith(a):
                return b + x[len(a):]
        return x
    over = ENTRY[str(eid)]
    mdir = os.path.join(root, "models")
    acq = dict(apix=float(ent["apix"]), kv=float(ent["kv"]), cs_mm=float(ent["cs_mm"] or 2.7),
               dose_total=float(ent["dose_total"]))
    if over.get("bin"):
        acq["bin"] = int(over["bin"])
    gain = rp(ent["gain"][0]) if ent.get("gain") else ""
    if over.get("gain") == "estimate":
        gain = "estimate"
        acq["gain_base"] = rp(os.path.join(ent["data_dir"], over["gain_base"]))
    model = rp(ent["scoring_model"]["path"])
    tc = (ent.get("template_candidates") or [{}])[0]
    tfile = rp(tc.get("file") or tc.get("map") or "")
    dp = ent.get("deposited_particles") or {}
    dfiles = [rp(x) for x in dp.get("files") or []]
    cfg = dict(name=f"EMPIAR-{eid}", movies=rp(ent["movies"]["glob"]), gain=gain, acquisition=acq,
               frames=int(ent["movies"].get("frames") or 0) or None, sym=over["sym"], diameter_a=over["diameter_a"],
               model=model, map=rp(ent.get("emdb_map") or ""), model_dir=mdir, post=[],
               entry=dict(id=str(eid), case=ent.get("case"), particle=ent.get("particle"), emdb=ent.get("emdb"),
                          scoring_model=ent["scoring_model"], template=tc, symmetry_deposited=ent["symmetry_deposited"]),
               coord=dict(files=dfiles, scale_to_movie_px=float(ent["coordinates"].get("scale_to_movie_px") or 1.0),
                          movie_apix=float(ent["apix"]), folder=over.get("picks_folder"),
                          panel_orientation=ent["coordinates"].get("orientation")),
               helical=over.get("helical"))
    if tfile and not over.get("helical"):
        cfg["template"] = dict(file=tfile, emdb=tc.get("emdb"), res_a=6.0, note=tc.get("note"))
    if dfiles and not over.get("helical"):
        cfg["deposited_picks"] = dict(path=dfiles[0])
    return cfg


# ------------------------------------------------------------------------------------------------ coordinates
def read_deposited(cfg: dict):
    """The deposited particles: DataFrame with key (deposited_key of the micrograph), x_a / y_a (A in the deposition's
    micrograph frame) and, when present, poses (rot, tilt, psi), origins (A, two pixel-size readings), half set and
    defocus; helical entries: the helix boxes as segments (key, x0, y0, x1, y1 in A)."""
    import numpy as np
    import pandas as pd
    from celeris.empiar import deposited_key
    co = cfg["coord"]
    unit = co["scale_to_movie_px"] * co["movie_apix"]          # A per coordinate unit
    if cfg.get("helical"):
        rows = []
        for f in sorted(glob.glob(co["files"][0])):
            key = deposited_key(os.path.basename(f))
            a = np.loadtxt(f, ndmin=2)
            start = None
            for x, y, w, h, flag in a[:, :5]:
                c = ((x + w / 2) * unit, (y + h / 2) * unit)
                if int(flag) == -1:
                    start = c
                elif int(flag) == -2 and start is not None:
                    rows.append(dict(key=key, x0=start[0], y0=start[1], x1=c[0], y1=c[1]))
                    start = None
        return pd.DataFrame(rows), dict(unit_a=unit, kind="helix boxes")
    from celeris.star import read_star
    blocks = read_star(co["files"][0])
    t = next(b for b in reversed(list(blocks.values())) if hasattr(b, "columns") and "rlnCoordinateX" in b.columns)
    t = t.reset_index(drop=True)
    names = t["rlnMicrographName"].astype(str)
    if co.get("folder"):                                       # 10028: both parts use the names 001..: by folder
        t = t[names.str.contains(co["folder"], regex=False)].reset_index(drop=True)
        names = t["rlnMicrographName"].astype(str)
    df = pd.DataFrame(dict(key=[deposited_key(n) for n in names], x_a=t["rlnCoordinateX"].astype(float) * unit,
                           y_a=t["rlnCoordinateY"].astype(float) * unit))
    info = dict(unit_a=unit, rows=int(len(t)), kind="relion star")
    num = lambda c: pd.to_numeric(t[c], errors="coerce").to_numpy(np.float64)   # noqa: E731
    for c, k in (("rlnDefocusU", "dfu"), ("rlnDefocusV", "dfv"), ("rlnDefocusAngle", "dfa"),
                 ("rlnRandomSubset", "half")):
        if c in t:
            df[k] = num(c)
    if all(c in t for c in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi")):
        df["rot"], df["tilt"], df["psi"] = num("rlnAngleRot"), num("rlnAngleTilt"), num("rlnAnglePsi")
        opt = blocks.get("optics")
        if "rlnOriginXAngst" in t:
            df["ox_a"], df["oy_a"] = num("rlnOriginXAngst"), num("rlnOriginYAngst")
            info["origin_pixels"] = ["A"]
        elif "rlnOriginX" in t:
            df["ox_px"], df["oy_px"] = num("rlnOriginX"), num("rlnOriginY")
            px = []
            if "rlnDetectorPixelSize" in t and "rlnMagnification" in t:
                px.append(float(np.median(num("rlnDetectorPixelSize") / num("rlnMagnification") * 1e4)))
            if opt is not None and hasattr(opt, "columns") and "rlnImagePixelSize" in opt.columns:
                px.append(float(opt["rlnImagePixelSize"].astype(float).iloc[0]))
            px.append(unit)
            # our micrographs' pixel (binned super-resolution movies): 10025's star reads 0.98 A (detector / mag.)
            # and its coordinates 0.6575 A, while its particles may have been cut from 2x binned micrographs
            acq = cfg.get("acquisition") or {}
            px.append(float(acq.get("apix") or unit) * float(acq.get("bin") or 1))
            uniq = []
            for v in px:
                if all(abs(v - u) > 0.01 * u for u in uniq):
                    uniq.append(round(v, 5))
            info["origin_pixels"] = uniq
        info["poses"] = True
    return df, info


def line_samples(seg, step_a=10.0):
    """Points every step_a along the deposited helix segments: (key array, (n, 2) xy)."""
    import numpy as np
    keys, pts = [], []
    for r in seg.itertuples():
        L = float(np.hypot(r.x1 - r.x0, r.y1 - r.y0))
        k = max(2, int(L / step_a) + 1)
        s = np.linspace(0, 1, k)
        pts.append(np.stack([r.x0 + s * (r.x1 - r.x0), r.y0 + s * (r.y1 - r.y0)], 1))
        keys += [r.key] * k
    return np.asarray(keys), (np.concatenate(pts) if pts else np.zeros((0, 2)))


def apply_map(xy, name, W, H):
    import numpy as np
    T, o = next((np.asarray(t, float), np.asarray(o, float)) for n, t, o in MAPS if n == name)
    return xy @ T.T + o * np.array([W, H])


def match(a, b, r):
    """One-to-one matches of points a (n, 2) and b (m, 2) within r (greedy by distance): (ia, ib, distances)."""
    import numpy as np
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    pairs = cKDTree(a).sparse_distance_matrix(cKDTree(b), r, output_type="ndarray")
    if not len(pairs):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    pairs = pairs[np.argsort(pairs["v"], kind="stable")]
    ua, ub = np.zeros(len(a), bool), np.zeros(len(b), bool)
    ia, ib, dd = [], [], []
    for i, j, v in zip(pairs["i"], pairs["j"], pairs["v"]):
        if not ua[i] and not ub[j]:
            ua[i] = ub[j] = True
            ia.append(i)
            ib.append(j)
            dd.append(v)
    return np.asarray(ia, int), np.asarray(ib, int), np.asarray(dd)


def near_share(a, b, r) -> int:
    """How many points of a lie within r of any point of b."""
    import numpy as np
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return 0
    d, _ = cKDTree(b).query(a, distance_upper_bound=r)
    return int(np.isfinite(d).sum())


# ------------------------------------------------------------------------------------------------ the bench
DOCK_RES_A = 8.0       # fit_score: the model is also docked at this resolution (see fit_score)


class PanelBench(eb.Bench):
    def __init__(self, cfg, root, out):
        # jobs from the project queue, each in a process of its own (as the dashboard runs them): inline jobs in this
        # one process kept the earlier jobs' GPU memory and a box-640 Refine3D ran out of it (smoke test, RTX 5090)
        super().__init__(cfg, root, out, inline=False)
        self.res["mode"] = "panel"
        self.res["arm_wall_s"] = {}
        self.res["picks"] = {}

    def step(self, stage, job_type, prev_id=None, inputs=None, user=None, settings=None, suggest=True):
        """Bench.step, with an Extract whose default box is over MAX_BOX Fourier-cropped to it (box_px; recorded)."""
        if job_type == "Extract":
            self.panel_limits(stage, (inputs or {}).get("picks") or prev_id)
        if job_type == "Extract" and not (user or {}).get("box_px"):
            try:
                from celeris import pipeline
                pid = int((inputs or {}).get("picks") or prev_id)
                b = pipeline.extract_box(self.store, self.store.job(pid), pipeline.ExtractSettings())
            except Exception as e:                             # noqa: BLE001 - the job decides its box then
                b = {}
                log(f"[{stage}] default box not known: {type(e).__name__}: {e}")
            if b and b.get("box", 0) > MAX_BOX:
                user = {**(user or {}), "box_px": MAX_BOX}
                self.intervene(stage, "input", f"box: the default {b['box']} px box (at {b['out_apix']:.3f} A/px) is "
                               f"over what Refine3D holds on a 24 GB card; Fourier-cropped to {MAX_BOX} px",
                               f"box_px {MAX_BOX}: {b['src_box'] * b['out_apix'] / MAX_BOX:.3f} A/px")
        return super().step(stage, job_type, prev_id, inputs=inputs, user=user, settings=settings, suggest=suggest)

    def panel_limits(self, stage, picks_id):
        """The micrograph panel's default limits leave out more than half of the micrographs (10097: tilted grids,
        CTF fits 8.7-10.9 A against the default ctf_fit_a <= 8 A, so Extract kept none): the user widens the limits
        that did it on the MotionCtf page (each such limit removed), recorded as an input intervention."""
        try:
            from celeris import miclimits
            mc = miclimits._mc(self.store, int(picks_id))
            v = miclimits.verdicts(self.store, mc)
            out = [w for k, _, w in v.values() if not k]
            if not v or len(out) <= len(v) / 2:
                return
            cols = sorted({c.strip() for w in out for c in str(w).split(",") if c.strip() in miclimits.COLUMNS})
            if not cols:
                return
            before = miclimits.state(self.store, mc)["limits"]
            miclimits.save(self.store, mc, limits={c: [None, None] for c in cols}, source={c: "typed" for c in cols})
            kept = sum(1 for k, _, _ in miclimits.verdicts(self.store, mc).values() if k)
            self.intervene(stage, "input", f"micrograph limits: the defaults left out {len(out)} of {len(v)} "
                           f"micrographs ({', '.join(f'{c} {before.get(c)}' for c in cols)}); those limits removed "
                           f"on MotionCtf {mc.id}'s page, {kept} kept", "")
        except Exception as e:                                 # noqa: BLE001 - the job runs with what is saved
            log(f"[{stage}] panel limits not checked: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------ the run
    def run(self, select_modes=("rule",), arms=("default", "tm", "deposited")):
        c = self.cfg
        self.select_modes = ("rule",)
        self.res["user_inputs"] = dict(acquisition=c["acquisition"], gain=c.get("gain", ""), sym=c["sym"],
                                       diameter_a=c["diameter_a"], helical=c.get("helical"))
        self.res["arms"] = list(arms)
        t0 = time.time()
        imp = self.step("import", "Import", user=dict(movies=c["movies"]), suggest=False)
        if imp is None:
            return self.finish()
        self.res["movies"] = self.store.movie_count(imp.id)
        if c.get("frames"):
            got = (self.store.summary_of(self.store.job(imp.id)) or {}).get("frames")
            self.res["frames"] = dict(expected=c["frames"], import_says=got)
        mc_user = {k: v for k, v in c["acquisition"].items() if k in eb.MC_KEYS or k == "gain_base"}
        if c.get("gain"):
            mc_user["gain"] = c["gain"]
        mc = self.step("motion", "MotionCtf", imp.id, inputs=dict(movies=imp.id), user=mc_user)
        if mc is None or mc.status != "finished":
            return self.finish()
        hx = c.get("helical")
        self.intervene("pick", "input", "particle diameter: Pick waits until the user gives one",
                       f"given: {c['diameter_a']} A (the scoring model's longest dimension"
                       + (", the filament width)" if hx else ")"))
        pick_user = dict(diameter_a=c["diameter_a"])
        if hx:
            pick_user["filament_width_a"] = hx["width_a"]
            self.intervene("pick", "input", "filament width: a filament Pick needs it", f"given {hx['width_a']} A")
        pk = self.step("pick", "Pick", mc.id, inputs=dict(micrographs=mc.id), user=pick_user)
        blob = pk if pk is not None and pk.status == "finished" else None
        self.res["arm_wall_s"]["shared"] = round(time.time() - t0, 1)
        try:
            self.place_deposited(mc, blob)
        except Exception as e:                                 # noqa: BLE001 - the arms still run
            self.intervene("orientation", "failure", f"harness: {type(e).__name__}: {e}", traceback.format_exc())
        for arm in arms:
            t1 = time.time()
            try:
                if arm == "default" and blob is not None:
                    (self.helical_arm(blob) if hx else self.particle_arm("default", blob))
                elif arm == "tm" and not hx and c.get("template"):
                    self.tm_arm(mc)
                elif arm == "deposited" and not hx:
                    self.deposited_pose_arm(mc)
            except Exception as e:                             # noqa: BLE001 - one arm's harness error
                self.intervene(arm, "failure", f"harness: {type(e).__name__}: {e}", traceback.format_exc())
            self.res["arm_wall_s"][arm] = round(time.time() - t1, 1)
            self.save()
        try:
            self.pick_stats()
        except Exception as e:                                 # noqa: BLE001
            self.res["notes"].append(f"pick statistics failed: {type(e).__name__}: {e}: "
                                     f"{traceback.format_exc()[-1500:]}")
        return self.finish()

    # ------------------------------------------------------------------ Select: the Live rule, relaxed if needed
    def select(self, mode, c2, stage=""):
        from celeris.abinitio import MIN_START_CLASSES
        st = stage or "select_rule"
        tab = self.class_table(c2)
        tot = sum(float(r.get("particles") or 0) for r in tab) or 1.0
        need = 1 if self.cfg.get("helical") else int(MIN_START_CLASSES)
        from celeris.autoselect import detector_classes          # (as the Live rule: classes at one detector
        det = detector_classes(self.store, c2.id)                 # position left out)
        if det:
            self.res["notes"].append("select: classes " + ", ".join(map(str, sorted(det))) + " left out - "
                                     + "; ".join(r["message"] for r in det.values()))
        for lim in SELECT_STEPS:
            keep = [int(r["cls"]) for r in tab if r.get("res_a") is not None and float(r["res_a"]) <= lim
                    and float(r.get("particles") or 0) / tot >= MIN_SHARE and int(r["cls"]) not in det]
            if len(keep) >= need:
                break
        if len(keep) < need:
            self.intervene(st, "failure", f"the select rule keeps {len(keep)} classes even at {SELECT_STEPS[-1]} A",
                           json.dumps(tab, default=str))
            return None
        if lim > SELECT_STEPS[0]:
            self.intervene(st, "decision", f"select rule relaxed to {lim} A: at {SELECT_STEPS[0]} A it kept fewer "
                           f"than {need} classes", f"classes {keep}")
        t0 = time.time()
        sel = c2.select(keep, note=f"panel bench: Live's select rule at {lim} A, share >= {MIN_SHARE * 100:g} %")
        self.res["stages"].append(self.job_record(sel, st, t0, None, dict(classes=keep, max_res_a=lim,
                                                                          min_share=MIN_SHARE)))
        self.res.setdefault("select", {})[st] = dict(max_res_a=lim, classes=keep, of=len(tab))
        self.save()
        return sel

    def post(self, mode, b, rf):
        super().post(mode, b, rf)
        self.sharpen(mode, b)

    def sharpen(self, mode, b):
        if not b.get("final"):
            return
        sh = self.step(f"sharpen_{mode}", "Sharpen", None, inputs=dict(refine=int(b["final"])), suggest=False)
        if sh is not None and sh.status == "finished":
            b["jobs"]["sharpen"] = sh.id
            s = self.store.summary_of(self.store.job(sh.id)) or {}
            b["sharpen"] = {k: s.get(k) for k in ("resolution_a", "b_factor", "bfactor", "local_res_median_a")
                            if s.get(k) is not None}

    # ------------------------------------------------------------------ the 2DTM arm: the template's hand
    def tm_arm(self, mc):
        o = self.res.get("orientation") or {}
        t = self.cfg["template"]
        # the template's hand is kept whatever the micrographs' orientation (a projection does not fix the hand: a
        # mirrored template matches the same particles at mirrored poses; e2e_bench.template_flip). Flipping it for a
        # reflected orientation made the template-route map mirrored against the deposited model.
        t["flip_hand"] = False
        t["flip_reason"] = ("template kept; coordinate orientation " +
                            (f"{o['best']} ({'a reflection' if o.get('reflection') else 'proper'})"
                             if o.get("verified") else "not verified"))
        f = t.get("file") or ""
        if f.endswith(".gz"):
            t["file"] = _gunzip(f, self.cfg["model_dir"])
        super().tm_arm(mc)

    # ------------------------------------------------------------------ helical (filaments)
    def helical_arm(self, pk):
        c, hx = self.cfg, self.cfg["helical"]
        ex = self.step("extract", "Extract", pk.id, inputs=dict(picks=pk.id))
        if ex is None or ex.status != "finished":
            return
        c2 = self.step("class2d", "Class2D", ex.id, inputs=dict(particles=ex.id))
        if c2 is None or c2.status != "finished":
            return
        self.intervene("select", "decision", "Select's default mode is 'wait': the user chooses the 2D classes",
                       "stand-in: Live's select rule")
        sel = self.select("rule", c2, stage="select_rule")
        if sel is None:
            return
        self.intervene("refine3d_helical", "input", "helical symmetry: the user's choice (never detected)",
                       f"given: rise {hx['rise_a']} A, twist {hx['twist_deg']} deg, C1 about the axis (EMD-6428)")
        for sign, key in ((1, "helical"), (-1, "helical_other_twist")):
            if sign < 0:
                self.intervene("refine3d_helical_other_twist", "decision", "the other twist sign: the stated one "
                               "failed or its map does not dock", f"twist {-hx['twist_deg']} deg")
            b = self.res["branches"].setdefault(key, dict(arm="default", select=sel.id, jobs={},
                                                          twist_deg=sign * hx["twist_deg"]))
            rf = self.step(f"refine3d_{key}", "Refine3D", None, inputs=dict(particles=sel.id), suggest=False,
                           user=dict(sym="C1", helical_rise_a=hx["rise_a"], helical_twist_deg=sign * hx["twist_deg"],
                                     helical_start="cylinder"))
            ok = rf is not None and rf.status == "finished"
            if ok:
                b["jobs"]["refine3d"] = rf.id
                b["final"] = rf.id
                self.sharpen(key, b)
                sc = self.score_jobs([rf.id])
                row = (sc.get("rows") or [{}])[0]
                b["quick_score"] = {k: row.get(k) for k in ("mm_fsc05_a", "cc_mask", "docking")}
                if row.get("mm_fsc05_a") and float(row["mm_fsc05_a"]) <= 10.0:
                    break
            if sign < 0:
                break

    # ------------------------------------------------------------------ deposited coordinates on our micrographs
    def place_deposited(self, mc, blob):
        """self.placed = {movie_id: dict(xy (n, 2) A in our micrograph frame, rows: indices into self.dep)}, the
        orientation decided against our blob candidates and recorded in res['orientation']."""
        import numpy as np
        from celeris.empiar import deposited_key
        c = self.cfg
        if not c["coord"]["files"]:
            return
        dep, info = read_deposited(c)
        self.dep, self.dep_info = dep, info
        mics = self.store.micrographs(mc.id)
        key2mid = {deposited_key(st): int(m) for st, m in zip(mics["stem"], mics["movie_id"])}
        self.mic_wh = {int(m): (float(nx) * float(a), float(ny) * float(a))
                       for m, nx, ny, a in zip(mics["movie_id"], mics["nx"], mics["ny"], mics["apix"])}
        hx = c.get("helical")
        if hx:
            keys, pts = line_samples(dep)
        else:
            keys, pts = dep["key"].to_numpy(), dep[["x_a", "y_a"]].to_numpy(np.float64)
        mids = np.array([key2mid.get(k, -1) for k in keys])
        on = mids >= 0
        rec = dict(file=c["coord"]["files"][0], **info, micrographs_matched=int(len(set(mids[on]))),
                   of_micrographs=int(len(mics)), points=int(len(pts)), points_on_our_micrographs=int(on.sum()))
        self.res["orientation"] = rec
        if not on.any():
            self.intervene("orientation", "failure", "no deposited micrograph name matches a movie of this project",
                           f"e.g. {list(keys[:3])} vs {list(mics['stem'][:3])}")
            return
        d = float(c["diameter_a"])
        cand = {}
        if blob is not None:
            # the kept picks (all candidates of a crowded micrograph lie within d/4 of nearly any point)
            z = self.store.table(self.store.job(blob.id), "picks").read(["x_a", "y_a", "keep"])
            kp = np.asarray(z["keep"], bool)
            mv = np.asarray(z["movie"])[kp]
            xy = np.stack([z["x_a"], z["y_a"]], 1)[kp]
            for m in set(mids[on]):
                cand[int(m)] = xy[mv == m]
        scores = []
        for sc in (1.0, 2.0, 0.5):
            for name, _, _ in MAPS:
                hit = inside = 0
                for m in set(mids[on]):
                    W, H = self.mic_wh[int(m)]
                    q = apply_map(pts[mids == m] * sc, name, W, H)
                    ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] <= W) & (q[:, 1] <= H)
                    inside += int(ok.sum())
                    hit += near_share(q[ok], cand.get(int(m), np.zeros((0, 2))), d / 4)
                scores.append(dict(map=name, scale=sc, match=round(hit / max(int(on.sum()), 1), 4),
                                   inside=round(inside / max(int(on.sum()), 1), 4)))
        scores.sort(key=lambda s: -s["match"])
        best, second = scores[0], scores[1]
        verified = best["match"] >= 0.2 and best["match"] >= 1.5 * max(second["match"], 1e-3)
        T = np.asarray(next(t for n, t, _ in MAPS if n == best["map"]), float)
        rec.update(scores=scores[:8], best=best["map"], scale=best["scale"], match=best["match"],
                   second=dict(map=second["map"], scale=second["scale"], match=second["match"]), verified=verified,
                   reflection=bool(np.linalg.det(T) < 0),
                   panel_json=(c["coord"].get("panel_orientation") or {}).get("best"))
        log(f"[orientation] best {best} second {second} verified {verified}")
        if not verified:
            self.intervene("orientation", "failure", "the deposited coordinates' orientation is not clear from our "
                           "candidates: no pick statistics or deposited poses", json.dumps(scores[:4]))
            return
        # each micrograph's offset to our candidates (motion correction's reference frame: RELION frame 1 vs our
        # frame average), the median of the matched pairs (global median below 10 pairs)
        placed, offs = {}, {}
        for m in set(mids[on]):
            m = int(m)
            W, H = self.mic_wh[m]
            q = apply_map(pts[mids == m] * best["scale"], best["map"], W, H)
            ia, ib, _ = match(q, cand.get(m, np.zeros((0, 2))), d / 4)
            offs[m] = (np.median(cand[m][ib] - q[ia], 0) if len(ia) >= 10 else None, len(ia))
            placed[m] = dict(xy=q, rows=np.flatnonzero(on & (mids == m)) if not hx else None)
        allo = [o for o, n in offs.values() if o is not None]
        g = np.median(np.stack(allo), 0) if allo else np.zeros(2)
        for m, (o, n) in offs.items():
            placed[m]["xy"] = placed[m]["xy"] + (o if o is not None else g)
            placed[m]["offset_a"] = (o if o is not None else g).tolist()
        sh = np.stack([np.asarray(p["offset_a"]) for p in placed.values()])
        rec["offset_a"] = dict(median=np.median(sh, 0).round(2).tolist(),
                               rms=round(float(np.sqrt((sh ** 2).sum(1).mean())), 2))
        self.placed = placed
        if hx:
            self.dep_lines = {}
            for m, p in placed.items():                        # the segments in our frame, with the same offset
                seg = dep[dep["key"].map(lambda k: key2mid.get(k, -1)) == m]
                W, H = self.mic_wh[m]
                a = apply_map(seg[["x0", "y0"]].to_numpy(float) * best["scale"], best["map"], W, H) + p["offset_a"]
                b = apply_map(seg[["x1", "y1"]].to_numpy(float) * best["scale"], best["map"], W, H) + p["offset_a"]
                self.dep_lines[m] = (a, b)
        self.save()

    # ------------------------------------------------------------------ upper reference: deposited particles + poses
    def deposited_pose_arm(self, mc):
        import numpy as np
        import pandas as pd
        from celeris.export import relion_particle_blocks
        from celeris.jobs import new_job
        from celeris.star import write_star
        o = self.res.get("orientation") or {}
        if not getattr(self, "placed", None) or not o.get("verified"):
            self.res["notes"].append("deposited: no verified orientation - the upper reference is not made")
            return
        if not self.dep_info.get("poses"):
            self.res["notes"].append("deposited: the deposited star holds no poses - no upper reference")
            return
        c, d = self.cfg, float(self.cfg["diameter_a"])
        t0 = time.time()
        j = new_job(self.store, "Pick", dict(micrographs=mc.id), dict(diameter_a=d), "deposited")
        self.store.update_params(j, deposited_picks=c["coord"]["files"][0], deposited_orientation=o.get("best"))
        n = 0
        for mid in self.mic_wh:
            p = self.placed.get(mid)
            xy = p["xy"].astype(np.float32) if p is not None else np.zeros((0, 2), np.float32)
            W, H = self.mic_wh[mid]
            ok = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] <= W) & (xy[:, 1] <= H)
            xy = xy[ok]
            k = len(xy)
            cols = dict(xy_a=xy, score=np.ones(k), local_std=np.ones(k), local_mean=np.zeros(k), inside=np.ones(k),
                        region=np.ones(k), manual=np.ones(k))
            self.store.add_picks(j, mid, cols, np.ones(k, bool), 0.0)
            n += k
        self.store.set_status(j, "finished", dict(micrographs=len(self.mic_wh), picks=n, diameter_a=d,
                                                  source=os.path.basename(c["coord"]["files"][0])))
        self.res["stages"].append(self.job_record(eb._Ref(j.id), "deposited_pick", t0, None,
                                                  dict(orientation=o.get("best"))))
        b = self.res["branches"].setdefault("deposited", dict(arm="deposited", jobs=dict(pick=j.id)))
        ex = self.step("deposited_extract", "Extract", None, inputs=dict(picks=j.id), suggest=False)
        if ex is None or ex.status != "finished":
            return
        b["jobs"]["extract"] = ex.id
        # each extracted particle -> its deposited row (by position: the extraction keeps the pick's centre)
        blocks = relion_particle_blocks(self.store, self.store.job(ex.id))
        part = blocks["particles"].reset_index(drop=True)
        rows = np.full(len(part), -1)
        mic_apix = None
        pp = self.prj.job(ex.id).particles()
        pos = {int(u): (float(x), float(y), int(m)) for u, x, y, m in
               zip(pp["uid"], pp["x_a"], pp["y_a"], pp["movie_id"])}
        for mid, p in self.placed.items():
            sel = np.flatnonzero(part["celMovie"].to_numpy() == mid)
            if not len(sel):
                continue
            xy = np.array([pos[int(u)][:2] for u in part["celUid"].to_numpy()[sel]])
            ia, ib, _ = match(xy, p["xy"], 2.0)
            rows[sel[ia]] = p["rows"][ib]
        ok = rows >= 0
        self.res["deposited_extract"] = dict(particles=int(len(part)), matched=int(ok.sum()))
        part = part[ok].reset_index(drop=True)
        dep = self.dep.iloc[rows[ok]].reset_index(drop=True)
        T = np.asarray(next(t for nme, t, _ in MAPS if nme == o["best"]), float)
        S = np.linalg.inv(T)
        M3 = np.eye(3)
        M3[:2, :2] = S
        M3[2, 2] = np.linalg.det(T)
        import torch
        from celeris.abinitio import euler_to_matrix, matrix_to_euler
        A = euler_to_matrix(torch.as_tensor(dep["rot"].to_numpy()), torch.as_tensor(dep["tilt"].to_numpy()),
                            torch.as_tensor(dep["psi"].to_numpy())).double()
        A2 = torch.as_tensor(M3.T)[None] @ A                   # image' (x) = image (S x): A' = M3^T A
        rot, tilt, psi = (v.double().numpy() for v in matrix_to_euler(A2))
        part["rlnAngleRot"], part["rlnAngleTilt"], part["rlnAnglePsi"] = rot, tilt, psi
        if "half" in dep:
            part["rlnRandomSubset"] = dep["half"].fillna(1).astype(int).to_numpy()
        # the CTF stays ours (the extraction's rows, fitted on these micrographs), as in the other arms: the arms then
        # differ by their particles and poses only. The authors' values were fitted on their micrographs at their
        # pixel size (10216 smoke test, 3 micrographs: -123 / +200 A from ours per micrograph). The deposited star's
        # poses are those of the job that wrote it (10216: Reconstruct at them 5.2-5.6 A with either CTF; origins as
        # written 5.61 A, zero 6.36 A, negated 10.67 A), so Refine3D from them is the reference (2.71 A, map-model
        # FSC 0.5 2.72 A on those 3 micrographs)
        if "dfu" in dep:
            dd = dep["dfu"].to_numpy() - part["rlnDefocusU"].astype(float).to_numpy()
            b["deposited_minus_our_defocus_a"] = dict(median=round(float(np.median(dd)), 1),
                                                      mad=round(float(np.median(np.abs(dd - np.median(dd)))), 1))
        readings = self.dep_info.get("origin_pixels") or ["A"]
        b["origin_readings"] = []
        best = None
        for k, px in enumerate(readings):
            if px == "A":
                ox, oy = dep["ox_a"].to_numpy(), dep["oy_a"].to_numpy()
            else:
                ox, oy = dep["ox_px"].to_numpy() * px, dep["oy_px"].to_numpy() * px
            oxy = np.stack([ox, oy], 1) @ T.T                  # shift' = T shift (RELION origin = -shift: linear)
            pk = part.copy()
            pk["rlnOriginXAngst"], pk["rlnOriginYAngst"] = oxy[:, 0], oxy[:, 1]
            star = os.path.join(self.root, f"deposited_poses_{k}.star")
            write_star(star, {"optics": blocks["optics"], "particles": pk})
            imp = self.step(f"deposited_import_{k}", "ImportParticles", None, suggest=False,
                            user=dict(path=star, invert="no", sym=c["sym"], particle_a=d))
            if imp is None or imp.status != "finished":
                continue
            rc = self.step(f"deposited_reconstruct_{k}", "Reconstruct", None, suggest=False,
                           inputs=dict(particles=imp.id, poses=imp.id), user=dict(sym=c["sym"]))
            if rc is None or rc.status != "finished":
                continue
            s = self.store.summary_of(self.store.job(rc.id)) or {}
            r_ = s.get("resolution_interp_a") or s.get("resolution_a") or 99
            b["origin_readings"].append(dict(pixel=px, import_job=imp.id, reconstruct=rc.id, resolution_a=r_))
            if best is None or r_ < best[0]:
                best = (r_, imp, rc, px)
        if best is None:
            return
        _, imp, rc, px = best
        b["origin_pixel"] = px
        b["jobs"].update(import_=imp.id, reconstruct=rc.id)
        self.intervene("deposited_refine3d", "input", "symmetry: the user's choice", f"given {c['sym']}")
        rf = self.step("deposited_refine3d", "Refine3D", None, suggest=False,
                       inputs=dict(particles=imp.id, poses=imp.id, reference=rc.id), user=dict(sym=c["sym"]))
        if rf is not None and rf.status == "finished":
            b["jobs"]["refine3d"] = rf.id
            b["final"] = rf.id
        else:
            b["final"] = rc.id
        self.sharpen("deposited", b)
        self.save()

    # ------------------------------------------------------------------ pick statistics
    def pick_stats(self):
        import numpy as np
        if not getattr(self, "placed", None):
            return
        d = float(self.cfg["diameter_a"])
        hx = self.cfg.get("helical")
        sets = {}
        pick = next((s for s in self.res["stages"] if s["stage"] == "pick" and s["status"] == "finished"), None)
        if pick:
            z = self.store.table(self.store.job(pick["job"]), "picks").read()
            mv = np.asarray(z["movie"])
            xy = np.stack([z["x_a"], z["y_a"]], 1)
            keep = np.asarray(z.get("keep", np.ones(len(mv), bool)), bool)
            sets["blob_candidates"] = (mv, xy)
            sets["blob_kept"] = (mv[keep], xy[keep])
        for key, br in self.res["branches"].items():
            if br.get("arm") == "default" and br.get("select") and "blob_after_select" not in sets:
                p = self.prj.job(int(br["select"])).particles()
                sets["blob_after_select"] = (p["movie_id"].to_numpy(), p[["x_a", "y_a"]].to_numpy(float))
        tmj = (self.res["branches"].get("tm") or {}).get("jobs", {}).get("templatematch")
        if tmj:
            z = self.store.table(self.store.job(int(tmj)), "picks").read()
            keep = np.asarray(z.get("keep", np.ones(len(z["movie"]), bool)), bool)
            sets["tm_kept"] = (np.asarray(z["movie"])[keep], np.stack([z["x_a"], z["y_a"]], 1)[keep])
        dx = (self.res["branches"].get("deposited") or {}).get("jobs", {}).get("extract")
        if dx:
            p = self.prj.job(int(dx)).particles()
            sets["deposited_extracted"] = (p["movie_id"].to_numpy(), p[["x_a", "y_a"]].to_numpy(float))
        out = {}
        mids = sorted(self.placed)
        for name, (mv, xy) in sets.items():
            row = dict(micrographs=len(mids))
            if hx:                                             # filaments: sampled lines vs segment centres
                tot_s = got_s = n_ours = n_on = 0
                for m in mids:
                    a, b = self.dep_lines.get(m, (np.zeros((0, 2)), np.zeros((0, 2))))
                    ours = xy[mv == m]
                    n_ours += len(ours)
                    smp = np.concatenate([a + s * (b - a) for s in np.linspace(0, 1, 11)]) if len(a) else a
                    tot_s += len(smp)
                    got_s += near_share(smp, ours, max(hx["width_a"] / 2, 30.0))
                    n_on += sum(_dist_to_segments(p, a, b) <= hx["width_a"] / 2 for p in ours) if len(a) else 0
                row.update(recall=round(got_s / max(tot_s, 1), 4), precision=round(n_on / max(n_ours, 1), 4),
                           ours=int(n_ours), deposited_samples=int(tot_s))
            else:
                for r_ in (d / 4, d / 2):
                    tp = n_dep = n_ours = 0
                    for m in mids:
                        q = self.placed[m]["xy"]
                        ours = xy[mv == m]
                        ia, _, _ = match(q, ours, r_)
                        tp += len(ia)
                        n_dep += len(q)
                        n_ours += len(ours)
                    tag = "q" if r_ == d / 4 else "h"
                    row.update({f"recall_{tag}": round(tp / max(n_dep, 1), 4),
                                f"precision_{tag}": round(tp / max(n_ours, 1), 4)})
                row.update(deposited=int(n_dep), ours=int(n_ours))
            out[name] = row
        if "tm_kept" in sets and "dfu" in self.dep and not hx:   # TM recall by the particle's defocus offset
            mv, xy = sets["tm_kept"]
            off, hit = [], []
            for m in mids:
                rows = self.placed[m]["rows"]
                df = 0.5 * (self.dep["dfu"].to_numpy()[rows] + self.dep["dfv"].to_numpy()[rows])
                ia, _, _ = match(self.placed[m]["xy"], xy[mv == m], d / 4)
                h = np.zeros(len(rows), bool)
                h[ia] = True
                off.append(df - np.median(df))
                hit.append(h)
            off, hit = np.abs(np.concatenate(off)), np.concatenate(hit)
            bins = [0, 300, 600, 1200, 2000, 4000, 1e9]
            out["tm_recall_by_defocus_offset"] = [
                dict(abs_offset_a=f"{bins[i]:g}-{bins[i + 1]:g}", n=int(((off >= bins[i]) & (off < bins[i + 1])).sum()),
                     recall=round(float(hit[(off >= bins[i]) & (off < bins[i + 1])].mean()), 4)
                     if ((off >= bins[i]) & (off < bins[i + 1])).any() else None) for i in range(len(bins) - 1)]
        self.res["picks"] = out
        log(f"[picks] {json.dumps(out)}")
        self.save()

    # ------------------------------------------------------------------ scores
    def score_jobs(self, jobs) -> dict:
        """e2e_bench.score of these jobs, with modelfit's global search where the docked model does not fit."""
        import numpy as np
        c = dict(self.cfg)
        if c.get("map", "").endswith(".gz"):
            c["map"] = _gunzip(c["map"], c["model_dir"])
        out = os.path.join(self.root, f"scores_{'_'.join(str(j) for j in jobs)}.json")
        try:
            sc = eb.score(c, self.root, jobs, [], out, hold=False)
        except Exception as e:                                 # noqa: BLE001 - the docking may fail on a map
            self.res["notes"].append(f"score {jobs}: {type(e).__name__}: {e}: {traceback.format_exc()[-1200:]}")
            sc = dict(rows=[dict(job=int(j)) for j in jobs])
        for row in sc.get("rows", []):
            row["docking"] = "dock"
            mm = row.get("mm_fsc05_a")
            if mm is not None and np.isfinite(mm) and mm <= 10.0:
                continue
            try:
                row.update(self.fit_score(int(row["job"])))
            except Exception as e:                             # noqa: BLE001
                row["fit_error"] = f"{type(e).__name__}: {e}"
        return sc

    def fit_score(self, jid) -> dict:
        import numpy as np
        from celeris import modelfit, modelval
        from celeris.voltools import flip_hand
        j = self.prj.job(jid)
        h1, h2, apix = j.half_maps()
        h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
        avg = 0.5 * (h1 + h2)
        res = float(j.summary.get("resolution_a") or 0) or 0.0
        model = self.read_model()
        # docked at a fixed 8 A and at the job's resolution; the placement whose model map correlates better with the map
        # in the model's mask (CC_mask, one rule for both) is kept. The job's resolution alone made the score follow the
        # reported number: EMPIAR-10671 InitialModel maps with the same cc to the truth map read 20 A docked at 10 A and
        # 32 A docked at 16 A (the other hand / place). The fit's own cc is not compared: it is measured at its own
        # search resolution.

        def fl(v):
            w = flip_hand(v)
            return np.asarray(w.cpu() if hasattr(w, "cpu") else w, np.float32)
        best = None
        for r_ in sorted({float(DOCK_RES_A), max(res, float(DOCK_RES_A))}):
            f_ = modelfit.fit_model(model, avg, float(apix), resolution_a=r_, search="global", copies=1, check_hand=True,
                                    log=lambda *x: None)
            a_, b1_, b2_ = (fl(avg), fl(h1), fl(h2)) if f_["hand_flipped"] else (avg, h1, h2)
            r_v = modelval.validate(a_, f_["model"], float(apix), b1_, b2_, q=False, log=lambda *x: None)
            cc_ = float(r_v["summary"].get("cc_model_mask") or -1)
            if best is None or cc_ > best[0]:
                best = (cc_, r_, f_, r_v)
        _, dock_res, f, r = best
        cv = np.asarray(r["curves"]["map_model_masked"], float)
        box_a = avg.shape[0] * float(apix)
        row = dict(docking="fitmodel", dock_res_a=dock_res, cc_mask=r["summary"].get("cc_model_mask"), fit_cc=f.get("cc"),
                   fit_cc_other_hand=f.get("cc_other_hand"), hand_mirrored=bool(f["hand_flipped"]),
                   mm_fsc05_a=round(box_a / max(float(sustained_crossing(cv, 0.5)), 1e-6), 3))
        for lo, hi in [tuple(b) for b in self.cfg.get("bands", [[8, 5], [5, 4], [4, 3.5], [3.5, 3.0]])]:
            k0, k1 = int(np.ceil(box_a / lo)), int(box_a / hi) + 1
            row[f"mm_{lo:g}_{hi:g}"] = round(float(np.nanmean(cv[k0:k1])), 4) if k0 < len(cv) else None
        return row


def sustained_crossing(f, thr: float = 0.5, run: int = 2) -> float:
    """Shell (fractional, linear from the shell before) where the curve f falls below thr and stays below for `run`
    shells; the last shell if it never does; a NaN ends the curve. maputil.fsc_crossing's first crossing read one
    low-frequency dip as the resolution: EMPIAR-10444 C8 refinements, map-model FSC 0.42 at the 80 A shell alone (0.9
    on either side, 0.6-0.8 to 13 A) read 83 A, maps with half the band FSC read 23 A."""
    import numpy as np
    f = np.asarray(f, float)
    for i in range(1, len(f)):
        if np.isnan(f[i]):
            return float(max(i - 1, 1))
        if f[i] < thr and all(not (f[k] >= thr) for k in range(i, min(i + run, len(f)))):
            a, b = f[i - 1], f[i]
            return i - 1 + (a - thr) / max(a - b, 1e-9) if a >= thr else float(i)
    return float(len(f) - 1)


def _dist_to_segments(p, a, b):
    import numpy as np
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.min(np.hypot(*(a + t[:, None] * ab - p).T))) if len(a) else np.inf


def purge(root: str) -> int:
    """Micrographs, particle stacks, previews and region maps under data/ (and any .mrcs there): bytes freed."""
    n = 0
    data = os.path.join(root, "data")
    for d in glob.glob(os.path.join(data, "*", "*")):
        if os.path.isdir(d) and os.path.basename(d) in ("Micrographs", "Particles", "Preview", "Regions",
                                                         "TiltPreview", "snapshots", "volumes"):
            n += eb.du(d)
            shutil.rmtree(d, ignore_errors=True)
    for f in glob.glob(os.path.join(data, "**", "*.mrcs"), recursive=True):
        try:
            n += os.path.getsize(f)
            os.remove(f)
        except OSError:
            pass
    return n


def score_child(root, jobs, gpu, b):
    """PanelBench.score_jobs in a process of its own with the GPU visible (this process keeps off it); None if it
    failed (the caller scores here, on the CPU)."""
    import subprocess
    out = os.path.join(root, "scores_child.json")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    env.pop("CELERIS_QUEUE_GPUS", None)
    cmd = [sys.executable, "-W", "ignore", os.path.abspath(__file__), "score", root, "--jobs",
           ",".join(str(j) for j in jobs), "--out", out]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode or not os.path.exists(out):
        b.res["notes"].append(f"scoring on the GPU failed (exit {r.returncode}): {(r.stderr or '')[-1500:]}; "
                              "scored on the CPU instead")
        return None
    with open(out) as f:
        got = json.load(f)
    b.res["notes"].extend(got.get("notes") or [])
    return got["scores"]


def score_cmd(a):
    root = os.path.abspath(a.root)
    with open(os.path.join(root, "panel_config.json")) as f:
        cfg = json.load(f)
    b = PanelBench(cfg, root, a.out + ".bench.json")
    sc = b.score_jobs([int(x) for x in a.jobs.split(",") if x])
    with open(a.out, "w") as f:
        json.dump(dict(scores=sc, notes=b.res["notes"]), f, indent=1, default=str)


def run_entry(a):
    root = os.path.abspath(os.path.join(a.out_dir, f"EMPIAR-{a.id}"))
    os.makedirs(root, exist_ok=True)
    os.environ.setdefault("CELERIS_GPU_LOCKS", "off")
    # this process never holds the GPU: its jobs run in processes of their own on it, and on the cluster's Exclusive_Process
    # GPUs a context here (the TemplateMatch omit check made one on 10444) left every later job "busy or unavailable".
    # The queue places them on the GPU LSF gave (CELERIS_QUEUE_GPUS); the checks and the scoring here run on the CPU
    # the scoring runs in a process of its own on that GPU once every job has ended (score_child)
    vis = os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    if vis and not os.environ.get("CELERIS_QUEUE_GPUS"):
        os.environ["CELERIS_QUEUE_GPUS"] = vis
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    gpu_for_scoring = os.environ.get("CELERIS_QUEUE_GPUS", "") if not os.environ.get("CUDA_VISIBLE_DEVICES") else ""
    remap = dict(x.split("=", 1) for x in a.remap) if a.remap else None
    cfg = entry_cfg(a.panel, a.id, root, remap)
    if a.max_movies:                                           # a smoke test: the first n movies, linked
        sub = os.path.join(root, "movies_subset")
        os.makedirs(sub, exist_ok=True)
        files = sorted(glob.glob(cfg["movies"]))[: a.max_movies]
        for f in files:
            if not os.path.exists(os.path.join(sub, os.path.basename(f))):
                os.symlink(f, os.path.join(sub, os.path.basename(f)))
        cfg["movies"] = os.path.join(sub, "*" + os.path.splitext(files[0])[1])
    with open(os.path.join(root, "panel_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    out = os.path.join(a.out_dir, f"EMPIAR-{a.id}.json")
    b = PanelBench(cfg, root, out)
    try:
        b.run(arms=tuple(x for x in a.arms.split(",") if x))
    except Exception as e:                                     # noqa: BLE001
        b.intervene("harness", "failure", f"{type(e).__name__}: {e}", traceback.format_exc())
        b.finish()
    finals = {}
    for k, v in b.res["branches"].items():
        js = [v.get("final")] + [v.get("jobs", {}).get(x) for x in ("refine3d", "reconstruct")]
        for jj in js:
            if jj:
                finals.setdefault(int(jj), []).append(k)
    if finals:
        t0 = time.time()
        sc = score_child(root, sorted(finals), gpu_for_scoring, b) if gpu_for_scoring else None
        if sc is None:
            sc = b.score_jobs(sorted(finals))
        for row in sc.get("rows", []):
            row["branches"] = finals.get(int(row.get("job") or 0), [])
        b.res["scores"] = sc
        b.res["score_seconds"] = round(time.time() - t0, 1)
        for s in sc.get("rows", []):
            if s.get("hand_mirrored"):
                b.res["notes"].append(f"the map of job {s['job']} is mirrored (the user flips it before building)")
    before = eb.disk(root)
    freed = round(purge(root) / 1e9, 3) if a.purge else 0.0
    b.res["finished_all"] = True
    b.finish()
    b.res.update(disk_before_purge=before, disk_purged_gb=freed, disk_after_purge=eb.disk(root))
    b.save()
    log(json.dumps(b.res.get("totals")))


# ------------------------------------------------------------------------------------------------ report
def report(a):
    rows, md = [], []
    for f in sorted(glob.glob(os.path.join(a.dir, "EMPIAR-*.json"))):
        if f.endswith(".scores.json"):
            continue
        with open(f) as fh:
            r = json.load(fh)
        sc = {int(s["job"]): s for s in (r.get("scores") or {}).get("rows", []) if s.get("job")}
        jobs = {s["job"]: s for s in r["stages"]}
        md.append(f"\n### {r['dataset']} - {r['config']['entry'].get('particle')} "
                  f"({r['config']['sym']}{', helical' if r['config'].get('helical') else ''}; commit "
                  f"{r['env']['commit']}, {r['env']['started']})\n")
        o = r.get("orientation") or {}
        if o:
            md.append(f"Coordinates: orientation {o.get('best')} x{o.get('scale')} (match {o.get('match')}, next "
                      f"{(o.get('second') or {}).get('map')} {(o.get('second') or {}).get('match')}; verified "
                      f"{o.get('verified')}; panel.json said {o.get('panel_json')}); offset {o.get('offset_a')}.\n")
        md.append("| branch | final job | particles | resolution (A) | interp (A) | map-model FSC 0.5 (A) | CC_mask | "
                  "8-5 | 5-4 | 4-3.5 | 3.5-3 | vs EMDB map, masked FSC 0.5 (A) | docking | mirrored |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, br in r["branches"].items():
            fj = br.get("final")
            if not fj:
                md.append(f"| {k} | - (did not finish) | | | | | | | | | | | | |")
                continue
            for lab, jid in (("", fj),) + ((("reconstruct", br["jobs"]["reconstruct"]),)
                                            if br.get("jobs", {}).get("reconstruct") and br["jobs"]["reconstruct"] != fj
                                            else ()):
                s, st = sc.get(int(jid), {}), jobs.get(int(jid), {})
                parts = (st.get("numbers") or {}).get("particles") or (st.get("numbers") or {}).get("particles_used")
                md.append(f"| {k}{' (' + lab + ')' if lab else ''} | {jid} | {parts} | {s.get('resolution_a')} | "
                          f"{s.get('resolution_interp_a')} | {s.get('mm_fsc05_a')} | {s.get('cc_mask')} | "
                          f"{s.get('mm_8_5')} | {s.get('mm_5_4')} | {s.get('mm_4_3.5')} | {s.get('mm_3.5_3')} | "
                          f"{s.get('map_fsc05_masked_a')} | {s.get('docking')} | {s.get('hand_mirrored')} |")
                rows.append({**s, **dict(entry=r["dataset"], branch=k, job=jid, label=lab, particles=parts)})
        pk = r.get("picks") or {}
        if pk:
            md.append("\n| pick set | deposited | ours | recall d/4 | precision d/4 | recall d/2 | precision d/2 |")
            md.append("|---|---|---|---|---|---|---|")
            for k, v in pk.items():
                if isinstance(v, dict):
                    md.append(f"| {k} | {v.get('deposited', v.get('deposited_samples'))} | {v.get('ours')} | "
                              f"{v.get('recall_q', v.get('recall'))} | {v.get('precision_q', v.get('precision'))} | "
                              f"{v.get('recall_h')} | {v.get('precision_h')} |")
        md.append(f"\nWall time (s): {r.get('arm_wall_s')}; total {(r.get('totals') or {}).get('wall_s')}; "
                  f"GPU-hours {(r.get('totals') or {}).get('gpu_hours')}; disk {r.get('disk_before_purge')} -> "
                  f"{r.get('disk_after_purge')}")
        md.append("\nInterventions and failures:")
        for i in r["interventions"]:
            # given values (diameter, symmetry) are stated in the setup; changes to a default made for the user are listed
            if i["kind"] != "input" or i["what"].startswith(("box:", "micrograph limits:")):
                md.append(f"- {i['stage']} [{i['kind']}] {i['what']}")
    text = "\n".join(md) + "\n"
    if a.md:
        with open(a.md, "w") as f:
            f.write(text)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1, default=str)
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("panel")
    r.add_argument("id")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--arms", default="default,tm,deposited")
    r.add_argument("--purge", action="store_true")
    r.add_argument("--remap", nargs="*", default=[], help="OLD=NEW path prefixes (a smoke test's local copies)")
    r.add_argument("--max-movies", type=int, default=0, help="only the first n movies (a smoke test)")
    p = sub.add_parser("report")
    p.add_argument("dir")
    p.add_argument("--md", default="")
    p.add_argument("--json", default="")
    q = sub.add_parser("score", help="(internal) score these jobs of a panel project, in a process of its own")
    q.add_argument("root")
    q.add_argument("--jobs", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(run=run_entry, report=report, score=score_cmd)[a.cmd](a)


if __name__ == "__main__":
    main()
