# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle-picking precision and recall on the EMPIAR panel:
every picking route against the deposited particle coordinates, on the panel's own micrographs, and what reaches 2D.

    python scripts/pick_precision.py prep  PANEL_DIR OUT_DIR ID [ID ...]                 (copies, once; no GPU)
    python scripts/pick_precision.py run   PANEL_DIR OUT_DIR ID --routes blob,tmpl [--downstream]
    python scripts/pick_precision.py score PANEL_DIR OUT_DIR ID [ID ...] [--json FILE]
    python scripts/pick_precision.py report OUT_DIR [--json FILE]

Work happens in copies of the panel re-run projects (PANEL_DIR/projects_rerun1121/EMPIAR-<ID>; never
written): the catalog copied with sqlite's backup, jobs 1-7 (Import .. Select) copied, every other job folder and data/
as symlink trees (micrographs and region maps read in place, new jobs write their own folders). The panel's MotionCtf
002 (its micrograph limits as the panel left them), Pick 003 and Class2D 005 are those of the panel run.

Routes (each a job on MotionCtf 002 with the panel's stated diameter, every other setting at its default):
  blob       Pick (automatic blob: shape and threshold per micrograph, region filter on) - the panel's default
  log        Pick blob_shape log
  deeppick   DeepPick with the shipped general model (no training, no positives)
  tmpl_good  as tmpl, with the classes of Class2D 005 the deposited particles fill (rate >= the entry's good cut, below):
             the choice of a user who knows the particle - an upper reference for the two-pass route
  tmpl       Pick with templates: the class averages of the panel's Class2D 005 a user would keep (USER_RULE of
             scripts/initialmodel_diag.py: centred and kept by autoselect's split), template_ctf on (the default)
  fil        (helical entry) Pick filament_width_a = the stated width - the panel's route
  <name>     a variant from VARIANTS below (a fix under test)
--downstream: Extract (default box, Fourier-cropped to panel_run.MAX_BOX when larger, as the panel) -> Class2D (defaults)
of the route's picks.

Matching (as scripts/panel_run.py): the deposited coordinates in our frame by the panel's recorded orientation (map +
scale), each micrograph's median offset to the panel's own blob picks (Pick 003, kept) within d/4 (>= 10 pairs, else the
global median) - one placement for every route, so no route is matched against itself. One-to-one greedy matching within
d/2 (and d/4) on the micrographs with deposited picks. The deposited sets are the authors' final selections: precision is
a lower bound of the share of true particles. Filaments: points every 10 A along the deposited helix boxes; recall =
share of those within half the width of a segment centre, precision = share of segments within half the width of a
deposited helix line.

2D (per Class2D): each class's deposited match rate (share of its particles matched at d/2); a class is "good" when its
rate is >= GOOD_FRAC x the particle-weighted 90th percentile of the class rates of the panel's own Class2D 005 (blob
picks; a cut fixed per entry, so every route is judged by the same cut); good share = particles in good classes / particles classified,
good recall = deposited particles matched by particles of good classes / deposited particles on those micrographs. The
USER_RULE classes are reported too.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import panel_run as pr  # noqa: E402
from public_record import public_arguments  # noqa: E402

GOOD_FRAC = 0.5
COPY_JOBS = 7               # jobs 1 .. 7 copied (Import, MotionCtf, Pick, Extract, Class2D, Selects); others symlinked
MC, PANEL_PICK, PANEL_EXTRACT, PANEL_C2 = 2, 3, 4, 5
SPA = ("10025", "10216", "10028", "10097", "10671", "10345", "10444")
HELICAL = ("10031",)

# route -> (job type, settings beyond the diameter); "tmpl" gets its templates at run time
ROUTES = {
    "blob": ("Pick", {}),
    "log": ("Pick", {"blob_shape": "log"}),
    "deeppick": ("DeepPick", {}),
    "tmpl": ("Pick", {}),
    "tmpl_good": ("Pick", {}),
    "fil": ("Pick", {}),
}
# fixes under test: route name -> (job type, settings); filled as the work goes on
VARIANTS: dict = {
    "dp50": ("DeepPick", {"threshold": 0.5}),         # DeepPick's general model at 0.5 (deeppick-default-2026-11.md)
    "dp20": ("DeepPick", {"threshold": 0.2}),         # picker/class-selection study: threshold, scales, NMS
    "dp40": ("DeepPick", {"threshold": 0.4}),
    "dp_ms0": ("DeepPick", {"multiscale": "off"}),    # one scale (the TTA's contribution and cost)
    "dp_md4": ("DeepPick", {"min_dist_frac": 0.4}),
    "dp_md6": ("DeepPick", {"min_dist_frac": 0.6}),
    "blob0": ("Pick", {"noise_floor": 0.0, "min_score": 0.0}),        # the blob route as before (both floors off)
    "nf30": ("Pick", {"noise_floor": 0.3, "min_score": 0.0}),         # change 1: the noise floor alone
    "nf30z": ("Pick", {"noise_floor": 0.3, "min_score": 1.75}),       # change 1 + 2: and the threshold floor
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def commit():
    try:
        return subprocess.run(["git", "-C", os.path.join(HERE, ".."), "rev-parse", "--short=8", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:                                          # noqa: BLE001
        return ""


# ------------------------------------------------------------------------------------------------ prep
def _symtree(src, dst):
    """dst: real folders, every file a symlink to src's (cp -as)."""
    subprocess.run(["cp", "-as", src, dst], check=True)


def prep_entry(panel_dir, out_dir, eid, projects="projects_rerun1121"):
    src = os.path.join(panel_dir, projects, f"EMPIAR-{eid}")
    dst = os.path.join(out_dir, f"EMPIAR-{eid}")
    if os.path.exists(os.path.join(dst, ".prepared")):
        return dst
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for name in sorted(os.listdir(src)):
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if name in (".catalog-owner.lock", ".catalog-owner.json", ".catalog-repair.json", "e2e_jobs.log") or name.startswith("scores_") or name.endswith(("-wal", "-shm")):
            continue
        if name == "project.db":
            a, b = sqlite3.connect(f"file:{s}?mode=ro", uri=True), sqlite3.connect(d)
            with b:
                a.backup(b)
            a.close()
            b.close()
        elif name == "jobs":
            os.makedirs(d)
            for j in sorted(os.listdir(s)):
                if j[:3].isdigit() and int(j[:3]) <= COPY_JOBS:
                    shutil.copytree(os.path.join(s, j), os.path.join(d, j), symlinks=True)
                else:
                    _symtree(os.path.join(s, j), os.path.join(d, j))
        elif name == "data":
            os.makedirs(d)
            for j in sorted(os.listdir(s)):
                _symtree(os.path.join(s, j), os.path.join(d, j))
        elif os.path.isdir(s):
            shutil.copytree(s, d, symlinks=True)
        else:
            shutil.copy2(s, d)
    rec = os.path.join(panel_dir, projects, f"EMPIAR-{eid}.json")
    shutil.copy2(rec, os.path.join(out_dir, f"panel_EMPIAR-{eid}.json"))
    open(os.path.join(dst, ".prepared"), "w").close()
    return dst


# ------------------------------------------------------------------------------------------------ state
def state_path(out_dir, eid):
    return os.path.join(out_dir, f"pickprec_{eid}.json")


def load_state(out_dir, eid):
    p = state_path(out_dir, eid)
    return json.load(open(p)) if os.path.exists(p) else dict(entry=eid, routes={})


def save_state(out_dir, eid, st):
    """Merged into the file as it is now (runs of other routes of the same entry may write it meanwhile)."""
    p = state_path(out_dir, eid)
    if os.path.exists(p):                              # (in place: callers hold st["routes"][name])
        disk = json.load(open(p))
        for k, v in disk.items():
            if k == "routes":
                for r, rr in v.items():
                    mine = st["routes"].setdefault(r, {})
                    for kk, vv in rr.items():
                        mine.setdefault(kk, vv)
            else:
                st.setdefault(k, v)
    with open(p + ".tmp", "w") as f:
        json.dump(st, f, indent=1, default=str)
    os.replace(p + ".tmp", p)


# ------------------------------------------------------------------------------------------------ run
def user_select(prj, st, d):
    """The USER_RULE Select of the panel's Class2D 005 in the copy (made once)."""
    from initialmodel_diag import user_rule
    if st.get("user_select"):
        return int(st["user_select"]["job"])
    keep, rows = user_rule(prj.store, PANEL_C2, d)
    sel = prj.job(PANEL_C2).select(keep, note="pick_precision: USER_RULE (centred, kept by autoselect's split)")
    st["user_select"] = dict(job=sel.id, classes=keep, rows=rows)
    return sel.id


def good_classes(panel_dir, out_dir, eid, st):
    """1-based classes of the panel's Class2D 005 whose deposited match rate reaches the entry's good cut (made once)."""
    if st.get("good_classes"):
        return st["good_classes"]
    E = Entry(panel_dir, out_dir, eid)
    rows = class_rates(E, PANEL_C2)[0]
    cut = good_cut(rows)
    st["good_classes"] = [r["cls"] for r in rows if r["rate"] >= cut]
    return st["good_classes"]


def route_spec(name):
    if name in VARIANTS:
        return VARIANTS[name]
    return ROUTES[name]


def run_cmd(a):
    import celeris as cel
    from celeris import pipeline
    eid = a.id
    root = os.path.join(a.out_dir, f"EMPIAR-{eid}")
    prj = cel.open(root)
    st = load_state(a.out_dir, eid)
    st.setdefault("code", commit())
    d = float(pr.ENTRY[eid]["diameter_a"])
    for name in a.routes.split(","):
        rr = st["routes"].setdefault(name, {})
        jt, extra = route_spec(name)
        settings = dict(diameter_a=d, **extra)
        if name == "tmpl":
            settings["templates"] = user_select(prj, st, d)
        if name == "tmpl_good":                            # the classes the deposited particles fill (an expert's choice)
            settings.update(templates=PANEL_C2, template_classes=good_classes(a.panel_dir, a.out_dir, eid, st))
        if name == "fil":
            settings["filament_width_a"] = float(pr.ENTRY[eid]["helical"]["width_a"])
        if not rr.get("pick"):
            t0 = time.time()
            log(f"[{eid}] {name}: {jt} {settings}")
            r = prj.run(jt, inputs={"micrographs": MC}, settings=settings, label=f"pp_{name}", wait=True, log=False)
            rr.update(pick=r.id, settings=settings, seconds=round(time.time() - t0, 1))
            save_state(a.out_dir, eid, st)
        if not a.downstream:
            continue
        if not rr.get("extract"):
            t0 = time.time()
            ex = {}
            b = pipeline.extract_box(prj.store, prj.store.job(int(rr["pick"])), pipeline.ExtractSettings())
            if b and b.get("box", 0) > pr.MAX_BOX:
                ex["box_px"] = pr.MAX_BOX
            r = prj.run("Extract", inputs={"picks": int(rr["pick"])}, settings=ex, label=f"pp_{name}", wait=True,
                        log=False)
            rr.update(extract=r.id, extract_settings=ex, extract_seconds=round(time.time() - t0, 1))
            save_state(a.out_dir, eid, st)
        if not rr.get("class2d_s0"):                       # (Class2D has no seed setting: one run)
            t0 = time.time()
            r = prj.run("Class2D", inputs={"particles": int(rr["extract"])}, settings={}, label=f"pp_{name}",
                        wait=True, log=False)
            rr["class2d_s0"] = r.id
            rr["class2d_s0_seconds"] = round(time.time() - t0, 1)
            save_state(a.out_dir, eid, st)
    save_state(a.out_dir, eid, st)


# ------------------------------------------------------------------------------------------------ scoring
class Entry:
    """The deposited particles placed on one entry's micrographs, and readers of the copy's tables."""

    def __init__(self, panel_dir, out_dir, eid):
        import numpy as np
        import celeris as cel
        from celeris.empiar import deposited_key
        self.eid = eid
        self.root = os.path.join(out_dir, f"EMPIAR-{eid}")
        self.prj = cel.open(self.root)
        self.store = self.prj.store
        self.cfg = pr.entry_cfg(os.path.join(panel_dir, "panel.json"), eid, panel_dir)
        self.d = float(self.cfg["diameter_a"])
        self.hx = self.cfg.get("helical")
        rec = json.load(open(os.path.join(out_dir, f"panel_EMPIAR-{eid}.json")))
        o = rec["orientation"]
        self.orientation = dict(map=o["best"], scale=o["scale"], match=o["match"], verified=o["verified"])
        dep, info = pr.read_deposited(self.cfg)
        mics = self.store.micrographs(MC)
        self.mics = mics
        key2mid = {deposited_key(s): int(m) for s, m in zip(mics["stem"], mics["movie_id"])}
        self.wh = {int(m): (float(nx) * float(ap), float(ny) * float(ap))
                   for m, nx, ny, ap in zip(mics["movie_id"], mics["nx"], mics["ny"], mics["apix"])}
        self.apix = float(np.median(mics["apix"]))
        if self.hx:
            keys, pts = pr.line_samples(dep)
        else:
            keys, pts = dep["key"].to_numpy(), dep[["x_a", "y_a"]].to_numpy(np.float64)
        mids = np.array([key2mid.get(k, -1) for k in keys])
        z = self.store.table(self.store.job(PANEL_PICK), "picks").read(["x_a", "y_a", "keep"])
        kp = np.asarray(z["keep"], bool)
        rmv, rxy = np.asarray(z["movie"])[kp], np.stack([z["x_a"], z["y_a"]], 1)[kp]
        placed, offs = {}, {}
        for m in sorted(set(mids[mids >= 0].tolist())):
            W, H = self.wh[m]
            q = pr.apply_map(pts[mids == m] * o["scale"], o["best"], W, H)
            ia, ib, _ = pr.match(q, rxy[rmv == m], self.d / 4)
            offs[m] = np.median(rxy[rmv == m][ib] - q[ia], 0) if len(ia) >= 10 else None
            placed[m] = q
        allo = [v for v in offs.values() if v is not None]
        g = np.median(np.stack(allo), 0) if allo else np.zeros(2)
        self.offset = {m: (v if v is not None else g) for m, v in offs.items()}
        self.placed = {m: q + self.offset[m] for m, q in placed.items()}
        if self.hx:                                            # the segments in our frame, with the same offsets
            self.lines = {}
            for m in self.placed:
                seg = dep[dep["key"].map(lambda k: key2mid.get(k, -1)) == m]
                W, H = self.wh[m]
                p0 = pr.apply_map(seg[["x0", "y0"]].to_numpy(float) * o["scale"], o["best"], W, H) + self.offset[m]
                p1 = pr.apply_map(seg[["x1", "y1"]].to_numpy(float) * o["scale"], o["best"], W, H) + self.offset[m]
                self.lines[m] = (p0, p1)
        self.mids = sorted(self.placed)
        self.deposited = int(sum(len(self.placed[m]) for m in self.mids))

    # -------------------------------------------------------------- tables
    def picks(self, jid):
        import numpy as np
        z = self.store.table(self.store.job(int(jid)), "picks").read()
        out = {k: np.asarray(v) for k, v in z.items()}
        out["keep"] = np.asarray(out.get("keep", np.ones(len(out["movie"]), bool)), bool)
        return out

    def particles(self, jid):
        """uid, movie_id, x_a, y_a (and class for a Class2D) of a particle job."""
        return self.prj.job(int(jid)).particles()

    # -------------------------------------------------------------- matching
    def hits(self, mv, xy, r=None):
        """Per point: matched one-to-one to a deposited particle within r (default d/2); and the deposited count."""
        import numpy as np
        r = self.d / 2 if r is None else r
        hit = np.zeros(len(mv), bool)
        for m in self.mids:
            sel = np.flatnonzero(mv == m)
            if not len(sel):
                continue
            _, ib, _ = pr.match(self.placed[m], xy[sel], r)
            hit[sel[ib]] = True
        return hit

    def line_hits(self, mv, xy):
        """Filaments: (per segment on a deposited line, deposited samples covered, samples)."""
        import numpy as np
        w = float(self.hx["width_a"])
        on = np.zeros(len(mv), bool)
        got = tot = 0
        for m in self.mids:
            a, b = self.lines.get(m, (np.zeros((0, 2)), np.zeros((0, 2))))
            sel = np.flatnonzero(mv == m)
            smp = np.concatenate([a + s * (b - a) for s in np.linspace(0, 1, 11)]) if len(a) else a
            tot += len(smp)
            got += pr.near_share(smp, xy[sel], max(w / 2, 30.0))
            if len(a) and len(sel):
                on[sel] = [pr._dist_to_segments(p, a, b) <= w / 2 for p in xy[sel]]
        return on, got, tot

    def pr_of(self, mv, xy):
        """precision / recall at d/2 and d/4 on the micrographs with deposited picks."""
        import numpy as np
        on = np.isin(mv, self.mids)
        mv, xy = mv[on], xy[on]
        if self.hx:
            hit, got, tot = self.line_hits(mv, xy)
            return dict(ours=int(len(mv)), precision=round(float(hit.mean()) if len(hit) else 0.0, 4),
                        recall=round(got / max(tot, 1), 4), deposited_samples=int(tot))
        out = dict(ours=int(len(mv)), deposited=self.deposited)
        for tag, r in (("h", self.d / 2), ("q", self.d / 4)):
            h = self.hits(mv, xy, r)
            out[f"precision_{tag}"] = round(float(h.mean()) if len(h) else 0.0, 4)
            out[f"recall_{tag}"] = round(float(h.sum()) / max(self.deposited, 1), 4)
        return out

    def ranking(self, mv, xy, score, targets=()):
        """The candidates ranked by score over all micrographs with deposited picks: each deposited particle goes to the
        best-scoring candidate within d/2 (greedy by score), so precision / recall of every top-N set follow from one
        pass. AP, and per target recall the precision (and score threshold) where the ranking first reaches it."""
        import numpy as np
        from scipy.spatial import cKDTree
        on = np.isin(mv, self.mids)
        mv, xy, score = mv[on], xy[on], np.asarray(score, float)[on]
        hit = np.zeros(len(mv), bool)
        for m in self.mids:
            sel = np.flatnonzero(mv == m)
            q = self.placed[m]
            if not len(sel) or not len(q):
                continue
            sel = sel[np.argsort(-score[sel], kind="stable")]
            used = np.zeros(len(q), bool)
            tree = cKDTree(q)
            for i in sel:
                for j in sorted(tree.query_ball_point(xy[i], self.d / 2), key=lambda j: np.hypot(*(q[j] - xy[i]))):
                    if not used[j]:
                        used[j] = hit[i] = True
                        break
        o = np.argsort(-score, kind="stable")
        tp = np.cumsum(hit[o])
        prec = tp / np.arange(1, len(o) + 1)
        rec = tp / max(self.deposited, 1)
        ap = float(np.sum(prec[hit[o]]) / max(self.deposited, 1))
        out = dict(ap=round(ap, 4), max_recall=round(float(rec[-1]) if len(rec) else 0.0, 4))
        for t in targets:
            k = np.flatnonzero(rec >= t)
            out[f"at_recall_{t:.3f}"] = (dict(precision=round(float(prec[k[0]]), 4), score=round(float(score[o][k[0]]), 4),
                                              picks=int(k[0] + 1)) if len(k) else None)
        return out


def class_rates(E, c2_id):
    """Per class of a Class2D: particles, deposited match rate (d/2), and the per-particle (class, hit) arrays."""
    import numpy as np
    p = E.particles(c2_id)
    cls = p["class"].to_numpy() if "class" in p else p["cls"].to_numpy()
    mv, xy = p["movie_id"].to_numpy(), p[["x_a", "y_a"]].to_numpy(float)
    hit = E.hits(mv, xy)
    on = np.isin(mv, E.mids)
    K = int(cls.max()) + 1 if len(cls) else 0
    rows = []
    for k in range(K):
        m = (cls == k) & on
        rows.append(dict(cls=k + 1, particles=int((cls == k).sum()), rate=round(float(hit[m].mean()) if m.any() else 0.0, 4)))
    return rows, cls, hit, on


def good_cut(rows):
    import numpy as np
    n = np.array([r["particles"] for r in rows], float)
    rate = np.array([r["rate"] for r in rows], float)
    if not n.sum():
        return 0.0
    o = np.argsort(rate)
    cw = np.cumsum(n[o]) / n.sum()
    p90 = float(rate[o][np.searchsorted(cw, 0.9)])
    return round(GOOD_FRAC * p90, 4)


def two_d(E, c2_id, cut, user_keep=None):
    import numpy as np
    rows, cls, hit, on = class_rates(E, c2_id)
    good = np.array([r["rate"] >= cut for r in rows])
    gp = good[cls] if len(cls) else np.zeros(0, bool)
    out = dict(job=int(c2_id), classes=len(rows), particles=int(len(cls)), cut=cut, good_classes=int(good.sum()),
               good_share=round(float(gp.mean()) if len(gp) else 0.0, 4),
               good_precision=round(float(hit[gp & on].mean()) if (gp & on).any() else 0.0, 4),
               good_recall=round(float(hit[gp & on].sum()) / max(E.deposited, 1), 4))
    if user_keep is not None:
        uk = np.isin(cls + 1, list(user_keep))
        out.update(user_classes=len(user_keep), user_share=round(float(uk.mean()) if len(uk) else 0.0, 4),
                   user_precision=round(float(hit[uk & on].mean()) if (uk & on).any() else 0.0, 4),
                   user_recall=round(float(hit[uk & on].sum()) / max(E.deposited, 1), 4))
    out["rows"] = rows
    return out


def eligible(z):
    """Candidates a threshold could keep: inside the micrograph, on ice (region >= 0.05) and past Pick's local std / mean
    filters (max_std 2, max_mean 3)."""
    import numpy as np
    ok = np.ones(len(z["movie"]), bool)
    if "inside" in z:
        ok &= np.asarray(z["inside"]) > 0
    if "region" in z:
        ok &= np.asarray(z["region"]) >= 0.05
    if "local_std" in z:
        ok &= (np.asarray(z["local_std"]) <= 2.0) & (np.abs(np.asarray(z["local_mean"])) <= 3.0)
    return ok


def score_entry(panel_dir, out_dir, eid):
    import numpy as np
    from initialmodel_diag import user_rule
    E = Entry(panel_dir, out_dir, eid)
    st = load_state(out_dir, eid)
    res = dict(entry=eid, diameter_a=E.d, orientation=E.orientation, deposited=E.deposited, micrographs=len(E.mids),
               routes={})
    # the panel's own blob pick and Class2D: the 2D cut of the entry
    cut = None
    targets = ()
    for name, rr in [("panel", dict(pick=PANEL_PICK, extract=PANEL_EXTRACT, class2d_s0=PANEL_C2))] + list(st["routes"].items()):
        if not rr.get("pick"):
            continue
        z = E.picks(rr["pick"])
        xy = np.stack([z["x_a"], z["y_a"]], 1).astype(float)
        row = dict(job=int(rr["pick"]), candidates=E.pr_of(z["movie"], xy),
                   kept=E.pr_of(z["movie"][z["keep"]], xy[z["keep"]]))
        sm = E.store.summary_of(E.store.job(int(rr["pick"]))) or {}       # the job's own run time (seconds)
        # micrographs the job processed (its summary; a micrograph without candidates counts), else those in its table
        n_mic = int(sm.get("micrographs") or len(set(z["movie"].tolist())))
        # the whole job for both: Pick's seconds; DeepPick's pick_seconds + train_seconds (the latter = loading the
        # general model when nothing is trained)
        secs = sm.get("seconds") or ((sm.get("pick_seconds") or 0) + (sm.get("train_seconds") or 0))
        if secs:
            row.update(seconds=round(float(secs), 1), micrographs=n_mic,
                       s_per_micrograph=round(float(secs) / max(n_mic, 1), 2))
        if not E.hx:                                           # what a threshold on this score could reach
            ok = eligible(z)
            if name == "panel":
                r0 = row["kept"]["recall_h"]
                targets = (round(r0 - 0.02, 3), round(r0, 3))
                res["targets"] = targets
            row["ranking"] = E.ranking(z["movie"][ok], xy[ok], z["score"][ok], targets)
        if rr.get("extract"):
            p = E.particles(rr["extract"])
            row["extracted"] = E.pr_of(p["movie_id"].to_numpy(), p[["x_a", "y_a"]].to_numpy(float))
        for key in sorted(k for k in rr if k.startswith("class2d_s") and not k.endswith("_seconds")):
            if E.hx:
                continue
            if cut is None:                                    # the panel's Class2D sets the entry's cut
                cut = good_cut(class_rates(E, rr[key])[0])
                res["good_cut"] = cut
            keep, _ = user_rule(E.store, int(rr[key]), E.d)
            row[key] = two_d(E, rr[key], cut, keep)
        res["routes"][name] = row
        log(f"[{eid}] {name}: kept {row['kept']}" + (f" 2D {({k: v.get('good_share') for k, v in row.items() if k.startswith('class2d')})}"))
    return res


# ------------------------------------------------------------------------------------------------ diagnosis
FP_TYPES = ("second_on_particle", "beside_particle", "junk_region", "fixed_position", "ice_particle_class",
            "ice_junk_class", "ice_not_classified")
# ice darkness (ln of the micrograph median over the 600 A-smoothed intensity) and the best LoG scale were measured too
# on the panel's picks: AUC 0.38 - 0.52, no separation; left out
FEATURES = ("score_rel", "score", "local_std", "local_mean", "region", "p_film", "p_thick", "p_edge", "p_contam",
            "contrast", "neighbours")


def fixed_positions(mv, xy, d, z=6.0, ratio=2.0, min_mics=10):
    """Picks at a detector position that recurs on many micrographs (a detector line / defect): bins of d / 2; a bin is
    flagged when the number of micrographs with a pick in it is >= ratio x and z sd above what picks spread evenly over
    each micrograph would give (sum over micrographs of 1 - exp(-n_m a / A_m)), and >= min_mics."""
    import numpy as np
    b = np.floor(xy / (d / 2)).astype(np.int64)
    key = b[:, 0] * 100003 + b[:, 1]
    mids, n_m = np.unique(mv, return_counts=True)
    nb = {}
    for m in mids:                                             # occupied extent of each micrograph, in bins
        s = mv == m
        nb[m] = max(1.0, float(np.ptp(b[s, 0]) + 1) * float(np.ptp(b[s, 1]) + 1))
    p = np.array([1 - np.exp(-n / nb[m]) for m, n in zip(mids, n_m)])
    e, v = float(p.sum()), float((p * (1 - p)).sum())
    pairs = np.unique(np.stack([key, mv], 1), axis=0)
    k, c = np.unique(pairs[:, 0], return_counts=True)
    bad = set(k[(c >= ratio * e) & (c >= e + z * np.sqrt(max(v, 1e-9))) & (c >= min_mics)].tolist())
    return np.array([x in bad for x in key.tolist()], bool)


def mic_features(E, mid, xy, dev):
    """Per pick of one micrograph: LoG best diameter / d (0.5 - 2 d), darkness of the ice (ln of the micrograph's
    median intensity over the 600 A-smoothed intensity at the pick: thicker ice darker, > 0), contrast (sd of the
    band-passed image inside 0.5 d over the sd in the 0.6 - 1.0 d ring), and the MotionCtf region map's class
    probabilities (film, thick, edge, contamination)."""
    import math
    import numpy as np
    import torch
    from celeris import picking as pk, pipeline as pl, regions as rg
    mc = E.store.job(MC)
    img, apix, ctf = pl._load_mic(E.store, mc, int(mid))
    img = img.to(dev)
    opt = pl.optics_of(E.store, mc)
    d = E.d
    pim, wa = pk.prepare(img, apix, d, ctf, opt, True, work_apix=d / 16)
    h, w = pim.shape
    ix = np.clip((xy[:, 0] / getattr(wa, "x", wa)).round().astype(int), 0, w - 1)
    iy = np.clip((xy[:, 1] / float(wa)).round().astype(int), 0, h - 1)
    ky, kx = pk._grid(h, w, wa, pim.device)
    k2 = ky * ky + kx * kx
    F = torch.fft.rfft2(pim)
    diam = np.geomspace(0.5 * d, 2 * d, 13)
    resp = []
    for dd in diam:
        s2 = (dd / (2 * math.sqrt(2))) ** 2
        K = s2 * (4 * math.pi ** 2) * k2 * torch.exp(-2 * math.pi ** 2 * s2 * k2)
        resp.append(torch.fft.irfft2(F * K, s=(h, w))[iy, ix])
    R = torch.stack(resp).cpu().numpy()
    log_ratio = diam[R.argmax(0)] / d
    # contrast: inner disk vs ring sd of the band-passed image
    yy = (torch.arange(h, device=pim.device) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=pim.device) - w // 2).float()[None, :] * wa
    rr = torch.sqrt(yy * yy + xx * xx)

    def local_var(mask):
        m = mask.float()
        n = float(m.sum())
        mu = pk._conv(F, m, (h, w)) / n
        return (pk._conv(torch.fft.rfft2(pim * pim), m, (h, w)) / n - mu * mu).clamp_min(1e-9)
    vin = local_var(rr <= 0.5 * d)[iy, ix]
    vring = local_var((rr >= 0.6 * d) & (rr <= 1.0 * d))[iy, ix]
    contrast = torch.sqrt(vin / vring).cpu().numpy()
    # ice darkness: raw intensity smoothed over 600 A
    sig = 600.0 / apix
    ny, nx = img.shape
    fy = torch.fft.fftfreq(ny, device=img.device)[:, None]
    fx = torch.fft.rfftfreq(nx, device=img.device)[None, :]
    G = torch.exp(-2 * math.pi ** 2 * sig ** 2 * (fy * fy + fx * fx))
    sm = torch.fft.irfft2(torch.fft.rfft2(img.float()) * G, s=(ny, nx))
    med = float(img.float().flatten()[::97].median())
    jx = np.clip((xy[:, 0] / apix).astype(int), 0, nx - 1)
    jy = np.clip((xy[:, 1] / apix).astype(int), 0, ny - 1)
    loc = sm[jy, jx].cpu().numpy()
    ice_dark = np.log(np.clip(med, 1e-6, None) / np.clip(loc, 1e-6, None)) if med > 0 else np.zeros(len(xy))
    mv = E.store.movie(int(mid))
    rp = os.path.join(mc.data_path, "Regions", mv["subdir"] or "", mv["stem"] + ".npz")
    if os.path.exists(rp):
        rm = rg.from_compact(rg.load_compact(rp), dev)
    else:
        rm = rg.region_map(img, apix)
    P = rm.at(xy)
    return dict(log_ratio=log_ratio, ice_dark=ice_dark, contrast=contrast, p_film=P[:, 1], p_thick=P[:, 2],
                p_edge=P[:, 3], p_contam=P[:, 4])


def auc(pos, neg):
    """P(a positive scores above a negative) (ties half)."""
    import numpy as np
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def diag_table(E, pick_id, extract_id=None, c2_id=None, cut=None, max_mics=0, dev=None):
    """Every kept pick on the micrographs with deposited picks: hit, nearest deposited distance, FP type, features."""
    import numpy as np
    from scipy.spatial import cKDTree
    z = E.picks(pick_id)
    k = z["keep"] & np.isin(z["movie"], E.mids)
    mv = z["movie"][k]
    xy = np.stack([z["x_a"][k], z["y_a"][k]], 1).astype(float)
    T = dict(movie=mv, x=xy[:, 0], y=xy[:, 1], score=z["score"][k], local_std=z["local_std"][k],
             local_mean=z["local_mean"][k], region=z["region"][k] if "region" in z else np.ones(k.sum()))
    T["score_rel"] = T["score"] / np.where(np.isfinite(z["auto_th"][k]), z["auto_th"][k], 1.0) if "auto_th" in z \
        else T["score"]
    T["hit"] = E.hits(mv, xy)
    dn = np.full(len(mv), np.inf)
    neigh = np.zeros(len(mv))
    for m in set(mv.tolist()):
        s = np.flatnonzero(mv == m)
        if len(E.placed[m]):
            dn[s] = cKDTree(E.placed[m]).query(xy[s])[0]
        neigh[s] = [len(v) - 1 for v in cKDTree(xy[s]).query_ball_point(xy[s], 1.5 * E.d)]
    T["dn"], T["neighbours"] = dn, neigh
    T["fixed"] = fixed_positions(mv, xy, E.d)
    # 2D fate: the Extract's particle at the same place -> its class
    cls = np.full(len(mv), -1)
    if extract_id and c2_id:
        p = E.particles(c2_id)
        pm, pxy, pc = p["movie_id"].to_numpy(), p[["x_a", "y_a"]].to_numpy(float), p["cls"].to_numpy()
        for m in set(mv.tolist()):
            s, t = np.flatnonzero(mv == m), np.flatnonzero(pm == m)
            if len(t):
                dd, j = cKDTree(pxy[t]).query(xy[s], distance_upper_bound=1.0)
                ok = np.isfinite(dd)
                cls[s[ok]] = pc[t[j[ok]]]
        rows = class_rates(E, c2_id)[0]
        good = np.array([r["rate"] >= cut for r in rows])
        T["good_class"] = np.where(cls >= 0, good[np.clip(cls, 0, len(good) - 1)], False)
    T["cls"] = cls
    # micrograph features (a sample of micrographs when max_mics)
    mids = sorted(set(mv.tolist()))
    if max_mics and len(mids) > max_mics:
        mids = mids[:: max(1, len(mids) // max_mics)][:max_mics]
    for f in ("log_ratio", "ice_dark", "contrast", "p_film", "p_thick", "p_edge", "p_contam"):
        T[f] = np.full(len(mv), np.nan)
    for m in mids:
        s = np.flatnonzero(mv == m)
        try:
            fe = mic_features(E, m, xy[s], dev)
        except Exception as e:                                 # noqa: BLE001 - a micrograph without its file
            log(f"[{E.eid}] features of movie {m}: {type(e).__name__}: {e}")
            continue
        for f, v in fe.items():
            T[f][s] = v
    # FP types (first that applies, in this order)
    t = np.full(len(mv), "", object)
    fp = ~T["hit"]
    junk = (T["region"] < 0.5) | (np.nan_to_num(T["p_thick"] + T["p_edge"] + T["p_contam"] + T["p_film"]) > 0.5)
    t[fp & (dn <= E.d / 2)] = "second_on_particle"
    t[fp & (t == "") & (dn <= E.d)] = "beside_particle"
    t[fp & (t == "") & T["fixed"]] = "fixed_position"
    t[fp & (t == "") & junk] = "junk_region"
    if "good_class" in T:
        t[fp & (t == "") & (cls >= 0) & T["good_class"]] = "ice_particle_class"
        t[fp & (t == "") & (cls >= 0)] = "ice_junk_class"
    t[fp & (t == "")] = "ice_not_classified"
    T["fp_type"] = t
    return T


def diag_summary(E, T):
    import numpy as np
    n = len(T["hit"])
    fp = ~T["hit"]
    out = dict(kept=int(n), true=int(T["hit"].sum()), precision=round(float(T["hit"].mean()), 4),
               fp=int(fp.sum()), fp_types={k: int((T["fp_type"] == k).sum()) for k in FP_TYPES})
    out["fp_shares"] = {k: round(v / max(int(fp.sum()), 1), 4) for k, v in out["fp_types"].items()}
    have = np.isfinite(T["log_ratio"])
    out["features_on"] = int(have.sum())
    # separation of true picks from false ones in ice far from any particle (the bulk of the false picks)
    bg = fp & (T["dn"] > E.d)
    out["auc_true_vs_background"] = {f: round(auc(T[f][T["hit"] & have], T[f][bg & have]), 3) if f in T else None
                                     for f in FEATURES}
    out["auc_true_vs_all_false"] = {f: round(auc(T[f][T["hit"] & have], T[f][fp & have]), 3) for f in FEATURES}
    q = {}
    for f in FEATURES:
        v_t, v_f = T[f][T["hit"] & have], T[f][bg & have]
        if len(v_t) and len(v_f):
            q[f] = dict(true=[round(float(x), 3) for x in np.nanpercentile(v_t, [10, 50, 90])],
                        background=[round(float(x), 3) for x in np.nanpercentile(v_f, [10, 50, 90])])
    out["quantiles_10_50_90"] = q
    return out


def diag_cmd(a):
    import numpy as np
    import torch
    from celeris import gpu
    dev = gpu.default() if torch.cuda.is_available() else torch.device("cpu")
    res = {}
    for eid in a.ids:
        E = Entry(a.panel_dir, a.out_dir, eid)
        if E.hx:
            continue
        st = load_state(a.out_dir, eid)
        rr = dict(pick=PANEL_PICK, extract=PANEL_EXTRACT, class2d_s0=PANEL_C2) if a.route == "panel" else st["routes"][a.route]
        cut = good_cut(class_rates(E, PANEL_C2)[0])
        T = diag_table(E, rr["pick"], rr.get("extract"), rr.get("class2d_s0"), cut, a.max_mics, dev)
        res[eid] = dict(route=a.route, pick=int(rr["pick"]), cut=cut, **diag_summary(E, T))
        np.savez_compressed(os.path.join(a.out_dir, f"diag_{eid}_{a.route}.npz"),
                            **{k: np.asarray(v) if k != "fp_type" else np.asarray(v, str) for k, v in T.items()})
        log(f"[{eid}] {json.dumps({k: res[eid][k] for k in ('kept', 'precision', 'fp_shares')})}")
    rec = dict(record="pick_precision diag", date=time.strftime("%Y-%m-%d"), code=commit(),
               arguments=public_arguments(a), entries=res)
    path = a.json or os.path.join(a.out_dir, f"diag_{a.route}_{'_'.join(a.ids)}.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    log(f"wrote {path}")


# ------------------------------------------------------------------------------------------------ figures
FP_COLOURS = dict(true="#2ca02c", second_on_particle="#ffbf00", beside_particle="#ff7f0e", junk_region="#d62728",
                  fixed_position="#e377c2", ice_particle_class="#17becf", ice_junk_class="#1f77b4",
                  ice_not_classified="#7f7f7f")


def figs_cmd(a):
    """Per entry: one micrograph (the one whose kept-pick precision is the entry's median) with the kept picks coloured
    by match / false-pick type and the deposited particles as crosses; and the false-pick shares per entry."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from scipy.ndimage import gaussian_filter
    from celeris.maputil import read_micrograph
    os.makedirs(a.figs, exist_ok=True)
    shares = {}
    for eid in a.ids:
        E = Entry(a.panel_dir, a.out_dir, eid)
        T = dict(np.load(os.path.join(a.out_dir, f"diag_{eid}_{a.route}.npz"), allow_pickle=False))
        hit, mv = T["hit"].astype(bool), T["movie"]
        fp = ~hit
        shares[eid] = {k: float((T["fp_type"][fp] == k).mean()) for k in FP_TYPES}
        prec = {m: hit[mv == m].mean() for m in np.unique(mv)}
        ms = sorted(prec, key=prec.get)
        m = ms[len(ms) // 2] if a.mic < 0 else ms[min(a.mic, len(ms) - 1)]
        row = E.mics[E.mics["movie_id"] == m].iloc[0]
        img = np.asarray(read_micrograph(E.store.abs(row["path"])), np.float32)
        ap = float(row["apix"])
        b = max(1, int(round(4.0 / ap)))                      # ~4 A per shown pixel
        ny, nx = (img.shape[0] // b) * b, (img.shape[1] // b) * b
        sm = img[:ny, :nx].reshape(ny // b, b, nx // b, b).mean((1, 3))
        pxa = ap * b
        sm = gaussian_filter(sm, 10.0 / pxa)                   # ~20 A low-pass
        lo, hi = np.percentile(sm, [1, 99])
        H, W = sm.shape
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(sm, cmap="gray", vmin=lo, vmax=hi)
        ax.set_axis_off()
        s = mv == m
        for x, y, h_, t in zip(T["x"][s], T["y"][s], hit[s], T["fp_type"][s]):
            col = FP_COLOURS["true" if h_ else str(t)]
            ax.add_patch(Circle((x / pxa, y / pxa), E.d / 2 / pxa, fill=False, lw=1.4, color=col))
        q = E.placed.get(m, np.zeros((0, 2)))
        ax.plot(q[:, 0] / pxa, q[:, 1] / pxa, "+", color="#ffffff", ms=7, mew=1.2)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        n = {k: int(((T["fp_type"] == k) & s & ~hit).sum()) for k in FP_TYPES}
        txt = (f"EMPIAR-{eid}, one micrograph (kept-pick precision {prec[m]:.2f}, the entry's median), {pxa:.1f} A/px shown,"
               f" ~20 A low-pass; circles = kept blob picks ({E.d:.0f} A), + = deposited particles\n"
               f"green matched {int((hit & s).sum())}; " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in n.items() if v))
        ax.text(6, 6, txt, color="#ffffff", fontsize=9, va="top", bbox=dict(facecolor="#000000", alpha=0.65, lw=0))
        y0 = 70
        for k in ("true",) + FP_TYPES:
            ax.text(6, y0, "o " + k.replace("_", " "), color=FP_COLOURS[k], fontsize=9, va="top",
                    bbox=dict(facecolor="#000000", alpha=0.65, lw=0))
            y0 += 18
        fig.savefig(os.path.join(a.figs, f"picks_{eid}_{a.route}.png"), dpi=100)
        plt.close(fig)
        log(f"[{eid}] figure of movie {m}")
    # false-pick types per entry
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=110)
    ids = list(shares)
    left = np.zeros(len(ids))
    for k in FP_TYPES:
        v = np.array([shares[e][k] for e in ids])
        ax.barh(ids, v, left=left, color=FP_COLOURS[k], label=k.replace("_", " "))
        left += v
    ax.set_xlabel("share of the false kept picks (not within d/2 of a deposited particle)")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.legend(fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, f"fp_types_{a.route}.png"))
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ a map from a route
def select_cmd(a):
    """The Live rule's Select (panel_run: class resolution <= 10 A and share >= 0.5 %, relaxed to 15 / 20 A when it keeps
    fewer classes than ab initio needs) on each route's Class2D; prints the arm spec for an ab initio
    panel run (InitialModel with the user's symmetry -> Refine3D -> map-model FSC), which runs in the copy."""
    import celeris as cel
    from celeris.abinitio import MIN_START_CLASSES
    from celeris.project import class_table
    eid = a.id
    root = os.path.join(a.out_dir, f"EMPIAR-{eid}")
    prj = cel.open(root)
    st = load_state(a.out_dir, eid)
    arms = {}
    for name in a.routes.split(","):
        rr = st["routes"][name]
        if not rr.get("select_rule"):
            c2 = prj.store.job(int(rr["class2d_s0"]))
            s = prj.store.summary_of(c2)
            tab = s.get("table") or class_table(s)
            tot = sum(float(r.get("particles") or 0) for r in tab) or 1.0
            for lim in pr.SELECT_STEPS:
                keep = [int(r["cls"]) for r in tab if r.get("res_a") is not None and float(r["res_a"]) <= lim
                        and float(r.get("particles") or 0) / tot >= pr.MIN_SHARE]
                if len(keep) >= int(MIN_START_CLASSES):
                    break
            sel = prj.job(c2.id).select(keep, note=f"pick_precision: the Live rule at {lim:g} A")
            rr["select_rule"] = dict(job=sel.id, max_res_a=lim, classes=keep)
            save_state(a.out_dir, eid, st)
        arms[name] = dict(input=int(rr["select_rule"]["job"]), settings={})
    cfgp = os.path.join(root, "panel_config.json")             # the copy's own models folder (scoring writes there)
    cfg = json.load(open(cfgp))
    if cfg.get("model_dir") != os.path.join(root, "models"):
        cfg["model_dir"] = os.path.join(root, "models")
        json.dump(cfg, open(cfgp, "w"), indent=1)
    open(os.path.join(root, ".rebuilt"), "a").close()          # (abinitio_panel: nothing to rebuild in the copy)
    print(json.dumps(arms))


# ------------------------------------------------------------------------------------------------ threshold probe
def probe_rules():
    """Threshold rules on a blob Pick's candidates, each a function (candidates, the job's threshold) -> threshold."""
    import numpy as np
    rules = {"floors_off": lambda c, th: th}          # the automatic threshold without noise_floor / min_score
    for q in (0.5, 0.75, 0.9, 0.95):
        rules[f"null_q{q:g}"] = (lambda c, th, q=q: max(th, float(np.quantile(c.null_score, q)))
                                 if c.null_score is not None and len(c.null_score) else th)
    for z in (1.5, 1.75, 2.0, 2.25):
        rules[f"z{z:g}"] = lambda c, th, z=z: max(th, z)

    def keep(c, k):
        if c.null_score is None or not len(c.score):
            return None
        n = getattr(c, "null_copies", 1)               # (the copies' peaks pooled: counts per copy)
        t = min(pk.fdr_threshold(c.score, c.null_score, pk.BLOB_FDR, n)[0],
                pk.excess_threshold(c.score, c.null_score, k, copies=n))
        return t if np.isfinite(t) else float(c.score.max()) + 1
    from celeris import picking as pk
    for k in (2.0, 3.0):
        rules[f"keep{k:g}"] = lambda c, th, k=k: keep(c, k) if keep(c, k) is not None else th
        rules[f"keep{k:g}_z1.75"] = lambda c, th, k=k: max(1.75, keep(c, k) if keep(c, k) is not None else th)

    def raw_floor(c, q):                       # the plain correlation above the copy's q-quantile (a mask)
        if c.raw is None or c.null_raw is None or not len(c.null_raw):
            return np.ones(len(c.score), bool)
        return c.raw >= float(np.quantile(c.null_raw, q))
    for q in (0.2, 0.25, 0.3, 0.35, 0.4):
        rules[f"raw_q{q:g}"] = lambda c, th, q=q: (th, raw_floor(c, q))
        rules[f"raw_q{q:g}_z1.75"] = lambda c, th, q=q: (max(th, 1.75), raw_floor(c, q))
    return rules


def probe_cmd(a):
    """The blob route's candidates computed again per micrograph (as its Pick job did, with the null copy's peaks kept,
    both floors off whatever the job's settings) and kept by each rule of probe_rules (the job's filters: inside,
    region, local std / mean). floors_off = the automatic threshold as before settings version 4."""
    import numpy as np
    import torch
    from celeris import gpu, picking as pk, pipeline as pl
    dev = gpu.default() if torch.cuda.is_available() else torch.device("cpu")
    res = {}
    for eid in a.ids:
        E = Entry(a.panel_dir, a.out_dir, eid)
        st = load_state(a.out_dir, eid)
        job = E.store.job(int(st["routes"][a.route]["pick"]))
        s = pl.pick_settings_of(job.params)
        s.noise_floor, s.min_score = 0.0, 0.0           # the baseline: both floors off (a job of settings version >= 4
        #                                                 has them on); every rule adds its own
        mc = E.store.job(MC)
        opt = pl.optics_of(E.store, mc)
        rules = probe_rules()
        kept = {k: ([], []) for k in rules}
        ths = {k: [] for k in rules}
        mids = E.mids[:: max(1, len(E.mids) // a.max_mics)] if a.max_mics else E.mids
        for m in mids:
            img, apix, ctf = pl._load_mic(E.store, mc, int(m))
            img = img.to(dev)
            c = pl.pick_candidates(E.store, s, img, apix, ctf, opt,    # (the noise copies a Pick job draws for it)
                                   seed=pl.noise_seed(E.store.movie(int(m))["stem"]))
            ok = pl._inside(img, apix, c.xy_a)
            if s.region_filter:
                rm = pl.regions_for(E.store, mc, int(m), img, apix, s.dark)
                ok = ok & (rm.ice_margin(c.xy_a, 0.5 * s.diameter_a) >= s.region_min)
            th0 = c.default_threshold if c.default_threshold is not None else pk.auto_threshold(c.score[ok])
            for k, f in rules.items():
                th = f(c, th0)
                th, extra = th if isinstance(th, tuple) else (th, None)
                keep = np.zeros(len(c.score), bool)
                keep[pk.select(c, th, s.max_std, s.max_mean, s.upper_threshold)] = True
                keep &= ok
                if extra is not None:
                    keep &= extra
                kept[k][0].append(np.full(int(keep.sum()), m))
                kept[k][1].append(c.xy_a[keep])
                ths[k].append(float(th))
            pl._mem.clear() if hasattr(pl, "_mem") else None
        out = {}
        for k in rules:
            mv, xy = np.concatenate(kept[k][0]), np.concatenate(kept[k][1]).astype(float)
            sub = E.mids
            E.mids = list(mids)
            dep0 = E.deposited
            E.deposited = int(sum(len(E.placed[m]) for m in mids))
            out[k] = E.pr_of(mv, xy)
            out[k]["threshold_median"] = round(float(np.median(ths[k])), 3)
            E.mids, E.deposited = sub, dep0
        res[eid] = dict(route=a.route, pick=job.id, shape=s.blob_shape, micrographs=len(mids), rules=out)
        log(f"[{eid}] " + " | ".join(f"{k} P {v['precision_h']:.3f} R {v['recall_h']:.3f}" for k, v in out.items()))
    rec = dict(record="pick_precision probe", date=time.strftime("%Y-%m-%d"), code=commit(),
               arguments=public_arguments(a), entries=res)
    path = a.json or os.path.join(a.out_dir, f"probe_{a.route}_{'_'.join(a.ids)}.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    log(f"wrote {path}")


def score_cmd(a):
    out = {}
    for eid in a.ids:
        for attempt in range(4):                       # (the catalog on a network file system: a busy moment)
            try:
                out[eid] = score_entry(a.panel_dir, a.out_dir, eid)
                break
            except sqlite3.OperationalError as e:
                log(f"[{eid}] {e}: again in 20 s")
                time.sleep(20)
    rec = dict(record="pick_precision", date=time.strftime("%Y-%m-%d"), code=commit(), arguments=public_arguments(a),
               entries=out)
    path = a.json or os.path.join(a.out_dir, f"scores_{'_'.join(a.ids)}.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    log(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("panel_dir")
    p.add_argument("out_dir")
    p.add_argument("ids", nargs="+")
    p = sub.add_parser("run")
    p.add_argument("panel_dir")
    p.add_argument("out_dir")
    p.add_argument("id")
    p.add_argument("--routes", default="blob")
    p.add_argument("--downstream", action="store_true")
    p = sub.add_parser("score")
    p.add_argument("panel_dir")
    p.add_argument("out_dir")
    p.add_argument("ids", nargs="+")
    p.add_argument("--json", default="")
    p = sub.add_parser("diag")
    p.add_argument("panel_dir")
    p.add_argument("out_dir")
    p.add_argument("ids", nargs="+")
    p.add_argument("--route", default="panel")
    p.add_argument("--max-mics", type=int, default=0)
    p.add_argument("--json", default="")
    p = sub.add_parser("probe")
    p.add_argument("panel_dir")
    p.add_argument("out_dir")
    p.add_argument("ids", nargs="+")
    p.add_argument("--route", default="blob")
    p.add_argument("--max-mics", type=int, default=0)
    p.add_argument("--json", default="")
    p = sub.add_parser("figs")
    p.add_argument("panel_dir")
    p.add_argument("out_dir")
    p.add_argument("ids", nargs="+")
    p.add_argument("--route", default="panel")
    p.add_argument("--figs", required=True)
    p.add_argument("--mic", type=int, default=-1, help="rank of the micrograph by its precision (-1: the median)")
    p = sub.add_parser("select")
    p.add_argument("panel_dir")
    p.add_argument("out_dir")
    p.add_argument("id")
    p.add_argument("--routes", default="blob")
    a = ap.parse_args()
    if a.cmd == "select":
        select_cmd(a)
    if a.cmd == "figs":
        figs_cmd(a)
    if a.cmd == "probe":
        probe_cmd(a)
    if a.cmd == "diag":
        diag_cmd(a)
    if a.cmd == "prep":
        for eid in a.ids:
            t0 = time.time()
            prep_entry(a.panel_dir, a.out_dir, eid)
            log(f"[{eid}] prepared in {time.time() - t0:.0f} s")
    elif a.cmd == "run":
        run_cmd(a)
    elif a.cmd == "score":
        score_cmd(a)


if __name__ == "__main__":
    main()
