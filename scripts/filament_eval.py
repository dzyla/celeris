# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament picking against a refined set of helical segments: recall / precision of segment centres.

    python scripts/filament_eval.py PROJECT --truth 33 [--jobs 5,47,52] [--trace NAME:k=v,...] [--net NAME:JOB]
                                    [--exclude-jobs 45] [--checked tests/data/tmv_filaments_checked.json]
                                    [--only-checked] [--out results.json]

truth: a particle job of filament segments (a helical Refine3D, a Select, ...): its particles' picked positions
(the extraction they descend from) grouped into filaments by (micrograph, filament id) and ordered by track length
are the true filaments (polylines through consecutive segments; a gap of more than 2.5 steps starts a new piece).
Evaluated, on the same micrographs:
    --jobs      picking jobs (Pick / FilamentPick / FilamentNet / ReviewPicks): their kept segments
    --trace     filament.filament_candidates run now with these keyword arguments (e.g. old:legacy=1 for the bar
                tracer as it was, new: for the default), kept by filament.select, timed per micrograph
    --net       a FilamentNet job's network (NAME:JOB, or NAME:path/to/filamentnet.pt[,threshold=0.3,...]) run now
                with this code's filamentnet.candidates, kept by filament.select at the job's threshold, timed
    --exclude-jobs  micrographs where these jobs have picks are left out (a network's hand-labelled training set)
    --checked   filaments checked by eye (tests/data/tmv_filaments_checked.json: 'sure' / 'maybe' polylines per
                micrograph): recall of the sure axes (points every 10 A, half a width in from the micrograph's edges
                and a quarter width in from each annotated end) within hypot(width / 4, step / 2) of a picked segment;
                precision = picked segments within a quarter width of a sure axis (its ends extended by a quarter
                width) among those not near a 'maybe' one; crossings (sure axes intersecting at > 25 deg): found when
                both filaments have aligned picks (psi within 15 deg) within a width of the crossing, under different
                filament ids, and an X crossing (both run on beyond it) is passed through when each filament's own id
                has picks on both sides of it
    --only-checked  evaluate on the checked micrographs only
Numbers: recall = share of true segments within half a step of a picked filament (the polyline through its
consecutive segments) and within half a step of a picked segment; precision = share of picked segments within half a
step (and within a quarter width) of a true filament; picked segments per true segment; filaments split / merged.
The truth only holds filaments the truth's picker found and 2D / 3D kept, so precision is a lower bound and recall is
relative to that picker's filaments.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from celeris import filament as fl
from celeris import pipeline as pl
from celeris.project import Project


def truth_filaments(prj: Project, job) -> dict:
    """movie -> list of (m, 2) polylines (A) of the truth job's segments, and movie -> (n, 2) segment centres."""
    j = prj.job(job)
    ex = j if j.type == "Extract" else prj.ancestor(j, ("Extract",))
    uids = None if j.type == "Extract" else np.unique(
        prj.selected_uids(j) if j.type == "Select" else prj.table(j, "particles").read(["uid"])["uid"])
    t = prj.table(ex, "particles").read(["uid", "x_a", "y_a", "filament_id", "track_len_a"])
    k = np.ones(len(t["uid"]), bool) if uids is None else np.isin(t["uid"], uids)
    out = {}
    for m in np.unique(t["movie"][k]):
        s = k & (t["movie"] == m)
        out[int(m)] = _polylines(np.stack([t["x_a"][s], t["y_a"][s]], 1), t["filament_id"][s], t["track_len_a"][s])
    return out


def _polylines(xy, fid, track, step=None) -> tuple[list, np.ndarray]:
    """Polylines through consecutive segments of each filament (split at gaps over 2.5 steps), and the centres."""
    xy = np.asarray(xy, np.float64)
    lines = []
    for f in np.unique(fid):
        k = np.flatnonzero(fid == f)
        k = k[np.argsort(track[k])]
        p, tr = xy[k], np.asarray(track)[k]
        st = step or (float(np.median(np.diff(tr))) if len(tr) > 1 else 1.0)
        cut = np.flatnonzero(np.diff(tr) > 2.5 * max(st, 1e-6)) + 1
        lines += [q for q in np.split(p, cut) if len(q)]
    return lines, xy


def _dense(lines: list, spacing: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Points every `spacing` A along polylines, and the polyline index of each."""
    pts, idx = [], []
    for i, q in enumerate(lines):
        if len(q) == 1:
            pts.append(q)
            idx.append(np.full(1, i))
            continue
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        s = np.arange(0, d[-1] + 1e-9, spacing)
        pts.append(np.stack([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], 1))
        idx.append(np.full(len(s), i))
    if not pts:
        return np.zeros((0, 2)), np.zeros(0, int)
    return np.concatenate(pts), np.concatenate(idx)


def score_micrograph(true_lines, true_xy, pick_lines, pick_xy, half_step: float, width: float) -> dict:
    """Counts for one micrograph (see the module docstring)."""
    n_t, n_p = len(true_xy), len(pick_xy)
    out = dict(true=n_t, picked=n_p, rec_line=0, rec_seg=0, prec_line=0, prec_axis=0)
    if not n_t or not n_p:
        return out
    pd_, _ = _dense(pick_lines)
    td, tid = _dense(true_lines)
    out["rec_line"] = int((cKDTree(pd_).query(true_xy)[0] <= half_step).sum())
    out["rec_seg"] = int((cKDTree(pick_xy).query(true_xy)[0] <= half_step).sum())
    d, j = cKDTree(td).query(pick_xy)
    out["prec_line"] = int((d <= half_step).sum())
    out["prec_axis"] = int((d <= 0.25 * width).sum())
    return out


def picks_of(prj: Project, job) -> dict:
    """movie -> (polylines, centres) of a picking job's kept segments."""
    z = prj.table(job, "picks").read()
    k = np.asarray(z["keep"]) > 0
    out = {}
    for m in np.unique(z["movie"][k]):
        s = k & (z["movie"] == m)
        out[int(m)] = _polylines(np.stack([z["x_a"][s], z["y_a"][s]], 1), z["filament_id"][s], z["track_len_a"][s])
    return out


def summarise(rows: list) -> dict:
    t = {k: sum(r[k] for r in rows) for k in ("true", "picked", "rec_line", "rec_seg", "prec_line", "prec_axis")}
    f = lambda a, b: round(a / b, 4) if b else None             # noqa: E731
    return dict(micrographs=len(rows), true=t["true"], picked=t["picked"], recall=f(t["rec_line"], t["true"]),
                recall_segments=f(t["rec_seg"], t["true"]), precision=f(t["prec_line"], t["picked"]),
                precision_axis=f(t["prec_axis"], t["picked"]), picked_per_true=f(t["picked"], t["true"]))


def load_checked(path: str, prj: Project, movies: list) -> dict:
    """movie id -> dict(sure=[polylines A], maybe=[...]) of the checked file (keys: the micrograph name's first
    field)."""
    with open(path) as fh:
        d = json.load(fh)
    mv = prj.movies().set_index("id")
    out = {}
    for m in movies:
        key = str(mv.loc[m, "stem"]).split("_")[0]
        if key in d["micrographs"]:
            e = d["micrographs"][key]
            out[m] = dict(sure=[np.asarray(q, np.float64) for q in e["sure"]],
                          maybe=[np.asarray(q, np.float64) for q in e.get("maybe", [])])
    return out


def _extend_ends(q: np.ndarray, by: float) -> np.ndarray:
    if len(q) < 2:
        return q
    a = q[0] - by * (q[1] - q[0]) / max(np.linalg.norm(q[1] - q[0]), 1e-9)
    b = q[-1] + by * (q[-1] - q[-2]) / max(np.linalg.norm(q[-1] - q[-2]), 1e-9)
    return np.concatenate([a[None], q, b[None]])


def _seg_x(p1, p2, q1, q2):
    """Intersection point of two segments, or None."""
    d1, d2 = p2 - p1, q2 - q1
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((q1[0] - p1[0]) * d2[1] - (q1[1] - p1[1]) * d2[0]) / den
    u = ((q1[0] - p1[0]) * d1[1] - (q1[1] - p1[1]) * d1[0]) / den
    if 0 <= t <= 1 and 0 <= u <= 1:
        return p1 + t * d1
    return None


def _arc_to(Q, k, c):
    return float(np.sum(np.linalg.norm(np.diff(Q[:k + 1], axis=0), axis=1))) + float(np.linalg.norm(c - Q[k]))


def _arc_from(Q, k, c):
    return float(np.linalg.norm(Q[k + 1] - c)) + float(np.sum(np.linalg.norm(np.diff(Q[k + 1:], axis=0), axis=1)))


def crossings_of(lines: list, width: float, min_deg: float = 25.0) -> list:
    """Crossings of polylines: (i, j, point, angle_i, angle_j, kind) with kind 'X' when both run on more than half a
    width beyond the point either way, else 'T' (a junction: one ends at the other)."""
    out = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            A, B = lines[i], lines[j]
            for a in range(len(A) - 1):
                for b in range(len(B) - 1):
                    c = _seg_x(A[a], A[a + 1], B[b], B[b + 1])
                    if c is None:
                        continue
                    da, db = A[a + 1] - A[a], B[b + 1] - B[b]
                    cos = abs(da @ db) / (np.linalg.norm(da) * np.linalg.norm(db))
                    if math.degrees(math.acos(min(1.0, cos))) < min_deg:
                        continue
                    ra = min(_arc_to(A, a, c), _arc_from(A, a, c))
                    rb = min(_arc_to(B, b, c), _arc_from(B, b, c))
                    kind = "X" if ra > 0.5 * width and rb > 0.5 * width else "T"
                    out.append((i, j, c, math.degrees(math.atan2(da[1], da[0])) % 180,
                                math.degrees(math.atan2(db[1], db[0])) % 180, kind))
    return out


def score_checked(chk: dict, xy: np.ndarray, psi: np.ndarray, fid: np.ndarray, width: float, step: float,
                  extent: tuple) -> dict:
    """Counts of one micrograph against its checked filaments (see the module docstring)."""
    from celeris.filament import direction_from_psi
    sure, maybe = chk["sure"], chk["maybe"]
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    out = dict(c_true=0, c_hit=0, c_picked=0, c_good=0, c_maybe=0, x_n=0, x_found=0, x_through=0, t_n=0, t_found=0)
    pts, _ = _dense(sure, 10.0)
    ends = np.concatenate([np.stack([q[0], q[-1]]) for q in sure]) if sure else np.zeros((0, 2))
    e = 0.5 * width + 10.0
    ok = (pts[:, 0] >= e) & (pts[:, 0] <= extent[0] - e) & (pts[:, 1] >= e) & (pts[:, 1] <= extent[1] - e)
    if len(ends):
        ok &= cKDTree(ends).query(pts)[0] > 0.25 * width
    pts = pts[ok]
    out["c_true"] = int(len(pts))
    if len(xy) and len(pts):
        out["c_hit"] = int((cKDTree(xy).query(pts)[0] <= math.hypot(0.25 * width, 0.5 * step)).sum())
    if len(xy):
        sd, _ = _dense([_extend_ends(q, 0.25 * width) for q in sure], 2.0)
        good = cKDTree(sd).query(xy)[0] <= 0.25 * width if len(sd) else np.zeros(len(xy), bool)
        md, _ = _dense([_extend_ends(q, 0.5 * width) for q in maybe], 2.0)
        mb = (cKDTree(md).query(xy)[0] <= 0.5 * width) if len(md) else np.zeros(len(xy), bool)
        mb &= ~good
        out.update(c_picked=int((~mb).sum()), c_good=int(good.sum()), c_maybe=int(mb.sum()))
    dirs = direction_from_psi(psi) if len(xy) else None
    for i, j, c, ai, aj, kind in crossings_of(sure, width):
        out["x_n" if kind == "X" else "t_n"] += 1
        if not len(xy):
            continue
        ids, through = [], True
        for q, a in ((sure[i], ai), (sure[j], aj)):
            u = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
            qd, _ = _dense([q], 2.0)
            near_line = cKDTree(qd).query(xy)[0] <= 0.25 * width
            aligned = np.abs(dirs @ u) >= math.cos(math.radians(15.0))
            rel = xy - c
            k = near_line & aligned & (np.linalg.norm(rel, axis=1) <= width)
            if not k.any():
                ids.append(None)
                through = False
                continue
            vals, cnt = np.unique(fid[k], return_counts=True)
            ids.append(int(vals[np.argmax(cnt)]))
            side = rel[k] @ u
            mine = fid[k] == ids[-1]
            if not ((side[mine] > 0.25 * width).any() and (side[mine] < -0.25 * width).any()):
                through = False
        found = ids[0] is not None and ids[1] is not None and ids[0] != ids[1]
        if kind == "X":
            out["x_found"] += int(found)
            out["x_through"] += int(found and through)
        else:
            out["t_found"] += int(found)
    return out


def summarise_checked(rows: list) -> dict:
    t = {k: sum(r[k] for r in rows) for k in rows[0]} if rows else {}
    f = lambda a, b: round(a / b, 4) if b else None             # noqa: E731
    return dict(checked_micrographs=len(rows), checked_recall=f(t.get("c_hit", 0), t.get("c_true", 0)),
                checked_precision=f(t.get("c_good", 0), t.get("c_picked", 0)),
                crossings_X=f"{t.get('x_found', 0)}/{t.get('x_n', 0)} found, {t.get('x_through', 0)} passed through",
                junctions_T=f"{t.get('t_found', 0)}/{t.get('t_n', 0)} found")


def load_net(spec: str, prj: Project):
    """(network, threshold) of a FilamentNet job number or a saved network file."""
    from celeris import filamentnet as fn
    from celeris import gpu
    dev = gpu.default()
    load = getattr(fn, "load_net", None)
    if load is None:                                    # an older checkout: one channel
        def load(path, dev):
            net = fn.FilamentUNet().to(dev)
            net.load_state_dict(__import__("torch").load(path, map_location=dev))
            return net.eval()
    if spec.isnumeric():
        j = prj.job(int(spec))
        return load(j.find("filamentnet.pt"), dev), float(j.params.get("threshold") or 0.3)
    return load(spec, dev), None


def _extent(prj: Project, mc, m) -> tuple:
    """A micrograph's size (A)."""
    import mrcfile
    r = prj.micrographs(mc).set_index("movie_id").loc[m]
    with mrcfile.open(prj.abs(r["path"]), permissive=True, header_only=True) as f:
        ny, nx = int(f.header.ny), int(f.header.nx)
    return nx * float(r["apix"]), ny * float(r["apix"])


def _kw(spec: str) -> tuple[str, dict]:
    name, _, rest = spec.partition(":")
    kw = {}
    for item in filter(None, rest.split(",")):
        k, _, v = item.partition("=")
        try:
            kw[k] = json.loads(v)
        except ValueError:
            kw[k] = v
    return name, kw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--micrographs", default=None, help="MotionCtf job (default: the truth's)")
    ap.add_argument("--jobs", default="")
    ap.add_argument("--trace", action="append", default=[])
    ap.add_argument("--net", action="append", default=[])
    ap.add_argument("--checked", default="")
    ap.add_argument("--only-checked", action="store_true")
    ap.add_argument("--exclude-jobs", default="")
    ap.add_argument("--width", type=float, default=0.0)
    ap.add_argument("--step", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="at most this many micrographs (every k-th)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    prj = Project(a.project)
    truth = truth_filaments(prj, a.truth)
    pick = prj.ancestor(a.truth, ("Pick", "FilamentPick", "FilamentNet", "ReviewPicks"))
    width = a.width or float(pick.params.get("filament_width_a") or pick.params["diameter_a"])
    step = a.step or (float(pick.params.get("filament_step_a") or 0) or 0.5 * width)
    mc = prj.job(a.micrographs) if a.micrographs else prj.ancestor(a.truth, "MotionCtf")
    movies = prj.micrographs(mc)["movie_id"].astype(int).tolist()
    for e in filter(None, a.exclude_jobs.split(",")):
        ex = set(int(m) for m in np.unique(prj.table(int(e), "picks").read(["keep"])["movie"]))
        movies = [m for m in movies if m not in ex]
    if a.limit and len(movies) > a.limit:
        movies = movies[::int(math.ceil(len(movies) / a.limit))]
    checked = load_checked(a.checked, prj, movies) if a.checked else {}
    if a.only_checked:
        movies = [m for m in movies if m in checked]
    print(f"truth {prj.job(a.truth).name}: {sum(len(truth.get(m, ([], []))[1]) for m in movies):,} segments on "
          f"{len(movies)} micrographs; width {width:g} A, step {step:g} A")
    results = {}
    for jid in filter(None, a.jobs.split(",")):
        j = prj.job(int(jid))
        p = picks_of(prj, j)
        rows = [score_micrograph(*truth.get(m, ([], np.zeros((0, 2)))), *p.get(m, ([], np.zeros((0, 2)))),
                                 0.5 * step, width) for m in movies]
        results[j.name] = summarise(rows)
        if checked:
            z = prj.table(j, "picks").read()
            crow = []
            for m in movies:
                if m not in checked:
                    continue
                k = (z["movie"] == m) & (np.asarray(z["keep"]) > 0)
                crow.append(score_checked(checked[m], np.stack([z["x_a"][k], z["y_a"][k]], 1), z["psi_prior_deg"][k],
                                          z["filament_id"][k], width, step, _extent(prj, mc, m)))
            results[j.name].update(summarise_checked(crow))
        print(j.name, results[j.name])
    optics = pl.optics_of(prj, mc)
    runs = [("trace", sp) for sp in a.trace] + [("net", sp) for sp in a.net]
    for kind, spec in runs:
        if kind == "trace":
            name, kw = _kw(spec)
        else:
            name, _, rest = spec.partition(":")
            src, _, rest = rest.partition(",")
            _, kw = _kw("x:" + rest)
            net, th = load_net(src, prj)
            th = float(kw.pop("threshold", th if th is not None else 0.3))
        rows, crow, secs = [], [], []
        for m in movies:
            img, apix, ctf = pl._load_mic(prj, mc, m)
            t0 = time.perf_counter()
            if kind == "trace":
                c = fl.filament_candidates(img, apix, width, step, ctf, optics, **kw)
                k = fl.select(c)
            else:
                from celeris import filamentnet as fn
                pim, wa = fn.prepare(img, apix, width, ctf, optics)
                c = fn.candidates(net, pim, wa, width, step, th, mic=img, apix=apix, **kw)
                k = fl.select(c, th, None, 3.0)
                k = k[pl._inside(pim, wa, c.xy_a[k])] if len(k) else k
            secs.append(time.perf_counter() - t0)
            lines, xy = _polylines(c.xy_a[k], c.filament_id[k], c.track_len_a[k], step)
            rows.append(score_micrograph(*truth.get(m, ([], np.zeros((0, 2)))), lines, xy, 0.5 * step, width))
            if m in checked:
                crow.append(score_checked(checked[m], c.xy_a[k], c.psi_prior_deg[k], c.filament_id[k], width, step,
                                          (img.shape[1] * apix, img.shape[0] * apix)))
        results[name] = dict(summarise(rows), seconds_per_micrograph=round(float(np.mean(secs)), 3), kwargs=kw)
        if crow:
            results[name].update(summarise_checked(crow))
        print(name, results[name], flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
