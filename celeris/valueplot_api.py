# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the 2D plots on the "Select particles by their values" page (filtersel.py, web/valueplot.js):
any two per-particle values of a particle job against each other, the selection drawn on them.

    POST /api/project/valueplot/density   {job, x, y, bins, xlog, ylog, range: robust | all, xr, yr, color, rules,
                                           regions, invert}: 2D histogram (all and selected particles), bin edges in
                                           plot units (log10 on a log axis), colour per bin (filtersel.density)
    POST /api/project/valueplot/points    {job, x, y, color, rules, regions, invert, max, seed, xlog, ylog}: the
                                           particles (a random sample beyond max) as base64 float32 / uint8 arrays
    POST /api/project/valueplot/hist1d    {job, rules, regions, invert}: the selected particles in the bins of
                                           /api/project/values' histograms
    POST /api/project/valueplot/gallery   {job, rules, regions, invert, n, seed, lowpass}: a random handful of the
                                           selected particles' images (jobview.particle_gallery)
    POST /api/project/valueplot/ends      {job, col, n, lowpass}: the n particles with the lowest and the n with the
                                           highest value of col, each with its value, and the value's percentiles
                                           (the Extract page's "particles by a value"); without col: the values
                                           offered (ENDS_FIRST first)

Every request names the selection (rules = the page's ranges, regions = polygons): its mask is cached per values
table (`selection`), and the plots per request, so moving between plots and the count do not test the polygons
again. The browser never gets more than `max` points; the density of a million particles is a few hundred kB."""
from __future__ import annotations

import base64
import collections
import json
import threading

import numpy as np

_LOCK = threading.Lock()
_MASKS: collections.OrderedDict = collections.OrderedDict()     # (id(df), selection) -> (df, mask)
_PLOTS: collections.OrderedDict = collections.OrderedDict()     # (id(df), request) -> (df, result)


def _remember(cache, key, df, value, size):
    with _LOCK:
        cache[key] = (df, value)
        cache.move_to_end(key)
        while len(cache) > size:
            cache.popitem(last=False)


def _hit(cache, key, df):
    with _LOCK:
        h = cache.get(key)
        if h is not None and h[0] is df:             # (the entry holds its table: an id is never reused while cached)
            cache.move_to_end(key)
            return h[1]
    return None


def selection(df, rules, regions=None, invert=False):
    """filtersel.mask of the page's ranges and regions on df (a filtersel.Values or a DataFrame), cached; None when
    nothing is chosen (no selection)."""
    from .filtersel import _has, can_rule, mask
    rules = [r for r in rules or [] if r.get("col") and can_rule(df, r["col"])     # (as saving takes them)
             and (r.get("min") is not None or r.get("max") is not None)]
    regions = [r for r in regions or [] if r.get("x") and r.get("y") and _has(df, r["x"]) and _has(df, r["y"])]
    if not rules and not regions:
        return None
    key = (id(df), json.dumps([rules, regions, bool(invert)], sort_keys=True, default=float))
    m = _hit(_MASKS, key, df)
    if m is None:
        m = mask(df, rules, regions, bool(invert))
        _remember(_MASKS, key, df, m, 8)
    return m


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


# the values the Extract page offers first for "particles by a value": the ones that point at junk or bad micrographs
ENDS_FIRST = ("score", "junk_box", "junk_dist_a", "local_std", "defocus", "astigmatism", "ctf_fit_res", "ice_a",
              "ice_ring", "local_rms_a", "motion_path_a", "mic_particles")
ENDS_SKIP = {"uid", "x_a", "y_a", "movie_id", "defocus_u", "defocus_v", "defocus_angle", "defocus_offset_a"}


def router(project_of, values_of):
    """The endpoints, with project_of() giving the open project (webapp's _prj) and values_of(prj, job) -> (job,
    filtersel.Values), webapp's cached one."""
    from fastapi import APIRouter, Body, HTTPException

    from . import filtersel as fs
    from .figjson import _clean

    r = APIRouter(prefix="/api/project/valueplot")

    def table(body):
        prj = project_of()
        try:
            j, df = values_of(prj, body["job"])
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return prj, j, df

    def sel_of(df, body):
        try:
            return selection(df, body.get("rules"), body.get("regions"), body.get("invert"))
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e))

    @r.post("/density")
    def density(body: dict = Body(...)):
        prj, j, df = table(body)
        keep = sel_of(df, body)
        req = {k: body.get(k) for k in ("x", "y", "bins", "xlog", "ylog", "range", "xr", "yr", "color")}
        key = (id(df), json.dumps(req, sort_keys=True, default=float), None if keep is None else id(keep))
        out = _hit(_PLOTS, key, df)
        if out is None or (keep is not None and out.get("_keep") is not keep):
            try:
                out = fs.density(df, body["x"], body["y"], int(body.get("bins") or 120), bool(body.get("xlog")),
                                 bool(body.get("ylog")), body.get("range", "robust") != "all", body.get("xr"),
                                 body.get("yr"), keep, body.get("color") or None)
            except (ValueError, KeyError, TypeError) as e:
                raise HTTPException(400, str(e))
            out["_keep"] = keep
            _remember(_PLOTS, key, df, out, 32)
        return _clean({k: v for k, v in out.items() if k != "_keep"} | dict(job=j.name))

    @r.post("/points")
    def points(body: dict = Body(...)):
        prj, j, df = table(body)
        keep = sel_of(df, body)
        try:
            p = fs.points(df, body["x"], body["y"], keep, body.get("color") or None,
                          max(1000, min(int(body.get("max") or 50000), 200000)), int(body.get("seed") or 0),
                          bool(body.get("xlog")), bool(body.get("ylog")))
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e))
        out = dict(job=j.name, n=p["n"], sampled=p["sampled"], count=int(len(p["x"])), x=_b64(p["x"]), y=_b64(p["y"]))
        if "sel" in p:
            out.update(sel=_b64(p["sel"]), kept=p["kept"])
        if "c" in p:
            out["c"] = _b64(p["c"])
            if "levels" in p:
                out["levels"] = p["levels"]
        return _clean(out)

    @r.post("/hist1d")
    def hist1d(body: dict = Body(...)):
        """{job, rules, regions, invert}: per value, the selected particles in the bins of /api/project/values'
        histograms (filtersel.histograms: 40 bins over lo - hi, clipped), so every histogram card shows the
        selection; {} when nothing is chosen."""
        prj, j, df = table(body)
        keep = sel_of(df, body)
        if keep is None:
            return dict(job=j.name, counts={})
        out, hs = {}, _hit(_PLOTS, (id(df), "histograms"), df)
        if hs is None:
            hs = fs.histograms(df)
            _remember(_PLOTS, (id(df), "histograms"), df, hs, 32)
        for h in hs:
            v = np.asarray(df[h["name"]], np.float64)[keep]
            v = v[np.isfinite(v)]
            out[h["name"]] = np.histogram(np.clip(v, h["lo"], h["hi"]), bins=len(h["counts"]), range=(h["lo"], h["hi"]))[0].tolist()
        return dict(job=j.name, counts=out, kept=int(keep.sum()))

    @r.post("/ends")
    def ends(body: dict = Body(...)):
        """The particles at both ends of one value, to see what a range on it would keep or remove."""
        from .jobview import particle_gallery
        prj, j, df = table(body)
        cols = [c for c in df.columns if c not in ENDS_SKIP and c not in fs.CATEGORICAL]
        cols = [c for c in ENDS_FIRST if c in cols] + [c for c in cols if c not in ENDS_FIRST]
        offered = [dict(name=c, label=fs.value_label(c)) for c in cols]
        col = body.get("col")
        if not col:
            return dict(job=j.name, columns=offered, total=int(len(df)))
        if col not in cols:
            raise HTTPException(400, f"{col!r}: not a value of {j.name}'s particles")
        v = np.asarray(df[col], np.float64)
        ok = np.flatnonzero(np.isfinite(v))
        out = dict(job=j.name, col=col, label=fs.value_label(col), total=int(len(v)), valid=int(len(ok)), columns=offered)
        if not len(ok):
            return _clean(dict(out, low=[], high=[]))
        n = max(1, min(int(body.get("n") or 12), 40))
        order = ok[np.argsort(v[ok], kind="stable")]
        low, high = order[:n], order[::-1][:min(n, max(0, len(order) - n))]     # the two ends never share a particle
        uids, movies = np.asarray(df["uid"]), np.asarray(df["movie_id"])
        lp = float(body.get("lowpass") or 0.0)

        def tiles(rows, reverse):
            if not len(rows):
                return [], {}
            try:
                g = particle_gallery(prj, df.ex if hasattr(df, "ex") else j, len(rows), 0, lp, uids=uids[rows],
                                     movies=np.unique(movies[rows]))
            except (ValueError, KeyError, OSError) as e:
                raise HTTPException(400, str(e))
            val = dict(zip(uids[rows].tolist(), v[rows].tolist()))
            t = g.get("tiles") or []
            for x in t:
                x["value"] = val.get(x["uid"])
            t.sort(key=lambda x: (x["value"] is None, x["value"] if x["value"] is not None else 0), reverse=reverse)
            return t, g
        lo, g = tiles(low, False)
        hi, g2 = tiles(high, True)
        g = g or g2
        q = np.percentile(v[ok], [1, 5, 50, 95, 99])
        return _clean(dict(out, low=lo, high=hi, box=g.get("box"), apix=g.get("apix"),
                           percentiles=dict(zip(("p1", "p5", "p50", "p95", "p99"), [float(x) for x in q]))))

    @r.post("/gallery")
    def gallery(body: dict = Body(...)):
        from .jobview import particle_gallery
        prj, j, df = table(body)
        keep = sel_of(df, body)
        rows = np.arange(len(df)) if keep is None else np.flatnonzero(keep)
        n = max(1, min(int(body.get("n") or 24), 60))
        if not len(rows):
            return dict(job=j.name, tiles=[], selected=0)
        pick = np.sort(np.random.default_rng(int(body.get("seed") or 0)).choice(rows, min(n, len(rows)), replace=False))
        uids = np.asarray(df["uid"])[pick]
        try:                                         # (only their micrographs are read)
            movies = np.unique(np.asarray(df["movie_id"])[pick])
        except (KeyError, ValueError):
            movies = None
        try:
            out = particle_gallery(prj, df.ex if hasattr(df, "ex") else j, len(pick), 0,
                                   float(body.get("lowpass") or 0.0), uids=uids, movies=movies)
        except (ValueError, KeyError, OSError) as e:
            raise HTTPException(400, str(e))
        return _clean(dict(out, selected=int(len(rows))))

    return r
