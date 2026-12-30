# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What the dashboard shows on the Import, Pick and Extract job pages - each job's own numbers, not the micrographs'
(those are MotionCtf's panel, micview.py): the imported movies (count, format, frames, sizes, when they were
recorded), the picks (per micrograph, scores kept / rejected, against defocus) and the particles (per micrograph,
box, a random handful as images). Read-only, computed in the dashboard's request threads.
"""
from __future__ import annotations

import base64
import io
import math
import os
import threading
from collections import Counter

import numpy as np

from .project import Project

_PLAIN = frozenset((float, int, bool, str, type(None)))      # JSON's own scalars: only a float can need cleaning
_isfinite = math.isfinite


def _clean(v):
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        # a long list of plain values (a page's 40,000 sampled scores, twelve such columns a payload) is not walked
        # value by value through this function: its floats are checked in one pass
        if len(v) > 64 and _PLAIN.issuperset(map(type, v)):
            return [None if x.__class__ is float and not _isfinite(x) else x for x in v]
        return [_clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def _finite(v, nd: int | None = None):
    """v as a float rounded to nd places, or None when it is missing or not a finite number (catalog columns hold None
    for values not measured: an untrusted CTF fit, a pick job without a threshold)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f if nd is None else round(f, nd)


def _header(path: str) -> dict:
    """Frames, size and pixel size of one movie from its header (TIFF: the page count and first page; a compressed
    movie: movieio.packed_header)."""
    from . import movieio, pathmap
    path = pathmap.native(path)  # (recorded on WSL or Windows: pathmap)
    p = path.lower()
    if p.endswith(movieio.COMPRESSED):
        return movieio.packed_header(path)
    try:
        if p.endswith((".mrc", ".mrcs")):
            import warnings
            import mrcfile
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with mrcfile.open(path, header_only=True, permissive=True) as m:
                    h = m.header
                    return dict(frames=int(h.nz), nx=int(h.nx), ny=int(h.ny), apix=round(float(m.voxel_size.x), 4) or None,
                                mode=int(h.mode))
        if p.endswith((".tif", ".tiff", ".eer")):
            import tifffile
            with tifffile.TiffFile(path) as t:
                pg = t.pages[0]
                return dict(frames=len(t.pages), ny=int(pg.shape[0]), nx=int(pg.shape[1]), dtype=str(pg.dtype),
                            compression=str(getattr(pg.compression, "name", pg.compression)))
    except Exception:                                 # noqa: BLE001 - shown as unknown
        pass
    return {}


def import_info(project: Project, job) -> dict:
    """An Import job: how many movies, where, in what format and size, the first movie's header, and when they were
    recorded (file times: a timeline and the rate) - the session at a glance."""
    j = project.job(job)
    mv = project.movies(j)
    paths = mv["path"].tolist()
    t, size, missing = [], 0, 0
    from . import pathmap
    for p in paths:
        try:
            st = os.stat(pathmap.native(p))
        except OSError:
            missing += 1
            continue
        t.append(st.st_mtime)
        size += st.st_size
    t = np.sort(np.asarray(t, np.float64))
    ext = Counter(os.path.splitext(p)[1].lower() for p in paths)
    sub = Counter(mv["subdir"].fillna("").tolist())
    head = _header(paths[0]) if paths else {}
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    out = dict(job=j.name, movies=len(paths), missing=missing, bytes=size, formats=dict(ext),
               folders=[dict(name=k or "(top folder)", n=v) for k, v in sub.most_common(30)],
               root=j.params.get("root") or (os.path.commonpath(paths) if paths else ""),
               first=os.path.basename(paths[0]) if paths else None, header=head,
               recorded_from=float(t[0]) if len(t) else None, recorded_to=float(t[-1]) if len(t) else None,
               hours=span / 3600, per_hour=(len(t) - 1) / span * 3600 if span > 0 else None,
               created=j.params.get("run_started") or (float(mv["added"].min()) if len(mv) else None),
               skipped=project.summary_of(j).get("skipped", []), particles_from=j.params.get("particles_from"))
    from .beamtilt import load as load_groups
    g = load_groups(project, j)                       # beam-tilt groups (beamtilt.py): the page's card and figure
    if g is not None:
        out["beam_tilt"] = dict(method=g["method"], requested=g.get("requested"), source=g.get("source") or None,
                                unmatched=g.get("unmatched"),
                                groups=[dict(name=str(nm), movies=int(c),
                                             **({"tilt_mrad": [o.get("rlnBeamTiltX"), o.get("rlnBeamTiltY")]}
                                                if o and ("rlnBeamTiltX" in o or "rlnBeamTiltY" in o) else {}))
                                        for nm, c, o in zip(g["names"], g["counts"], g.get("optics") or [{}] * len(g["names"]))],
                                shifts=int(sum(v is not None for v in g["shift_x"])))
    step = max(1, len(t) // 4000)                     # the timeline, thinned for the browser
    out["times"] = t[::step].round(1).tolist()
    out["times_step"] = step
    if len(t) > 2:                                    # gaps longer than 10x the median interval: grid changes, pauses
        d = np.diff(t)
        med = float(np.median(d))
        gaps = np.nonzero(d > max(10 * med, 300))[0]
        out["median_interval_s"] = med
        out["pauses"] = [dict(after=int(i + 1), minutes=round(float(d[i]) / 60, 1)) for i in gaps[:50]]
    return _clean(out)


def pick_stats(project: Project, job) -> dict:
    """A Pick job: per micrograph the candidates and picks (and its defocus), and the candidates' scores, kept and
    rejected (sampled), for the histograms."""
    from .micview import _mc_job
    j = project.job(job)
    tab = project.pick_table(j)
    mc = j.params.get("micrographs") or _mc_job(project, j)      # TemplateMatch: no micrographs parameter
    cols = ["movie_id", "defocus_u", "defocus_v", "ctf_fit_res"]
    import pandas as pd                                           # no micrographs up its inputs: picks without defocus
    mics = project.micrographs(mc)[cols] if mc is not None else pd.DataFrame({c: pd.Series(dtype=tab[c].dtype if c == "movie_id" else float) for c in cols})
    tab = tab.merge(mics, on="movie_id", how="left")
    rows = [dict(i=i + 1, stem=r.stem, candidates=int(r.n_candidates), picks=int(r.n_kept),
                 threshold=_finite(r.threshold, 4), ctf_fit_a=_finite(r.ctf_fit_res, 2),
                 defocus_a=None if _finite(r.defocus_u) is None or _finite(r.defocus_v) is None
                 else round(0.5 * (float(r.defocus_u) + float(r.defocus_v))))
            for i, r in enumerate(tab.sort_values("created").itertuples())]
    out = dict(job=j.name, rows=rows, diameter_a=j.params.get("diameter_a"),
               method="learned" if j.type == "DeepPick" or j.params.get("positives") else "reviewed"
               if j.type == "ReviewPicks" else "templates" if j.params.get("templates") or j.params.get("template_file")
               else "blob")
    if float(j.params.get("filament_width_a") or 0) > 0:      # filament segments (traced, learned or drawn)
        out["method"] = dict(FilamentPick="filaments by hand", FilamentNet="learned filaments").get(j.type,
                                                                                                  "traced filaments")
        out["filament_width_a"] = float(j.params["filament_width_a"])
    tm = j.type == "TemplateMatch"
    from . import pickthreshold as pt
    thr = j.type in pt.TYPES
    try:
        t = project.table(j, "picks")
        have = set(t.columns)
        want = ["score", "keep", "local_std"] + (["defocus_offset", "auto_th"] if tm else []) + (
            [c for c in ("local_mean", "inside", "noise_ok", "region", "edge") if c in have] if thr else [])
        if tm:                                        # the values its rules / colours can take (pt.page_columns)
            want += [c for c in pt.page_columns(project, j) if c in have and c not in want]
        z = t.read([c for c in want if c in have or c in ("score", "keep")])
        if tm and len(z["score"]):                    # (older tables: made from the stored columns)
            from .tm2d import PICK_COLUMNS
            z = pt.with_rule_columns(project, j, z, [dict(col=c) for c in PICK_COLUMNS])
    except Exception:                                 # noqa: BLE001 - nothing picked yet
        z = None
    if z is not None and len(z["score"]):
        g = np.random.default_rng(0)
        idx = g.permutation(len(z["score"]))[:40000]
        out.update(score=pt.page_values(z["score"][idx]), keep=z["keep"][idx].astype(int).tolist(),
                   local_std=np.round(z["local_std"][idx], 3).tolist() if "local_std" in z else None,
                   candidates=int(len(z["score"])), kept=int(z["keep"].sum()))
        if thr:                                       # the page's slider: kept at t = elig & score >= t & region >= limit
            zi = {k: v[idx] for k, v in z.items() if k != "movie"}
            out["elig"] = pt.eligible(j, zi).astype(int).tolist()
            if tm:                                    # without the job's rules (the page applies the edited ones)
                from .tm2d import COLUMN_NAMES
                out["elig_nr"] = pt.eligible(j, zi, rules=False).astype(int).tolist()
                out["values"] = {c: pt.page_values(zi[c]) for c in pt.page_columns(project, j) if c in zi}
                out["value_names"] = {c: COLUMN_NAMES.get(c, c) for c in out["values"]}
                # each candidate's automatic z threshold (its stored auto_th, as reflag keeps by it): the page's
                # counts. None: no automatic threshold - nothing kept "automatic"
                at = pt.auto_thresholds(z)[idx]
                out["auto_th"] = pt.page_values(at, wide=True)
            if "region" in z:
                out["region"] = pt.page_values(z["region"][idx])
    if thr:
        out["threshold_state"] = pt.state(project, j)
        if tm and z is not None and len(z["score"]) and "defocus_offset" in z:   # each pick's depth: its defocus offset (A)
            out["dz"] = np.round(z["defocus_offset"][idx], 1).tolist()
    if tm:
        out["method"] = "template matching"
    return _clean(out)


def _rate(created: np.ndarray, recent_s: float = 900.0) -> dict:
    """Micrographs per hour from their rows' creation times: over the whole run (first to last row) and over the last
    recent_s seconds before the newest row (the speed now, while it runs; a cluster's rows arrive in batches, so the
    window is long). Fewer than 10 rows or no time between them: nothing."""
    t = np.sort(created[np.isfinite(created)])
    out = {}
    if len(t) >= 10 and t[-1] > t[0]:
        out["mics_per_hour"] = round(3600 * (len(t) - 1) / (t[-1] - t[0]), 1)
        w = t[t >= t[-1] - recent_s]
        if len(w) >= 10 and w[-1] > w[0]:
            out["mics_per_hour_recent"] = round(3600 * (len(w) - 1) / (w[-1] - w[0]), 1)
    return out


def extract_stats(project: Project, job) -> dict:
    """An Extract job: particles per micrograph, the box and pixel size, scores and defocus of the particles."""
    j = project.job(job)
    with project._db() as c:
        got = c.execute("SELECT v.stem, k.n, k.box, k.apix, k.created FROM chunks k JOIN movies v ON v.id = k.movie_id "
                        "WHERE k.job_id=? ORDER BY k.created", (j.id,)).fetchall()
    rows = [dict(i=i + 1, stem=s, particles=int(n)) for i, (s, n, _, _, _) in enumerate(got)]
    box = got[0][2] if got else j.params.get("box")
    apix = got[0][3] if got else j.params.get("out_apix")
    out = dict(job=j.name, rows=rows, box=box, apix=apix, box_a=None if not box or not apix else round(box * apix, 1),
               particles=int(sum(r["particles"] for r in rows)), dtype=j.params.get("dtype"),
               particle_a=_finite(j.params.get("particle_a"), 1), recentred=bool(j.params.get("recenter")),
               recentred_on=project.job(j.params["recenter"]).name if j.params.get("recenter") else None,
               select=j.params.get("select") or None)
    try:
        from .pipeline import src_box_of
        out["raw_box"] = src_box_of(project, j)
    except (KeyError, ValueError, TypeError):
        out["raw_box"] = box
    out.update(_rate(np.array([float(r[4]) for r in got if r[4] is not None])))
    from .miclimits import left_out_report            # micrographs the panel's limits left out (also while it runs)
    lo = left_out_report(j)
    if lo:
        lo = left_out_report(j, total=len(rows) + lo["n"])
        out["left_out_by_limits"], out["left_out_limits"], out["left_out_note"] = lo["n"], lo["by"], lo["warning"]
    from .miclimits import flagged_report             # micrographs extracted although flagged (curate.FLAGS)
    fr = flagged_report(j, total=len(rows) + (lo["n"] if lo else 0))
    if fr:
        out["flagged_micrographs"], out["flagged_by"], out["flagged_note"] = fr["n"], fr["by"], fr["note"]
    from .pickthreshold import extract_note           # its picks' threshold changed after it had extracted some
    out["threshold_note"] = extract_note(project, j) or None
    try:                                              # the sample's rows, a shard in memory at a time (5M particles:
        t = project.table(j, "particles")             # all rows of 5 columns, 100 MB, for 40,000)
        cols = [k for k in ("score", "defocus_u", "defocus_v", "dx_a", "dy_a") if k in t.columns]
        n = int(t.segments()[1].sum()) if cols else 0
        z = t.take(cols, np.random.default_rng(0).permutation(n)[:40000]) if n else {}
    except Exception:                                 # noqa: BLE001 - nothing extracted yet
        z = {}
    if z:
        if "score" in z:
            out["score"] = np.round(z["score"], 4).tolist()
        if "defocus_u" in z:
            out["defocus_a"] = np.round(0.5 * (z["defocus_u"] + z["defocus_v"])).tolist()
        if "dx_a" in z:                               # re-centred: how far each particle moved from its pick
            out["shift_a"] = np.round(np.hypot(z["dx_a"], z["dy_a"]), 1).tolist()
    return _clean(out)


def particle_gallery(project: Project, job, n: int = 60, seed: int = 0, lowpass_a: float = 0.0, uids=None,
                     movies=None) -> dict:
    """A random handful of an Extract job's particles as small PNGs (each normalised; low-passed to lowpass_a when
    given), with the micrograph and score of each - to see what was boxed. uids: these particles (on the micrographs
    `movies`, when known: only those are read) instead of a random handful."""
    j = project.job(job)
    tab = project.table(j, "particles")
    with project._db() as c:                          # the rows that are chunks in the catalog, as particles()
        have = np.asarray([r[0] for r in c.execute("SELECT movie_id FROM chunks WHERE job_id=?", (j.id,))], np.int64)
    ids, counts = tab.segments()
    on = np.isin(ids, have)
    ids, counts = ids[on], counts[on]
    total = int(counts.sum())
    if not total:
        return dict(job=j.name, tiles=[])
    cols = ["uid", "slice", "score"] if "score" in tab.columns else ["uid", "slice"]
    if uids is not None:                              # (Select by values: a handful of the selected particles)
        mv = ids if movies is None else ids[np.isin(ids, np.asarray(movies, np.int64))]
        df = project.particles(j, cols, movies=mv.tolist()) if len(mv) else None
        pick = df[df["uid"].isin(np.asarray(uids, np.int64))].drop_duplicates("uid").head(n) if df is not None else None
        if pick is None or not len(pick):
            return dict(job=j.name, tiles=[])
    else:
        g = np.random.default_rng(seed)
        rows = np.sort(g.permutation(total)[:n])      # positions among all rows; only their micrographs are read
        ends = np.cumsum(counts)
        mic = np.searchsorted(ends, rows, side="right")
        used = np.unique(mic)
        df = project.particles(j, cols, movies=ids[used].tolist())
        if len(df) != int(counts[used].sum()):        # the table changed since: its rows are not these
            raise ValueError(f"{j.name} changed while it was read: load the page again")
        start = np.zeros(len(ids), np.int64)
        start[used] = np.cumsum(np.r_[0, counts[used][:-1]])
        pick = df.iloc[rows - (ends[mic] - counts[mic]) + start[mic]]
    tiles = []
    from PIL import Image
    from .particlestore import open_stack
    for stack, grp in pick.groupby("stack"):
        with open_stack(project.abs(stack)) as m:     # (MRC or compact: particlestore)
            for r in grp.itertuples():
                a = m.read(int(r.slice)) * np.float32(getattr(r, "sign", 1.0))
                if lowpass_a and r.apix:
                    from scipy import ndimage
                    a = ndimage.gaussian_filter(a, 0.1874 * lowpass_a / float(r.apix))
                lo, hi = np.percentile(a, [1, 99])
                im = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8))
                if im.width < 96:
                    im = im.resize((96, 96), Image.BICUBIC)
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                tiles.append(dict(src="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                                  stem=r.stem, uid=int(r.uid), score=None if not hasattr(r, "score") else float(r.score),
                                  defocus_a=round(0.5 * (float(r.defocus_u) + float(r.defocus_v)))))
    return _clean(dict(job=j.name, tiles=tiles, box=int(pick["box"].iloc[0]), apix=float(pick["apix"].iloc[0]),
                       total=total))


def pick_crops(project: Project, job, threshold: float | None = None, n: int = 16, seed: int = 0) -> dict:
    """The candidates of a Pick job nearest the threshold (the job's own when None: per micrograph), cut out of a few
    micrographs (2 x the diameter, low-passed to 20 A) - the hardest calls, to judge the threshold by eye."""
    from PIL import Image
    from scipy import ndimage
    from .micview import _mc_job
    j = project.job(job)
    mc = _mc_job(project, j) or j.params.get("micrographs")
    tab = project.pick_table(j)
    if mc is None or not len(tab):
        return dict(job=j.name, tiles=[])
    mics = project.micrographs(mc)
    if not len(tab):
        return dict(job=j.name, tiles=[])
    g = np.random.default_rng(seed)
    rows = tab.iloc[g.permutation(len(tab))[:6]]
    diam = float(j.params.get("diameter_a", 150))
    cand = []
    from . import pickthreshold as pt
    for r in rows.itertuples():
        p = project.picks(j, int(r.movie_id))
        if not len(p.get("score", ())):
            continue
        sc = np.asarray(p["score"], np.float64)
        if threshold is not None:                     # a z threshold tried: nearest it, kept at it
            v, th, kept = sc, float(threshold), sc >= float(threshold)
        else:                                         # the job's own: the one its mode keeps by (threshold_for: an snr
            at = pt.auto_thresholds(dict(p, score=sc))    # cut is not a z), kept as stored
            on, th = pt.threshold_for(j, j.params, float(at[0]) if len(at) else None)
            if on == "snr":                           # (the job's cut: in its summary - _fdr_cut is a re-flag's own)
                th = (project.summary_of(j) or {}).get("fdr_snr_cut")
                if "snr" not in p:
                    continue
            if th is None and pt.kind(j) == "blob":   # (a blob / learned picker without one stored: its own rule)
                th = pt.own_automatic(j, j.params, sc)
            v = np.asarray(p["snr"], np.float64) if on == "snr" else sc
            kept = np.asarray(p.get("keep", sc >= (th if th is not None else np.inf)), bool)
        if th is None or not np.isfinite(th):
            continue
        d = np.abs(v - th)
        for i in np.argsort(d)[:max(3, n // 3)]:
            cand.append((float(d[i]), r.stem, p["xy_a"][i], float(sc[i]), bool(kept[i])))
    cand.sort(key=lambda c: c[0])
    tiles, cache = [], {}
    for _, stem, xy, sc, keep in cand[:n]:
        if stem not in cache:
            from .maputil import read_micrograph
            m = mics[mics["stem"] == stem]
            try:                                      # a micrograph purged or not in this copy: its crops are left out
                m = m.iloc[0]
                img, apix = read_micrograph(project.abs(m["path"]), np.float32), float(m["apix"])
            except (IndexError, OSError, ValueError):
                cache[stem] = None
                continue
            f = max(1, int(round(diam / 40 / apix)))          # ~40 px across the particle
            h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
            small = img[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))
            cache[stem] = (ndimage.gaussian_filter(small, 0.1874 * 20 / (apix * f)), apix * f)
        if cache[stem] is None:
            continue
        small, px = cache[stem]
        r_ = int(1.0 * diam / px)
        cx, cy = int(xy[0] / px), int(xy[1] / px)
        a = small[max(cy - r_, 0):cy + r_, max(cx - r_, 0):cx + r_]
        if a.size == 0:
            continue
        lo, hi = np.percentile(a, [1, 99])
        im = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)).resize((96, 96))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        tiles.append(dict(src="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), stem=stem,
                          score=round(sc, 4), kept=bool(keep)))
    tiles.sort(key=lambda t: t["score"])
    return _clean(dict(job=j.name, tiles=tiles))


def _png(a: np.ndarray, px: int = 0, disc: bool = True, fast: bool = False) -> str:
    """A grey PNG data URL of an image (1-99.5 % stretch, inside the central disc when disc), resized to px across
    (0: as it is). fast: zlib level 1 (5 ms for 560 px, 10 % larger) instead of the smallest file (40 ms): the
    Extract form's pictures, made again as its fields change."""
    from PIL import Image
    a = np.asarray(a, np.float32)
    h, w = a.shape
    yy, xx = np.ogrid[:h, :w]
    inside = ((yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.45 * min(h, w)) ** 2) if disc else np.ones(a.shape, bool)
    lo, hi = np.percentile(a[inside], [1, 99.5])
    im = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8))
    if px and im.width != px:
        im = im.resize((px, px), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", **(dict(compress_level=1) if fast else dict(optimize=True)))
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _lowpass(a: np.ndarray, apix: float, res_a: float) -> np.ndarray:
    """A Gaussian low-pass of an image to about res_a (A) (sigma 0.1874 res / apix: amplitude 0.5 at 1 / res)."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.asarray(a, np.float32), 0.1874 * res_a / apix) if res_a > 0 else a


def fourier_crop(a: np.ndarray, box: int) -> np.ndarray:
    """An image (n, n) Fourier-cropped to box (as picking.extract: the same field of view, pixel size n / box
    larger; values keep their scale)."""
    n = a.shape[0]
    if box == n:
        return np.asarray(a, np.float32)
    F = np.fft.fftshift(np.fft.fft2(a))
    c, h = n // 2, box // 2
    return (np.fft.ifft2(np.fft.ifftshift(F[c - h:c - h + box, c - h:c - h + box])).real * (box / n) ** 2).astype(np.float32)


def _centre(a: np.ndarray, n: int) -> np.ndarray:
    """The central n x n of an image (padded with its mean when it is smaller)."""
    m = a.shape[0]
    if n <= m:
        o = (m - n) // 2
        return a[o:o + n, o:o + n]
    out = np.full((n, n), float(a.mean()), np.float32)
    o = (n - m) // 2
    out[o:o + m, o:o + m] = a
    return out


def psf_image(wavelength: float, defocus_a: float, cs_mm: float, amp: float, apix: float, n: int, res_a: float,
              offset_px: tuple = (0.0, 0.0), band: tuple | None = None, offsets: list | None = None) -> np.ndarray:
    """The image (n x n, pixel size apix) of a point through the CTF at this defocus (weak phase object: the
    inverse Fourier transform of CTF(k) = -(sqrt(1 - amp^2) sin chi + amp cos chi), chi = pi lambda df k^2 -
    pi/2 Cs lambda^3 k^4), band-limited to res_a (cosine edge from 0.85 / res_a to 1 / res_a; band: (k0, k1) 1/A
    instead, a ring of frequencies), the point offset_px (x, y) from the centre. Computed on a grid large enough
    that the spread signal (lambda df / res_a away) does not wrap around, then cropped to n. offsets: several points
    (x, y) instead, the sum of their images (one transform: the image is linear in the points)."""
    pts = [tuple(offset_px)] if offsets is None else [tuple(o) for o in offsets]
    kmax = 1.0 / res_a if band is None else band[1]
    reach = (wavelength * defocus_a * kmax + 0.5 * cs_mm * 1e7 * wavelength ** 3 * kmax ** 3) / apix
    need = n + 2 * int(math.ceil(reach + max(abs(ox) + abs(oy) for ox, oy in pts))) + 16
    N = _fft_size(need)
    f = np.fft.fftfreq(N, apix)
    kx, ky = f[None, :], f[:, None]
    k2 = kx ** 2 + ky ** 2
    k = np.sqrt(k2)
    chi = math.pi * wavelength * defocus_a * k2 - 0.5 * math.pi * cs_mm * 1e7 * wavelength ** 3 * k2 ** 2
    ctf = -(math.sqrt(1 - amp * amp) * np.sin(chi) + amp * np.cos(chi))
    if band is None:
        w = np.clip((k - 0.85 * kmax) / (0.15 * kmax), 0, 1)
        ctf = ctf * np.where(k > kmax, 0.0, 0.5 + 0.5 * np.cos(math.pi * w))
    else:
        ctf = ctf * ((k >= band[0]) & (k <= band[1]))
    ph = sum(np.exp(-2j * math.pi * kx * ox * apix) * np.exp(-2j * math.pi * ky * oy * apix) for ox, oy in pts)   # (a
    # point's phase is a row times a column: two N-long exponentials, not N x N)
    img = np.fft.fftshift(np.fft.ifft2(ctf * ph).real)
    o = (N - n) // 2
    return img[o:o + n, o:o + n].astype(np.float32)


def _fft_size(n: int) -> int:
    """The smallest even 2^a 3^b 5^c >= n."""
    m = max(2, int(n) + (int(n) % 2))
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 2


def _psf_png(img: np.ndarray, centre_px, px: int, fast: bool = False) -> str:
    """A point-spread image as grey, linear (mid grey 0; a non-linear stretch would add frequencies the pixels cannot
    hold), scaled by its rings (clipped only near the points - centre_px: one (x, y) or a list - where the peaks are)."""
    from PIL import Image
    h, w = img.shape
    yy, xx = np.ogrid[:h, :w]
    far = np.ones((h, w), bool)
    for cx, cy in ([centre_px] if np.isscalar(centre_px[0]) else centre_px):
        far &= (xx - cx) ** 2 + (yy - cy) ** 2 > 36
    s = float(np.percentile(np.abs(img[far]), 99.0)) if far.any() else 1.0
    v = np.clip(img / max(s, 1e-12), -1, 1)
    g = (128 + 127 * v).astype(np.uint8)
    im = Image.fromarray(g)
    if px and im.width != px:
        im = im.resize((px, px), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", **(dict(compress_level=1) if fast else dict(optimize=True)))
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


VIEW_PX = 560                     # the box view's canvases (web/extractbox.js BoxView): pictures at most this wide
PSF_PERIODS = 140                 # the point-spread image holds at most this many periods across the view


def _optics(project: Project, picks) -> dict:
    from .pipeline import optics_of
    o = optics_of(project, picks)
    return dict(kv=o.voltage_kv, cs_mm=o.cs_mm, amp_contrast=o.q0, wavelength_a=o.wavelength)


def _defocus(project: Project, picks, mics=None) -> dict:
    """Median and highest defocus (mean of u / v) of the micrographs with picks (all, without a pick table)."""
    mics = project.micrographs(picks.params["micrographs"]) if mics is None else mics
    try:
        have = set(project.pick_table(picks)["movie_id"].astype(int))
        sub = mics[mics["movie_id"].astype(int).isin(have)] if have else mics
    except Exception:                                 # noqa: BLE001 - not a pick job
        sub = mics
    d = (sub[["defocus_u", "defocus_v"]].to_numpy(float).mean(1) if {"defocus_u", "defocus_v"} <= set(sub.columns)
         else np.zeros(0))
    d = d[np.isfinite(d) & (d > 0)]
    return dict(median_a=float(np.median(d)) if len(d) else 20000.0, max_a=float(np.max(d)) if len(d) else 20000.0,
                n=int(len(d)))


def _psfs(optics: dict, defocus: dict, mic_apix: float, fov_a: float, particle_a: float, res_a: float) -> list:
    """Two points, at the particle's left and right edges, imaged at the median and highest defocus, band-limited to
    res_a and to what the pixels and the drawing resolve (2.5 micrograph pixels a period; PSF_PERIODS across the view:
    the canvas is shown 300 - 560 px wide, so no aliased rings) and so that the rings stay inside the view (spread
    lambda df / d at most 0.46 of the view less the particle's radius: rings cut by the picture's edge looked like a
    drawing error), at the micrograph pixel size, over the view (fov_a, centred on the particle)."""
    n = int(round(fov_a / mic_apix / 2)) * 2
    ox = 0.5 * particle_a / mic_apix
    room = 0.46 * fov_a - 0.5 * particle_a          # A from a point to the view's edge, less a margin
    out = []
    for name, df in (("median", defocus["median_a"]), ("highest", defocus["max_a"])):
        res = max(res_a, 2.5 * mic_apix, 2.0 * fov_a / PSF_PERIODS,
                  optics["wavelength_a"] * df / room if room > 0 else 0.0)
        key = (optics["wavelength_a"], df, optics["cs_mm"], optics["amp_contrast"], mic_apix, n, res, ox)
        src = _hit(_psf_cache, key)                  # (the box changes res_a; the picture only when it sets res)
        if src is None:
            img = psf_image(optics["wavelength_a"], df, optics["cs_mm"], optics["amp_contrast"], mic_apix, n, res,
                            offsets=[(ox, 0.0), (-ox, 0.0)])
            src = _kept(_psf_cache, key, _psf_png(img, [(n / 2 + ox, n / 2), (n / 2 - ox, n / 2)], min(n, VIEW_PX),
                                                  fast=True), 16)
        out.append(dict(defocus=name, defocus_a=round(df), res_a=round(res, 2), apix=mic_apix, size=n,
                        reach_a=round(optics["wavelength_a"] * df / res, 1), src=src))
    return out


_prev_cache: dict = {}        # (root, picks, recenter, select, fov px, sample, dark, the tables' stamps) -> the cut particles
_psf_cache: dict = {}         # a point image's arguments -> its picture (_psfs)
_ctx_cache: dict = {}         # (root, picks, micrograph job, the catalog's numbers) -> _context
_cache_lock = threading.Lock()   # the three above (the dashboard's request threads and the preview pool share them)
PREVIEW_MICS, PREVIEW_PER_MIC = 16, 4     # the Extract form's sample: 64 picks (it was 16 x 20; cold reads of 320
                                          # crops took 12.6 s through a cluster's network file system)
CUT_THREADS = 16              # micrographs read at once (measured with 12: row bands of 48 crops, 1.6 kB a row, 2.1 s
                              # one at a time, 0.4 s with 12; a crop through mmap: 10 s, 1.5 s - a page read per row)
_pool_made = None


def _pool():
    """The preview's one pool of CUT_THREADS threads (micrograph reads, point images) for the whole process: requests
    at once share it instead of each starting threads of its own."""
    global _pool_made
    with _cache_lock:
        if _pool_made is None:
            from concurrent.futures import ThreadPoolExecutor
            _pool_made = ThreadPoolExecutor(CUT_THREADS, thread_name_prefix="extract-preview")
        return _pool_made


def _kept(cache: dict, key, value, n: int = 8):
    """value kept under key, the oldest entry dropped past n."""
    with _cache_lock:
        cache.pop(key, None)
        cache[key] = value
        while len(cache) > n:
            cache.pop(next(iter(cache)))
    return value


def _hit(cache: dict, key):
    """The value kept under key (None: none), made the newest."""
    with _cache_lock:
        v = cache.pop(key, None)
        if v is not None:
            cache[key] = v
        return v


def _cut(mic, x: float, y: float, apix: float, h: int) -> np.ndarray:
    """A 2h x 2h crop of a micrograph centred on (x, y) A (nearest pixel), off the edge filled with its mean."""
    cx, cy = int(round(x / apix)), int(round(y / apix))
    y0, x0 = max(0, cy - h), max(0, cx - h)
    y1, x1 = max(y0, min(mic.shape[0], cy + h)), max(x0, min(mic.shape[1], cx + h))   # (wholly off: empty, not a
    part = np.asarray(mic[y0:y1, x0:x1], np.float32)                                    # slice from the far end)
    c = np.full((2 * h, 2 * h), float(part.mean()) if part.size else 0.0, np.float32)
    if part.size:
        c[y0 - (cy - h):y1 - (cy - h), x0 - (cx - h):x1 - (cx - h)] = part
    return c


def _cuts(path: str, groups: list, apix: float, h: int) -> list:
    """_cut of a micrograph file at several positions, reading only the rows each needs: groups = [(n, 2) A, ...]
    whose positions are cut from one read of the rows they span together (a pick and its aligned centre). Returns
    the crops as groups. The file is read with pread (the rows of a crop at once) where it is a plain MRC image;
    else through mrcfile's mmap."""
    lay = _mrc_layout(path) if hasattr(os, "pread") else None       # (not on Windows: mmap there)
    if lay is None:
        import mrcfile
        from .maputil import micrograph_image, read_micrograph
        try:
            with mrcfile.mmap(path, permissive=True) as f:
                mic = micrograph_image(f.data, path)     # (a single-section stack (1, ny, nx): one image)
                return [[_cut(mic, x, y, apix, h) for x, y in g] for g in groups]
        except (OSError, ValueError) as e:       # (compressed: no mmap - read whole, as every micrograph reader)
            if "not one image" in str(e):
                raise
        mic = read_micrograph(path)
        return [[_cut(mic, x, y, apix, h) for x, y in g] for g in groups]
    off, dt, ny, nx = lay
    out = []
    fd = os.open(path, os.O_RDONLY)
    try:
        for g in groups:
            cy = [int(round(y / apix)) for _, y in g]
            y0, y1 = max(0, min(cy) - h), min(ny, max(cy) + h)
            if y1 <= y0:
                band = np.zeros((0, nx), dt)
            else:
                n = (y1 - y0) * nx * dt.itemsize
                buf = os.pread(fd, n, off + y0 * nx * dt.itemsize)
                while len(buf) < n:                  # (a short read: the rest)
                    more = os.pread(fd, n - len(buf), off + y0 * nx * dt.itemsize + len(buf))
                    if not more:
                        raise OSError(f"{path}: the file ends inside its image")
                    buf += more
                band = np.frombuffer(buf, dt).reshape(y1 - y0, nx)
            rows = _Rows(band, y0, ny)               # (the band at its place in the micrograph)
            out.append([_cut(rows, x, y, apix, h) for x, y in g])
    finally:
        os.close(fd)
    return out


def _mrc_layout(path: str):
    """(data offset, dtype, ny, nx) of an MRC file holding one image (or a single-section stack), from its header
    alone; None for anything else (read through mrcfile then)."""
    import mrcfile
    from mrcfile.utils import data_dtype_from_header, data_shape_from_header
    from mrcfile.mrcfile import MrcFile
    try:
        with mrcfile.open(path, permissive=True, header_only=True) as f:
            if type(f) is not MrcFile:               # (gzip / bzip2: the file's bytes are not the pixels)
                return None
            h = f.header
            dt, shape = data_dtype_from_header(h), data_shape_from_header(h)
            off = 1024 + int(h.nsymbt)
    except (ValueError, OSError, AttributeError):
        return None
    if off < 1024:
        return None
    if len(shape) == 3 and shape[0] == 1:
        shape = shape[1:]
    if len(shape) != 2 or os.path.getsize(path) < off + shape[0] * shape[1] * dt.itemsize:
        return None
    return off, dt, int(shape[0]), int(shape[1])


class _Rows:
    """Rows y0 .. y0 + len(band) of a micrograph of ny rows, indexed as the whole micrograph (_cut reads only them)."""
    def __init__(self, band: np.ndarray, y0: int, ny: int):
        self.band, self.y0, self.shape = band, y0, (ny, band.shape[1])

    def __getitem__(self, k):
        ys, xs = k
        return self.band[ys.start - self.y0:ys.stop - self.y0, xs]


def _context(project: Project, picks) -> dict:
    """The micrographs of a pick job's MotionCtf job (by movie id) and the defocus of those with picks (_defocus),
    kept while the catalog's counts and defocus sums for both jobs stay the same (one row each: the form's box
    changes read no table)."""
    mj = int(picks.params["micrographs"])
    with project._db() as c:
        k = (c.execute("SELECT COUNT(*), TOTAL(defocus_u), TOTAL(defocus_v), MAX(created) FROM micrographs "
                       "WHERE job_id=?", (mj,)).fetchone()
             + c.execute("SELECT COUNT(*), TOTAL(n_kept), MAX(created) FROM picks WHERE job_id=?",
                         (picks.id,)).fetchone())
    key = (project.root, picks.id, mj, k)
    hit = _hit(_ctx_cache, key)
    if hit is not None:
        return hit
    mics = project.micrographs(mj)
    return _kept(_ctx_cache, key, dict(mics=mics.set_index("movie_id"), defocus=_defocus(project, picks, mics),
                                       key=key), 4)


def _sample(project: Project, picks, s, fov_px: int, n_mics: int, per_mic: int, seed: int) -> dict:
    """Picked particles cut from a few micrographs over fov_px micrograph pixels: their average and a dozen of them
    (one micrograph after the other), centred on the picks, and - re-centring (s.recenter) - the same particles
    centred where the alignment puts them (white protein, each normalised over its crop). Only the chosen
    micrographs' rows of the tables are read (2 x n_mics at a time until n_mics hold particles), and only the rows of
    each micrograph the crops need (_cuts, on the preview pool). Kept by (picks, settings, the stamps of the tables
    read) for the session: the pictures do not depend on the box."""
    from . import pipeline as pl
    from .particleindex import table_stamp
    ctx = _context(project, picks)
    stamps = (table_stamp(picks, "picks"), pl.aligned_stamps(project, s.recenter) if s.recenter else None,
              table_stamp(project.job(s.select), "particles") if s.select else None, ctx["key"])
    key = (project.root, picks.id, int(s.recenter or 0), int(s.select or 0), fov_px, n_mics, per_mic, seed,
           bool(s.dark), stamps)
    hit = _hit(_prev_cache, key)
    if hit is not None:
        return hit
    mics = ctx["mics"]
    rng = np.random.default_rng(seed)
    chosen = []                                  # (movie id, pick positions (n, 2), centres (n, 2) or None)
    if s.recenter:
        rj = project.job(s.recenter)
        cand = [int(m) for m in rng.permutation(project.table(rj, "particles").segments()[0]) if int(m) in mics.index]
    else:
        pt = project.pick_table(picks)
        cand = [int(m) for m in rng.permutation([int(m) for m, k in zip(pt["movie_id"], pt["n_kept"]) if k])
                if int(m) in mics.index]
        sel = np.sort(project.selected_uids(s.select)) if s.select else None
    for a in range(0, len(cand), 2 * n_mics):    # (a selection of a few micrographs: on until n_mics hold some)
        order = cand[a:a + 2 * n_mics]
        if s.recenter:
            rc = pl.recentred_positions(project, picks, s.recenter, s.select, movies=order)
            chosen += [(m, rc[m][2], rc[m][1]) for m in order if m in rc and len(rc[m][0])]
        else:
            z = project.table(picks, "picks").read(["x_a", "y_a", "keep"], movies=order)
            if not {"x_a", "y_a"} <= set(z):
                continue
            mv = np.asarray(z["movie"])
            for m in order:
                i = np.flatnonzero(mv == m)
                if not len(i):
                    continue
                xy = np.stack([z["x_a"][i], z["y_a"][i]], 1).astype(np.float64)
                keep = np.asarray(z["keep"][i], bool) if "keep" in z else np.ones(len(i), bool)
                if sel is not None:
                    from .project import particle_uids
                    u = particle_uids(project.movie(m)["fingerprint"], xy)
                    pos = np.clip(np.searchsorted(sel, u), 0, max(len(sel) - 1, 0))
                    keep &= (sel[pos] == u) if len(sel) else False
                if keep.any():
                    chosen.append((m, xy[keep], None))
        if len(chosen) >= n_mics:
            break
    chosen = chosen[:n_mics]
    h = fov_px // 2
    sign = -1.0 if s.dark else 1.0
    work = []
    for m, pick, cen in chosen:
        k = rng.permutation(len(pick))[:per_mic]
        groups = [np.asarray([pick[i]] + ([cen[i]] if cen is not None else []), np.float64) for i in k]
        row = mics.loc[m]
        work.append((project.abs(row["path"]), float(row["apix"]), str(row["stem"]), groups))

    cut = [f.result() for f in [_pool().submit(_cuts, w[0], w[3], w[1], h) for w in work]]
    norm = lambda c: sign * (c - c.mean()) / max(float(c.std()), 1e-6)
    acc_p = np.zeros((fov_px, fov_px), np.float64)
    acc_c = np.zeros((fov_px, fov_px), np.float64) if s.recenter else None
    shown, n = [], 0
    for (path, _a, stem, _g), crops in zip(work, cut):
        mine = []
        for g in crops:
            cp = norm(g[0])
            acc_p += cp
            if acc_c is not None:
                cc = norm(g[1])
                acc_c += cc
                mine.append(cc)
            else:
                mine.append(cp)
            n += 1
        shown.append([(c, stem) for c in mine])
    tiles = []                                   # a dozen: one micrograph after the other
    for k in range(per_mic):
        tiles += [t[k] for t in shown if k < len(t)]
    tiles = tiles[:12]
    out = dict(n=n, avg_picks=(acc_p / max(n, 1)).astype(np.float32),
               avg_rc=None if acc_c is None else (acc_c / max(n, 1)).astype(np.float32), tiles=tiles, png={})
    return _kept(_prev_cache, key, out)


def _saved(a: np.ndarray, raw: int, box: int) -> np.ndarray:
    """What the stack holds of a crop: its central raw box, Fourier-cropped to box (picking.extract)."""
    return fourier_crop(_centre(a, raw), box)


def _default_fov(particle_a: float, auto_a: float, box_a: float) -> float:
    """The view (A) of the Extract form: room for the candidate boxes (up to 2.6 x the particle) and the box
    (web/extractbox.js wantFov)."""
    fov = max(1.04 * max(2.6 * particle_a, 1.15 * auto_a), 1.25 * box_a) or 400.0
    return 10.0 * math.ceil(fov / 10.0)


def extract_preview(project: Project, picks, s, n_mics: int = PREVIEW_MICS, per_mic: int = PREVIEW_PER_MIC,
                    seed: int = 0, fov_a: float = 0.0, part: str = "all") -> dict:
    """The Extract form's box preview, all in pixels with A as information: the boxes these settings give
    (pipeline.box_numbers: raw box in micrograph px, saved box after Fourier cropping, pixel size; box_error when
    there is none) and what they depend on (box_inputs: web/extractbox.js redraws as fields change), the automatic
    raw box, FFT-friendly raw boxes near it; picked particles cut from n_mics micrographs over a field of view fov_a
    (0: room for every candidate box): a dozen as images (crops) and the average of all (n_mics x per_mic) - centred
    on the picks, or with re-centring on the aligned centres (and the average at the picks beside it); the average
    and a strip of particles as the stack will hold them (raw box, Fourier-cropped to the saved box); the optics,
    the micrographs' median and highest defocus and the image of a point at the particle's edge at both
    (psf_image); the re-centring source (pipeline.recenter_source). part "box": without the crops and the averages
    (what does not change with the box: web/extractbox.js keeps them while only box fields change). The cut
    particles and their pictures are kept for the session (_sample), the point images by their arguments."""
    with project.batch():                        # (one catalog connection: 64 lookups took 0.6 s on a cluster's disk)
        return _extract_preview(project, picks, s, n_mics, per_mic, seed, fov_a, part)


def _extract_preview(project: Project, picks, s, n_mics: int, per_mic: int, seed: int, fov_a: float,
                     part: str) -> dict:
    from dataclasses import replace
    from . import pipeline as pl
    picks = project.job(picks)
    s = replace(s, dark=pl.resolve_dark(s.dark, pl.picks_dark(project, picks)))     # "pick": the Pick job's
    inp = pl.box_inputs(project, picks)
    mic_apix = inp["mic_apix"]
    try:
        b, err = pl.box_numbers(s, **inp), ""
    except ValueError as e:
        b, err = {}, str(e)
    particle_a = s.particle_a or 1.3 * inp["pick_diameter"]
    auto_a = (pk_box_for(particle_a, max(s.box_res_a, 2 * mic_apix), inp["wavelength"], inp["box_defocus_a"])
              if particle_a > 0 else 0.0)
    auto_raw = next((x for x in pl.EVEN_BOXES if x >= math.ceil(auto_a / mic_apix)), 0) if auto_a else 0
    if not fov_a > 0:
        fov_a = _default_fov(particle_a, auto_a, b.get("box_a_used", 0.0))
    fov_px = int(min(max(round(fov_a / mic_apix / 2) * 2, 32), 1600))
    fov_a = fov_px * mic_apix
    optics = _optics(project, picks)
    try:
        defocus = _context(project, picks)["defocus"]
    except FileNotFoundError:                    # (a picks table not on disk: the nominal defocus; _preview_rest says why)
        defocus = dict(median_a=20000.0, max_a=20000.0, n=0)
    src = None
    if s.recenter and pl._recenter_later(project, picks, s.recenter):     # queued / running: shown at the picks
        rj = project.job(s.recenter)
        src = dict(id=rj.id, name=rj.name, type=rj.type, label=rj.label, status=rj.status, pending=True)
    elif s.recenter:
        src = pl.recenter_source(project, picks, s.recenter)
        if src is None:
            err = err or f"{project.job(s.recenter).name} holds no aligned shifts of these picks"
    usable = src is not None and not src.get("pending")
    psf = None
    if particle_a > 0:                           # (the point images on the pool while the micrographs are read)
        psf = _pool().submit(_psfs, optics, defocus, mic_apix, fov_a, particle_a, 2 * b["out_apix"] if b else 2 * mic_apix)
    try:
        return _preview_rest(project, picks, s, b, err, inp, mic_apix, auto_a, auto_raw, fov_a, fov_px, optics,
                             defocus, particle_a, src, usable, n_mics, per_mic, seed, part, psf)
    finally:
        if psf is not None and not psf.cancel():
            psf.exception()                      # (a request that failed waits for its point images: no work after it)


def _preview_rest(project, picks, s, b, err, inp, mic_apix, auto_a, auto_raw, fov_a, fov_px, optics, defocus,
                  particle_a, src, usable, n_mics, per_mic, seed, part, psf) -> dict:
    from . import pipeline as pl
    # the picks' tables or micrographs not on disk (purged, a project copied without its data folder): the boxes all
    # the same - they come from the catalog - with the reason there are no particle pictures (images_error; the
    # form says it beside the boxes), not a 404 for the whole preview
    try:
        smp = _sample(project, picks, s if usable or not s.recenter else _no_rc(s), fov_px, n_mics, per_mic, seed)
        missing = ""
    except FileNotFoundError as e:
        smp = dict(tiles=[], n=0, avg_rc=None, avg_picks=None)
        missing = f"not on disk: {os.path.basename(str(e.filename or '')) or e} (purged, moved or not copied)"
    with _cache_lock:
        png = smp.setdefault("png", {})          # (pictures that do not change with the box: made once)
    if part != "box" and "crops" not in png:
        crops = [dict(src=_png(_lowpass(c, mic_apix, 6.0), 192, disc=False, fast=True), micrograph=stem)
                 for c, stem in smp["tiles"]]
        with _cache_lock:
            png.setdefault("crops", crops)
    out = dict(b, box_error=err, inputs=inp, mic_apix=mic_apix, auto_a=auto_a, auto_raw=auto_raw,
               defocus_a=defocus["median_a"], defocus=defocus, optics=optics, particle_a=particle_a or None,
               fov_a=round(fov_a, 2), fov_px=fov_px, recenter=src, part=part,
               nice=[x for x in pl.EVEN_BOXES if b.get("src_box") and 0.75 * b["src_box"] <= x <= 1.33 * b["src_box"]][:12],
               **({"images_error": missing} if missing else {}))
    if part != "box":
        out["crops"] = png["crops"]
    if smp["n"]:
        main = smp["avg_rc"] if smp["avg_rc"] is not None else smp["avg_picks"]
        disp = min(fov_px, VIEW_PX)
        if part != "box":
            if "averages" not in png:            # (both pictures kept at once: never one without the other)
                av = dict(average=dict(src=_png(_lowpass(main, mic_apix, 4.0), disp, fast=True), n=smp["n"],
                                       apix=mic_apix, size=fov_px,
                                       centred="recentred" if smp["avg_rc"] is not None else "picks"))
                if smp["avg_rc"] is not None:
                    av["average_picks"] = dict(src=_png(_lowpass(smp["avg_picks"], mic_apix, 4.0), disp, fast=True),
                                               n=smp["n"], apix=mic_apix, size=fov_px, centred="picks")
                with _cache_lock:
                    png.setdefault("averages", av)
            out.update(png["averages"])
        if b:
            raw, box, oa = b["src_box"], b["box"], b["out_apix"]
            out["saved"] = dict(src=_png(_saved(main, raw, box), 0, fast=True), box=box, apix=oa, raw_box=raw)
            out["strip"] = [_png(_lowpass(_saved(c, raw, box), oa, 10.0), 0, fast=True) for c, _ in smp["tiles"][:8]]
    if psf is not None:
        out["psf"] = psf.result()
    return _clean(out)


def _no_rc(s):
    from dataclasses import replace
    return replace(s, recenter=0)


def pk_box_for(particle_a: float, res_a: float, wavelength: float, defocus_a: float | None = None) -> float:
    from . import picking as pk
    from .pipeline import BOX_DEFOCUS_A
    return pk.box_for(particle_a, BOX_DEFOCUS_A if defocus_a is None else defocus_a, res_a, wavelength)


def shift_holders(project: Project, job) -> list[dict]:
    """The finished 2D / 3D alignments holding per-particle shifts of an Extract job's particles (aligned on this
    extraction): name, type, particles."""
    from .pipeline import ALIGN_TYPES
    j = project.job(job)
    out = []
    for r in project.jobs().itertuples():
        if r.status != "finished" or r.type not in ALIGN_TYPES:
            continue
        try:
            a = project.job(int(r.id))
            if project.aligned_particles(a).id != j.id:
                continue
        except (ValueError, KeyError):
            continue
        out.append(dict(id=a.id, name=a.name, type=a.type, particles=(project.summary_of(a) or {}).get("particles")))
    return sorted(out, key=lambda d: -d["id"])


def box_view(project: Project, job, fov_a: float = 0.0, n: int = 300) -> dict:
    """The finished Extract page's box card (web/extractbox.js BoxView, as on the Extract form): the boxes in pixels
    (raw in micrograph px, saved after Fourier cropping, pixel size; A for information), the average of n of its
    particles and a strip of them as stored (its own centres: re-centred ones when it was re-centred), the optics,
    the micrographs' median and highest defocus and the image of a point at the particle's edge at both; whether
    the particles were re-centred and which 2D / 3D jobs hold aligned shifts of them."""
    from . import pipeline as pl
    j = project.job(job)
    if j.type != "Extract":
        raise ValueError(f"{j.name} is not an Extract job")
    p = j.params
    picks = project.job(p["picks"]) if p.get("picks") else None
    box, oa = int(p["box"]), float(p["out_apix"])
    try:
        raw = pl.src_box_of(project, j)
        mic_apix = raw and oa * box / raw
    except (KeyError, ValueError, TypeError):
        raw, mic_apix = box, oa
    particle_a = float(p.get("particle_a") or 0) or (1.3 * float(picks.params.get("diameter_a") or 0) if picks else 0)
    optics = _optics(project, picks or j)
    defocus = _defocus(project, picks) if picks else dict(median_a=20000.0, max_a=20000.0, n=0)
    nyq = 2 * oa
    far = optics["wavelength_a"] * defocus["max_a"] / nyq
    box_a = raw * mic_apix
    if not fov_a > 0:
        fov_a = 10.0 * math.ceil(max(1.12 * box_a, min(particle_a + 2 * far, 3 * box_a) * 1.06) / 10.0)
    df = project.particles(j, ["uid", "slice"])
    pic, strip = None, []
    if len(df):
        g = np.random.default_rng(0)
        take = df.iloc[np.sort(g.permutation(len(df))[:n])]
        acc, k = np.zeros((box, box), np.float64), 0
        from .particlestore import open_stack
        for stack, grp in take.groupby("stack"):
            with open_stack(project.abs(stack)) as m:
                for r in grp.itertuples():
                    a = m.read(int(r.slice)) * np.float32(getattr(r, "sign", 1.0))
                    acc += a
                    k += 1
                    if len(strip) < 8:
                        strip.append(_png(_lowpass(a, oa, 10.0), 0))
        pic = dict(src=_png(_lowpass(acc / max(k, 1), oa, 4.0), 0), n=k, apix=oa, size=box,
                   centred="recentred" if p.get("recenter") else "picks")
    summ = project.summary_of(j) or {}
    rec = None
    if p.get("recenter"):
        rec = dict(name=project.job(p["recenter"]).name, shift_median_a=summ.get("recenter_shift_median_a"),
                   shift_p95_a=summ.get("recenter_shift_p95_a"))
    out = dict(job=j.name, picks=picks.name if picks else None, mic_apix=mic_apix, src_box=raw, box=box, out_apix=oa,
               box_a_used=round(box_a, 1), particle_a=particle_a or None, optics=optics, defocus=defocus,
               fov_a=round(fov_a, 1), average=pic, saved=pic and dict(pic, box=box, raw_box=raw), strip=strip,
               recentred=rec, holders=shift_holders(project, j))
    if particle_a > 0 and picks is not None:
        out["psf"] = _psfs(optics, defocus, mic_apix, fov_a, particle_a, nyq)
    return _clean(out)
