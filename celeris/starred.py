# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Starred job ("Starred micrographs"): the project's stars (stars.py) as a micrograph set with a number of its own.

    j = starred_job(project, None, StarredSettings(tags=("picking",)))    MotionCtf: the newest one holding most stars
    run_starred(project, j)                                               snapshot: starred.json, RELION files

The snapshot (data/jNNN_starred.json) holds every starred micrograph (only those with one of `tags` when given) with
the MotionCtf job whose micrograph image it is - the chosen one (`micrographs`) when it has the movie, else the newest
finished or running MotionCtf job that has it - its tags, note, when and where it was starred; tilt series stars too
(listed, not part of the micrograph set). Its micrograph set is the starred micrographs of the job's MotionCtf job
(params micrographs): a Pick, ManualPick, DeepPick, TemplateMatch or FilamentNet job given it as micrographs picks only
those (stored as a Curate job is: micrographs = the MotionCtf job, curate = this job; curate.accepted asks accepted()
here), and an Extract of such picks extracts only those. RELION: data/jNNN_starred_micrographs_ctf.star (and
corrected_micrographs.star) of that set.

A LIGHT_JOB on the CPU, a second or less. Stars added since are taken by refresh() (the page's Update): in place while
no job that uses this one has started, else in a new Starred job. The page (web/stars.js CelerisStarred) is a gallery
of the starred micrographs: low-pass, contrast, the picks of a chosen picking job, scale bar; Save image renders one
micrograph from its full-size file (render_png), Save all a zip of them (zip_all).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
import zipfile
from dataclasses import asdict, dataclass

import numpy as np

from . import pathmap
from . import stars as st
from .jobspec import params_of, settings_of
from .project import Job, Project, logged


@dataclass
class StarredSettings:
    tags: tuple = ()                    # only micrographs starred with one of these tags (publication, picking,
                                        # example, your own; untagged: those without a tag); empty: every starred
                                        # micrograph


PICK_TYPES = ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "TemplateMatch", "FilamentPick", "FilamentNet", "ImportPicks")


def _motion_jobs(project: Project, movie_ids: list) -> dict:
    """{movie_id: [MotionCtf job ids that have its micrograph, newest first]} (finished or running jobs)."""
    if not movie_ids:
        return {}
    out: dict = {}
    with project._db() as c:
        for k in range(0, len(movie_ids), 900):
            part = movie_ids[k:k + 900]
            got = c.execute("SELECT m.movie_id, m.job_id FROM micrographs m JOIN jobs j ON j.id = m.job_id WHERE "
                            "j.type = 'MotionCtf' AND j.status IN ('finished', 'running') AND m.movie_id IN "
                            f"({','.join('?' * len(part))})", [int(x) for x in part]).fetchall()
            for m, j in got:
                out.setdefault(int(m), []).append(int(j))
    return {m: sorted(v, reverse=True) for m, v in out.items()}


def choose_motion(project: Project, rows: list, chosen: int = 0) -> int:
    """The MotionCtf job of a set of stars: `chosen`, else the one holding most of them (the newest on a tie); 0: none."""
    if chosen:
        return int(chosen)
    have = _motion_jobs(project, [r["movie_id"] for r in rows if r.get("movie_id") is not None])
    n: dict = {}
    for v in have.values():
        for j in v:
            n[j] = n.get(j, 0) + 1
    return max(n, key=lambda j: (n[j], j)) if n else 0


def starred_job(project: Project, micrographs, s: StarredSettings, label: str = "") -> Job:
    """A Starred job (queued; the run takes the snapshot). micrographs: the MotionCtf job whose micrographs the set
    is (None: the one holding most of the stars now)."""
    s = StarredSettings(tags=tuple(st.clean_tags(s.tags)))
    if micrographs not in (None, "", 0):
        mc = project.job(micrographs)
        if mc.type != "MotionCtf":
            raise ValueError(f"{mc.name} is not a MotionCtf job")
        mid = mc.id
    else:
        mid = choose_motion(project, st.table(project, s.tags))
    ins = [project.job(mid)] if mid else []
    return project.new_job("Starred", dict(params_of(s), micrographs=mid, chosen=bool(micrographs not in (None, "", 0))),
                           ins, label or ("_".join(s.tags)[:30] if s.tags else ""))


def snapshot(project: Project, job, log=print) -> dict:
    """The stars now -> data/jNNN_starred.json (+ RELION files); returns the summary. Does not change the status."""
    job = project.job(job)
    s = settings_of(job, StarredSettings)
    rows = st.table(project, s.tags, kind=None)
    mics = [r for r in rows if r["kind"] == "micrograph"]
    tilts = [r for r in rows if r["kind"] == "tilt_series"]
    mid = int(job.params.get("micrographs") or 0)
    if not mid and mics:
        mid = choose_motion(project, mics)
        if mid:
            project.update_params(job, micrographs=mid)
    if mid and mid not in (job.inputs or []):         # (the set's MotionCtf job in its lineage: an Update of a snapshot
        project.add_inputs(job, mid)                  # made before any star had no input - micrographs() found none)
    have = _motion_jobs(project, [r["movie_id"] for r in mics])
    names = {}
    out = []
    for r in mics:
        js = have.get(int(r["movie_id"]), [])
        mc = mid if mid in js else (js[0] if js else 0)
        if mc and mc not in names:
            names[mc] = project.job(mc).name
        out.append(dict(stem=r["name"], movie_id=int(r["movie_id"]), mc=mc, mc_name=names.get(mc, ""),
                        in_set=bool(mid and mc == mid), tags=r["tags"], note=r["note"], starred=r["created"],
                        where=r["job"]))
    tlist = [dict(name=r["name"], tags=r["tags"], note=r["note"], starred=r["created"], where=r["job"]) for r in tilts]
    rev = st.read(project)[0]
    data = dict(version=1, made=time.time(), rev=rev, tags=list(s.tags), micrographs=mid,
                micrographs_name=names.get(mid) or (project.job(mid).name if mid else ""), rows=out, tilt_series=tlist)
    p = job.out("starred.json")
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    pathmap.replace(tmp, p)
    n_set = sum(r["in_set"] for r in out)
    files = {}
    if n_set:
        try:
            files["relion"] = project.rel(relion(project, job, data))
        except Exception as e:                          # noqa: BLE001 - the set stands without the RELION file
            log(f"[starred] RELION files not written: {e}")
    others = sorted({r["mc_name"] for r in out if r["mc"] and not r["in_set"]})
    warnings = []
    if len(out) - n_set:
        warnings.append(f"{len(out) - n_set} starred micrograph(s) not in {data['micrographs_name'] or 'a MotionCtf job'}"
                        + (f" (images from {', '.join(others)})" if others else " (no micrograph image yet)")
                        + ": shown, not part of the set")
    if s.tags:                                      # a tag no star carries (a typo): said - it gave 0 and no word
        used = st.tag_counts(st.table(project, None, kind=None))
        unknown = [t for t in s.tags if t not in used]
        if unknown:
            warnings.append(f"no star carries the tag{'s' if len(unknown) > 1 else ''} {', '.join(unknown)} (tags in "
                            f"use: {', '.join(sorted(used)) or 'none'})")
    summ = dict(micrographs=len(out), in_set=n_set, tilt_series=len(tlist), tags=st.tag_counts(rows) if rows else {},
                micrographs_job=data["micrographs_name"], stars_rev=rev, files=files)
    if s.tags:
        summ["only_tags"] = ", ".join(s.tags)
    if warnings:
        summ["warnings"] = warnings
    log(f"[starred] {len(out)} starred micrograph(s), {n_set} in {data['micrographs_name'] or '-'}"
        + (f", {len(tlist)} tilt series" if tlist else "") + (f" (tags: {', '.join(s.tags)})" if s.tags else ""))
    return summ


@logged
def run_starred(project: Project, job, log=print) -> dict:
    job = project.job(job)
    summ = snapshot(project, job, log)
    project.set_status(job, "finished", summ)
    return summ


def data_of(job: Job) -> dict:
    p = job.find("starred.json")
    if p is None:
        raise ValueError(f"{job.name} has not taken its snapshot yet")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


_acc: dict = {}


def accepted(project: Project, job, movie_id: int) -> bool:
    """Is the micrograph of this movie in the Starred job's set (curate.accepted for a Starred job)? A Job given is used
    as it is (no catalog read per micrograph)."""
    if not isinstance(job, Job):
        job = project.job(job)
    if job.status != "finished":
        raise ValueError(f"{job.name} has not run yet")
    p = job.find("starred.json")
    key = (os.path.realpath(project.root), job.id)
    stamp = os.stat(p).st_mtime_ns if p else 0
    hit = _acc.get(key)
    if hit is None or hit[0] != stamp:
        d = data_of(job)
        hit = (stamp, {int(r["movie_id"]) for r in d["rows"] if r.get("in_set")})
        if len(_acc) > 16:
            _acc.clear()
        _acc[key] = hit
    return int(movie_id) in hit[1]


def relion(project: Project, job, data: dict | None = None) -> str:
    """micrographs_ctf.star (and corrected_micrographs.star) of the set, in this job's data folder."""
    from .export import _relion_micrographs
    job = project.job(job)
    data = data or data_of(job)
    ids = [r["movie_id"] for r in data["rows"] if r.get("in_set")]
    if not ids:
        raise ValueError(f"{job.name}: no starred micrograph in a MotionCtf job")
    return _relion_micrographs(project, project.job(data["micrographs"]), movies=ids, into=job, prefix="starred_")


def _used_by(project: Project, job: Job) -> list[str]:
    """Jobs that started on this set (a stopped picker too: it keeps what it picked of it when resumed)."""
    from .scheduler import resumes_from
    used = [project.job(d) for d in project.dependents(job)]
    return [d.name for d in used if d.status not in ("queued", "waiting", "cancelled", "deleted") or resumes_from(d)]


def refresh(project: Project, job) -> Job:
    """Take the stars again: in place while no job that uses this one has started (it stays this job), else a new
    Starred job with the same settings. Returns the job that holds the new snapshot."""
    job = project.job(job)
    started = _used_by(project, job)
    if job.status == "finished" and not started:
        summ = snapshot(project, job)
        project.set_status(job, "finished", summ)
        return job
    s = settings_of(job, StarredSettings)
    new = starred_job(project, job.params.get("micrographs") if job.params.get("chosen") else None, s, job.label)
    run_starred(project, new)
    return project.job(new.id)


# ------------------------------------------------------------------------------------- the page's data and images
def gallery(project: Project, job) -> dict:
    """The page: the snapshot's rows, the picking jobs whose picks can be drawn (on the set's MotionCtf job), the
    stars changed since (new ones, ones taken off)."""
    job = project.job(job)
    d = data_of(job)
    s = settings_of(job, StarredSettings)
    now = st.table(project, s.tags)
    snap = {r["stem"] for r in d["rows"]}
    cur = {r["name"] for r in now}
    # what else Update would change: tilt series starred / unstarred, tags or notes edited since the snapshot
    ts_now = {r["name"]: r for r in st.table(project, s.tags, kind="tilt_series")}
    ts_snap = {r["name"]: r for r in d.get("tilt_series", [])}
    mic_snap = {r["stem"]: r for r in d["rows"]}

    def differs(a, b):
        return sorted(a.get("tags") or []) != sorted(b.get("tags") or []) or (a.get("note") or "") != (b.get("note") or "")
    edited = sorted([r["name"] for r in now if r["name"] in mic_snap and differs(r, mic_snap[r["name"]])]
                    + [n for n, r in ts_now.items() if n in ts_snap and differs(r, ts_snap[n])])
    mcs = {r["mc"] for r in d["rows"] if r["mc"]}
    picks = []
    if mcs:
        jobs = project.jobs()
        for r in jobs[jobs["type"].isin(PICK_TYPES) & jobs["status"].isin(["finished", "running", "waiting"])].itertuples():
            try:
                mc = int(json.loads(r.params).get("micrographs") or 0)
            except (ValueError, TypeError):
                continue
            if mc in mcs:
                picks.append(dict(name=r.name, type=r.type, status=r.status, micrographs=mc))
        picks.sort(key=lambda x: -int(x["name"][:3]))
    rows = [dict(r) for r in d["rows"]]
    for mc in mcs:                                     # pixel size and size of each micrograph (the scale bar, picks)
        try:
            mi = project.micrographs(mc, [r["movie_id"] for r in rows if r["mc"] == mc]).set_index("movie_id")
        except KeyError:
            continue
        for r in rows:
            if r["mc"] == mc and r["movie_id"] in mi.index:
                m = mi.loc[r["movie_id"]]
                du, dv = m["defocus_u"], m["defocus_v"]
                r.update(apix=float(m["apix"]), ny=int(m["ny"]), nx=int(m["nx"]),
                         defocus_a=None if du is None or not np.isfinite(du) else round(0.5 * (du + dv)),
                         ctf_fit_a=None if m["ctf_fit_res"] is None or not np.isfinite(m["ctf_fit_res"])
                         else round(float(m["ctf_fit_res"]), 2))
    return dict(job=job.name, status=job.status, rows=rows, tilt_series=d.get("tilt_series", []),
                micrographs=d.get("micrographs_name", ""), tags=d.get("tags", []), made=d.get("made"),
                picks=picks, new=sorted(cur - snap), gone=sorted(snap - cur), rev=st.read(project)[0],
                new_tilt_series=sorted(set(ts_now) - set(ts_snap)), gone_tilt_series=sorted(set(ts_snap) - set(ts_now)),
                edited=edited,
                updatable=not _used_by(project, job))


def nice_bar_a(width_a: float) -> float:
    """A scale bar length (A) about a fifth of the image width: 1, 2 or 5 x a power of ten nm (web/stars.js niceBar)."""
    if not width_a > 0:
        return 0.0
    t = width_a / 5
    e = 10 ** math.floor(math.log10(t))
    for m in (5, 2, 1):
        if m * e <= t:
            return float(m * e)
    return float(e)


def bar_label(a: float) -> str:
    return f"{a / 10:g} nm" if a >= 10 else f"{a:g} Å"


def _font(px: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=max(10, int(px)))
    except TypeError:                                  # Pillow < 10.1
        return ImageFont.load_default()


def render_png(project: Project, mc, stem: str, size: int = 0, lowpass_a: float = 20.0, contrast: float = 1.0,
               picks=None, bar_a: float = 0.0, bar: str = "light", color: str = "#FFE600", width: float = 2.0,
               invert: bool = False, levels: str = "auto", flat: bool = True, black: float = 0.0, white: float = 1.0,
               diameter_a: float = 0.0) -> bytes:
    """One micrograph as a picture for a figure, from its full-size file: binned to `size` px on the long side (0: full
    size), Gaussian low-pass with half amplitude at lowpass_a (0: none), grey levels as the dashboard shows them
    (micdisplay.py = web/micdisplay.js: levels "auto" from the main population or "range" 0.5 - 99.5 % of the inside,
    `flat` flattened at max(400 A, 2.5 diameter_a), black / white points as fractions of the window, contrast > 1
    narrows it, invert), `picks`' kept picks as circles (a picking job), scale bar of bar_a A (0: about a fifth of the
    width; < 0: none) in white (bar "light") or black ("dark") with an outline."""
    from PIL import Image, ImageDraw
    from .micview import _micrograph
    from .plots_preprocess import display_blur
    mc = project.job(mc)
    img, apix, _ = _micrograph(project, mc, stem)
    ny, nx = img.shape
    f = 1
    if size and size < max(ny, nx):
        f = max(1, int(max(ny, nx) // size))
        h, w = (ny // f) * f, (nx // f) * f
        img = img[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))
    px = apix * f
    if lowpass_a and lowpass_a > 0:
        img = display_blur(img, px, float(lowpass_a))
    from . import micdisplay as md
    u8 = md.render(img, 0.0, md.flat_sigma(px, diameter_a), mode="range" if levels == "range" else "auto",
                   flat=bool(flat), black=float(black), white=float(white), contrast=float(contrast), invert=bool(invert))
    im = Image.fromarray(u8).convert("RGB")
    sc = 1.0
    if size and max(im.size) != size:                 # exactly `size` on the long side
        sc = size / max(im.size)
        im = im.resize((max(1, round(im.size[0] * sc)), max(1, round(im.size[1] * sc))), Image.LANCZOS)
    px /= sc
    d = ImageDraw.Draw(im)
    u = max(1.0, max(im.size) / 1000)                 # line widths in units of a 1000 px picture
    if picks not in (None, "", 0):
        pj = project.job(picks)
        mv = project.movie_by_stem(stem)
        p = None
        # (only picks made on this image's MotionCtf job: another one's micrograph of the movie may be in another
        # frame - binning, TIFF flip - so its picks would land in the wrong places)
        if mv is not None and int(pj.params.get("micrographs") or 0) == project.job(mc).id:
            try:
                p = project.picks(pj, int(mv["id"]))
            except Exception:                         # noqa: BLE001 - not picked
                p = None
        if p is not None and len(p["xy_a"]):
            keep = np.asarray(p.get("keep", np.ones(len(p["xy_a"]), bool)), bool)
            r = 0.5 * float(pj.params.get("diameter_a") or 150) / px
            lw = max(1, round(width * u))
            for (x, y) in np.asarray(p["xy_a"], np.float64)[keep] / px:
                box = (x - r, y - r, x + r, y + r)
                d.ellipse(box, outline=(0, 0, 0), width=lw + max(2, round(1.5 * u)))
                d.ellipse(box, outline=color if _hex(color) else "#FFE600", width=lw)
    if bar_a >= 0:
        L = float(bar_a) or nice_bar_a(im.size[0] * px)
        if L > 0:
            W, H = im.size
            lpx, th, mg = L / px, max(3, round(6 * u)), round(max(W, H) * 0.03)
            fg, rim = ((255, 255, 255), (0, 0, 0)) if bar != "dark" else ((0, 0, 0), (255, 255, 255))
            x0, y1 = mg, H - mg
            y0 = y1 - th
            o = max(1, round(1.5 * u))
            d.rectangle((x0 - o, y0 - o, x0 + lpx + o, y1 + o), fill=rim)
            d.rectangle((x0, y0, x0 + lpx, y1), fill=fg)
            ft = _font(round(22 * u))
            t = bar_label(L)
            ty = y0 - round(8 * u) - round(22 * u)
            d.text((x0, ty), t, fill=fg, font=ft, stroke_width=max(1, round(1.5 * u)), stroke_fill=rim)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _hex(c) -> bool:
    return isinstance(c, str) and len(c) == 7 and c[0] == "#" and all(x in "0123456789abcdefABCDEF" for x in c[1:])


def file_name(job: Job, stem: str, size: int) -> str:
    return f"{job.prefix}{stem}{'_' + str(size) + 'px' if size else ''}.png"


def _picks_state(project: Project, picks):
    """What the drawn picks of a picking job depend on: its threshold revision and filters, status and kept counts per
    micrograph (a threshold changed in place, or a running picker's new micrographs, change the zip)."""
    if not picks:
        return None
    try:
        pj = project.job(picks)
    except (KeyError, ValueError):
        return None
    p = pj.params
    tab = project.pick_table(pj)
    kept = [[int(m), int(k)] for m, k in zip(tab["movie_id"], tab["n_kept"])] if len(tab) else []
    return [pj.id, pj.status, p.get("threshold_rev"), p.get("threshold"), p.get("region_min"), p.get("rules"), kept]


def zip_all(project: Project, job, stems=None, **opts) -> str:
    """Every starred micrograph of the snapshot (or those in `stems`) rendered (render_png's options) into one zip in
    the job's data folder; returns its path (made again only when the options or the snapshot changed)."""
    job = project.job(job)
    d = data_of(job)
    rows = [r for r in d["rows"] if r["mc"] and (stems is None or r["stem"] in set(stems))]
    if not rows:
        raise ValueError("no starred micrograph with an image")
    key = hashlib.sha256(json.dumps([d.get("made"), [r["stem"] for r in rows], sorted(opts.items()),
                                     _picks_state(project, opts.get("picks"))],
                                    default=str).encode()).hexdigest()[:12]
    out = os.path.join(job.data_path, "export", f"{job.prefix}starred_{key}.zip")
    if os.path.exists(out):
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.tmp{os.getpid()}"
    size = int(opts.get("size") or 0)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:   # PNGs are compressed already
        for r in rows:
            try:
                z.writestr(file_name(job, r["stem"], size), render_png(project, r["mc"], r["stem"], **opts))
            except (OSError, ValueError, KeyError) as e:   # a micrograph whose file is gone: said in the zip
                z.writestr(f"{r['stem']}.MISSING.txt", f"{r['stem']}: {e}\n")
        z.writestr("README.txt", "Starred micrographs of " + job.name + " (" + project.root + ")\n"
                   + "\n".join(f"{r['stem']}\t{r['mc_name']}\t{', '.join(r['tags'])}\t{r['note']}" for r in rows) + "\n"
                   + f"\nlow-pass {opts.get('lowpass_a', 20)} A, contrast {opts.get('contrast', 1)}, size "
                   + f"{size or 'full'}, picks {opts.get('picks') or 'none'}\n")
    for old in os.listdir(os.path.dirname(out)):           # the previous zips of this job: replaced
        if old.startswith(f"{job.prefix}starred_") and old.endswith(".zip"):
            try:
                os.remove(os.path.join(os.path.dirname(out), old))
            except OSError:
                pass
    pathmap.replace(tmp, out)
    return out


def key(s: dict) -> str:
    if s.get("micrographs") is None:
        return ""
    t = f"{s['micrographs']:,} starred"
    if s.get("in_set") is not None and s["in_set"] != s["micrographs"]:
        t += f" · {s['in_set']:,} in set"
    if s.get("only_tags"):
        t += f" · {s['only_tags']}"
    return t


def spec():
    """The Starred entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("Starred", "the micrographs starred on any page (for a figure, to pick by hand, as examples) as a "
                   "micrograph set: an input of picking jobs, a gallery to save figures from, RELION files",
                   StarredSettings,
                   (Input("micrographs", ("MotionCtf",), optional=True,
                          doc="the Motion & CTF job whose micrographs the set is (default: the one holding most stars)"),),
                   starred_job, run_starred, key=key, holds=("micrographs",))
