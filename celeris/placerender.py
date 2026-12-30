# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Pictures and movies of a Place molecules scene from Python: the job's page itself (web/placemol.html, the scene
alone with ?bare=1) in headless Chromium through playwright, driven through its window.celerisScene.

    import celeris as cel
    prj = cel.open("/data/hiv")
    r = prj.place_molecules(particles=["144"], tomograms=142).wait()
    s = r.scene("TS_01")                                   # (or placerender.Scene(prj, 152, "TS_01"))
    s.camera(axis="tilted", zoom=2, at_a=[0, 0, 0])        # a view: axis z / y / x / side / tilted, turn_deg, tilt_deg,
    s.look(tomo="slab", slab_a=800, color_by="class")      #   zoom, at_a (the view's centre, Å in the tomogram's frame)
    s.render("ts01.png", width=2400)
    s.movie("ts01.mp4", seconds=8)                         # a turn about the view's vertical axis
    s.movie("fly.mp4", keys=[dict(axis="z", zoom=1), dict(axis="tilted", zoom=3, at_a=[500, 0, 0])], seconds=6)

Settings kept by the Scene (camera, look, levels, opacities - s.opacity("t1", 0.4), 0 hidden .. 1 opaque -, hidden types,
colour mode, tomogram) are applied to a fresh page for every render, so a Scene is a plain description and can be reused
or changed between renders. look keys: tomo (slice / slab / off), alpha (the tomogram's opacity, 0 .. 1), axis, pos
(0 - 1), thick_a, slab_a, contrast [lo, hi], invert, clip, box, ao, shadows, outlines,
detail (> 1: finer surfaces than the screen needs), budget (triangles per frame), color_by (type, class, score, depth,
orientation, half, localres, membrane), graphics (shared lighting/DOF/fog/exposure settings), background (hex colour).

Headless Chromium draws on the GPU when one of the GPU launches gives a hardware WebGL2 renderer (ANGLE over EGL with
playwright's full Chromium; else its Vulkan backend), otherwise on its software renderer (SwiftShader: correct pictures,
seconds per frame for millions of triangles, and without ambient occlusion and shadows, as on the page). browser="gpu"
refuses the fallback, "software" forces it; info["renderer"] says which drew. Movies are PNG frames joined by ffmpeg
(.mp4 H.264, .webm VP9, .gif); without ffmpeg the frames are left in a folder.

Needs the optional playwright package and its Chromium:  pip install playwright && python -m playwright install chromium
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from urllib.parse import quote

from . import pathmap
from . import render as rd

GPU_TRIES = [("gpu", dict(channel="chromium"), rd.GPU_FLAGS),
             ("gpu-vulkan", dict(channel="chromium"), ["--use-angle=vulkan", "--enable-features=Vulkan",
                                                        "--ignore-gpu-blocklist", "--enable-gpu"]),
             ("gpu-shell", {}, rd.GPU_FLAGS)]
SOFT_TRY = ("software", {}, rd.SOFT_FLAGS)
SOFT_WORDS = ("swiftshader", "llvmpipe", "software", "lavapipe")
RENDERER_JS = ("() => { const g = document.createElement('canvas').getContext('webgl2'); if (!g) return ''; "
               "const e = g.getExtension('WEBGL_debug_renderer_info'); "
               "return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown'; }")
LOOK_KEYS = {"tomo", "axis", "pos", "thick_a", "slab_a", "contrast", "invert", "clip", "box", "ao", "shadows", "outlines",
             "detail", "budget", "light", "alpha", "color_by", "image", "graphics", "background"}
CAMERA_KEYS = {"axis", "turn_deg", "tilt_deg", "zoom", "dist", "q", "pan", "ctr", "at_a"}
CHUNK = 12                                          # frames per page call (PNG data URLs)


def is_software(renderer: str) -> bool:
    return not renderer or any(w in renderer.lower() for w in SOFT_WORDS)


def launch(p, browser: str = "auto", log=None):
    """(browser, kind, renderer) of the first launch giving WebGL2 of the kind asked for: auto = the GPU launches in turn,
    then the software renderer; gpu = a GPU one or an error; software = SwiftShader."""
    say = log or (lambda *a: None)
    tries = {"auto": GPU_TRIES + [SOFT_TRY], "gpu": GPU_TRIES, "software": [SOFT_TRY]}[browser]
    seen = []
    for kind, kw, flags in tries:
        try:
            b = p.chromium.launch(headless=True, args=flags, **kw)
        except Exception as e:                      # noqa: BLE001 - that launch is not installed here: the next
            msg = str(e)
            if "Executable doesn't exist" in msg or "playwright install" in msg:
                seen.append(f"{kind}: not installed")
                continue
            raise
        try:
            pg = b.new_page()
            pg.goto("about:blank")
            ren = pg.evaluate(RENDERER_JS)
            pg.close()
        except Exception as e:                      # noqa: BLE001
            ren, _ = "", seen.append(f"{kind}: {e}")
        if ren and (kind == "software" or not is_software(ren)):
            return b, kind, ren
        seen.append(f"{kind}: {ren or 'no WebGL2'}")
        b.close()
    if browser == "gpu":
        raise RuntimeError("no GPU WebGL2 in headless Chromium here (" + "; ".join(seen) + "): browser='software' draws on the CPU")
    raise RuntimeError(f"no WebGL2 in headless Chromium ({'; '.join(seen)}): {rd.INSTALL}")


class Scene:
    """One Place molecules job's scene in one tomogram, as headless Chromium draws it (see the module's docstring)."""

    def __init__(self, project, job, unit: str | None = None, url: str | None = None, browser: str = "auto",
                 timeout: float = 600, log=None):
        from . import placemol as pm
        from .project import Project
        self.project = project if isinstance(project, Project) else Project(rd._root(project))
        self.job = self.project.job(getattr(job, "id", job))
        if self.job.type != "PlaceMolecules":
            raise ValueError(f"{self.job.name} is not a Place molecules job")
        sc = pm.scene_of(self.project, self.job)
        names = [u["name"] for u in sc["units"]]
        if unit is not None and unit not in names:
            raise ValueError(f"{self.job.name}: no tomogram {unit!r} (it has {', '.join(names)})")
        self.units = names
        self.types = [t["key"] for t in sc["types"]] + [g["key"] for g in sc.get("segments") or []]
        self.unit = unit or (sc.get("edits") or {}).get("tomogram") or (names[0] if names else None)
        self.url, self.browser, self.timeout = url, browser, timeout
        self.log = log or (lambda *a: None)
        self._camera: dict | None = None
        self._look: dict = {}
        self._levels: dict = {}
        self._visible: dict = {}
        self._opacity: dict = {}
        self.info: dict = {}

    def __repr__(self):
        return f"<Scene {self.job.name} {self.unit}: camera {self._camera or 'saved/default'}, look {self._look or 'saved/default'}>"

    # ------------------------------------------------------------------ the description
    def camera(self, **kw):
        """Set the view (axis z / y / x / side / tilted, turn_deg, tilt_deg, zoom, at_a [x, y, z] Å, or q / dist / pan /
        ctr as Save view keeps them) and return the Scene; with no arguments: the camera as set (None: the saved one)."""
        if not kw:
            return self._camera
        bad = set(kw) - CAMERA_KEYS
        if bad:
            raise ValueError(f"camera keys: {', '.join(sorted(CAMERA_KEYS))} (not {', '.join(sorted(bad))})")
        self._camera = dict(kw)
        return self

    def look(self, **kw):
        """Set look keys (module docstring) over the saved ones; with no arguments: the look as set."""
        if not kw:
            return dict(self._look)
        bad = set(kw) - LOOK_KEYS
        if bad:
            raise ValueError(f"look keys: {', '.join(sorted(LOOK_KEYS))} (not {', '.join(sorted(bad))})")
        self._look.update(kw)
        return self

    def level(self, type_key: str, value: float):
        """A type's surface level (the page's level box)."""
        self._check_type(type_key)
        self._levels[type_key] = float(value)
        return self

    def opacity(self, type_key: str, value: float):
        """A type's or a segmentation's opacity, 0 (hidden) .. 1 (opaque) (the page's opacity slider)."""
        self._check_type(type_key)
        v = float(value)
        if not 0 <= v <= 1:
            raise ValueError(f"opacity is 0 .. 1 (not {value})")
        self._opacity[type_key] = v
        return self

    def show(self, type_key: str, on: bool = True):
        self._check_type(type_key)
        self._visible[type_key] = bool(on)
        return self

    def tomogram(self, name: str):
        if name not in self.units:
            raise ValueError(f"no tomogram {name!r} (it has {', '.join(self.units)})")
        self.unit = name
        return self

    def _check_type(self, k):
        if k not in self.types:
            raise ValueError(f"no type {k!r} (types: {', '.join(self.types)})")

    # ------------------------------------------------------------------ drawing
    def _page_url(self, base):
        u = f"{base.rstrip('/')}/placemol?project={quote(self.project.root)}&job={quote(self.job.name)}&bare=1"
        return u + (f"&unit={quote(self.unit)}" if self.unit else "")

    def _session(self, width, height, fn):
        """fn(page) on the scene at width x height CSS px, with this Scene's settings applied; returns fn's value."""
        base = self.url or rd.serve(self.project.root)
        page_url = self._page_url(base)

        def go():
            with rd._playwright()() as p:
                b, kind, ren = launch(p, self.browser, self.log)
                try:
                    pg = b.new_page(viewport={"width": int(width), "height": int(height)}, device_scale_factor=1)
                    pg.set_default_timeout(self.timeout * 1000)
                    errs = []
                    pg.on("pageerror", lambda e: errs.append(str(e)))
                    t0 = time.perf_counter()
                    pg.goto(page_url)
                    pg.wait_for_function("() => window.celerisScene", timeout=self.timeout * 1000)
                    pg.evaluate("async () => { await window.celerisScene.ready; }")
                    for k, on in self._visible.items():
                        pg.evaluate("([k, on]) => window.celerisScene.setVisible(k, on)", [k, on])
                    for k, v in self._opacity.items():
                        pg.evaluate("([k, v]) => window.celerisScene.setOpacity(k, v)", [k, v])
                    for k, v in self._levels.items():
                        pg.evaluate("async ([k, v]) => await window.celerisScene.setLevel(k, v)", [k, v])
                    if self._look:
                        pg.evaluate("async o => await window.celerisScene.setLook(o)", self._look)
                    if self._camera:
                        pg.evaluate("async o => await window.celerisScene.setCamera(o)", self._camera)
                    load_s = time.perf_counter() - t0
                    out = fn(pg)
                    st = pg.evaluate("() => ({stats: window.celerisScene.stats(), software: window.celerisScene.software, "
                                     "state: window.celerisScene.state()})")
                    self.info = dict(renderer=ren, launch=kind, software=bool(st["software"]),
                                     triangles=st["stats"].get("triangles"), lods=st["stats"].get("lods"),
                                     state=st["state"], load_s=round(load_s, 2),
                                     seconds=round(time.perf_counter() - t0, 2), page_errors=errs)
                    if errs:
                        self.log("page errors: " + "; ".join(errs[:3]))
                    return out
                finally:
                    b.close()
        return rd._in_thread(go)

    @staticmethod
    def _size(width, height, scale):
        width = int(width)
        height = int(height or round(width * 0.75))
        if not (16 <= width <= rd.MAX_SIDE and 16 <= height <= rd.MAX_SIDE):
            raise ValueError(f"width and height: 16 - {rd.MAX_SIDE} px")
        s = float(scale) if scale else max(1.0, max(width, height) / rd.CSS_MAX)
        return rd.css_size(width, height, s)            # (exactly width x height: width / css_w alone missed the height)

    def render(self, out: str = "", width: int = 1600, height: int | None = None, scale: float | None = None,
               background: str = "shown") -> str:
        """A PNG of the scene (width x height pixels; height default 3/4 of the width); background shown / white /
        transparent. Returns its path; self.info says what drew it."""
        css_w, css_h, s = self._size(width, height, scale)
        data = self._session(css_w, css_h, lambda pg: pg.evaluate(
            "async ([sc, bg]) => await window.celerisScene.snapshot({scale: sc, background: bg})", [s, background]))
        return _write_png(data, out or f"{self.job.name}_{self.unit}.png")

    def movie(self, out: str = "", seconds: float = 8, fps: int = 30, width: int = 1280, height: int | None = 720,
              keys: list | None = None, turn_deg: float = 360, scale: float | None = None, background: str = "shown",
              keep_frames: bool = False) -> str:
        """A movie: through camera keyframes `keys` (camera dicts, optional t in 0 - 1; eased in and out of each), or by
        default a turn of turn_deg about the view's vertical axis from the camera as set (constant speed, a loop when 360).
        out: .mp4 (H.264), .webm (VP9) or .gif via ffmpeg, else a folder of PNG frames. Returns its path."""
        n = max(1, int(round(seconds * fps)))
        css_w, css_h, s = self._size(width, height, scale)
        cam = dict(self._camera or {})
        linear = keys is None
        loop = keys is None and abs(abs(turn_deg) - 360) < 1e-6
        if keys is None:
            base = cam.get("turn_deg", 0.0)
            m = max(2, int(abs(turn_deg) // 45) + 1)                # a key every <= 45 deg: slerp turns the short way
            keys = [dict(cam, turn_deg=base + turn_deg * i / (m - 1), t=i / (m - 1)) for i in range(m)]
        out = os.path.abspath(os.path.expanduser(out or f"{self.job.name}_{self.unit}.mp4"))
        if keep_frames or os.path.splitext(out)[1].lower() not in MOVIE_EXT or shutil.which("ffmpeg") is None:
            _frames_dst(out, n)                              # (refused before the frames are drawn, not after)
        os.makedirs(os.path.dirname(out), exist_ok=True)     # (ffmpeg makes no folders: it failed after the frames)
        tmp = tempfile.mkdtemp(prefix="celeris-movie-", dir=os.path.dirname(out) if os.path.isdir(os.path.dirname(out)) else None)
        t0 = time.perf_counter()

        def shoot(pg):
            for a in range(0, n, CHUNK):
                urls = pg.evaluate("async ([k, n, o]) => await window.celerisScene.frames(k, n, o)",
                                   [keys, n, dict(start=a, count=CHUNK, linear=linear, loop=loop, scale=s, background=background)])
                for i, d in enumerate(urls):
                    with open(os.path.join(tmp, f"f{a + i:05d}.png"), "wb") as fh:
                        fh.write(base64.b64decode(d.split(",", 1)[1]))
                if a and a % (CHUNK * 10) == 0:
                    self.log(f"movie: {a} of {n} frames")
        try:
            self._session(css_w, css_h, shoot)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)           # (no movie: its partial frames are not left beside it)
            raise
        self.info["frames"] = n
        self.info["frame_s"] = round((time.perf_counter() - t0) / n, 3)
        return _encode(tmp, out, fps, keep_frames, self.log)

    def state(self) -> dict:
        """The page's state after the last render (camera as Save view keeps it, look, levels ...)."""
        return (self.info or {}).get("state", {})


def _write_png(data: str, out: str) -> str:
    head = "data:image/png;base64,"
    if not data or not data.startswith(head):
        raise RuntimeError("the page returned no PNG")
    out = os.path.abspath(os.path.expanduser(out))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as fh:
        fh.write(base64.b64decode(data[len(head):]))
    return out


MOVIE_EXT = (".mp4", ".webm", ".gif")
FRAMES_RECORD = ".celeris_frames.json"      # in a frames folder: the frame files a movie of ours put there
FRAME_NAME = r"f\d{5,}\.png"         # (f00000.png ...; a 100,000th frame has six digits)


def _frames_dst(out: str, n: int = 0) -> str:
    """The folder a movie's frames go to when they are not joined (out is no movie file, or there is no ffmpeg) or are
    kept, checked before the frames are drawn. Nothing that a movie of ours did not put there is ever removed (a
    folder given as out was removed with everything in it; so was any folder that only looked like frames): the
    frames are added to an existing folder, and of what is in it only the frame files its record (FRAMES_RECORD)
    lists - an earlier movie's - are replaced. Refused: a file or a link under the name, and a folder that holds an
    entry named like one of the n new frames that the record does not list."""
    dst = out if os.path.splitext(out)[1].lower() not in MOVIE_EXT else os.path.splitext(out)[0] + "_frames"
    if os.path.lexists(dst):
        if not os.path.isdir(dst) or os.path.islink(dst):
            raise ValueError(f"{dst} exists and is not a folder: give another name for the frames (.mp4, .webm or "
                             ".gif for a movie file)")
        _refuse_clash(dst, [f"f{i:05d}.png" for i in range(int(n))])
    return dst


def _ours(p: str) -> bool:
    """p is a regular file (no link, no folder): the only kind of entry a movie of ours replaces or reads a record from."""
    return os.path.isfile(p) and not os.path.islink(p)


def _refuse_clash(dst: str, names: list, keep: str | None = None) -> None:
    """Refused before anything in dst is removed: its record (FRAMES_RECORD) that is no regular file, or one of the
    new frame names held by an entry the record does not list or that is no regular file (a recorded name since
    replaced by a folder or a link: it was let through, the earlier frames removed and the move then failed)."""
    rec = os.path.join(dst, FRAMES_RECORD)
    if os.path.lexists(rec) and not _ours(rec):
        raise ValueError(f"{dst}: {FRAMES_RECORD} there is not a file of ours: give another name for the frames")
    ours = set(_recorded(dst))
    clash = [x for x in names if os.path.lexists(os.path.join(dst, x))
             and (x not in ours or not _ours(os.path.join(dst, x)))]
    if clash:
        raise ValueError(f"{dst} holds {clash[0]}" + (f" and {len(clash) - 1} more" if len(clash) > 1 else "")
                         + " that no movie of ours put there: " + (f"the frames are kept in {keep}" if keep else
                                                                    "give another name for the frames"))


def _recorded(dst: str) -> list:
    """The frame files the folder's record lists (plain frame names only: a record is a file anyone can write)."""
    if not _ours(os.path.join(dst, FRAMES_RECORD)):
        return []
    try:
        with open(os.path.join(dst, FRAMES_RECORD), encoding="utf-8") as fh:
            names = json.load(fh)
    except (OSError, ValueError):
        return []
    return [x for x in names if isinstance(x, str) and re.fullmatch(FRAME_NAME, x)] if isinstance(names, list) else []


def _place_frames(frames: str, out: str) -> str:
    """The frames of this run (the temporary folder `frames`, made by movie) moved into their folder (_frames_dst).
    An earlier movie's frame files there - regular files its record lists - are removed one by one; no folder is
    removed but the temporary one this run made, and nothing else in the folder is touched."""
    new = sorted(x for x in os.listdir(frames) if re.fullmatch(FRAME_NAME, x))
    dst = _frames_dst(out, 0)
    os.makedirs(dst, exist_ok=True)
    _refuse_clash(dst, new, keep=frames)            # (checked whole before anything is removed)
    for x in sorted(set(_recorded(dst))):
        p = os.path.join(dst, x)
        if _ours(p):
            os.remove(p)
    for x in new:
        pathmap.replace(os.path.join(frames, x), os.path.join(dst, x))
    tmp = os.path.join(dst, f"{FRAMES_RECORD}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(new, fh)
    pathmap.replace(tmp, os.path.join(dst, FRAMES_RECORD))
    shutil.rmtree(frames, ignore_errors=True)       # (this run's own temporary folder, now empty)
    return dst


def _encode(frames: str, out: str, fps: int, keep: bool, log) -> str:
    """frames: the temporary folder this run made (movie) with its f00000.png ...; joined into out by ffmpeg, or moved
    to their folder."""
    ext = os.path.splitext(out)[1].lower()
    ff = shutil.which("ffmpeg")
    if ext not in MOVIE_EXT or ff is None:
        dst = _place_frames(frames, out)
        if ff is None and ext in MOVIE_EXT:
            log(f"no ffmpeg here: the frames are in {dst}")
        return dst
    src = os.path.join(frames, "f%05d.png")
    even = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    args = {".mp4": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-vf", even, "-movflags", "+faststart"],
            ".webm": ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "0", "-crf", "30", "-vf", even],
            ".gif": ["-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse"]}[ext]
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", src, *args, out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.strip()[-500:]} (frames kept in {frames})")
    if keep:
        _place_frames(frames, out)
    else:
        shutil.rmtree(frames, ignore_errors=True)   # (this run's own temporary folder)
    return out


def scene(project, job, unit: str | None = None, **kw) -> Scene:
    return Scene(project, job, unit, **kw)


def describe(project, job) -> dict:
    """The scene's types, tomograms and saved view, for tools (MCP) that choose what to render."""
    from . import placemol as pm
    from .project import Project
    P = project if isinstance(project, Project) else Project(rd._root(project))
    j = P.job(getattr(job, "id", job))
    sc = pm.scene_of(P, j)
    return dict(job=j.name, types=[{k: t.get(k) for k in ("key", "label", "n", "level", "default_level", "color", "radius_a")}
                                   for t in sc["types"]],
                tomograms=[{k: u.get(k) for k in ("name", "apix", "counts")} for u in sc["units"]],
                segments=[dict(key=g["key"], label=g["label"], color=g["color"],
                               tomograms={u: e.get("labels") for u, e in (g.get("units") or {}).items()})
                          for g in sc.get("segments") or []],
                check=sc.get("check"), saved=sc.get("edits") or {},
                camera_keys=sorted(CAMERA_KEYS), look_keys=sorted(LOOK_KEYS))


__all__ = ["Scene", "scene", "describe", "launch"]
