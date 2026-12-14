# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the dashboard's 3D viewer from Python: maps and atomic models rendered by the browser viewer itself (web/view.html
+ view.js on volume.js / modelview.js), every setting from a view spec (viewspec.py), in headless Chromium through
playwright.

    import celeris as cel
    cel.render("/data/bgal", {"maps": ["25"], "style": "paper", "background": "white"}, out="bgal.png", width=3000)
    cel.render(prj, maps=["25"], level={"sigma": 3}, camera={"axis": "z"})       # spec keys as keyword arguments
    r.render(out="fit.png", surface="solid", color_by="chain")                    # a JobResult (map or model job)
    url = cel.render.view_url(prj, {"model": "54"})       # the same view in a browser: pose it, Copy view spec

The project is served by a temporary view-only dashboard on a free localhost port (webapp.create(view_only=True): no
queue, nothing written into the project; kept for this Python process and reused), unless `url` names a running
dashboard of the same project. The module is callable: cel.render(...) is render.render(...).

Headless Chromium draws WebGL2 on the GPU when the flags for it work here (ANGLE over EGL: Linux and WSL with a driver)
and else on its software renderer (SwiftShader: correct pictures, slower - seconds to a minute at 3000 px - and without
the model's ambient occlusion, as on any software renderer). `browser="software"` forces it, `"gpu"` refuses the
fallback. The result's renderer is in `info["renderer"]`.

Needs the optional playwright package and its Chromium:  pip install playwright && python -m playwright install chromium
"""
from __future__ import annotations

import base64
import json
import math
import os
import socket
import sys
import tempfile
import threading
import time
import types
from urllib.parse import quote

from . import viewspec

INSTALL = "pip install playwright && python -m playwright install chromium"
GPU_FLAGS = ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu"]
# WSL: Mesa's D3D12 driver over the Windows GPU (ANGLE on its OpenGL); gl-egl gives SwiftShader there
WSL_FLAGS = ["--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"]
WSL_ENV = {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA", "LD_LIBRARY_PATH": "/usr/lib/wsl/lib"}
SOFT_FLAGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
CSS_MAX = 1200          # default page size (CSS px) for big outputs: line widths and the outline follow the CSS size
MAX_SIDE = 8192         # WebGL drawing buffers above this are refused / clamped by browsers


def _root(project) -> str:
    """A project given as a path, cel.open(...) Project, project.Project or a JobResult -> its root folder."""
    if hasattr(project, "project") and hasattr(project.project, "root"):       # JobResult
        project = project.project
    root = getattr(project, "root", project)
    root = os.path.abspath(os.path.expanduser(str(root)))
    if not os.path.isfile(os.path.join(root, "project.db")):
        raise FileNotFoundError(f"no Celeris project at {root}")
    return root


def spec_of(spec=None, root: str | None = None, **kw) -> dict:
    """A spec given as a dict, a JSON string or a .json file (also relative to the project `root`, e.g. a Studio scene
    studio/scenes/<name>.json: its "spec"), with keyword spec keys over it -> viewspec.normalize."""
    if isinstance(spec, str) and spec.strip().endswith(".json"):
        f = spec.strip()
        if not os.path.isfile(f) and root and os.path.isfile(os.path.join(root, f)):
            f = os.path.join(root, f)
        if os.path.isfile(f):
            with open(f, encoding="utf-8") as fh:
                spec = json.load(fh)
    if isinstance(spec, str):
        spec = json.loads(spec) if spec.strip() else {}
    if isinstance(spec, dict) and isinstance(spec.get("spec"), dict) and "saved" in spec:     # a saved Studio scene
        spec = spec["spec"]
    spec = dict(spec or {})
    spec.update({k: v for k, v in kw.items() if v is not None})
    return viewspec.normalize(spec)


# ------------------------------------------------------------------ the temporary view-only dashboard
def _work_dir() -> str:
    """The view server's work folder: <this account's cache folder>/viewers/<host>~<pid>~..., never the temporary
    folder (memory on some systems); the folders of this host's processes that have ended are removed first
    (access.reap_ended: a home shared by several machines keeps the others' live viewers)."""
    from .access import process_tag, reap_ended, user_cache_base
    base = os.path.join(user_cache_base(), "viewers")
    try:
        os.makedirs(base, exist_ok=True)
        reap_ended(base)
        return tempfile.mkdtemp(prefix=process_tag(), dir=base)
    except OSError:                                   # (no cache folder to write: the temporary one)
        return tempfile.mkdtemp(prefix="celeris_view_")


class _Server:
    def __init__(self, root: str):
        import uvicorn
        from . import webapp
        self.root = root
        self.work = _work_dir()                       # (on disk: its caches can be large, access.open_viewer_cache)
        self.app = webapp.create(self.work, project_dir=root, view_only=True)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(self.app, log_level="warning", access_log=False))
        self.thread = threading.Thread(target=self.server.run, kwargs=dict(sockets=[sock]), daemon=True,
                                       name=f"celeris-view-{self.port}")
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            if not self.thread.is_alive() or time.time() - t0 > 60:
                raise RuntimeError("the temporary view server did not start")
            time.sleep(0.05)

    def close(self):
        self.server.should_exit = True
        self.thread.join(10)
        stop = getattr(self.app.state, "stop_loops", None)
        if stop is not None:
            from . import webapp
            stop(5.0)
            if stop in webapp._running:
                webapp._running.remove(stop)
        import shutil
        shutil.rmtree(self.work, ignore_errors=True)


_servers: dict = {}
_lock = threading.Lock()


def serve(project) -> str:
    """The base URL of a view-only dashboard of this project in this process (started on first use, then reused)."""
    root = _root(project)
    with _lock:
        s = _servers.get(root)
        if s is None or not s.thread.is_alive():
            s = _servers[root] = _Server(root)
        return s.url


def close():
    """Stop the temporary view servers of this process."""
    with _lock:
        for s in _servers.values():
            s.close()
        _servers.clear()


def _page_url(base: str, root: str, spec: dict | None = None, bare: bool = False) -> str:
    u = f"{base.rstrip('/')}/view?project={quote(root)}"
    if bare:
        u += "&bare=1"
    if spec is not None:
        u += "&spec=" + quote(json.dumps(spec, separators=(",", ":")))
    return u


def view_url(project, spec=None, url: str | None = None, open_browser: bool = False, **kw) -> str:
    """The standalone view of this spec as a URL: on the dashboard at `url` (it must have this project open), else on
    this process's temporary view server (alive as long as the process). In the page, turn the view by hand and press
    Copy view spec: its camera reproduces the view in render()."""
    root = _root(project)
    sp = spec_of(spec, root, **kw)
    u = _page_url(url or serve(root), root, _compact(sp))
    if open_browser:
        import webbrowser
        webbrowser.open(u)
    return u


def _compact(sp: dict) -> dict:
    """The keys of a normalised spec that differ from the defaults (shorter URLs; the page normalises again)."""
    out = {}
    for k, (d, _) in viewspec.KEYS.items():
        if k in sp and sp[k] != d and not (sp[k] in (None, {}, []) and d in (None, {}, [])):
            out[k] = sp[k]
    return out


# ------------------------------------------------------------------ the browser
def _wsl() -> bool:
    import platform
    return os.path.isdir("/usr/lib/wsl/lib") and "microsoft" in platform.release().lower()


def _tries(browser: str) -> list:
    """(kind, flags, env) to launch Chromium with, in order: the GPU (WSL: Mesa D3D12 first), then SwiftShader."""
    gpu = [("gpu", GPU_FLAGS, None)]
    if _wsl():
        env = dict(os.environ, **WSL_ENV)
        if os.environ.get("LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = WSL_ENV["LD_LIBRARY_PATH"] + ":" + os.environ["LD_LIBRARY_PATH"]
        gpu = [("gpu", WSL_FLAGS, env)] + gpu
    return {"auto": gpu + [("software", SOFT_FLAGS, None)], "gpu": gpu, "software": [("software", SOFT_FLAGS, None)]}[browser]


def _playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise RuntimeError(f"rendering needs playwright and its Chromium: {INSTALL}") from None
    return sync_playwright


def _in_thread(fn):
    """fn() on a thread of its own: playwright's sync API refuses to run where an asyncio loop runs (an MCP server, Jupyter)."""
    out = {}

    def run():
        try:
            out["v"] = fn()
        except BaseException as e:            # noqa: BLE001 - re-raised in the caller
            out["e"] = e
    th = threading.Thread(target=run, name="celeris-render")
    th.start()
    th.join()
    if "e" in out:
        raise out["e"]
    return out["v"]


def css_size(width: int, height: int, s0: float) -> tuple:
    """(css_w, css_h, s): a page of at least 16 CSS px a side whose snapshot at scale s - the page rounds css x s
    (Math.round) - is exactly width x height px, s as near s0 as allows (s = width / css_w alone missed the height of
    non-square sizes: 1600 x 3001 came back 3000 high). s = 1 always fits."""
    def fits(cw, ch, s):
        return math.floor(cw * s + 0.5) == width and math.floor(ch * s + 0.5) == height
    s0 = min(float(s0), min(width, height) / 16)
    for st in (s0, *[s0 - (s0 - 1) * k / 8 for k in range(1, 9)]):     # (a smaller s when none fits: s = 1 always does)
        base = max(16, round(width / st))
        for cw in sorted(range(max(16, base - 2), base + 3), key=lambda c: abs(c - base)):
            lo, hi = (width - 0.5) / cw, (width + 0.5) / cw
            for ch in (round(height * cw / width) + d for d in (0, -1, 1)):
                if ch < 16:
                    continue
                a, b = max(lo, (height - 0.5) / ch), min(hi, (height + 0.5) / ch)
                for s in (width / cw, (a + b) / 2):
                    if a <= s < b and fits(cw, ch, s):
                        return cw, ch, s
    return width, height, 1.0


def _shot(page_url: str, spec: dict, css_w: int, css_h: int, scale: float, background: str, browser: str,
          timeout_s: float, log) -> tuple:
    sync_playwright = _playwright()
    with sync_playwright() as p:
        tries = _tries(browser)
        last = None
        for n_try, (kind, flags, env) in enumerate(tries):
            try:
                b = p.chromium.launch(args=flags, env=env)
            except Exception as e:                       # noqa: BLE001 - no browser installed
                msg = str(e)
                if "Executable doesn't exist" in msg or "playwright install" in msg:
                    raise RuntimeError(f"playwright has no Chromium here: {INSTALL}") from None
                raise
            try:
                pg = b.new_page(viewport={"width": css_w, "height": css_h}, device_scale_factor=1)
                pg.set_default_timeout(timeout_s * 1000)
                errs = []
                pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.goto(page_url)
                ok = pg.evaluate("() => !!document.createElement('canvas').getContext('webgl2')")
                if not ok or (kind == "gpu" and n_try + 1 < len(tries) and tries[n_try + 1][0] == "gpu" and _software(pg)):
                    last = f"no WebGL2 with the {kind} flags" if not ok else "these GPU flags gave a software renderer"
                    continue
                t0 = time.perf_counter()
                info = pg.evaluate("async s => await window.celerisView.apply(s)", spec)
                t1 = time.perf_counter()
                if kind == "gpu" and info.get("renderer") == "software" and browser == "auto":
                    log("the GPU flags gave a software renderer")
                if spec.get("objects"):
                    # a Studio scene: its own export (path traced when its look says so; verified by the tracer)
                    ex = spec.get("export") or {}
                    # (background: the scene's own - export.background, background, its preset's - resolved by the page)
                    rt = pg.evaluate("async ([sc, n, fit]) => await window.celerisView.snapshotAsync({scale: sc, background: null, "
                                     "samples: n, fit})", [scale, int(ex.get("samples") or 0), bool(ex.get("fit"))])
                    data = rt.pop("url")
                    if rt.get("colour_scale"):                   # (the colour key's ramps: a free corner, or a band below)
                        info["colour_scale"] = rt["colour_scale"]
                    rt.pop("colour_scale", None)
                    info["raytrace"] = rt
                    if rt.get("target") and not rt.get("traced"):
                        info.setdefault("warnings", []).append(f"ray tracing: {rt.get('reason')} (the regular renderer drew this)")
                    for f in rt.get("display_filters") or []:     # (also in the PNG's Comment: studioscene.js pngText)
                        info.setdefault("warnings", []).append(
                            f"map #{f['object']} shown with a display-only filter (B {f['bfactor']} A^2, low-pass "
                            f"{f['lowpass_a'] or 'none'} A): the map file is unchanged")
                elif spec.get("raytrace"):
                    # path traced (spec raytrace): the tracer compiles / builds its scene first, then exports its samples;
                    # a view it cannot trace is drawn by the regular renderer and says why
                    rt = pg.evaluate("async ([sc, bg]) => await window.celerisView.snapshotAsync({scale: sc, background: bg})",
                                     [scale, background])
                    data = rt.pop("url")
                    info["raytrace"] = rt
                    if rt.get("reason"):
                        info.setdefault("warnings", []).append(f"ray tracing: {rt['reason']} (the regular renderer drew this)")
                else:
                    data = pg.evaluate("async ([sc, bg]) => await window.celerisView.snapshot({scale: sc, background: bg})", [scale, background])
                if not spec.get("objects"):
                    # the colour scale of a numeric colouring (local resolution, a model's scores; spec colour_scale): in a
                    # free corner, or a band added below the picture (its height in px: band)
                    cs = pg.evaluate("() => window.celerisView.lastColourScale || null")
                    if cs:
                        info["colour_scale"] = cs
                    if isinstance(info.get("raytrace"), dict):
                        info["raytrace"].pop("colour_scale", None)
                info.update(renderer=info.get("renderer"), flags=kind, load_s=round(t1 - t0, 2),
                            draw_s=round(time.perf_counter() - t1, 2), page_errors=errs)
                return data, info
            except Exception as e:                       # noqa: BLE001 - the next flags, or the error
                last = str(e)
                gl_trouble = any(w in last.lower() for w in ("webgl", "context", "shader", "gpu"))
                if n_try == len(tries) - 1 or not gl_trouble:
                    raise RuntimeError(f"rendering failed: {last}") from None
                log(f"rendering with the {kind} flags failed ({last.splitlines()[0][:200]}): trying the software renderer")
            finally:
                b.close()
        raise RuntimeError(f"rendering failed: {last}")


def _software(pg) -> bool:
    """The page's WebGL2 renderer is a software one (SwiftShader, llvmpipe)."""
    try:
        r = pg.evaluate("() => { const g = document.createElement('canvas').getContext('webgl2'); const e = g && g.getExtension('WEBGL_debug_renderer_info'); "
                        "return g ? String(g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER)) : ''; }")
    except Exception:                                    # noqa: BLE001 - a page that cannot say: take it as it is
        return False
    return any(w in r.lower() for w in ("swiftshader", "llvmpipe", "software"))


def png_dpi(raw: bytes, dpi: float) -> bytes:
    """A PNG with its resolution (a pHYs chunk, pixels per metre) set to dpi; an older pHYs is replaced. (Journals read
    the print size from it; web/studio.js pngDpi writes the same chunk.)"""
    import struct
    import zlib
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    ppm = int(round(float(dpi) / 0.0254))
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    out, i = [raw[:8]], 8
    while i < len(raw):
        n = struct.unpack(">I", raw[i:i + 4])[0]
        typ, end = raw[i + 4:i + 8], i + 12 + n
        if typ != b"pHYs":
            out.append(raw[i:end])
        if typ == b"IHDR":
            out.append(chunk)
        i = end
    return b"".join(out)


def render(project, spec=None, out: str = "view.png", width: int | None = None, height: int | None = None,
           scale: float | None = None, url: str | None = None, browser: str = "auto", timeout: float = 300,
           info: dict | None = None, log=None, samples: int | None = None, rt_quality: str | None = None,
           **spec_keys) -> str:
    """A PNG of the 3D view of `spec` (viewspec.py; keyword arguments are spec keys over it: maps=, model=, level=,
    style=, camera= ...). width / height: the image in pixels (height: = width; default: a Studio scene's export
    {width, height}, else 1600); scale: device pixels per CSS pixel
    (default: width / 1200 when wider, so lines and outlines keep their look at 3000 - 4000 px); url: a running dashboard
    with this project open (default: a temporary view-only one); browser: auto (GPU, else software), gpu, software;
    info: a dict filled with what the page reports (renderer, maps, level, warnings, seconds; colour_scale: where the colour
    scale of a numeric colouring went - a free corner, or a band of `band` px added below the picture, so the PNG is
    that much taller than height; spec colour_scale false: none); samples / rt_quality: path
    traced (spec key raytrace: preview 32, figure 128 denoised, poster 1024 samples) with this many samples / quality.
    Returns the PNG's path."""
    t0 = time.perf_counter()
    root = _root(project)
    sp = spec_of(spec, root, **spec_keys)
    ex = sp.get("export") or {}
    if sp.get("objects") and (samples or rt_quality):    # (asked samples, not the scene's export's)
        sp["export"] = {k: v for k, v in ex.items() if k != "samples"}
    if width is None:                                     # a Studio scene's export size, else 1600
        width, height = ex.get("width") or 1600, height or (ex.get("height") if ex.get("width") else None)
    if samples or rt_quality:
        # the spec's top layer (raytrace, over graphics): a quality replaces the saved one with its own samples / bounces /
        # denoiser; samples alone keep the saved quality's bounces and denoiser
        rt = dict(sp.get("raytrace") or {"raytrace": "progressive"})
        if rt_quality:
            for k in ("rtQuality", "rtSamples", "rtBounces", "rtDenoise"):
                rt.pop(k, None)
            rt.update(viewspec.raytrace_of(rt_quality))
        if samples:
            rt["rtSamples"] = max(1, min(16384, int(samples)))
        sp["raytrace"] = rt
    width = int(width)
    height = int(height or width)
    if not (16 <= width <= MAX_SIDE and 16 <= height <= MAX_SIDE):
        raise ValueError(f"width and height: 16 - {MAX_SIDE} px")
    if browser not in ("auto", "gpu", "software"):
        raise ValueError("browser: auto, gpu or software")
    s = float(scale) if scale else max(1.0, max(width, height) / CSS_MAX)
    css_w, css_h, s = css_size(width, height, s)       # (exactly width x height pixels)
    say = log or (lambda *a: None)
    base = url or serve(root)
    page = _page_url(base, root, bare=True)
    data, got = _in_thread(lambda: _shot(page, _compact(sp), css_w, css_h, s, sp["background"], browser, timeout, say))
    head = "data:image/png;base64,"
    if not data.startswith(head):
        raise RuntimeError("the page returned no PNG")
    import struct
    raw = base64.b64decode(data[len(head):])
    pw, ph = struct.unpack(">II", raw[16:24])           # (the PNG's IHDR: the size the browser gave)
    band = int((got.get("colour_scale") or {}).get("band") or 0)      # (the colour scale's band below the picture)
    if (pw, ph) != (width, height + band):
        raise RuntimeError(f"the browser returned {pw} x {ph} px instead of {width} x {height}: ask for a smaller image")
    if ex.get("dpi"):
        raw = png_dpi(raw, ex["dpi"])
    out = os.path.abspath(os.path.expanduser(out))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as fh:
        fh.write(raw)
    if info is not None:
        info.pop("colour_scale", None)                  # (a dict reused across renders: this picture's scale only)
        info.update(got, seconds=round(time.perf_counter() - t0, 2), path=out, css=[css_w, css_h], scale=round(s, 4))
    for w in got.get("warnings") or []:
        say(f"warning: {w}")
    return out


# ------------------------------------------------------------------ movies (web/studiomovie.js, studio_movie.py)
def movie(project, scene=None, script=None, out: str = "movie.mp4", width: int | None = None, height: int | None = None,
          fps: float | None = None, samples: int | None = None, trace: bool | None = None, quality: str | None = None,
          denoise: str | None = None, supersample: int | None = None, url: str | None = None, browser: str = "auto",
          timeout: float = 7200, frames_dir: str | None = None, info: dict | None = None, log=None) -> str:
    """A Studio scene's movie as an MP4 (H.264; .webm: VP9): the scene (a spec, a JSON text or file, a saved scene
    studio/scenes/NAME.json) opened in the Studio page of a view-only server in headless Chromium, its movie script run
    frame by frame (the scene's own movie {script, start, settings}, or `script`: command lines, a list or a text with
    one a line), every frame drawn at width x height by the interactive renderer or the path tracer (trace true, or the
    scene's path tracing; samples a frame) and handed back here as a PNG, then encoded by ffmpeg (the PATH's, else the
    imageio-ffmpeg package's). frames_dir: keep the PNGs there (default: a temporary folder, removed). denoise
    'temporal': ffmpeg's atadenoise across neighbouring frames. info gets the renderer, frames, ms per frame, encoder.
    Without ffmpeg the frames are kept (frames_dir, else next to out) and RuntimeError says so. Returns out's path."""
    import shutil
    from . import studio_movie
    t0 = time.perf_counter()
    root = _root(project)
    say = log or (lambda *a: None)
    sp = scene
    if isinstance(sp, str) and sp.strip().endswith(".json"):
        f = sp.strip() if os.path.isfile(sp.strip()) else os.path.join(root, sp.strip())
        with open(f, encoding="utf-8") as fh:
            sp = json.load(fh)
    if isinstance(sp, str):
        sp = json.loads(sp)
    if isinstance(sp, dict) and isinstance(sp.get("spec"), dict) and "saved" in sp:
        sp = sp["spec"]
    sp = viewspec.normalize(dict(sp or {}))
    if not sp.get("objects"):
        raise ValueError("a movie needs a Studio scene (a spec with objects)")
    mv = sp.get("movie") or {}
    start = mv.get("start") or {k: v for k, v in sp.items() if k != "movie"}
    lines = script if script is not None else mv.get("script")
    if isinstance(lines, str):
        lines = lines.splitlines()
    lines = [x.strip() for x in (lines or []) if x and x.strip() and not x.strip().startswith("#")]
    if not lines:
        raise ValueError("no movie script: give script= (command lines) or a scene with a movie")
    s = dict(width=int(width or mv.get("width") or 1280), height=int(height or mv.get("height") or 720),
             fps=float(fps or mv.get("fps") or 30), samples=int(samples or mv.get("samples") or 64),
             trace=trace if trace is not None else mv.get("trace"), quality=quality or mv.get("quality") or "high",
             supersample=int(supersample or mv.get("supersample") or 1))
    if not (16 <= s["width"] <= MAX_SIDE and 16 <= s["height"] <= MAX_SIDE):
        raise ValueError(f"width and height: 16 - {MAX_SIDE} px")
    out = os.path.abspath(os.path.expanduser(out))
    keep = frames_dir is not None
    fdir = os.path.abspath(os.path.expanduser(frames_dir)) if keep else tempfile.mkdtemp(prefix="celeris_movie_")
    os.makedirs(fdir, exist_ok=True)
    for old in glob_frames(fdir):
        os.remove(old)
    base = url or serve(root)
    page = f"{base.rstrip('/')}/studio?project={quote(root)}"
    got = {}

    def run():
        sync_playwright = _playwright()
        with sync_playwright() as p:
            last = None
            tries = _tries(browser)
            for n_try, (kind, flags, env) in enumerate(tries):
                try:
                    b = p.chromium.launch(args=flags, env=env)
                except Exception as e:                   # noqa: BLE001 - no browser, or these flags fail: the next ones
                    last = str(e)
                    if "Executable doesn't exist" in last or "playwright install" in last:
                        raise RuntimeError(f"playwright has no Chromium here: {INSTALL}") from None
                    if n_try == len(tries) - 1:
                        raise RuntimeError(f"the movie failed: {last}") from None
                    continue
                try:
                    pg = b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
                    pg.set_default_timeout(timeout * 1000)
                    errs = []
                    pg.on("pageerror", lambda e: errs.append(str(e)))
                    count = [0]

                    def frame(i, data):
                        head = "data:image/png;base64,"
                        if not str(data).startswith(head):
                            raise ValueError("a frame that is not a PNG")
                        with open(os.path.join(fdir, f"frame_{int(i):05d}.png"), "wb") as fh:
                            fh.write(base64.b64decode(data[len(head):]))
                        count[0] += 1
                        if count[0] % 10 == 0:
                            say(f"frame {count[0]}")
                    pg.expose_function("celerisMovieFrame", frame)
                    pg.goto(page)
                    pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.movie", timeout=120000)
                    if kind == "gpu" and n_try + 1 < len(tries) and _software(pg):
                        last = "these GPU flags gave a software renderer"
                        continue
                    pg.evaluate("async s => { await window.celerisStudio.apply(s); }", start)
                    pg.wait_for_function("() => window.celerisStudio.drawn > 0 && !window.celerisStudio.busy", timeout=timeout * 1000)
                    r = pg.evaluate("""async ([lines, s]) => {
                      const st = window.celerisStudio, M = st.movie;
                      await M.loadNow(lines);
                      const msg = await M.encode(s);
                      return {msg, last: M.state.last, renderer: st.scene.viewer.software ? 'software' : 'gpu'};
                    }""", [lines, dict(s, name=os.path.splitext(os.path.basename(out))[0] or "movie")])
                    got.update(r, flags=kind, page_errors=errs)
                    return
                except Exception as e:                   # noqa: BLE001 - the next flags, or the error
                    last = str(e)
                    if n_try == len(tries) - 1 or not any(w in last.lower() for w in ("webgl", "context", "shader", "gpu")):
                        raise RuntimeError(f"the movie failed: {last}") from None
                    say(f"the movie with the {kind} flags failed ({last.splitlines()[0][:200]}): trying the next")
                finally:
                    b.close()
            raise RuntimeError(f"the movie failed: {last}")
    try:
        _in_thread(run)
        n = len(glob_frames(fdir))
        if not n:
            raise RuntimeError("the page made no frames")
        enc = studio_movie.encoder()
        if not enc["encoder"]:
            if not keep:
                # (a folder of that name already there is left alone: the frames go to the next free name)
                dst = base_dst = os.path.splitext(out)[0] + "_frames"
                k = 2
                while os.path.exists(dst):
                    dst, k = f"{base_dst}_{k}", k + 1
                shutil.move(fdir, dst)
                fdir, keep = dst, True
            raise RuntimeError(f"no ffmpeg here ({n} frames kept in {fdir}): install ffmpeg or pip install imageio-ffmpeg")
        res = studio_movie.encode_dir(fdir, out, fps=s["fps"], quality=s["quality"],
                                      denoise=denoise if denoise is not None else mv.get("denoise"), log=say)
    finally:
        if not keep:
            shutil.rmtree(fdir, ignore_errors=True)
    last = got.get("last") or {}
    if info is not None:
        info.update(path=out, frames=res["frames"], width=s["width"], height=s["height"], fps=s["fps"], renderer=got.get("renderer"),
                    flags=got.get("flags"), traced=last.get("traced"), traced_frames=last.get("traced_frames"),
                    samples=last.get("samples"), ms_per_frame=last.get("ms_per_frame"),
                    render_s=last.get("seconds"), encoder=res["encoder"], codec=res["codec"], encode_s=res["seconds"], bytes=res["bytes"],
                    seconds=round(time.perf_counter() - t0, 1), page_errors=got.get("page_errors"), frames_dir=fdir if keep else None)
        if last.get("reason"):
            info.setdefault("warnings", []).append(f"ray tracing: {last['reason']} ({last.get('traced_frames', 0)} of {res['frames']} "
                                                   "frames path traced, the others by the regular renderer)")
    return out


def glob_frames(d: str) -> list:
    import glob
    return sorted(glob.glob(os.path.join(d, "frame_*.png")))


def cli(argv=None) -> int:
    """celeris render PROJECT [SPEC.json | JSON] [-o fig.png] [--width 3000] [--maps 48 ...] [--model 54] [--open]"""
    import argparse
    ap = argparse.ArgumentParser(prog="celeris render", description="A PNG of the dashboard's 3D view of maps and models "
                                 "(headless Chromium; needs: " + INSTALL + ")")
    ap.add_argument("project", nargs="?", help="the project folder")
    ap.add_argument("spec", nargs="?", default="", help="the view spec: a .json file or JSON text (see --help-spec)")
    ap.add_argument("-o", "--out", default="view.png")
    ap.add_argument("--width", type=int, default=0, help="default: a Studio scene's export width, else 1600")
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0, help="device pixels per CSS pixel (default: width / 1200 when wider)")
    ap.add_argument("--maps", nargs="*", default=None, help="map jobs or project paths (spec key maps)")
    ap.add_argument("--model", default=None, help="a model job (spec key model)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON", help="more spec keys, e.g. style=\"paper\" level='{\"sigma\": 3}'")
    ap.add_argument("--url", default=None, help="a running dashboard with this project open (default: a temporary one)")
    ap.add_argument("--browser", default="auto", choices=("auto", "gpu", "software"))
    ap.add_argument("--samples", type=int, default=0, help="path traced with this many samples (spec key raytrace)")
    ap.add_argument("--rt-quality", default=None, choices=viewspec.RT_QUALITY, help="path traced at this quality: "
                    "preview (32 samples), figure (128, denoised), poster (1024)")
    ap.add_argument("--open", action="store_true", help="open the view in a browser instead (serves until Ctrl-C)")
    ap.add_argument("--help-spec", action="store_true", help="list the view spec's keys")
    a = ap.parse_args(argv)
    if a.help_spec or not a.project:
        print(viewspec.help_text())
        return 0 if a.help_spec else 2
    kw = {}
    for s in a.set:
        k, _, v = s.partition("=")
        try:
            kw[k] = json.loads(v)
        except ValueError:
            kw[k] = v
    if a.maps is not None:
        kw["maps"] = a.maps
    if a.model:
        kw["model"] = a.model
    try:
        if a.open:
            print(view_url(a.project, a.spec or None, url=a.url, open_browser=True, **kw), flush=True)
            print("serving the view: Ctrl-C ends it", flush=True)
            while True:
                time.sleep(3600)
        info = {}
        p = render(a.project, a.spec or None, out=a.out, width=a.width or None, height=a.height or None, scale=a.scale or None,
                   url=a.url, browser=a.browser, info=info, log=lambda m: print(m, file=sys.stderr),
                   samples=a.samples or None, rt_quality=a.rt_quality, **kw)
    except KeyboardInterrupt:
        return 0
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{p} ({info.get('renderer')}, {info.get('seconds')} s)")
    return 0


class _CallableModule(types.ModuleType):
    """cel.render(...) = render.render(...); cel.render.view_url(...), cel.render.close() ..."""

    def __call__(self, project, spec=None, **kw):
        return render(project, spec, **kw)


sys.modules[__name__].__class__ = _CallableModule
