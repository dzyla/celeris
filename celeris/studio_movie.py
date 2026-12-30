# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Movies of the Studio (web/studiomovie.js; docs/studio.md "Movies"): frames (PNG) in, a video out. The encoder is
ffmpeg - the one on the PATH, else the one the optional imageio-ffmpeg package carries - writing H.264 (libx264, yuv420p,
+faststart) into an MP4, or VP9 into a WebM; without either the page encodes in the browser (WebCodecs / MediaRecorder,
WebM) and cel.render.movie leaves the frames as PNGs.

    info = encoder()                                     # {encoder, exe, version, h264, vp9} or {encoder: None}
    encode_dir(frames_dir, "turn.mp4", fps=30, quality="high", denoise="temporal")

The dashboard's routes (studio_api.py) keep a movie's frames in studio/movies/.frames/<id>/ until it is encoded into
studio/movies/<name>.mp4 (a view-only server: its own work folder, and the page's browser encoder instead). A failed
encode keeps the frames (marked FAILED, kept KEEP_FAILED_S): the page names each render by a key of what decides its
pixels (script, start, size, tracing), and begin with that key reopens the kept folder and lists the frames it holds, so
encoding again re-encodes them and a render the page or the server did not finish goes on from where it stopped
(open_movie); a render stopped by an error is marked the same way (cancel with keep)."""
from __future__ import annotations

import glob
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from . import pathmap

try:                                                # (a module-level name: the frame route's annotation is resolved here)
    from starlette.requests import Request
except ImportError:                                 # pragma: no cover - the dashboard needs it anyway
    Request = None

MOVIES = "studio/movies"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
ID = re.compile(r"^[0-9a-f]{16}$")
KEY = re.compile(r"^[0-9a-f]{8,64}$")         # a render's key (the page's hash of what decides its frames)
FRAME = re.compile(r"^frame_(\d{5})\.png$")
FAILED = "encode_failed.json"                  # in a frame folder whose encode failed: kept longer, reopened by its key
KEEP_S = 86400                                 # a frame folder of ours untouched this long is dropped (begin) ...
KEEP_FAILED_S = 7 * 86400                      # ... one whose encode failed, after this long
BUSY_S = 600                                   # a folder written to this recently (and not marked) is a render going on
                                               # (a path-traced frame can take minutes): not reopened
MAX_FRAMES = 20000
MAX_FRAME_BYTES = 64 << 20
# libx264's constant rate factor per quality (lower: better; 18 is visually lossless for most content), VP9's crf
CRF = {"high": 16, "medium": 21, "low": 27}
VP9_CRF = {"high": 24, "medium": 31, "low": 38}
_cache: dict = {}
_claim = threading.Lock()                       # (open_movie: one request at a time picks and claims a kept folder)


def encoder(refresh: bool = False) -> dict:
    """The ffmpeg found here: {encoder: 'ffmpeg' (the PATH's) | 'imageio-ffmpeg' | None, exe, version, h264, vp9}."""
    if _cache and not refresh:
        return dict(_cache)
    exe, how = shutil.which("ffmpeg"), "ffmpeg"
    if not exe:
        try:
            import imageio_ffmpeg
            exe, how = imageio_ffmpeg.get_ffmpeg_exe(), "imageio-ffmpeg"
        except Exception:                              # noqa: BLE001 - not installed, or no binary for this platform
            exe = None
    out = {"encoder": None, "exe": None, "version": "", "h264": False, "vp9": False}
    if exe:
        try:
            v = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True, text=True, timeout=20).stdout.splitlines()
            e = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
            out.update(encoder=how, exe=exe, version=(v[0] if v else "").replace("ffmpeg version ", "").split(" Copyright")[0],
                       h264=" libx264 " in e, vp9=" libvpx-vp9 " in e, mpeg4=" mpeg4 " in e)
        except (OSError, subprocess.SubprocessError):
            pass
    _cache.clear()
    _cache.update(out)
    return dict(out)


def _args(fmt: str, quality: str, info: dict) -> tuple:
    """ffmpeg's codec arguments for a format and quality -> (args, codec name)."""
    q = quality if quality in ("high", "medium", "low", "lossless") else "high"
    if fmt == "webm":
        if not info.get("vp9"):
            raise RuntimeError("this ffmpeg has no VP9 encoder (libvpx-vp9): ask for an MP4")
        if q == "lossless":
            return ["-c:v", "libvpx-vp9", "-lossless", "1", "-pix_fmt", "yuv444p"], "VP9 lossless"
        return ["-c:v", "libvpx-vp9", "-crf", str(VP9_CRF[q]), "-b:v", "0", "-row-mt", "1", "-pix_fmt", "yuv420p"], f"VP9 crf {VP9_CRF[q]}"
    if info.get("h264"):
        if q == "lossless":                           # (yuv444p, qp 0: exact, but few players take it)
            return ["-c:v", "libx264", "-preset", "slow", "-qp", "0", "-pix_fmt", "yuv444p"], "H.264 lossless (yuv444p)"
        return (["-c:v", "libx264", "-preset", "slow", "-crf", str(CRF[q]), "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
                f"H.264 crf {CRF[q]}")
    if info.get("mpeg4"):                             # (an ffmpeg built without libx264)
        return ["-c:v", "mpeg4", "-q:v", {"high": "2", "medium": "4", "low": "7"}.get(q, "2"), "-pix_fmt", "yuv420p"], "MPEG-4 part 2"
    raise RuntimeError("this ffmpeg has no H.264 encoder (libx264)")


def encode_dir(frames: str, out: str, fps: float = 30, quality: str = "high", fmt: str | None = None,
               denoise: str | None = None, log=None) -> dict:
    """frames/frame_00000.png ... -> out (.mp4: H.264, .webm: VP9). denoise 'temporal': ffmpeg's atadenoise (adaptive
    temporal averaging: a pixel is averaged with the neighbouring frames' where they agree within its thresholds, so the
    path tracer's left-over noise steadies and moving edges stay). Odd sizes are padded by a pixel (yuv420p). Returns
    {path, bytes, frames, encoder, codec, seconds}."""
    info = encoder()
    if not info["encoder"]:
        raise RuntimeError("no ffmpeg here: install it (apt install ffmpeg, conda install ffmpeg) or pip install imageio-ffmpeg")
    files = sorted(glob.glob(os.path.join(frames, "frame_*.png")))
    if not files:
        raise ValueError("no frames to encode")
    fmt = (fmt or os.path.splitext(out)[1].lstrip(".") or "mp4").lower()
    if fmt not in ("mp4", "webm"):
        raise ValueError(f"format {fmt}: mp4 or webm")
    codec_args, codec = _args(fmt, quality, info)
    n = len(files)
    missing = [i for i in range(n) if not os.path.isfile(os.path.join(frames, f"frame_{i:05d}.png"))]
    if missing:
        raise ValueError(f"frames missing: {missing[:5]} (of {n})")
    vf = ["pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    if denoise == "temporal":
        vf.insert(0, "atadenoise=0a=0.02:0b=0.04:1a=0.02:1b=0.04:2a=0.02:2b=0.04:s=5")
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    tmp = out + ".part." + fmt
    cmd = [info["exe"], "-hide_banner", "-loglevel", "error", "-y", "-framerate", f"{float(fps):g}", "-i",
           os.path.join(frames, "frame_%05d.png"), "-vf", ",".join(vf), *codec_args, "-r", f"{float(fps):g}", tmp]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=max(600, 2 * n))
    if r.returncode != 0 or not os.path.isfile(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError(f"ffmpeg failed: {(r.stderr or '').strip()[-600:]}")
    pathmap.replace(tmp, out)
    res = {"path": out, "bytes": os.path.getsize(out), "frames": n, "encoder": f"{info['encoder']} {info['version']}".strip(),
           "codec": codec + (", temporal denoise (atadenoise)" if denoise == "temporal" else ""), "seconds": round(time.perf_counter() - t0, 2)}
    if log:
        log(f"encoded {n} frames into {out} ({res['codec']}, {res['seconds']} s)")
    return res


# ------------------------------------------------------------------ the dashboard's movies (studio_api.py)
def movies_dir(root: str) -> str:
    return os.path.join(root, MOVIES)


def _frames_of(base: str, mid: str) -> str:
    if not ID.match(str(mid or "")):
        raise ValueError("not a movie id")
    return os.path.join(base, ".frames", mid)


MARK = ".celeris_movie"         # in a frame folder begin made: the only folders _drop removes (its text: {key})


def _ours(d: str) -> bool:
    """A frame folder begin made: a real folder (no link) named by a movie id holding MARK."""
    return bool(ID.match(os.path.basename(d))) and os.path.isdir(d) and not os.path.islink(d) \
        and os.path.isfile(os.path.join(d, MARK))


def _drop(d: str) -> None:
    """A frame folder removed only when begin made it (_ours). Anything else under .frames (another program's folder,
    a link) is never removed."""
    if _ours(d):
        shutil.rmtree(d, ignore_errors=True)


def _key_of(d: str) -> str:
    try:
        with open(os.path.join(d, MARK), encoding="utf-8") as fh:
            k = str((json.loads(fh.read() or "{}") or {}).get("key") or "")
    except (OSError, ValueError, AttributeError):
        return ""
    return k if KEY.match(k) else ""


def frames_in(d: str) -> list:
    """The frame numbers a frame folder holds (frame_00000.png ...), sorted."""
    try:
        return sorted(int(m.group(1)) for m in map(FRAME.match, os.listdir(d)) if m)
    except OSError:
        return []


def _sweep(root: str) -> None:
    """Frame folders of ours untouched for KEEP_S dropped (a render the page never finished), those whose encode failed
    after KEEP_FAILED_S."""
    now = time.time()
    for d in glob.glob(os.path.join(root, "*")):
        try:
            keep = KEEP_FAILED_S if os.path.isfile(os.path.join(d, FAILED)) else KEEP_S
            if now - os.path.getmtime(d) > keep:
                _drop(d)
        except OSError:
            pass


def begin(base: str, key: str = "") -> str:
    """A new movie's frame folder under base (studio/movies, or a view-only server's work folder) -> its id; key: the
    render's key (KEY), kept in its mark for open_movie. Old frame folders of ours are dropped first (_sweep)."""
    root = os.path.join(base, ".frames")
    os.makedirs(root, exist_ok=True)
    _sweep(root)
    mid = secrets.token_hex(8)
    os.makedirs(os.path.join(root, mid))
    with open(os.path.join(root, mid, MARK), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": key}) if key and KEY.match(key) else "")
    return mid


def kept(base: str, key: str) -> dict | None:
    """The kept frame folder of an earlier render with this key - its encode failed, or the page or the server stopped
    before the end - as {id, have (frame numbers), failed (the encode's error or '')}; the one holding most frames.
    None without one. A folder written to in the last BUSY_S seconds (and not failed) is another page's render going
    on: not taken."""
    if not KEY.match(str(key or "")):
        return None
    now, best = time.time(), None
    for d in glob.glob(os.path.join(base, ".frames", "*")):
        if not _ours(d) or _key_of(d) != key:
            continue
        fail = ""
        try:
            with open(os.path.join(d, FAILED), encoding="utf-8") as fh:
                fail = str(json.load(fh).get("error") or "encode failed")
        except (OSError, ValueError, AttributeError):
            try:
                if now - os.path.getmtime(d) < BUSY_S:
                    continue
            except OSError:
                continue
        have = frames_in(d)
        if best is None or len(have) > len(best["have"]):
            best = dict(id=os.path.basename(d), have=have, failed=fail)
    return best


def open_movie(base: str, key: str = "") -> dict:
    """A render's frame folder: the kept one of its key (kept) - its failure mark removed, so it reads as going on
    again -, else a new one (begin). Returns {id, have (frame numbers already there: not to be rendered again),
    reused (how many), failed (the earlier encode's error, or '')}."""
    root = os.path.join(base, ".frames")
    os.makedirs(root, exist_ok=True)
    _sweep(root)
    with _claim:                                      # (two pages asking at once: the second finds it busy)
        k = kept(base, key) if key else None
        if k is None:
            return dict(id=begin(base, key), have=[], reused=0, failed="")
        d = os.path.join(root, k["id"])
        try:
            os.remove(os.path.join(d, FAILED))
        except OSError:
            pass
        os.utime(d)
    return dict(k, reused=len(k["have"]))


def _mark(d: str, error: str, **info) -> None:
    """A frame folder marked as stopped by an error (FAILED): kept KEEP_FAILED_S, reopened at once by its key."""
    try:
        tmp = os.path.join(d, FAILED) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(dict(info, error=str(error), time=time.time()), fh)
        pathmap.replace(tmp, os.path.join(d, FAILED))
    except OSError:
        pass


def add_frame(base: str, mid: str, i: int, data: bytes) -> int:
    d = _frames_of(base, mid)
    if not os.path.isdir(d):
        raise ValueError("no such movie (begin first)")
    i = int(i)
    if not 0 <= i < MAX_FRAMES:
        raise ValueError(f"frame {i}: 0 - {MAX_FRAMES - 1}")
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > MAX_FRAME_BYTES:
        raise ValueError("a frame is a PNG of at most 64 MB")
    p = os.path.join(d, f"frame_{i:05d}.png")
    with open(p + ".tmp", "wb") as fh:
        fh.write(data)
    pathmap.replace(p + ".tmp", p)
    return len(data)


def finish(base: str, mid: str, name: str, fps: float = 30, quality: str = "high", fmt: str = "mp4",
           denoise: str | None = None) -> dict:
    """The frames of movie `mid` -> base/<name>.<fmt>: the frames dropped after a good encode, kept (marked FAILED) after
    a failed one - the error then says so."""
    if not NAME.match(str(name or "")):
        raise ValueError("a movie's name: letters, digits, _ . - (at most 80)")
    if not 1 <= float(fps) <= 120:
        raise ValueError("framerate 1 - 120")
    d = _frames_of(base, mid)
    if not os.path.isdir(d):
        raise ValueError("no such movie")
    fmt = (fmt or "mp4").lower()
    out = os.path.join(base, f"{name}.{fmt}")
    try:
        res = encode_dir(d, out, fps=fps, quality=quality, fmt=fmt, denoise=denoise if denoise == "temporal" else None)
    except Exception as e:                            # noqa: BLE001 - the frames kept (marked), the error passed on
        n = len(frames_in(d))
        _mark(d, str(e), name=name, fps=float(fps), quality=quality, format=fmt)
        msg = (f"{e}; the {n} rendered frames are kept on the server, and encoding the same movie again uses them "
               f"instead of rendering them anew")
        raise (type(e)(msg) if isinstance(e, (ValueError, RuntimeError)) else RuntimeError(msg)) from e
    _drop(d)
    return res


def cancel(base: str, mid: str, keep: str = "") -> bool:
    """A movie's frames dropped; keep (the error that stopped the render): kept instead, marked (_mark), for the next
    render of the same key to go on from."""
    d = _frames_of(base, mid)
    if keep:
        if _ours(d):
            _mark(d, keep[:600])
        return True
    _drop(d)
    return True


def add_routes(r, project_of, view_only: bool, workdir: str):
    """The movie routes on the Studio's router (studio_api.py): encoder, begin, frame, encode, cancel, file. A view-only
    server encodes nothing (writable false: the page encodes in the browser)."""
    from fastapi import Body, HTTPException

    def base_of(prj) -> str:
        return movies_dir(prj.root)

    def need_writable():
        if view_only:
            raise HTTPException(403, "this is a view-only server: movies are encoded in the browser")

    @r.get("/api/project/studio/movie/encoder")
    def movie_encoder():
        """Whether this server encodes movies: {encoder ('ffmpeg' | 'imageio-ffmpeg' | null), version, h264, vp9, writable}."""
        e = encoder()
        return {k: v for k, v in e.items() if k != "exe"} | {"writable": not view_only and bool(e["encoder"])}

    @r.post("/api/project/studio/movie/begin")
    async def movie_begin(body: dict = Body(default={})):
        """{key (optional): the render's key} -> {id, have, reused, failed}: the kept frames of an earlier render of that
        key reopened (open_movie), else a new movie."""
        need_writable()
        from anyio import to_thread
        prj = await to_thread.run_sync(project_of)
        key = str((body or {}).get("key") or "")
        if key and not KEY.match(key):
            raise HTTPException(400, "a render's key: 8 to 64 hexadecimal digits")
        return await to_thread.run_sync(lambda: open_movie(base_of(prj), key))

    @r.post("/api/project/studio/movie/frame")
    async def movie_frame(request: Request, id: str, i: int):
        """One frame (the body: a PNG) of movie `id` at index i (0-based)."""
        need_writable()
        from anyio import to_thread
        prj = await to_thread.run_sync(project_of)
        data, size = bytearray(), 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_FRAME_BYTES:
                raise HTTPException(413, "a frame larger than 64 MB")
            data += chunk
        try:
            n = await to_thread.run_sync(lambda: add_frame(base_of(prj), id, i, bytes(data)))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "bytes": n}

    @r.post("/api/project/studio/movie/encode")
    async def movie_encode(body: dict = Body(...)):
        """{id, name, fps, quality, format mp4 | webm, denoise temporal | off} -> studio/movies/<name>.<format>."""
        need_writable()
        from anyio import to_thread
        prj = await to_thread.run_sync(project_of)
        fmt = str(body.get("format") or "mp4").lower()
        try:
            res = await to_thread.run_sync(lambda: finish(base_of(prj), str(body.get("id") or ""), str(body.get("name") or ""),
                                                          float(body.get("fps") or 30), str(body.get("quality") or "high"), fmt,
                                                          body.get("denoise")))
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))
        name = os.path.basename(res["path"])
        from urllib.parse import quote
        return dict(res, path=prj.rel(res["path"]), url=f"/api/project/studio/movie/file?name={quote(name)}&project={quote(prj.root)}")

    @r.post("/api/project/studio/movie/cancel")
    async def movie_cancel(body: dict = Body(...)):
        """{id, keep (optional: the error that stopped the render)}: the frames dropped, or kept for the next render."""
        need_writable()
        from anyio import to_thread
        prj = await to_thread.run_sync(project_of)
        try:
            return {"ok": await to_thread.run_sync(lambda: cancel(base_of(prj), str(body.get("id") or ""),
                                                                  str(body.get("keep") or "")))}
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.get("/api/project/studio/movie/file")
    def movie_file(name: str):
        """A movie of the project (studio/movies/<name>), as a download."""
        from .filesend import SnapshotFileResponse, served
        prj = project_of()
        n = os.path.basename(str(name or ""))
        if not NAME.match(n) or not n.lower().endswith((".mp4", ".webm")):
            raise HTTPException(400, "a movie's file name (NAME.mp4 or NAME.webm)")
        p = os.path.join(base_of(prj), n)
        if not os.path.isfile(p) or os.path.islink(p):
            raise HTTPException(404, f"no movie {n}")
        p = served(prj.root, p)                       # (every folder on the way too: filesend.project_file)
        return SnapshotFileResponse(p, root=prj.root, media_type="video/mp4" if n.lower().endswith(".mp4") else "video/webm", filename=n)

    return r
