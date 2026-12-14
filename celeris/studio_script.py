# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Studio command scripts (docs/studio.md "Command scripts"; web/studioscript.js runs them in the page): text files of
Studio commands, one per line. Kept in the project's studio/ folder (studio/scripts/<name>.cxc by `save script NAME`;
any .cxc / .txt below studio/ is read), and the user's startup script (studio_startup.cxc in the user's Celeris folder,
CELERIS_CONFIG_DIR; off while studio_startup.off is next to it).

The server only reads and writes the text: the page runs each line through the Studio's command line, which knows
Studio commands alone (no shell, no Python). Paths are relative to the project and stay below its studio/ folder
(no '..', no absolute path, no link on the way); files of at most MAX_BYTES and MAX_LINES lines."""
import os
import re
import tempfile
import time
from . import pathmap

SCRIPT_DIR = "studio/scripts"
EXT = (".cxc", ".txt")
MAX_BYTES = 256 * 1024
MAX_LINES = 5000
NAME = re.compile(r"^[\w][\w .-]{0,79}$")
STARTUP = "studio_startup.cxc"
STARTUP_OFF = "studio_startup.off"


def check_text(text) -> str:
    """A script's text as stored: str, at most MAX_BYTES (UTF-8) and MAX_LINES lines, no NUL; line ends made \\n."""
    if not isinstance(text, str):
        raise ValueError("a script is text")
    if "\x00" in text:
        raise ValueError("a script is text (it holds a NUL byte)")
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError(f"a script of at most {MAX_BYTES // 1024} kB")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.count("\n") + 1 > MAX_LINES + 1:
        raise ValueError(f"a script of at most {MAX_LINES} lines")
    return text


def _no_links(root: str, path: str) -> None:
    """Every folder from the project's root down to path (and path) is not a link."""
    rel = os.path.relpath(path, root)
    cur = root
    for part in rel.split(os.sep):
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            raise ValueError(f"{os.path.relpath(cur, root)} is a link: scripts are read and written only in the "
                             "project's own studio/ folder")


def script_path(root: str, rel: str) -> str:
    """A project-relative path of a script ('studio/scripts/x.cxc', 'studio/x.txt') -> its absolute path; refused
    unless it lies below studio/ with a .cxc / .txt name, with no '..', no absolute path and no link on the way."""
    r = str(rel or "").strip().replace("\\", "/")
    if not r or r.startswith("/") or re.match(r"^[A-Za-z]:", r) or "\x00" in r:
        raise ValueError(f"{rel!r}: a path in the project's studio/ folder (studio/scripts/NAME.cxc)")
    parts = r.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"{rel!r}: no '..' or empty parts - a path in the project's studio/ folder")
    if parts[0] != "studio" or len(parts) < 2:
        raise ValueError(f"{rel!r}: scripts are read from the project's studio/ folder (studio/scripts/NAME.cxc)")
    if not parts[-1].lower().endswith(EXT):
        raise ValueError(f"{rel!r}: a script is a .cxc or .txt file")
    root = os.path.abspath(root)
    p = os.path.join(root, *parts)
    _no_links(root, p)
    real_studio = os.path.realpath(os.path.join(root, "studio"))
    if not os.path.realpath(p).startswith(real_studio + os.sep):
        raise ValueError(f"{rel!r}: outside the project's studio/ folder")
    return p


def name_path(root: str, name: str) -> str:
    """A script's name (save script NAME) -> studio/scripts/NAME.cxc (a .txt / .cxc given is kept)."""
    n = str(name or "").strip()
    if not n.lower().endswith(EXT):
        n += ".cxc"
    stem = n[:-4]
    if not NAME.match(stem) or ".." in stem:
        raise ValueError(f"script name {name!r}: letters, digits, space, '.', '_' and '-' (up to 80)")
    return script_path(root, f"{SCRIPT_DIR}/{n}")


def resolve(root: str, what: str) -> str:
    """`run X`: a project path below studio/ (studio/scripts/x.cxc), else a name in studio/scripts/ (x or x.cxc)."""
    w = str(what or "").strip().replace("\\", "/")
    if "/" in w:
        return script_path(root, w)
    p = name_path(root, w)
    if not os.path.exists(p) and not w.lower().endswith(EXT):
        t = script_path(root, f"{SCRIPT_DIR}/{w}.txt")
        if os.path.exists(t):
            return t
    return p


def read(root: str, what: str) -> dict:
    """{path (project-relative), name, text} of a script (see resolve)."""
    p = resolve(root, what)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no script {what!r} in the project's studio/ folder")
    if os.path.getsize(p) > MAX_BYTES:
        raise ValueError(f"{os.path.basename(p)}: larger than {MAX_BYTES // 1024} kB - a script is a short text")
    with open(p, encoding="utf-8", errors="replace") as fh:
        text = check_text(fh.read())
    return dict(path=os.path.relpath(p, os.path.abspath(root)).replace(os.sep, "/"), name=os.path.basename(p), text=text)


def _write(p: str, text: str) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".script-", suffix=".part", dir=os.path.dirname(p))   # (its own file, no link)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        pathmap.replace(tmp, p)                           # (a link at p is replaced, not written through)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save(root: str, name: str, text: str) -> dict:
    """studio/scripts/NAME.cxc written (replaced when it is there)."""
    text = check_text(text)
    p = name_path(root, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    _no_links(os.path.abspath(root), os.path.dirname(p))
    _write(p, text if text.endswith("\n") or not text else text + "\n")
    return dict(path=os.path.relpath(p, os.path.abspath(root)).replace(os.sep, "/"), name=os.path.basename(p),
                lines=sum(1 for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")))


def delete(root: str, what: str) -> bool:
    p = resolve(root, what)
    if not os.path.lexists(p):
        return False
    os.remove(p)
    return True


def listing(root: str) -> list:
    """The scripts of the project's studio/ folder and studio/scripts/: [{name, path, bytes, mtime}] (links left out)."""
    root = os.path.abspath(root)
    out = []
    for sub in ("studio", SCRIPT_DIR):
        d = os.path.join(root, *sub.split("/"))
        try:
            _no_links(root, d)
            names = sorted(os.listdir(d))
        except (OSError, ValueError):
            continue
        for f in names:
            p = os.path.join(d, f)
            if not f.lower().endswith(EXT) or f.startswith(".") or os.path.islink(p) or not os.path.isfile(p):
                continue
            st = os.stat(p)
            out.append(dict(name=f, path=f"{sub}/{f}", bytes=st.st_size, mtime=st.st_mtime))
    return out


# ---------------------------------------------------------------------------------------------- the startup script
def config_dir() -> str:
    return os.path.expanduser(os.environ.get("CELERIS_CONFIG_DIR") or os.path.join("~", ".config", "celeris"))


def startup() -> dict:
    """{path, text, on}: the user's startup script (text '' when there is none; on false when studio_startup.off is
    there or the file holds no command)."""
    d = config_dir()
    p = os.path.join(d, STARTUP)
    text = ""
    if os.path.isfile(p) and not os.path.islink(p):
        if os.path.getsize(p) > MAX_BYTES:
            raise ValueError(f"{p}: larger than {MAX_BYTES // 1024} kB - a script is a short text")
        with open(p, encoding="utf-8", errors="replace") as fh:
            text = check_text(fh.read())
    has = any(ln.strip() and not ln.lstrip().startswith("#") for ln in text.splitlines())
    return dict(path=p, text=text, on=has and not os.path.exists(os.path.join(d, STARTUP_OFF)),
                off=os.path.exists(os.path.join(d, STARTUP_OFF)))


def save_startup(text=None, on=None) -> dict:
    """The startup script's text replaced (text given; '' clears it) and / or turned on or off (studio_startup.off)."""
    d = config_dir()
    os.makedirs(d, exist_ok=True)
    if text is not None:
        text = check_text(text)
        p = os.path.join(d, STARTUP)
        if os.path.islink(p):
            raise ValueError(f"{p} is a link: it is left as it is")
        _write(p, text if text.endswith("\n") or not text else text + "\n")
    if on is not None:
        off = os.path.join(d, STARTUP_OFF)
        if on and os.path.lexists(off):
            os.remove(off)
        elif not on and not os.path.exists(off):
            with open(off, "w", encoding="utf-8") as fh:
                fh.write(f"the Studio's startup script is off (since {time.strftime('%Y-%m-%d %H:%M')}); "
                         "delete this file or type startup on\n")
    return startup()


def add_routes(r, project_of, refuse_view_only) -> None:
    """The routes on the Studio's router (studio_api.py): scripts listed, read, saved and deleted in the project's
    studio/ folder; the user's startup script read and saved."""
    from fastapi import Body, HTTPException

    def bad(fn):
        try:
            return fn()
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @r.get("/api/project/studio/scripts")
    def studio_scripts():
        prj = project_of()
        return dict(scripts=listing(prj.root))

    @r.get("/api/project/studio/script")
    def studio_script(path: str):
        """A script's text: path below the project's studio/ folder, or a name in studio/scripts/."""
        prj = project_of()
        return bad(lambda: read(prj.root, path))

    @r.post("/api/project/studio/script/save")
    def studio_script_save(body: dict = Body(...)):
        """{name, text}: studio/scripts/<name>.cxc (save script NAME)."""
        refuse_view_only("saving a script")
        prj = project_of()
        return bad(lambda: save(prj.root, body.get("name") or "", body.get("text")))

    @r.post("/api/project/studio/script/delete")
    def studio_script_delete(body: dict = Body(...)):
        refuse_view_only("deleting a script")
        prj = project_of()
        if not bad(lambda: delete(prj.root, body.get("path") or body.get("name") or "")):
            raise HTTPException(404, f"no script {body.get('path') or body.get('name')!r}")
        return dict(ok=True)

    @r.get("/api/project/studio/startup")
    def studio_startup():
        """The user's startup script: {path, text, on, off}."""
        return bad(startup)

    @r.post("/api/project/studio/startup/save")
    def studio_startup_save(body: dict = Body(...)):
        """{text?, on?}: the user's startup script replaced and / or turned on or off."""
        refuse_view_only("changing the startup script")
        on = body.get("on")
        if on is not None and not isinstance(on, bool):
            raise HTTPException(400, "on: true or false")
        return bad(lambda: save_startup(body.get("text"), on))
