# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Is the installed Python environment complete? Run by the installer in the environment's own Python
(`<env python> -I install_envcheck.py`): standard library only (packaging, or pip's copy of it, for markers when there).

uv (like pip) takes a package whose dist-info folder is there as installed. An install stopped while uv copied files
(a closed window, a lost connection) leaves dist-info folders whose package files are missing, and every later
`uv pip install` reports success over them (issue 5: matplotlib's metadata without matplotlib). Found here:
- broken: a file its RECORD lists is not there (sizes are not compared: healthy environments differ in INSTALLER,
  launchers, byte code, edited files), or its METADATA cannot be read (missing, empty, no Name / Version: uv stops on
  it). A dist-info without RECORD or INSTALLER is not broken by itself; editable installs are not checked.
- ours: the packages the installer itself installs: Celeris' requirements, transitively (markers evaluated, extras
  only where a requirement asks for them); torch_side: PyTorch's, transitively (installed from PyTorch's index).
The installer repairs only broken packages of ours; anything else (extras, seeded pip, the user's own) is left alone.

Prints JSON lines: {"result": ...} first, then {"importing": "celeris.cli"} and {"cli": {} or the import's failure}:
a crash while importing keeps the result and leaves the cli answer unknown."""
from __future__ import annotations

import csv
import glob
import importlib
import json
import os
import re
import site
import sys

_DIST_INFO = ".dist-info"

try:                                        # markers: packaging, else pip's copy (seeded pip), else none
    from packaging.markers import Marker as _Marker
except Exception:                           # noqa: BLE001 - any failure: try pip's copy
    try:
        from pip._vendor.packaging.markers import Marker as _Marker
    except Exception:                       # noqa: BLE001 - no marker evaluation: requirements with markers skipped
        _Marker = None


def norm(name: str) -> str:
    """A distribution name as PEP 503 compares it ("PyYAML" -> "pyyaml", "typing_extensions" -> "typing-extensions")."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _headers(path: str) -> dict | None:
    """METADATA's headers (Requires-Dist as a list); None when the file is missing, empty or has no Name / Version."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read().split("\n\n", 1)[0]
    except OSError:
        return None
    out: dict = {"requires": []}
    for line in head.splitlines():
        k, sep, v = line.partition(":")
        if not sep or line[:1].isspace():
            continue
        k = k.strip().lower()
        if k == "requires-dist":
            out["requires"].append(v.strip())
        elif k in ("name", "version") and k not in out:
            out[k] = v.strip()
    return out if out.get("name") and out.get("version") else None


def parse_requirement(req: str) -> tuple[str, set, str]:
    """(normalized name, extras, marker) of a Requires-Dist value."""
    body, _, marker = req.partition(";")
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[([^\]]*)\])?", body)
    if not m:
        return "", set(), marker.strip()
    extras = {norm(e.strip()) for e in (m.group(3) or "").split(",") if e.strip()}
    return norm(m.group(1)), extras, marker.strip()


def marker_holds(marker: str, extras: set) -> bool:
    """A requirement's marker for this Python, with the extras asked for; False when it cannot be evaluated."""
    if not marker:
        return True
    if _Marker is None:
        return False
    try:
        m = _Marker(marker)
        return any(m.evaluate({"extra": e}) for e in (extras or {""}))
    except Exception:                       # noqa: BLE001 - an odd marker: not ours
        return False


def site_dirs() -> list[str]:
    """This Python's site-packages folders (the environment's: -I leaves out the user's)."""
    return [d for d in dict.fromkeys(site.getsitepackages()) if os.path.isdir(d)]


def _editable(info: str) -> bool:
    try:
        with open(os.path.join(info, "direct_url.json"), encoding="utf-8") as f:
            return bool((json.load(f).get("dir_info") or {}).get("editable"))
    except (OSError, ValueError, AttributeError):
        return False


_BOOKKEEPING = ("INSTALLER", "REQUESTED", "direct_url.json")   # an installer's notes in a dist-info, not the package's
_IMPORTABLE = (".py", ".so", ".pyd")         # (a missing .pyi, .txt or header is no module)


def _modules(parts: list[str]) -> list[str]:
    """The module an importable file inside site-packages is, and its parent packages ("a/b/c.cpython-312.so" -> a,
    a.b, a.b.c); [] for any other file."""
    if not parts[-1].endswith(_IMPORTABLE):
        return []
    names = parts[:-1] + [parts[-1].split(".")[0]]
    if names[-1] == "__init__":
        names = names[:-1]
    return [".".join(names[:i]) for i in range(1, len(names) + 1)]


def _record(site_dir: str, record: str) -> tuple[int, list[str], list[str], list[str]]:
    """(files listed, files missing, top-level names, modules of the missing files and their parent packages) of a
    RECORD; nothing when it cannot be read."""
    try:
        with open(record, newline="", encoding="utf-8", errors="replace") as f:
            rows = list(csv.reader(f))
    except (OSError, csv.Error):
        return 0, [], [], []
    listed, missing, tops, modules = 0, [], [], set()
    for row in rows:
        if not row or not row[0]:
            continue
        rel = row[0].replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        path = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(site_dir, *rel.split("/")))
        if os.path.isabs(rel):             # (inside site-packages: as a relative entry)
            under = os.path.relpath(path, site_dir).replace("\\", "/") if _under(path, site_dir) else ""
            rel = under or rel
        parts = rel.split("/")
        if rel.endswith(".pyc") or "__pycache__" in parts:
            continue                       # byte code: Python writes it again
        if len(parts) > 1 and parts[-2].endswith(_DIST_INFO) and parts[-1] in _BOOKKEEPING:
            continue                       # (uv writes INSTALLER after the files: no sign of a package's files)
        inside = not os.path.isabs(rel) and parts[0] not in ("..", "") and not parts[0].endswith((_DIST_INFO, ".data"))
        listed += 1
        if len(parts) > 1 and inside:
            tops.append(parts[0])
        elif len(parts) == 1:
            tops.append(parts[0].split(".")[0])
        if not os.path.exists(path):        # (a link whose target is gone is missing too)
            missing.append(rel)
            if inside:
                modules.update(_modules(parts))
    return listed, missing, tops, sorted(modules)


def _under(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(folder)]) == os.path.abspath(folder)
    except ValueError:                     # (another drive)
        return False


def cache_requires(cache: str | None) -> dict:
    """{name: {dist-info folder name: Requires-Dist}} of every unpacked wheel in uv's cache
    (archive-v*/<id>/<name>-<version>.dist-info): the requirements of a package whose installed dist-info cannot be
    read, or is not there yet (an install stopped in uv)."""
    out: dict[str, dict] = {}
    if not cache:
        return out
    for info in sorted(glob.glob(os.path.join(glob.escape(cache), "archive-v*", "*", "*" + _DIST_INFO))):
        head = _headers(os.path.join(info, "METADATA"))
        if head:
            out.setdefault(norm(head["name"]), {}).setdefault(os.path.basename(info), head["requires"])
    return out


def _from_cache(cached: dict | None, name: str, entry: str | None, union: bool) -> list[str]:
    """Cached requirements of name: its installed version's (entry: the dist-info folder name) when that one is
    installed; else those of every cached version (union) or those all cached versions share (not union: pandas 2
    requires pytz, pandas 3 only with an extra, so pytz is not taken as required)."""
    versions = (cached or {}).get(name) or {}
    if entry and entry in versions:
        return list(versions[entry])
    if not versions or (entry and not union):
        return []
    lists = list(versions.values())
    if union:
        return list(dict.fromkeys(r for reqs in lists for r in reqs))
    return [r for r in lists[0] if all(r in reqs for reqs in lists[1:])]


def distributions(dirs: list[str] | None = None) -> list[dict]:
    """Every dist-info folder: {name, dist_info, requires, editable, unreadable, missing, listed, tops}."""
    dists = []
    for d in site_dirs() if dirs is None else dirs:
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            continue
        for entry in entries:
            path = os.path.join(d, entry)
            if not entry.endswith(_DIST_INFO) or entry.startswith(".") or not os.path.isdir(path):
                continue                   # (a "._x.dist-info" AppleDouble file on a FAT drive is no folder)
            head = _headers(os.path.join(path, "METADATA"))
            name = norm(head["name"] if head else entry[:-len(_DIST_INFO)].rsplit("-", 1)[0])
            editable = _editable(path)
            listed, missing, tops, modules = (0, [], [], []) if editable else _record(d, os.path.join(path, "RECORD"))
            if not editable and (not listed or (not tops and os.path.isfile(os.path.join(path, "top_level.txt")))):
                # no RECORD, or one cut short before any file of the package (its top_level.txt names them)
                tops, gone = _unrecorded_tops(d, path, name)
                missing, modules = missing + [g for g in gone if g not in missing], sorted(set(modules) | set(gone))
            dists.append({"name": name, "dist_info": os.path.abspath(path), "requires": head["requires"] if head else [],
                          "version": head["version"] if head else "", "editable": editable, "unreadable": head is None,
                          "missing": missing, "listed": listed, "tops": sorted(set(tops)), "modules": modules})
    return dists


def _unrecorded_tops(site_dir: str, info: str, name: str) -> tuple[list[str], list[str]]:
    """A dist-info without a readable RECORD: (its top-level modules, the ones not in site-packages). From its
    top_level.txt, else its name as a module ("typing-extensions" -> typing_extensions; a package whose module is
    named otherwise is then taken as broken: reinstalling one of ours rewrites its RECORD, nothing else is touched)."""
    try:
        with open(os.path.join(info, "top_level.txt"), encoding="utf-8", errors="replace") as f:
            tops = [t.strip() for t in f if t.strip() and not t.strip().startswith("_")]
    except OSError:
        tops = [name.replace("-", "_")]

    def there(top: str) -> bool:
        base = os.path.join(site_dir, *top.split("/"))
        return (os.path.isdir(base) and bool(os.listdir(base))) or any(os.path.isfile(base + ext) for ext in (".py", ".pyd", ".so")) or bool(
            glob.glob(glob.escape(base) + ".*.so") or glob.glob(glob.escape(base) + ".*.pyd"))
    gone = [t for t in tops if not there(t)]
    return tops, gone


def closure(start: str, by_name: dict, requires: list[str] | None = None, cached: dict | None = None,
            union: bool = False) -> set:
    """The names start requires, transitively (itself included), as a resolver installs them for this Python.
    requires: start's requirements given (Celeris' pyproject.toml: its dist-info comes last in an install, so a
    stopped first install has none). cached: cache_requires, for a package not installed or unreadable (_from_cache;
    union: every cached version's requirements, for a set that must not miss any)."""
    seen: dict[str, set] = {}
    todo = [(norm(start), set())]
    if requires is not None:
        seen[norm(start)] = set()
        todo = []
        for req in requires:
            rname, rextras, marker = parse_requirement(req)
            if rname and marker_holds(marker, set()):
                todo.append((rname, rextras))
    while todo:
        name, extras = todo.pop()
        if name in seen and extras <= seen[name]:
            continue
        seen[name] = seen.get(name, set()) | extras
        d = by_name.get(name)
        reqs = (d["requires"] if d is not None and not d["unreadable"] else
                _from_cache(cached, name, os.path.basename(d["dist_info"]) if d is not None else None, union))
        for req in reqs:                   # (unknown requirements: not followed)
            rname, rextras, marker = parse_requirement(req)
            if rname and marker_holds(marker, seen[name]):
                todo.append((rname, rextras))
    return set(seen)


def _why(d: dict) -> str:
    if d["unreadable"]:
        return "its METADATA file is missing or cannot be read"
    if d["missing"] and (not d["listed"] or set(d["missing"]) <= set(d["modules"])):
        return f"its file list (RECORD) and its module {d['missing'][0]} are missing"
    if d["missing"]:
        return f"{len(d['missing'])} of its {d['listed']} files are missing (for example {d['missing'][0]})"
    return ""


def project_requires(pyproject: str) -> list[str] | None:
    """[project] dependencies of a pyproject.toml; None when it cannot be read."""
    try:
        import tomllib
        with open(pyproject, "rb") as f:
            deps = tomllib.load(f).get("project", {}).get("dependencies")
    except Exception:                       # noqa: BLE001 - unreadable: Celeris' dist-info instead
        return None
    return [str(d) for d in deps] if isinstance(deps, list) else None


def torch_build(dirs: list[str] | None = None) -> str:
    """PyTorch's own version string from torch/version.py, read as text ("2.10.0+cu128": PyPI wheels' metadata says
    "2.10.0"); "" when there is none."""
    for d in site_dirs() if dirs is None else dirs:
        try:
            with open(os.path.join(d, "torch", "version.py"), encoding="utf-8", errors="replace") as f:
                m = re.search(r"^__version__\s*(?::\s*str\s*)?=\s*['\"]([^'\"]+)['\"]", f.read(), re.M)
        except OSError:
            continue
        if m:
            return m.group(1)
    return ""


def check(dirs: list[str] | None = None, pyproject: str | None = None, cache: str | None = None) -> dict:
    """pyproject: the app's pyproject.toml, the root of what the installer installs (else Celeris' dist-info); cache:
    uv's cache, for the requirements of dist-infos uv cannot read."""
    dists = distributions(dirs)
    by_name = {d["name"]: d for d in dists}
    cached = cache_requires(cache)
    requires = project_requires(pyproject) if pyproject else None
    ours = (closure("celeris", by_name, requires, cached) if requires is not None
            else closure("celeris", by_name, cached=cached) if "celeris" in by_name else set())
    torch = by_name.get("torch")
    torch_known = bool(torch) and (not torch["unreadable"]
                                   or os.path.basename(torch["dist_info"]) in cached.get("torch", {}))
    broken = [{"name": d["name"], "dist_info": d["dist_info"], "why": _why(d), "unreadable": d["unreadable"],
               "tops": d["tops"], "modules": d["modules"], "listed": d["listed"]}
              for d in dists if not d["editable"] and _why(d)]
    # torch_side: what PyTorch may require (every cached version's requirements when its own cannot be read): these
    # are installed again only from PyTorch's index, never by the Celeris step
    return {"dists": sorted(by_name), "editable": sorted(d["name"] for d in dists if d["editable"]),
            "unrecorded": sorted(d["name"] for d in dists if not d["editable"] and not d["listed"]),
            "versions": {**{d["name"]: d["version"] for d in dists if d["version"]},
                         **({"torch": tb} if (tb := torch_build(dirs)) else {})},   # (also without dist-info)
            "unrecorded_tops": {d["name"]: d["tops"] for d in dists if not d["editable"] and not d["listed"]},
            "ours": sorted(ours), "broken": broken, "torch_known": torch_known,
            "torch_side": sorted(closure("torch", by_name, cached=cached, union=True))}


def _missing_module(e: BaseException) -> str:
    """The module a ModuleNotFoundError names, also one re-raised inside another ImportError (pandas: "Unable to
    import required dependencies: dateutil: No module named 'dateutil'"); "" for any other failure (a loader error)."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, ModuleNotFoundError) and getattr(e, "name", None):
            return e.name
        if isinstance(e, ImportError):
            m = re.search(r"No module named '([\w.]+)'", str(e))
            if m:
                return m.group(1)
            # a module file gone from a package being imported ("cannot import name 'storage' from partially
            # initialized module 'torch'"): torch.storage, which only a broken package's missing files can own
            m = re.search(r"cannot import name '(\w+)' from (?:partially initialized module )?'([\w.]+)'", str(e))
            if m:
                return f"{m.group(2)}.{m.group(1)}"
        e = e.__cause__ or e.__context__
    return ""


def import_cli(module: str = "celeris.cli") -> dict:
    """{} when module imports, else {error, missing}: missing = the module a ModuleNotFoundError names ("nvidia.cudnn")."""
    try:
        importlib.import_module(module)
    except BaseException as e:             # noqa: BLE001 - any failure is the answer, also SystemExit from a module
        return {"error": f"{type(e).__name__}: {e}"[:300], "missing": _missing_module(e)}
    return {}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    pyproject = argv[argv.index("--pyproject") + 1] if "--pyproject" in argv[:-1] else None
    cache = argv[argv.index("--cache") + 1] if "--cache" in argv[:-1] else None
    print(json.dumps({"result": check(pyproject=pyproject, cache=cache)}), flush=True)
    if "--no-imports" not in argv:
        print(json.dumps({"importing": "celeris.cli"}), flush=True)
        print(json.dumps({"cli": import_cli()}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
