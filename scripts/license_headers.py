# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Licence header on every source file of the repository.
tests/test_license_headers.py keeps new files covered.

    python scripts/license_headers.py --check     # exit 1 and a list of the files without the header
    python scripts/license_headers.py --apply     # add it where missing (idempotent)
    python scripts/license_headers.py --list      # every file the header covers / skips, with the reason

Files: `git ls-files` (a tree without git, e.g. a `git archive` copy: every file under the root but caches / builds).
The header is HEADER rendered in the file's comment syntax (STYLE_BY_EXT, Dockerfiles, extensionless scripts by their
#! line). It goes after what must stay first - a UTF-8 BOM, a #! line, a Python encoding line, an HTML <!DOCTYPE>, a
YAML `---`, Dockerfile parser directives (# syntax=), a batch file's @echo off - and before everything else, so a Python
module docstring stays the first statement (__doc__ unchanged). One blank line follows it; line endings follow the file.
Skipped, with the reason --list prints: files that carry any SPDX-License-Identifier already (celeris/modelh.py:
Apache-2.0), files under their own licence (SKIP_PATHS, from celeris/licenses/NOTICE), test fixtures (tests/data/),
licence files, generated files (GENERATED in the first lines), and every type not in the covered list (data, images,
fonts, Markdown / reStructuredText documents, git / docker ignore files).
--check also reports a header that differs from HEADER (the text was changed since): fix those by hand.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "celeris/__init__.py"   # always covered: its header marks a tree where the headers were applied

# The header (we may edit it; it is rendered per comment syntax by _render).
HEADER = """\
Copyright (c) 2026 Dawid Zyla. Part of Celeris.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root."""

SPDX = re.compile(r"(?mi)^(?:@?rem[ \t]+|[^\w\n]{0,8})SPDX-License-Identifier:[ \t]*(\S+)")   # (a comment line)
OURS = "PolyForm-Noncommercial-1.0.0"

STYLE_BY_EXT = {
    ".py": "hash", ".sh": "hash", ".ps1": "hash", ".yml": "hash", ".yaml": "hash", ".lsf": "hash", ".rb": "hash",
    ".toml": "hash", ".cfg": "hash", ".ini": "hash", ".command": "hash",
    ".js": "slash", ".css": "block", ".html": "html", ".tex": "percent", ".bat": "rem",
    # .erb: the style of the extension before it (script.sh.erb: hash, submit.yml.erb: hash, view.html.erb: html)
}
DOCKERFILE = re.compile(r"^(?:Dockerfile(?:\..+)?|.+\.[Dd]ockerfile)$")

# Files under a licence of their own (celeris/licenses/NOTICE); files that carry an SPDX line are skipped anyway.
SKIP_PATHS = {
    "celeris/modelh.py": "Apache-2.0 (celeris/licenses/NOTICE section 1); carries its own SPDX line",
}
SKIP_PREFIXES = {
    "celeris/licenses/": "licence texts and NOTICE",
    "tests/data/": "test fixtures (may be compared byte for byte)",
}
SKIP_NAMES = {"LICENSE", "NOTICE", "COPYING"}
GENERATED = re.compile(r"(?i)do not edit|@generated|auto-?generated")
HEAD_LINES = 20                                     # (an SPDX line counts this near the top, a generated marker in
GEN_LINES = 5                                       #  the first GEN_LINES)

_CODING = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")
_DOCKER_DIRECTIVE = re.compile(r"^#\s*(?:syntax|escape|check)\s*=", re.I)
_EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", "node_modules", ".claude", "runs",
                  "celeris_web", "_docs"}


# --------------------------------------------------------------------------------------------------- what a file is
def files(root: Path = ROOT) -> list[str]:
    """Repository files, relative, with "/" separators: git's list, or a walk when the tree is not a git work tree."""
    if (root / ".git").exists():
        try:
            out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True,
                                 timeout=60)
            return sorted(p for p in out.stdout.decode("utf-8").split("\0") if p and (root / p).is_file())
        except (OSError, subprocess.SubprocessError):
            pass
    found = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in _EXCLUDED_DIRS and not d.endswith(".egg-info")]
        rel = os.path.relpath(dp, root).replace(os.sep, "/")
        found += [f if rel == "." else f"{rel}/{f}" for f in fns]
    return sorted(found)


def style_of(rel: str, first_line: str = "") -> str | None:
    """Comment style of a file, or None when the header does not cover its type."""
    name = rel.rsplit("/", 1)[-1]
    if DOCKERFILE.match(name):
        return "hash"
    stem, ext = os.path.splitext(name)
    if ext == ".erb":
        return STYLE_BY_EXT.get(os.path.splitext(stem)[1])
    if ext:
        return STYLE_BY_EXT.get(ext)
    return "hash" if first_line.startswith("#!") else None       # (extensionless scripts: fake scheduler commands)


def _read(path: Path) -> str | None:
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def classify(rel: str, root: Path = ROOT) -> tuple[str, str]:
    """("cover", style) | ("ok", style) when it has our header | ("skip", reason) | ("outdated", style)."""
    name = rel.rsplit("/", 1)[-1]
    if rel in SKIP_PATHS:
        return "skip", SKIP_PATHS[rel]
    first = ""
    if not os.path.splitext(name)[1] and not DOCKERFILE.match(name):
        try:
            with open(root / rel, "rb") as fh:
                first = fh.read(2).decode("latin-1")
        except OSError:
            return "skip", "unreadable"
    style = style_of(rel, first)
    if style is None:
        return "skip", "type not covered"
    for pre, why in SKIP_PREFIXES.items():
        if rel.startswith(pre):
            return "skip", why
    if name in SKIP_NAMES or name.startswith(("LICENSE", "LICENCE")):
        return "skip", "licence file"
    text = _read(root / rel)
    if text is None:
        return "skip", "not UTF-8 text"
    lines = text.splitlines()
    ids = SPDX.findall("\n".join(lines[:HEAD_LINES]))
    if ids:
        if OURS not in ids:
            return "skip", f"carries its own SPDX line ({ids[0]})"
        header = _render(style, "\n")
        joint = header.replace("Dawid Zyla.", "Dawid Zyla and Eric Alcaide.")
        normalized = text.replace("\r\n", "\n")
        return ("ok", style) if header in normalized or joint in normalized else ("outdated", style)
    if GENERATED.search("\n".join(lines[:GEN_LINES])):
        return "skip", "generated (do-not-edit marker near the top)"
    return "cover", style


# ------------------------------------------------------------------------------------------------------ the header
def _render(style: str, nl: str) -> str:
    lines = HEADER.splitlines()
    if style == "hash":
        out = ["# " + x for x in lines]
    elif style == "slash":
        out = ["// " + x for x in lines]
    elif style == "percent":
        out = ["% " + x for x in lines]
    elif style == "rem":
        out = ["rem " + x for x in lines]
    elif style == "block":
        out = ["/*"] + [" * " + x for x in lines] + [" */"]
    elif style == "html":
        out = ["<!--"] + ["  " + x for x in lines] + ["-->"]
    else:
        raise ValueError(style)
    return nl.join(out) + nl


def _preamble(lines: list[str], style: str, rel: str) -> int:
    """How many leading lines stay before the header."""
    n = 0
    if lines and lines[0].startswith("#!"):
        n = 1
    if rel.endswith(".py") and n < len(lines) and n < 2 and _CODING.match(lines[n]):
        n += 1
    if n == 0 and lines:
        first = lines[0].strip()
        if style == "html" and first.lower().startswith("<!doctype"):
            n = 1
        elif style == "rem" and first.lower() in ("@echo off", "@echo on"):
            n = 1
        elif first == "---" and rel.endswith((".yml", ".yaml", ".yml.erb", ".yaml.erb")):
            n = 1
        elif DOCKERFILE.match(rel.rsplit("/", 1)[-1]):
            while n < len(lines) and _DOCKER_DIRECTIVE.match(lines[n]):
                n += 1
    return n


def with_header(text: str, style: str, rel: str) -> str:
    """text with the header put in (text without one)."""
    bom = "﻿" if text.startswith("﻿") else ""
    body = text[len(bom):]
    nl = "\r\n" if body.split("\n", 1)[0].endswith("\r") else "\n"
    lines = body.splitlines(keepends=True)
    k = _preamble([x.rstrip("\r\n") for x in lines], style, rel)
    pre, rest = "".join(lines[:k]), "".join(lines[k:])
    if pre and not pre.endswith("\n"):
        pre += nl
    sep = "" if not rest or rest.startswith(("\n", "\r\n")) else nl
    return bom + pre + _render(style, nl) + sep + rest


# ------------------------------------------------------------------------------------------------------------- main
def scan(root: Path = ROOT) -> dict[str, list]:
    out = {"cover": [], "ok": [], "outdated": [], "skip": []}
    for rel in files(root):
        kind, what = classify(rel, root)
        out[kind].append((rel, what))
    return out


def apply(root: Path = ROOT) -> list[str]:
    done = []
    for rel, style in scan(root)["cover"]:
        p = root / rel
        text = _read(p)
        new = with_header(text, style, rel)
        with open(p, "w", encoding="utf-8", newline="") as fh:
            fh.write(new)
        done.append(rel)
    return done


def applied(root: Path = ROOT) -> bool:
    """True once the headers are in this tree (the cut): SENTINEL carries the Celeris SPDX line in its first lines."""
    p = root / SENTINEL
    return p.exists() and f"SPDX-License-Identifier: {OURS}" in "".join(_read(p).splitlines(True)[:8])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="exit 1 and list the files without the header")
    g.add_argument("--apply", action="store_true", help="add the header where it is missing (idempotent)")
    g.add_argument("--list", action="store_true", help="every file with what the header does to it")
    ap.add_argument("--root", default=str(ROOT), help="tree to work on (default: this repository)")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    if a.apply:
        done = apply(root)
        by = {}
        for rel in done:
            by[_kind(rel)] = by.get(_kind(rel), 0) + 1
        print(f"header added to {len(done)} files: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
        return 0
    s = scan(root)
    if a.list:
        for kind in ("cover", "ok", "outdated", "skip"):
            for rel, what in s[kind]:
                print(f"{kind}\t{what}\t{rel}")
        return 0
    bad = [f"missing   {r}" for r, _ in s["cover"]] + [f"outdated  {r}" for r, _ in s["outdated"]]
    if bad:
        print(f"{len(bad)} files without the current licence header (python scripts/license_headers.py "
              "--apply adds a missing one):\n" + "\n".join(bad))
        return 1
    print(f"licence header: {len(s['ok'])} files carry it, {len(s['skip'])} skipped")
    return 0


def _kind(rel: str) -> str:
    name = rel.rsplit("/", 1)[-1]
    if DOCKERFILE.match(name):
        return "Dockerfile"
    stem, ext = os.path.splitext(name)
    if ext == ".erb":
        return os.path.splitext(stem)[1] + ".erb"
    return ext or "(script)"


if __name__ == "__main__":
    sys.exit(main())
