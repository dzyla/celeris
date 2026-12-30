# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a benchmark result file may record: settings and numbers, no paths or data-set names.

A path names a data set, a project or someone's directories; a result file keeps an anonymous case ID instead (the
mapping from case ID to source stays in private configuration). Benchmark scripts call `public_arguments(args)`;
existing result files are cleaned in place with

    python scripts/public_record.py RESULT.json ... [--case case_01]

which replaces every path-like string in "arguments" by "<private>", drops the output/profile paths and, with --case,
sets the record's case ID. Other path-like strings anywhere in the file are reported, not rewritten.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

PRIVATE = "<private>"
DROP = ("out", "profile")                       # where the script wrote its files: never a property of the result
_PATHLIKE = re.compile(r"[/\\]|^~|\.(star|cs|csg|mrcs?|py|json|ya?ml|txt|tiff?|eer|db)$", re.I)


# not paths: units ("0.870 A/px", "65 e/A2") and RELION project-relative job paths ("Class2D/job007/run.star": a
# RELION project's own layout, naming no data set, host or person)
_NOT_PATHS = re.compile(r"(?<![\w/])(?:[AÅ]/(?:px|pix|pixel)|e-?/[AÅ]\^?2)(?![\w/])|(?<![\w/.])(?:Import|MotionCorr|"
                        r"CtfFind|ManualPick|AutoPick|Extract|Class2D|Select|InitialModel|Class3D|Refine3D|MaskCreate|"
                        r"PostProcess|CtfRefine|Polish|LocalRes|JoinStar|Subtract|External|MultiBody)/job\d{3}/\S*")


# web addresses ("https://host/page"): in a record's results a public source, such as a price quote, not a place on a
# machine (pathlike(web=True), as leftovers reads them); a script's argument that is one stays <private> (a dashboard
# or service address names a host)
_WEB = re.compile(r"\bhttps?://[^\s\"'<>()]+")


def public_web(url):
    """A web address of a public site: a dotted host name that is no IP address, localhost or .local name, no port, no
    user or password, and no path in its query ("?root=/srv/x"). Any other address names a machine or a place on one."""
    from urllib.parse import parse_qsl, urlsplit
    try:
        u = urlsplit(url)
        host, port = (u.hostname or "").lower().rstrip("."), u.port     # ("localhost." is localhost)
    except ValueError:
        return False
    if "[" in u.netloc or port is not None or u.username or u.password:    # an IP literal in brackets, a port, a login
        return False
    ipv4 = r"(?:0x[\da-f]*|\d+)(?:\.(?:0x[\da-f]*|\d+))*"           # (an IPv4 address, also written in hex: 0x7f.0.0.1)
    if "." not in host or host.endswith((".local", ".localhost")) or re.fullmatch(ipv4, host):
        return False
    vals = [v for kv in parse_qsl(u.query, keep_blank_values=True) for v in kv] or [u.query]
    data = r"\.(?:mrcs?|star|cs|csg|eer|tiff?|map|npy|h5|db)$"     # (a data file named in the query: data/run.mrc)
    return not any(re.match(r"[/\\]|~[\w.-]*/|[A-Za-z]:[\\/]|\.\.?[/\\]", v) or re.search(data, v, re.I) for v in vals)


def pathlike(value, web=False):
    """A path or file name; a slash with spaces either side is prose ("+1 / +2 / -3"), not a path, nor are units
    (A/px) and RELION project-relative job paths (_NOT_PATHS); with web, nor are addresses of public sites (public_web;
    an address of a machine, with a port or with a path in its query still counts)."""
    if not isinstance(value, str):
        return False
    if web:
        value = _WEB.sub(lambda m: " " if public_web(m.group(0)) else m.group(0), value)
    return bool(_PATHLIKE.search(re.sub(r"\s/\s", " ", _NOT_PATHS.sub(" ", value))))


def public_arguments(args, case=None):
    """argparse arguments (Namespace or dict) with paths replaced and output locations dropped."""
    items = vars(args) if not isinstance(args, dict) else args
    out = {}
    for key, value in items.items():
        if key in DROP or key == "case":
            continue
        if isinstance(value, (list, tuple)):
            value = [PRIVATE if pathlike(v) else v for v in value]
        elif pathlike(value):
            value = PRIVATE
        out[key] = value
    if case is not None:
        out = dict(case=case, **out)
    return out


def leftovers(record, where=""):
    """Path-like strings outside "arguments": (location, value) pairs to check before the record is published."""
    found = []
    if isinstance(record, dict):
        for key, value in record.items():
            if not (where == "" and key == "arguments"):
                found += leftovers(value, f"{where}.{key}")
    elif isinstance(record, list):
        for i, value in enumerate(record):
            found += leftovers(value, f"{where}[{i}]")
    elif pathlike(record, web=True) and not in_repo(record) and not anonymous(record):
        found.append((where, record))
    return found


_REPO = Path(__file__).resolve().parent.parent


def in_repo(value):
    """A relative path to a file of this repository (a record citing its protocol or a sibling record:
    'records/benchmarks/x.md'): part of the repository, so not a leftover. Absolute paths, '..', '~' and files that
    are not in the repository stay leftovers."""
    if not isinstance(value, str) or value.startswith(("/", "~", "\\")) or ".." in value.split("/") or ":" in value:
        return False
    head, _, rest = value.partition(" ")
    if rest.startswith("("):                    # 'scripts/x.py (its subcommands)': the file named before the note
        value = head
    try:
        found = (_REPO / value).is_file()
    except OSError:                             # (a sentence longer than a file name may be: no file, a leftover)
        return False
    return found and not export_ignored(value)


def export_ignored(value):
    """A repository path that a release does not ship (an export-ignore line of .gitattributes, e.g. internal/): a
    record citing it names a file its readers do not have."""
    for line in (_REPO / ".gitattributes").read_text(encoding="utf-8").splitlines() if (_REPO / ".gitattributes").is_file() else []:
        parts = line.split("#", 1)[0].split()
        if len(parts) >= 2 and "export-ignore" in parts[1:]:
            pattern = parts[0].lstrip("/")
            if value == pattern.rstrip("/") or (pattern.endswith("/") and value.startswith(pattern)):
                return True
    return False


def anonymous(value):
    """A value that names no place: a path below a placeholder ('<run dir>/arms/x.json', '<private>') or a bare
    file pattern ('*.mrcs')."""
    return isinstance(value, str) and (bool(re.match(r"<[^<>/]+>(?:[/\\]|$)", value)) or
                                       bool(re.fullmatch(r"\*\.[A-Za-z0-9]+", value)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--case", help="anonymous case ID to record (e.g. case_01)")
    a = p.parse_args(argv)
    bad = 0
    for name in a.files:
        path = Path(name)
        record = json.loads(path.read_text())
        if "arguments" in record:
            record["arguments"] = public_arguments(record["arguments"], a.case or record["arguments"].get("case"))
        path.write_text(json.dumps(record, indent=2) + "\n")
        for where, value in leftovers(record):
            print(f"{path.name}: {where} looks like a path: {value[:80]}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
