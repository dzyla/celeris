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


def pathlike(value):
    """A path or file name; a slash with spaces either side is prose ("+1 / +2 / -3"), not a path, nor are units
    (A/px) and RELION project-relative job paths (_NOT_PATHS)."""
    return isinstance(value, str) and bool(_PATHLIKE.search(re.sub(r"\s/\s", " ", _NOT_PATHS.sub(" ", value))))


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
    elif pathlike(record) and not in_repo(record) and not anonymous(record):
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
    return (_REPO / value).is_file()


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
