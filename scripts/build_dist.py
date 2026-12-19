# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Build the release's source distribution and wheel from a committed revision.

    python scripts/build_dist.py [--rev HEAD] [--out dist]

The tree is `git archive REV` (what a release zip holds: export-ignore applies, uncommitted edits do not), so the
packages hold exactly the release. In an unpacked release zip (no .git) the folder itself is that tree and is built as
it is. The output folder is left with this build's sdist and wheel only (earlier celeris-* packages in it are
removed), so `docker build --build-arg WHEEL=...` and a glob over it find one wheel. The documents the dashboard and the MCP server read at run time (the user guides
and reference pages of `celeris.mdpage.DOCS`, the wiki with its figures) live in docs/, outside the package; they are
copied into `celeris/_docs/` of that tree before the build, where `mdpage.docs_path` and `wiki.WIKI_DIR` find them in an
installed wheel. A plain `python -m build` of a checkout builds the same package without them: the guide pages then
link to the online copy.

The build is pinned: setuptools at SETUPTOOLS (the version the tested release wheel was built with, through
PIP_CONSTRAINT into build's isolated environment) and file times at the commit's time (SOURCE_DATE_EPOCH). The wheel
honours SOURCE_DATE_EPOCH; the sdist (setuptools' tar) does not - it keeps the build's file times, the builder's user
and group names and the umask's modes - so it is written again with the commit's time, no owner and 644 / 755 modes
(normalize_sdist): two builds of one commit then give the same bytes for both files.

Needs the `build` package (`pip install build`) and, in a checkout, git. Prints the files written.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETUPTOOLS = "84.2.1"           # the build backend's version (pyproject's build-system asks >= 77)


def docs_names(src: str) -> tuple:
    """mdpage.DOCS of the archived tree (mdpage imports only the standard library)."""
    spec = importlib.util.spec_from_file_location("_mdpage_of_release", os.path.join(src, "celeris", "mdpage.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return tuple(m.DOCS)


def add_docs(src: str) -> int:
    """Copy the served documents of src/docs into src/celeris/_docs; returns the number of files copied."""
    docs, dest = os.path.join(src, "docs"), os.path.join(src, "celeris", "_docs")
    n = 0
    for name in docs_names(src):
        p = os.path.join(docs, name + ".md")
        if os.path.isfile(p) and not os.path.islink(p):             # (served documents are plain files: mdpage.doc_file)
            os.makedirs(dest, exist_ok=True)
            shutil.copy2(p, dest)
            n += 1
    wiki = os.path.join(docs, "wiki")
    if os.path.isdir(wiki):
        for sub in ("", "figures"):
            d = os.path.join(wiki, sub)
            if not os.path.isdir(d):
                continue
            out = os.path.join(dest, "wiki", sub)
            os.makedirs(out, exist_ok=True)
            for f in sorted(os.listdir(d)):
                q = os.path.join(d, f)
                if os.path.isfile(q) and not os.path.islink(q) and (sub or f.endswith(".md")):
                    shutil.copy2(os.path.join(d, f), out)
                    n += 1
    explain = os.path.join(docs, "explain")                          # interactive explainers (wiki.explain_path)
    if os.path.isdir(explain):
        out = os.path.join(dest, "explain")
        os.makedirs(out, exist_ok=True)
        for f in sorted(os.listdir(explain)):
            q = os.path.join(explain, f)
            if f.endswith(".html") and os.path.isfile(q) and not os.path.islink(q):
                shutil.copy2(q, out)
                n += 1
    return n


def _tree(rev: str, src: str) -> int:
    """The release tree into src: `git archive rev` in a checkout, else (an unpacked release zip: already that tree) a
    copy of this folder without build outputs. Returns its time for SOURCE_DATE_EPOCH."""
    dot = os.path.join(ROOT, ".git")
    if os.path.isdir(dot) or os.path.isfile(dot):
        raw = subprocess.run(["git", "archive", "--format=tar", rev], cwd=ROOT, capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            t.extractall(src, filter="data")
        return int(subprocess.run(["git", "log", "-1", "--format=%ct", rev], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip())
    if rev != "HEAD":
        raise SystemExit(f"--rev {rev}: this folder is not a git checkout (an unpacked release builds as it is)")
    shutil.copytree(ROOT, src, symlinks=True, ignore=shutil.ignore_patterns("dist", "build", "*.egg-info", "__pycache__"))
    return int(os.path.getmtime(os.path.join(ROOT, "pyproject.toml")))


def normalize_sdist(path: str, when: int) -> None:
    """Rewrite the sdist path in place: every member's time `when`, owner 0 / "" and mode 644 (755 for folders and
    executables), the gzip header's time `when`. Member order and contents are kept."""
    out = io.BytesIO()
    with tarfile.open(path, "r:gz") as src, \
            gzip.GzipFile(filename=os.path.basename(path)[:-3], mode="wb", fileobj=out, mtime=when) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as dst:
        for m in src.getmembers():
            data = src.extractfile(m) if m.isfile() else None
            m.mtime, m.uid, m.gid, m.uname, m.gname = when, 0, 0, "", ""
            m.mode = 0o755 if (m.isdir() or m.mode & 0o111) else 0o644
            m.pax_headers = {}
            dst.addfile(m, data)
    with open(path, "wb") as fh:
        fh.write(out.getvalue())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rev", default="HEAD", help="the commit or tag to build (default HEAD)")
    ap.add_argument("--out", default=os.path.join(ROOT, "dist"), help="folder for the sdist and wheel (default dist/)")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    with tempfile.TemporaryDirectory(prefix="celeris-build-", dir=os.environ.get("CELERIS_BUILD_TMP")) as tmp:
        src = os.path.join(tmp, "src")
        when = _tree(a.rev, src)
        n = add_docs(src)
        print(f"{a.rev}: {n} documents copied into celeris/_docs", flush=True)
        os.makedirs(out, exist_ok=True)
        for f in os.listdir(out):                                    # one build's packages only (docker build, globs)
            if f.startswith("celeris-") and f.endswith((".whl", ".tar.gz")):
                os.remove(os.path.join(out, f))
        pin = os.path.join(tmp, "build-constraints.txt")
        with open(pin, "w", encoding="utf-8") as fh:
            fh.write(f"setuptools=={SETUPTOOLS}\n")
        env = dict(os.environ, PIP_CONSTRAINT=pin, SOURCE_DATE_EPOCH=str(when))
        subprocess.run([sys.executable, "-m", "build", "--outdir", out, src], check=True, env=env)
        for f in os.listdir(out):
            if f.startswith("celeris-") and f.endswith(".tar.gz"):
                normalize_sdist(os.path.join(out, f), when)
    for f in sorted(os.listdir(out)):
        if f.startswith("celeris-"):
            print(os.path.join(out, f))
    return 0


if __name__ == "__main__":
    sys.exit(main())
