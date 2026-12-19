# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Write docs/wiki as static pages for the project site (dzyla.github.io/celeris/wiki/): every page exactly as the
dashboard serves it at /docs/wiki (celeris.wiki.page: math as SVG, figures in both themes, the source of each
{{code}} function folded, references, and the interactive figures drawn in the browser by web/wikidemo.js with
web/wikimodel.js and web/wikispike.js - no server, no network).

    PYTHONPATH=. python scripts/build_site_wiki.py OUT_DIR [--commit SHA]

writes OUT_DIR/wiki/<page>.html (index.html = the wiki's home), OUT_DIR/wiki/figures/<file> (the figures the pages
use) and OUT_DIR/wiki/js/<file> (the demo scripts). The dashboard's absolute addresses are made relative to the site:
/docs/wiki/<page> -> <page>.html, /docs/wiki/figures/<f> -> figures/<f>, /web/<f>.js -> js/<f>.js, the back link to
the dashboard -> the site's home and the wiki's home; links to other documents of docs/ open their file on GitHub,
and every GitHub link names the commit the pages were built from (--commit, else $GITHUB_SHA, else HEAD). Run by
.github/workflows/pages.yml after the site's own pages are copied; needs the package importable (the {{code}} blocks
read the installed source with inspect, as the dashboard's wiki does).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from celeris import wiki  # noqa: E402

GITHUB = "https://github.com/dzyla/celeris"
JS = ("wikimodel.js", "wikispike.js", "wikidemo.js")
BACK = re.compile(r'<p class="back">.*?</p>', re.S)


def commit_of(given: str | None) -> str:
    if given:
        return given
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip() or "main"
    except (OSError, subprocess.CalledProcessError):
        return "main"


def site_url(url: str, blob: str, figures: set[str]) -> str:
    """One address of a dashboard page as the site's (a figure it names is added to `figures`). Full URLs, fragments
    and relative addresses are kept; the dashboard's absolute ones are mapped, their query dropped."""
    if not url.startswith("/") or url.startswith("//"):
        return url
    path, frag = (url.split("#", 1) + [""])[:2]
    frag = f"#{frag}" if "#" in url else ""
    path = path.split("?", 1)[0]
    if path in ("/docs/wiki", "/docs/wiki/", "/docs/wiki/index"):
        return f"index.html{frag}"
    if path.startswith("/docs/explain/"):              # an interactive explainer (docs/explain/*.html, copied to the site)
        return f'../explain/{path.rsplit("/", 1)[1]}.html{frag}'
    if path.startswith("/docs/wiki/figures/"):
        f = path.rsplit("/", 1)[1]
        figures.add(f)
        return f"figures/{f}{frag}"
    if path.startswith("/docs/wiki/"):
        return f'{path.rsplit("/", 1)[1]}.html{frag}'
    if path.startswith("/web/") and path[5:] in JS:
        return f"js/{path[5:]}{frag}"
    if path == "/docs/job-connections":                # a page the site has too (scripts/job_connections_diagram.py)
        return f"../job-connections.html{frag}"
    if path.startswith("/docs/"):                      # another document of docs/: its file on GitHub
        rel = path[len("/docs/"):]
        return f'{blob}docs/{rel if rel.endswith(".md") else rel + ".md"}{frag}'
    if path in ("/", "/project"):                      # the dashboard: the site's home
        return f"../index.html{frag}"
    if path == "/favicon.svg":
        return "../assets/logo.svg"
    return f"{GITHUB}{frag}"                           # another dashboard-only address: the repository


def relink(page: str, commit: str, figures: set[str]) -> str:
    """The dashboard's page with the site's relative addresses (figures used are added to `figures`)."""
    blob = f"{GITHUB}/blob/{commit}/"
    page = BACK.sub('<p class="back"><a href="../index.html">&larr; Celeris</a> &middot; <a href="index.html">Wiki</a></p>',
                    page, count=1)
    page = page.replace('<link rel="icon" href="/favicon.svg">', '<link rel="icon" type="image/svg+xml" href="../assets/logo.svg">')

    def attr(m: re.Match) -> str:
        name, value = m.group(1), m.group(2)
        if value.startswith(f"{GITHUB}/blob/main/"):   # GitHub links name the commit (text inside <pre> is left as it is)
            value = blob + value[len(f"{GITHUB}/blob/main/"):]
        if name == "srcset":                           # candidates "url [descriptor]", comma-separated
            value = ", ".join(" ".join([site_url(c.split()[0], blob, figures)] + c.split()[1:])
                              for c in value.split(",") if c.strip())
        else:
            value = site_url(value, blob, figures)
        return f'{name}="{value}"'
    return re.sub(r'\b(href|src|srcset)="([^"]*)"', attr, page)


def build(out: str, commit: str) -> list[str]:
    """Write every page; returns the page names written."""
    repo, wiki.REPO = wiki.REPO, f"{GITHUB}/blob/{commit}/"     # the {{code}} links: the file at this commit
    try:
        return _build(out, commit)
    finally:
        wiki.REPO = repo


def _build(out: str, commit: str) -> list[str]:
    d = os.path.join(out, "wiki")
    os.makedirs(os.path.join(d, "figures"), exist_ok=True)
    os.makedirs(os.path.join(d, "js"), exist_ok=True)
    figures: set[str] = set()
    done = []
    for name in wiki.names():
        page = wiki.page(name)
        if page is None:
            continue
        with open(os.path.join(d, f"{name}.html"), "w", encoding="utf-8") as fh:
            fh.write(relink(page, commit, figures))
        done.append(name)
    for f in sorted(figures):
        src = wiki.figure_path(f)
        if src:
            shutil.copyfile(src, os.path.join(d, "figures", f))
    web = os.path.join(ROOT, "celeris", "web")
    for f in JS:
        shutil.copyfile(os.path.join(web, f), os.path.join(d, "js", f))
    return done


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="the site folder (wiki/ is written inside it)")
    ap.add_argument("--commit", help="the commit GitHub links name (default: $GITHUB_SHA, else HEAD)")
    a = ap.parse_args(argv)
    done = build(a.out, commit_of(a.commit))
    print(f"{len(done)} wiki pages -> {os.path.join(a.out, 'wiki')}")


if __name__ == "__main__":
    main()
