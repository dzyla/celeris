# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Write docs/wiki as a GitHub wiki (github.com/dzyla/celeris/wiki): one page per file, index.md as Home, a sidebar
of the concept and job pages, and every {{code celeris.mod.fn}} replaced by that function's source as it is at the
given commit (folded, with its file and lines on GitHub). [[name]] links are GitHub wiki links already ([[Title|name]]
with the page's own title); $...$ / $$...$$ math is GitHub's. {{figure name "caption"}} becomes a <picture> of
figures/<name> (light by default, dark for a dark theme; docs/wiki/figures is copied to OUT_DIR/figures) with the
caption below it; {{refs ...}} a numbered list from citations.REFS.

    PYTHONPATH=. python scripts/export_github_wiki.py OUT_DIR [--commit SHA]
    cd OUT_DIR && git add -A && git commit -m "..." && git push        # OUT_DIR: a clone of celeris.wiki.git

Needs the package importable (the sources are read with inspect, as the dashboard's wiki does).
"""
from __future__ import annotations

import argparse
import inspect
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from celeris import citations, wiki  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB = "https://github.com/dzyla/celeris"


def page_name(name: str) -> str:
    return "Home" if name == "index" else name


def code_md(ref: str, commit: str) -> str:
    obj = inspect.unwrap(wiki.resolve(ref))
    src = inspect.getsource(obj)
    lines, first = inspect.getsourcelines(obj)
    rel = os.path.relpath(inspect.getsourcefile(obj) or "", ROOT).replace(os.sep, "/")
    last = first + len(lines) - 1
    url = f"{GITHUB}/blob/{commit}/{rel}#L{first}-L{last}"
    fence = "````" if "```" in src else "```"
    return (f"<details><summary><code>{ref}</code> · {rel}:{first} · {len(lines)} lines</summary>\n\n"
            f"{fence}python\n{src.rstrip()}\n{fence}\n\n</details>\n\n[{rel} lines {first}-{last} on GitHub]({url})\n")


def figure_md(name: str, caption: str, number: int) -> str:
    """A {{figure}} as GitHub shows it: the light image by default, the dark one for a dark theme (both copied to the
    wiki's figures/ folder by main), the caption as Markdown below it."""
    dark, light = wiki.figure_files(name) or (f"{name}.svg", f"{name}.light.svg")
    return (f'<picture><source media="(prefers-color-scheme: dark)" srcset="figures/{dark}">'
            f'<img src="figures/{light}" alt="Figure {number}" width="100%"></picture>\n\n'
            f"*Figure {number}.* {caption}\n")


SITE = "https://dzyla.github.io/celeris"
SITE_WIKI = SITE + "/wiki"      # the same pages with their interactive figures (scripts/build_site_wiki.py)


def demo_md(name: str, caption: str, page: str) -> str:
    """A {{demo}} on GitHub, whose wiki runs no scripts: a link to the same figure on the project site, and its caption."""
    return (f"> **Interactive figure**: [open it on the project site]({SITE_WIKI}/{page}.html#demo-{name}) (or in the "
            f"Celeris dashboard, at /docs/wiki; GitHub's wiki runs no scripts). {caption}\n")


HOME_INTRO = ("The same pages are served by the dashboard at /docs/wiki (the *How it works* links beside each job form and "
              "job page). Here the source of each function is shown as it is at commit `{short}` (open a folded block; "
              "the link under it opens the file at those lines on GitHub). The pages are generated from "
              "[docs/wiki]({github}/tree/{commit}/docs/wiki); the job pages are listed below and in the sidebar.")


def convert(name: str, commit: str) -> str:
    md = open(os.path.join(wiki.WIKI_DIR, name + ".md"), encoding="utf-8").read()
    if name == "index":
        # the index's first paragraph is about reading the files raw or in the dashboard; {{jobs}} is filled there
        head, _, rest = md.partition("\n\n")
        _, _, rest = rest.partition("\n\n")
        md = (head + "\n\n" + HOME_INTRO.format(short=commit[:7], commit=commit, github=GITHUB) + "\n\n" + rest)
        md = md.replace("{{jobs}}", wiki._job_table())
    md = re.sub(r"^\{\{code\s+([\w.]+)\s*\}\}\s*$", lambda m: code_md(m.group(1), commit), md, flags=re.M)
    # the dashboard's job connection page: on GitHub, the project site's copy
    md = re.sub(r"\]\(/docs/job-connections(#[^)]*)?\)", lambda m: f"]({SITE}/job-connections.html{m.group(1) or ''})", md)
    number = iter(range(1, 1000))
    md = wiki._FIGURE.sub(lambda m: figure_md(m.group(1), m.group(2), next(number)), md)
    md = wiki._DEMO.sub(lambda m: demo_md(m.group(1), m.group(2), name), md)
    md = wiki._REFS.sub(lambda m: "\n".join(citations.markdown([citations.REFS[k] for k in m.group(1).split()])), md)

    def link(m):
        target = m.group(1)
        return f"[[{wiki._title(target)}|{page_name(target)}]]"
    md = re.sub(r"\[\[([\w-]+)\]\]", link, md)
    # in a table row the | of [[Title|page]] would split the cell: a plain link to the page there
    md = "\n".join(re.sub(r"\[\[([^\]|]+)\|([\w-]+)\]\]", r"[\1](\2)", ln) if ln.lstrip().startswith("|") else ln
                   for ln in md.split("\n"))
    return md


def sidebar() -> str:
    out = ["**[[Home]]**", "", "**Concepts**", ""]
    out += [f"- [[{title}|{name}]]" for name, title in wiki.CONCEPTS]
    concept = {n for n, _ in wiki.CONCEPTS}
    jobs = sorted(set(wiki.names()) - concept - {"index"}, key=lambda n: wiki._title(n).lower())
    out += ["", "**Job pages**", ""] + [f"- [[{wiki._title(n)}|{n}]]" for n in jobs]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--commit", default="", help="the commit the code links point at (default: this checkout's HEAD)")
    a = ap.parse_args()
    commit = a.commit or subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                                        text=True).stdout.strip() or "main"
    os.makedirs(a.out, exist_ok=True)
    keep = {".git"}
    for f in os.listdir(a.out):                      # pages removed from docs/wiki go from the wiki too
        if f.endswith(".md") and f not in keep:
            os.remove(os.path.join(a.out, f))
    for name in wiki.names():
        with open(os.path.join(a.out, page_name(name) + ".md"), "w", encoding="utf-8") as fh:
            fh.write(convert(name, commit))
    figs = os.path.join(a.out, "figures")                 # the figures, as the pages reference them
    shutil.rmtree(figs, ignore_errors=True)
    if os.path.isdir(wiki.FIG_DIR):
        shutil.copytree(wiki.FIG_DIR, figs, ignore=lambda d, fs: [f for f in fs if not wiki.FIG_FILE.fullmatch(f)])
    with open(os.path.join(a.out, "_Sidebar.md"), "w", encoding="utf-8") as fh:
        fh.write(sidebar())
    with open(os.path.join(a.out, "_Footer.md"), "w", encoding="utf-8") as fh:
        fh.write(f"Generated from [docs/wiki]({GITHUB}/tree/{commit}/docs/wiki) at commit `{commit[:7]}` by "
                 f"`scripts/export_github_wiki.py`; edit the files there, not this wiki. The dashboard shows the same "
                 f"pages with rendered equations under Docs > How it works.\n")
    print(f"{len(wiki.names())} pages -> {a.out} (code at {commit[:7]})")


if __name__ == "__main__":
    main()
